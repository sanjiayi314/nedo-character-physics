"""Per-cage substep reductions. Vertex and element IDs use original local order throughout."""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace
import json
import math

import numpy as np
import torch

from .hybrid_solver import save_checkpoint


def _six_volumes(x, tets):
    # float64: flat tets lose their volume to float32 cancellation (false inversions).
    a, b, c, d = x.double()[tets].unbind(1)
    return (torch.linalg.cross(b - a, c - a) * (d - a)).sum(-1)


def _lengths(x, edges):
    return torch.linalg.vector_norm(x[edges[:, 0]] - x[edges[:, 1]], dim=-1)


def _snapshot(state):
    return SimpleNamespace(
        positions=state.positions.detach().clone(), velocity=state.velocity.detach().clone(),
        previous_velocity=None if state.previous_velocity is None else state.previous_velocity.detach().clone(),
        history=None if state.history is None else state.history.clone(), frame=state.frame,
    )


class _Cage:
    def __init__(self, soft, nc, device):
        tr = soft.tet_result
        self.name, self.index = soft.cage_name, int(soft.index)
        self.sl = slice(nc + soft.vert_slice.start, nc + soft.vert_slice.stop)
        self.ids = torch.as_tensor(tr.tets, device=device, dtype=torch.long)
        self.faces = torch.as_tensor(tr.boundary_faces, device=device, dtype=torch.long)
        rest = torch.as_tensor(tr.vertices, device=device, dtype=torch.float32)
        self.rest_v = _six_volumes(rest, self.ids)
        if not torch.isfinite(self.rest_v).all() or (self.rest_v == 0).any():
            raise ValueError(f"Invalid reference tetrahedra in {self.name}")
        neighbors = defaultdict(list)
        for i, face in enumerate(tr.boundary_faces):
            for a, b in combinations(face.tolist(), 2):
                neighbors[min(a,b), max(a,b)].append(i)
        self.edges = torch.tensor(list(neighbors), device=device, dtype=torch.long)
        self.hinges = torch.tensor([pair for pair in neighbors.values() if len(pair) == 2],
                                   device=device, dtype=torch.long).reshape(-1, 2)
        self.rest_l = _lengths(rest, self.edges)
        if (self.rest_l <= 0).any():
            raise ValueError(f"Zero reference edge in {self.name}")
        # Small lookup on CPU for the winning edge. No per-substep transfer of vertex buffers.
        self.incident = defaultdict(list)
        for i, tet in enumerate(tr.tets):
            for a, b in combinations(tet.tolist(), 2):
                key = min(a,b), max(a,b)
                if key in neighbors:
                    self.incident[key].append(i)
        self.rest_mm3 = (self.rest_v.abs() * (1e9 / 6)).cpu().numpy()
        self.free = torch.as_tensor(np.flatnonzero(~tr.pin_mask), device=device)
        self.pins = torch.as_tensor(np.flatnonzero(tr.pin_mask), device=device)
        # 4-pinned tets are strictly kinematic. 3-pinned tets remain solver-controlled
        # UNLESS their pinned base triangle itself kinematically collapses (<25% area)
        # or flips normal (e.g., concave rig crease bending sharper than pin offset).
        pin_flags = np.asarray(tr.pin_mask, dtype=bool)[tr.tets]
        pin_count = pin_flags.sum(axis=1)
        self.four_pin_mask = torch.as_tensor(pin_count == 4, device=device, dtype=torch.bool)
        tri_tet_ids = np.flatnonzero(pin_count == 3)
        self.tri_tet_ids = torch.as_tensor(tri_tet_ids, device=device, dtype=torch.long)
        if len(tri_tet_ids):
            tri_verts = np.array(
                [tr.tets[tid][pin_flags[tid]] for tid in tri_tet_ids], dtype=np.int64
            )
            self.tri_pins = torch.as_tensor(tri_verts, device=device, dtype=torch.long)
            p0, p1, p2 = rest.double()[self.tri_pins].unbind(1)
            c0 = torch.linalg.cross(p1 - p0, p2 - p0)
            a0 = c0.norm(dim=-1).clamp_min(1e-20)
            self.tri_rest_area = a0
            self.tri_prev_normal = c0 / a0[:, None]
            self.tri_folded = torch.zeros(len(tri_tet_ids), device=device, dtype=torch.bool)
        else:
            self.tri_pins = None
            self.tri_rest_area = None
            self.tri_prev_normal = None
            self.tri_folded = None

    def reduce(self, state, order, pin_error, depths, domain_order):
        ids = order[self.sl]
        x = state.positions[ids]
        volumes = _six_volumes(x, self.ids) / self.rest_v
        kinematic_mask = self.four_pin_mask.clone()
        if self.tri_pins is not None:
            p0, p1, p2 = x.double()[self.tri_pins].unbind(1)
            cross = torch.linalg.cross(p1 - p0, p2 - p0)
            area = cross.norm(dim=-1)
            safe_area = area.clamp_min(1e-20)
            normal = cross / safe_area[:, None]
            collapsed_or_flipped = (area < 0.25 * self.tri_rest_area) | (
                (normal * self.tri_prev_normal).sum(-1) <= 0.0
            )
            still_inverted = volumes[self.tri_tet_ids] <= 0
            # Only latch a kinematic fold when the base collapse/flip actually coincides with
            # an inverted tet; never carry an un-inverted base event across to a later free-apex flip.
            self.tri_folded = (self.tri_folded | collapsed_or_flipped) & still_inverted
            self.tri_prev_normal = torch.where(
                (area > 1e-18)[:, None], normal, self.tri_prev_normal
            )
            kinematic_mask[self.tri_tet_ids] = self.tri_folded
        solver_mask = ~kinematic_mask
        if solver_mask.any():
            solver_vols = torch.where(solver_mask, volumes, torch.full_like(volumes, float("inf")))
            min_vol, cell = solver_vols.min(0)
        else:
            min_vol = volumes.new_ones(())
            cell = torch.tensor(-1, device=x.device, dtype=torch.long)
        solver_invs = ((volumes <= 0) & solver_mask).sum()
        pinned_invs = ((volumes <= 0) & kinematic_mask).sum()
        lengths = _lengths(x, self.edges)
        ratio, edge_id = (lengths / self.rest_l).max(0)
        change, change_id = (lengths - self.rest_l).abs().max(0)
        a, b = self.edges.index_select(0, edge_id.reshape(1))[0]
        e0 = self.rest_l.gather(0, edge_id.reshape(1))[0]
        z = x.new_zeros(())
        no_id = z - 1
        pin_err, pin_id = z, no_id
        if len(self.pins):
            pin_err, p = pin_error[ids[self.pins]].max(0)
            pin_id = self.pins.gather(0, p.reshape(1))[0]
        depth, d_id = depths[ids].max(0)
        rms, p99, max_grad, max_upd = z, z, no_id, no_id
        scale = x.new_zeros(3)
        h = state.history
        if h is not None:
            key = f"cage:{self.index}"
            domain = domain_order.index(key) if key in domain_order else len(domain_order) - 1
            scale = h.log_scale[0, domain].exp()
            if len(self.free):
                free = ids[self.free]
                grad = h.last_gradient[0, free]
                upd = h.last_update[0, free].norm(dim=-1)
                rms = grad.square().mean().sqrt()
                p99 = torch.quantile(upd, 0.99)
                max_grad = self.free.gather(0, grad.norm(dim=-1).argmax().reshape(1))[0]
                max_upd = self.free.gather(0, upd.argmax().reshape(1))[0]
        angle, face_id = z, no_id
        if len(self.hinges):
            u, v, w = x[self.faces].unbind(1)
            normals = torch.nn.functional.normalize(torch.linalg.cross(v - u, w - u), dim=-1)
            pair = normals[self.hinges]
            cos, hinge = (pair[:,0] * pair[:,1]).sum(-1).min(0)
            angle = torch.rad2deg(cos.clamp(-1, 1).acos())
            face_id = self.hinges[:,0].gather(0, hinge.reshape(1))[0]
        return torch.stack((min_vol.to(x.dtype), cell, solver_invs, ratio, a, b, e0 * 1000,
                            (ratio - 1) * e0 * 1000, change * 1000, change_id, pin_err * 1000,
                            pin_id, depth * 1000, d_id, rms, max_grad, p99 * 1000, max_upd,
                            *scale.unbind(), angle, face_id, pinned_invs))

    def decode(self, row):
        a, b = int(row[4]), int(row[5])
        adj = self.incident[a, b]
        return dict(cage_id=self.index, name=self.name, min_signed_volume_ratio=row[0],
                    tet_id=int(row[1]), inversions=int(row[2]), pinned_base_inversions=int(row[23]),
                    max_edge_ratio=row[3],
                    edge=[a,b], edge_rest_mm=row[6], edge_delta_mm=row[7],
                    max_abs_edge_delta_mm=row[8], abs_edge_id=int(row[9]),
                    adjacent_tets=adj, adjacent_rest_mm3=self.rest_mm3[adj].tolist(),
                    pin_error_mm=row[10], pin_vertex=int(row[11]), penetration_mm=row[12],
                    penetration_vertex=int(row[13]), gradient_rms=row[14], peak_gradient_vertex=int(row[15]),
                    update_p99_mm=row[16], peak_update_vertex=int(row[17]), step_xyz=row[18:21],
                    max_dihedral_deg=row[21], boundary_face=int(row[22]))


class CageMonitor:
    """Capture before/after the first invalid substep. Never export a failed state."""
    def __init__(self, config, softs, nc, device, outbox, run_signature, dt):
        self.cages = [_Cage(s, nc, device) for s in softs]
        self.out = Path(outbox)
        self.first = int(config.get("frame_start", 1))
        self.tag, self.dt = run_signature, float(dt)
        self.last = None
        self.data = {"frames": [], "growth": {}, "duration_s": {}}
        options = config.get("solver", {})
        self.limit = float(options.get("divergence_edge_ratio", 3.0))
        self.window = int(options.get("divergence_substeps", 4))
        if not math.isfinite(self.limit) or self.limit <= 1 or self.window < 2:
            raise ValueError("Divergence requires an edge ratio > 1 and at least two substeps")

    def start(self, state, data=None):
        if data is not None:
            self.data = data
        self.last = _snapshot(state)

    def fail(self, state, record, reason):
        meta = {"run_signature": self.tag, "reason": reason, **record}
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "first_failure.json").write_text(
            json.dumps(meta, allow_nan=False, indent=2, ensure_ascii=False), encoding="utf-8")
        for name, snapshot in (("last_good", self.last), ("first_bad", state)):
            if snapshot is not None:
                save_checkpoint(self.out / (name + ".pt"), snapshot, frame_index=record["anim_frame"],
                                metadata={**meta, "snapshot": name}, pre_roll_done=record["phase"] != "pre_roll")
        self.write()
        raise FloatingPointError(f"{reason} at {record['phase']} frame {record['frame']}, "
                                 f"substep {record['substep']}. See first_failure.json")

    @torch.no_grad()
    def observe(self, solver, state, inv_perm, body, pins, f, substep, phase="animation"):
        record = dict(phase=phase, frame=f + self.first, anim_frame=f, substep=int(substep), cages=[])
        h = state.history
        tensors = [state.positions, state.velocity, state.previous_velocity]
        if h is not None:
            tensors += [h.last_gradient, h.last_update, h.log_scale]
        if not torch.stack([t.isfinite().all() for t in tensors if t is not None]).all():
            invalid = (~state.positions.isfinite().all(-1)) | (~state.velocity.isfinite().all(-1))
            if h is not None:
                invalid |= ~(h.last_gradient[0].isfinite() & h.last_update[0].isfinite()).all(-1)
            record["affected_cages"] = [c.index for c in self.cages if invalid[inv_perm[c.sl]].any()]
            self.fail(state, record, "non-finite solver state")
        pin_error = state.positions.new_zeros(len(state.positions))
        if pins is not None:
            pin_error[solver.pin_indices] = (state.positions[solver.pin_indices] - pins).norm(dim=-1)
        depths = torch.zeros_like(pin_error)
        if solver.body_query is not None:
            contact = solver.body_query.query(state.positions, body)
            depths = (-(state.positions[:, None] - contact.collision_points) *
                      contact.collision_normals).sum(-1).clamp_min(0).amax(-1)
        reductions = [c.reduce(state, inv_perm, pin_error, depths, solver.domain_order) for c in self.cages]
        if reductions:
            packed = torch.stack(reductions).cpu().numpy()
            if not np.isfinite(packed).all():
                self.fail(state, record, "non-finite cage diagnostics")
            record["cages"] = [c.decode(row) for c, row in zip(self.cages, packed.tolist())]
        for row in record["cages"]:
            key = str(row["cage_id"])
            if row["inversions"]:
                self.fail(state, record, f"inverted or collapsed tet in cage {key}")
            peak, count = self.data["growth"].get(key, [1.0, 0])
            current = row["max_edge_ratio"]
            count = count + 1 if current >= self.limit and current > peak else 0
            self.data["growth"][key] = [current, count]
            if count >= self.window:
                self.fail(state, record, f"sustained edge growth in cage {key}")
            duration = self.data["duration_s"].get(key, 0.0)
            if phase == "animation" and substep and row["penetration_mm"] > 0:
                duration += self.dt
            self.data["duration_s"][key] = duration
        frames = self.data["frames"]
        if not frames or frames[-1]["anim_frame"] != f or frames[-1]["phase"] != phase:
            frames.append({"frame": self.first + f, "anim_frame": f, "phase": phase, "samples": [],
                           "max_penetration_mm": {}, "min_signed_volume_ratio": {}})
        current = frames[-1]
        current["samples"].append({"substep": int(substep), "cages": record["cages"]})
        for r in record["cages"]:
            k = str(r["cage_id"])
            pen = current["max_penetration_mm"]
            vol = current["min_signed_volume_ratio"]
            pen[k] = max(pen.get(k, 0), r["penetration_mm"])
            vol[k] = min(vol.get(k, math.inf), r["min_signed_volume_ratio"])
        self.last = _snapshot(state)

    def write(self):
        from .runner import _atomic_write_json
        _atomic_write_json(self.out / "cage_diagnostics.json",
                           {"run_signature": self.tag, "dt": self.dt, **self.data})
