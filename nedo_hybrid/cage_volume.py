# SPDX-License-Identifier: Apache-2.0
"""Opt-in conservative bulk energy on closed connected soft-body volumes.

Both modes complement the existing local SNH material with
E = kappa * (V - V0)**2 / (2*V0).
``cage`` applies it to each physical cage's total volume. ``nodal`` applies it
to each vertex's dual volume (Bonet-Burton averaged nodal pressure, ANP), which
keeps displaced tissue local without the locking of per-tetrahedron volume.
Neither contains positional targets, surface-offsetting steps or post-DAT edits.
"""
from __future__ import annotations

import math
import numbers
import numpy as np

MAX_CLOSEUP_VOLUME_BULK_PA = 1_000_000.0
VALID_CLOSEUP_VOLUME_MODES = ("cage", "nodal")


def parse_closeup_volume_mode(value) -> str:
    if value is None:
        return "cage"
    if not isinstance(value, str) or value not in VALID_CLOSEUP_VOLUME_MODES:
        raise ValueError("closeup_volume_mode must be 'cage' or 'nodal'")
    return value


def parse_closeup_volume_bulk_pa(value) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError("closeup_volume_bulk_pa must be a finite number in [0, 1000000]")
    value = float(value)
    if not math.isfinite(value) or not 0.0 <= value <= MAX_CLOSEUP_VOLUME_BULK_PA:
        raise ValueError("closeup_volume_bulk_pa must be a finite number in [0, 1000000]")
    return value


def _validate_closed_connected_components(tets, groups) -> None:
    """Reject ambiguous pressure domains, shared/invalid faces and nonmanifold boundaries.

    Each stable physical cage must be a face-connected tetrahedral solid.
    Components touching only by an edge or point are not a coupled fluid volume.
    Boundary vertex links must be single loops as well as edge-manifold.
    """
    tets = np.asarray(tets, dtype=np.int64)
    groups = np.asarray(groups, dtype=np.int64)
    nt = len(tets)
    if not nt or tets.shape != (nt, 4) or groups.shape != (nt,):
        raise ValueError("close-up volume needs tetrahedra with stable cage IDs")
    canonical = np.sort(tets, axis=1)
    if (np.diff(canonical, axis=1) == 0).any() or len(np.unique(canonical, axis=0)) != nt:
        raise ValueError("close-up volume found repeated vertices or duplicate tetrahedra")

    # Outward oriented triangle faces of positively oriented tetrahedra.
    faces = tets[:, ((1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1))].reshape(-1, 3)
    owner = np.repeat(np.arange(nt, dtype=np.int64), 4)
    key = np.sort(faces, axis=1)
    # The parity (-1 vs +1) of the ordered triangle relative to the canonical face.
    f = faces
    odd = ((f[:, 0] > f[:, 1]).astype(np.int8) +
           (f[:, 0] > f[:, 2]).astype(np.int8) +
           (f[:, 1] > f[:, 2]).astype(np.int8)) % 2
    order = np.lexsort((key[:, 2], key[:, 1], key[:, 0]))
    starts = np.r_[0, 1 + np.flatnonzero(np.any(key[order][1:] != key[order][:-1], axis=1))]
    counts = np.diff(np.r_[starts, len(order)])
    if (counts > 2).any():
        raise ValueError("close-up volume found a nonmanifold tetrahedron face")
    pairs = starts[counts == 2]
    p, q = order[pairs], order[pairs + 1]
    if ((odd[p] == odd[q]).any() or (groups[owner[p]] != groups[owner[q]]).any()):
        raise ValueError("close-up volume found inconsistent face winding or a shared-domain face")

    parent = np.arange(nt, dtype=np.int64)
    rank = np.zeros(nt, dtype=np.int8)

    def root(i):
        while int(parent[i]) != i:
            parent[i] = parent[parent[i]]
            i = int(parent[i])
        return i

    for first, second in zip(owner[p].tolist(), owner[q].tolist()):
        a, b = root(first), root(second)
        if a != b:
            if rank[a] < rank[b]:
                a, b = b, a
            parent[b] = a
            if rank[a] == rank[b]:
                rank[a] += 1
    seen = {}
    for i, group in enumerate(groups.tolist()):
        r = root(i)
        if seen.setdefault(group, r) != r:
            raise ValueError("close-up volume requires each physical cage to be face-connected")

    boundary = faces[order[starts[counts == 1]]]
    if not len(boundary):
        raise ValueError("close-up volume has no closed boundary surface")
    edges = boundary[:, ((0, 1), (1, 2), (2, 0))].reshape(-1, 2)
    edge_key = np.sort(edges, axis=1)
    eo = np.lexsort((edge_key[:, 1], edge_key[:, 0]))
    es = np.r_[0, 1 + np.flatnonzero(np.any(edge_key[eo][1:] != edge_key[eo][:-1], axis=1))]
    ec = np.diff(np.r_[es, len(eo)])
    if ((ec != 2).any() or np.any(edges[eo[es], 0] == edges[eo[es + 1], 0])):
        raise ValueError("close-up volume boundary is open, nonmanifold or wrongly oriented")

    # An edge-manifold surface can still pinch at a vertex; the link of a
    # boundary vertex must be one connected cycle, not separate loops.
    links = {}
    for a, b, c in boundary.tolist():
        for v, u, w in ((a, b, c), (b, c, a), (c, a, b)):
            adj = links.setdefault(v, {})
            adj.setdefault(u, set()).add(w)
            adj.setdefault(w, set()).add(u)
    for adj in links.values():
        if any(len(neighbors) != 2 for neighbors in adj.values()):
            raise ValueError("close-up volume boundary vertex is nonmanifold")
        reached = set()
        work = [next(iter(adj))]
        while work:
            v = work.pop()
            if v not in reached:
                reached.add(v)
                work.extend(adj[v] - reached)
        if len(reached) != len(adj):
            raise ValueError("close-up volume boundary vertex has disconnected fans")


class _ClosedSoftVolumeEnergy:
    """Validated closed soft-cage topology and per-tetrahedron volume geometry."""

    term = ""

    def __init__(self, base, model, bulk_pa):
        import torch
        self.base = base
        self.model = model
        self.bulk_pa = parse_closeup_volume_bulk_pa(bulk_pa)
        if self.bulk_pa <= 0:
            raise ValueError("disabled close-up volume must not create an energy wrapper")
        if model.tets is None or not len(model.tets):
            raise ValueError("closeup_volume_bulk_pa requires a soft-body tetrahedral cage")
        if model.tets.dtype not in (torch.int32, torch.int64):
            raise ValueError("close-up volume requires integer tet indices")
        self.tets = model.tets.long().contiguous()
        info = model.hybrid_info
        nc = int(info.num_cloth_verts)
        if ((self.tets < nc).any() or (self.tets >= len(model.rest)).any()
                or self.tets.ndim != 2 or self.tets.shape[1] != 4):
            raise ValueError("close-up volume has invalid physical tet vertex IDs")
        labels = info.tet_cage_ids
        if (labels is None or labels.dtype not in (torch.int32, torch.int64) or
                tuple(labels.shape) != (len(model.rest) - nc,) or (labels < 0).any()):
            raise ValueError("close-up volume requires stable physical-cage vertex IDs")
        cell_labels = labels[self.tets - nc]
        if not (cell_labels == cell_labels[:, :1]).all():
            raise ValueError("close-up volume tetrahedron crosses physical cages")
        self.cage_ids, self.tet_cage_ids = torch.unique(
            cell_labels[:, 0].long(), sorted=True, return_inverse=True)
        self.tet_cage_ids = self.tet_cage_ids.contiguous()
        # Ensure all physical cage labels are actually represented.
        if not torch.equal(self.cage_ids, torch.unique(labels.long(), sorted=True)):
            raise ValueError("close-up volume has an empty physical cage")
        _validate_closed_connected_components(self.tets.cpu().numpy(),
                                               self.tet_cage_ids.cpu().numpy())
        rest_volume = self._geometry(model.rest)[0]
        if not torch.isfinite(rest_volume).all() or (rest_volume <= 0).any():
            raise ValueError("close-up volume requires finite positive rest tetrahedra")
        self._rest_tet_volume = rest_volume.contiguous()

    def __getattr__(self, name):
        from .cloth_controls import _reject_unwrapped_energy_attr
        _reject_unwrapped_energy_attr(type(self).__name__, name)
        return getattr(self.base, name)

    def _geometry(self, x):
        import torch
        tx = x[self.tets].double()
        a, b, c = (tx[:, i] - tx[:, 0] for i in (1, 2, 3))
        da = torch.cross(b, c, dim=-1) / 6.
        db = torch.cross(c, a, dim=-1) / 6.
        dc = torch.cross(a, b, dim=-1) / 6.
        return (a * da).sum(-1), (-da - db - dc, da, db, dc)

    def _candidate_geometry(self, x):
        import torch
        v, derivatives = self._geometry(x)
        if not torch.isfinite(v).all() or (v <= 0).any():
            raise FloatingPointError("close-up volume encountered an inverted/nonfinite candidate")
        return v, derivatives

    @staticmethod
    def _checked_energy(energy):
        import torch
        if not torch.isfinite(energy):
            raise FloatingPointError("nonfinite close-up volume energy")
        return energy

    @staticmethod
    def _checked_gradient(result, dtype):
        import torch
        result = result.to(dtype)
        if not torch.isfinite(result).all():
            raise FloatingPointError("nonfinite close-up volume gradient")
        return result

    def gradient(self, candidate, *args, **kwargs):
        base_gradient = self.base.gradient(candidate, *args, **kwargs)
        _, extra = self.energy_gradient(candidate)
        # Preserve an upstream supplied output buffer and the existing order.
        return base_gradient.add_(extra)

    def evaluate(self, candidate, *args, **kwargs):
        total, terms = self.base.evaluate(candidate, *args, **kwargs)
        extra, _ = self.energy_gradient(candidate, gradient=False)
        terms[self.term] = extra.to(total.dtype)
        return total + terms[self.term], terms


class CageVolumeEnergy(_ClosedSoftVolumeEnergy):
    """Wrap the existing tetrahedral energy; leave the DAT and pin pipeline intact."""

    term = "closeup_cage_volume"

    def __init__(self, base, model, bulk_pa):
        import torch
        super().__init__(base, model, bulk_pa)
        self.rest_cage_volumes = self._reduce(self._rest_tet_volume).contiguous()
        if not torch.isfinite(self.rest_cage_volumes).all() or (self.rest_cage_volumes <= 0).any():
            raise ValueError("close-up volume has invalid rest physical-cage volumes")

    def _reduce(self, tet_volume):
        import torch
        return torch.zeros(len(self.cage_ids), dtype=tet_volume.dtype, device=tet_volume.device).index_add_(
            0, self.tet_cage_ids, tet_volume)

    def energy_gradient(self, x, *, gradient=True):
        import torch
        v, derivatives = self._candidate_geometry(x)
        e = (self._reduce(v) - self.rest_cage_volumes) / self.rest_cage_volumes
        energy = self._checked_energy((0.5 * self.bulk_pa * self.rest_cage_volumes * e.square()).sum())
        if not gradient:
            return energy, None
        pressure = (self.bulk_pa * e)[self.tet_cage_ids]
        result = torch.zeros_like(x, dtype=torch.float64)
        for corner, derivative in enumerate(derivatives):
            result.index_add_(0, self.tets[:, corner], pressure.unsqueeze(1) * derivative)
        return energy, self._checked_gradient(result, x.dtype)

    def receipt(self):
        return {
            "method": "per-connected-cage conservative mean-volume penalty",
            "bulk_pa": self.bulk_pa,
            "cage_ids": self.cage_ids.detach().cpu().tolist(),
            "rest_volume_m3": self.rest_cage_volumes.detach().cpu().tolist(),
            "topology": "positive face-connected closed manifold",
            "contact_pipeline": "energy gradient before DAT",
        }


class NodalVolumeEnergy(_ClosedSoftVolumeEnergy):
    """Averaged nodal pressure: E = sum_i kappa/2 * V0_i * ((V_i - V0_i) / V0_i)**2.

    V_i is a quarter of the incident tetrahedron volumes. All reductions run in
    FP64 in tetrahedron-then-corner order, mirrored by nodal_volume_221.cl.
    """

    term = "closeup_nodal_volume"

    def __init__(self, base, model, bulk_pa):
        import torch
        super().__init__(base, model, bulk_pa)
        self.num_cloth_verts = int(model.hybrid_info.num_cloth_verts)
        self._num_verts = len(model.rest)
        self.rest_node_volumes = self._nodes(self._rest_tet_volume).contiguous()
        soft = self.rest_node_volumes[self.num_cloth_verts:]
        if not torch.isfinite(soft).all() or (soft <= 0).any():
            raise ValueError("close-up volume requires finite positive rest node volumes")

    def _nodes(self, tet_volume):
        import torch
        return torch.zeros(self._num_verts, dtype=tet_volume.dtype, device=tet_volume.device).index_add_(
            0, self.tets.reshape(-1), (0.25 * tet_volume).repeat_interleave(4))

    def energy_gradient(self, x, *, gradient=True):
        import torch
        v, derivatives = self._candidate_geometry(x)
        nc = self.num_cloth_verts
        rest = self.rest_node_volumes[nc:]
        e = (self._nodes(v)[nc:] - rest) / rest
        energy = self._checked_energy((0.5 * self.bulk_pa * rest * e.square()).sum())
        if not gradient:
            return energy, None
        p = torch.zeros(self._num_verts, dtype=torch.float64, device=v.device)
        p[nc:] = self.bulk_pa * e
        t = self.tets
        tet_pressure = (((p[t[:, 0]] + p[t[:, 1]]) + p[t[:, 2]]) + p[t[:, 3]]) * 0.25
        corners = tet_pressure[:, None, None] * torch.stack(derivatives, dim=1)
        result = torch.zeros_like(x, dtype=torch.float64).index_add_(0, t.reshape(-1), corners.reshape(-1, 3))
        return energy, self._checked_gradient(result, x.dtype)

    def receipt(self):
        return {
            "method": "per-node conservative averaged-nodal-pressure (ANP)",
            "mode": "nodal",
            "bulk_pa": self.bulk_pa,
            "num_nodes": self._num_verts - self.num_cloth_verts,
            "rest_total_volume_m3": float(self._rest_tet_volume.sum()),
            "topology": "positive face-connected closed manifold",
            "contact_pipeline": "energy gradient before DAT",
        }


def attach_closeup_volume(solver, bulk_pa, mode="cage"):
    """Return the same solver; disabled mode creates no wrapper or GPU resources."""
    bulk_pa = parse_closeup_volume_bulk_pa(bulk_pa)
    mode = parse_closeup_volume_mode(mode)
    if bulk_pa == 0:
        return solver
    cls = NodalVolumeEnergy if mode == "nodal" else CageVolumeEnergy
    energy = cls(solver.energy, solver.model, bulk_pa)
    solver.energy = energy
    solver._closeup_volume_energy = energy
    solver.iteration_graph = None
    return solver
