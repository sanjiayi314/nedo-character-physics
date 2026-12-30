"""Small-mesh CPU reference for comparing NeDO physics with the CUDA runner.

Use a trusted, local NeDO checkout and an inference checkpoint. This module
doesn't install packages, fetch weights, or register a Blender device. On the
supported upstream revision (50b39c7), importing nedo itself imports Triton.
Only the plain network, physical energy, collider and DAT kernels are needed.

Run tests/test_cpu_reference.py with the trusted checkout and checkpoint paths
specified in its module docstring. This is a developer validation path only.
The broad phase uses a memory-bounded 1D sort-and-sweep AABB cull.
Do not expose this as a production device until the CUDA comparisons pass.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from importlib import import_module
import math
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import torch

from .hybrid_solver import (
    DualDomainOptimizer, HybridSolver, PerCageOptimizer, SAFE_MAX_LOG_SCALE,
    SAFE_MIN_LOG_SCALE, _SafeScaleOptimizer, _build_domain_graph,
    validate_hybrid_solver_config,
)


@dataclass(frozen=True)
class CpuPairs:
    vertex_ids: torch.Tensor
    face_ids: torch.Tensor
    edge_a: torch.Tensor
    edge_b: torch.Tensor

    def select(self, vt_mask, ee_mask):
        """Same exact per-proposal contact selection as upstream CUDA ContactPairs."""
        return CpuPairs(self.vertex_ids[vt_mask],self.face_ids[vt_mask],
                        self.edge_a[ee_mask],self.edge_b[ee_mask])


_PAIR_BATCH_CAP = 524288


def _pairs(lo, hi, other_lo, other_hi, ids, exclusion_keys, radius, *, triangular=False, component=None):
    """Memory-bounded 1D sort-and-sweep AABB broad phase. Keep extra pairs for DAT's swept motion test."""
    n = len(other_lo)
    if (not math.isfinite(radius) or radius < 0 or lo.ndim != 2 or lo.shape[1] != 3
            or hi.shape != lo.shape or other_lo.ndim != 2 or other_lo.shape[1] != 3
            or other_hi.shape != other_lo.shape or ids.ndim != 1 or exclusion_keys.ndim != 1
            or ids.dtype not in (torch.int32, torch.int64)
            or exclusion_keys.dtype not in (torch.int32, torch.int64)
            or any(not torch.isfinite(a).all() for a in (lo, hi, other_lo, other_hi))
            or torch.any(lo > hi) or torch.any(other_lo > other_hi)
            or (len(ids) and (ids.min() < 0 or ids.max() >= len(lo)))
            or (len(exclusion_keys) > 1 and torch.any(exclusion_keys[:-1] > exclusion_keys[1:]))):
        raise ValueError("invalid CPU broadphase bounds, IDs or radius")
    if n == 0 or len(ids) == 0:
        return torch.empty(0, dtype=torch.int32), torch.empty(0, dtype=torch.int32)
    # Structure of arrays lets NumPy compare contiguous axis slices instead
    # of creating millions of short [x, y, z] vectors and reducing each one.
    lo, hi, other_lo, other_hi = (np.ascontiguousarray(t.numpy().T)
                                  for t in (lo, hi, other_lo, other_hi))
    ids = np.asarray(ids.numpy(), dtype=np.int32)
    keys = exclusion_keys.numpy()
    if component is not None:
        from .broadphase_budget import component_overlap_mask
        query_labels,target_labels,comp_lo,comp_hi=component
        query_labels=query_labels[ids]
    q_lo = lo[:, ids] - radius
    q_hi = hi[:, ids] + radius
    if not (np.isfinite(q_lo).all() and np.isfinite(q_hi).all()):
        raise ValueError("nonfinite expanded CPU broadphase bounds")

    span = other_hi.max(axis=1) - other_lo.min(axis=1)
    ax0, ax1, ax2 = (int(a) for a in np.argsort(span)[::-1])

    order = np.argsort(other_lo[ax0]).astype(np.int32)
    sorted_lo0, sorted_hi0 = other_lo[ax0, order], other_hi[ax0, order]
    sorted_lo1, sorted_hi1 = other_lo[ax1, order], other_hi[ax1, order]
    sorted_lo2, sorted_hi2 = other_lo[ax2, order], other_hi[ax2, order]
    prefix_hi = np.maximum.accumulate(sorted_hi0)

    left = np.searchsorted(prefix_hi, q_lo[ax0], side="left").astype(np.int32)
    right = np.searchsorted(sorted_lo0, q_hi[ax0], side="right").astype(np.int32)
    active = np.flatnonzero(right > left).astype(np.int32)
    if len(active) == 0:
        return torch.empty(0, dtype=torch.int32), torch.empty(0, dtype=torch.int32)

    q_order = np.argsort(left[active])
    s_rows = active[q_order]
    s_left = left[s_rows]
    s_right = right[s_rows]

    q_lo0, q_lo1, q_lo2 = q_lo[ax0], q_lo[ax1], q_lo[ax2]
    q_hi0, q_hi1, q_hi2 = q_hi[ax0], q_hi[ax1], q_hi[ax2]

    has_keys = len(keys) > 0
    row_parts, j_parts = [], []
    pos = 0
    num_s = len(s_rows)
    while pos < num_s:
        min_l = int(s_left[pos])
        max_r = int(s_right[pos])
        w0 = max_r - min_l
        if w0 > _PAIR_BATCH_CAP:
            r = int(s_rows[pos])
            row_id = int(ids[r])
            for k_start in range(min_l, max_r, _PAIR_BATCH_CAP):
                k_end = min(k_start + _PAIR_BATCH_CAP, max_r)
                mask = (q_lo1[r] <= sorted_hi1[k_start:k_end]) & (q_hi1[r] >= sorted_lo1[k_start:k_end])
                if component is not None:
                    mask &= component_overlap_mask(query_labels[r:r+1],target_labels[order[k_start:k_end]],
                                                    comp_lo,comp_hi,radius)[0]
                hit = np.flatnonzero(mask)
                if len(hit) == 0:
                    continue
                hit_k = hit + k_start
                mask2 = (q_lo0[r] <= sorted_hi0[hit_k]) & (
                    q_lo2[r] <= sorted_hi2[hit_k]
                ) & (q_hi2[r] >= sorted_lo2[hit_k])
                if not mask2.any():
                    continue
                kept_j = order[hit_k[mask2]]
                if triangular:
                    kept_j = kept_j[row_id < kept_j]
                if has_keys and len(kept_j):
                    key = np.int64(row_id) * n + kept_j.astype(np.int64)
                    idx = np.searchsorted(keys, key).clip(max=len(keys) - 1)
                    kept_j = kept_j[keys[idx] != key]
                if len(kept_j):
                    row_parts.append(np.full(len(kept_j), r, dtype=np.int32))
                    j_parts.append(kept_j)
            pos += 1
            continue

        width_limit = max(w0 + (w0 >> 1), 64)
        end = pos + 1
        while end < num_s:
            nr = int(s_right[end])
            new_max_r = max_r if nr <= max_r else nr
            w = new_max_r - min_l
            if w > width_limit or (end - pos + 1) * w > _PAIR_BATCH_CAP:
                break
            max_r = new_max_r
            end += 1

        b_rows = s_rows[pos:end]
        sl = slice(min_l, max_r)
        ov = (q_lo1[b_rows, None] <= sorted_hi1[sl]) & (q_hi1[b_rows, None] >= sorted_lo1[sl])
        if component is not None:
            ov &= component_overlap_mask(query_labels[b_rows],target_labels[order[sl]],comp_lo,comp_hi,radius)
        ri, cj = ov.nonzero()
        if len(ri):
            kept_r = b_rows[ri]
            hit_k = min_l + cj
            mask2 = (q_lo0[kept_r] <= sorted_hi0[hit_k]) & (q_hi0[kept_r] >= sorted_lo0[hit_k])
            mask2 &= (q_lo2[kept_r] <= sorted_hi2[hit_k]) & (q_hi2[kept_r] >= sorted_lo2[hit_k])
            if triangular:
                kept_j_all = order[hit_k]
                mask2 &= ids[kept_r] < kept_j_all
                kept_r = kept_r[mask2]
                kept_j = kept_j_all[mask2]
            else:
                kept_r = kept_r[mask2]
                kept_j = order[hit_k[mask2]]
            if has_keys and len(kept_j):
                kept_i = ids[kept_r]
                key = kept_i.astype(np.int64) * n + kept_j.astype(np.int64)
                idx = np.searchsorted(keys, key).clip(max=len(keys) - 1)
                keep = keys[idx] != key
                kept_r, kept_j = kept_r[keep], kept_j[keep]
            if len(kept_j):
                row_parts.append(kept_r)
                j_parts.append(kept_j)
        pos = end

    if not row_parts:
        return torch.empty(0, dtype=torch.int32), torch.empty(0, dtype=torch.int32)
    all_r = np.concatenate(row_parts)
    all_j = np.concatenate(j_parts)
    perm = np.argsort(all_r.astype(np.int64) * n + all_j.astype(np.int64))
    return torch.from_numpy(ids[all_r[perm]]), torch.from_numpy(all_j[perm])


class CpuDetector:
    """Uncapped surface VT and unique EE candidates, using global model IDs."""

    def __init__(self, model, config):
        if model.rest.device.type != "cpu":
            raise ValueError("CpuDetector needs a CPU model")
        self.model = model
        self.config = config
        self.surface = model.faces.unique()
        self.edge_ids = torch.arange(len(model.edges))
        self.vt = model.vertex_triangle_filter.sort().values
        self.ee = model.edge_edge_filter.sort().values
        self.component_labels = None

    def enable_component_filter(self):
        from .broadphase_budget import component_labels
        self.component_labels = component_labels(len(self.model.rest),self.model.faces.numpy(),self.model.edges.numpy())

    @torch.no_grad()
    def detect(self, positions, radius, *, capture=False, motion_budget=None):
        if capture or not math.isfinite(radius) or radius <= 0:
            raise ValueError("CPU detection needs a positive radius and CUDA Graph disabled")
        if positions.shape != self.model.rest.shape or not torch.isfinite(positions).all():
            raise ValueError("Invalid CPU contact positions")
        faces = positions[self.model.faces]
        edges = positions[self.model.edges]
        lo, hi = edges.amin(1), edges.amax(1)
        # Retain every possible contact up to the next DAT snapshot refresh.
        margin = max(radius, self.config.dat_gamma * radius + self.model.config.cloth_contact_radius)
        face_lo, face_hi = faces.amin(1), faces.amax(1)
        if motion_budget is not None:
            # Every endpoint, both current and proposed, is within b of the
            # reference. Thus each motion is <= 2b and each box grows by <= b
            # per side. Include the upstream DAT _expand_box padding plus
            # roundoff slack, and the contact kernel's separate distance cutoff.
            b = motion_budget
            scale = max(1., float(positions.abs().max()) + b)
            eps = max(1e-6, 4 * torch.finfo(torch.float32).eps * scale)
            extent = float((face_hi - face_lo).max()) + 2 * b
            pad = (2 * b + 24 * eps + .01 * extent) / .94 + 1e-5 * scale
            local = 2 * b + max(2 * pad, self.model.config.cloth_contact_radius) + 64 * eps
            margin = min(margin, local)
        vt_opts,ee_opts={},{}
        if self.component_labels is not None:
            from .broadphase_budget import component_bounds
            cb=component_bounds(positions.numpy(),self.component_labels)
            fl=self.component_labels[self.model.faces[:,0].numpy()]
            el=self.component_labels[self.model.edges[:,0].numpy()]
            vt_opts["component"]=(self.component_labels,fl,*cb)
            ee_opts["component"]=(el,el,*cb)
        vt = _pairs(positions, positions, face_lo, face_hi, self.surface, self.vt, margin,**vt_opts)
        ee = _pairs(lo, hi, lo, hi, self.edge_ids, self.ee, margin, triangular=True,**ee_opts)
        return CpuPairs(*vt, *ee)


class CpuRuntime:
    """Load plain PyTorch and Warp CPU components without touching the GPU package.

    The checkout is executable Python code. Pass a developer-selected local
    directory, never a path provided by a submitted simulation job.
    """

    @staticmethod
    def _source(checkout):
        root = (Path(checkout) / "nedo").resolve(strict=True)
        if not (root / "nn" / "network.py").is_file():
            raise ValueError("Expected a trusted NeDO source checkout")
        # Private namespace packages skip upstream __init__ files which
        # unconditionally import Triton. No edits to sys.path or nedo.*.
        prefix = "_nedo_cpu_" + hashlib.sha256(str(root).encode()).hexdigest()[:12]
        for sub in ("", ".nn", ".collision", ".energy"):
            name = prefix + sub
            package = ModuleType(name)
            package.__path__ = [str(root / sub.lstrip("."))]
            sys.modules.setdefault(name, package)

        def load(part):
            return import_module(f"{prefix}.{part}")

        return load

    @classmethod
    def load_network(cls, checkout: Path, weights: Path):
        """Plain PyTorch inference, also usable without Warp installed."""
        network = cls._source(checkout)("nn.network")
        payload = torch.load(Path(weights), map_location="cpu", weights_only=True)
        net = network.LearnedOptimizer(**payload["config"]["network"]).cpu().eval()
        net.load_state_dict(payload["network"], strict=True)
        return net

    def __init__(self, checkout: Path, weights: Path):
        self.network = self.load_network(checkout, weights)
        load = self._source(checkout)
        self.state = load("state")
        self.config = load("config")
        self.Energy = load("energy.physical").Energy
        self.TetEnergy = load("energy.tet").TetEnergy
        self.StitchEnergy = load("energy.stitch").StitchEnergy
        self.DAT = load("collision.dat").DAT
        self.BodyContactQuery = load("collision.body").BodyContactQuery


def _vectors(tensor, count, name):
    if (tensor is None or tensor.shape != (count, 3) or tensor.dtype != torch.float32
            or tensor.device.type != "cpu" or not torch.isfinite(tensor).all()):
        raise ValueError(f"{name} must contain {count} finite CPU float32 vectors")
    return tensor.contiguous()


class _CpuLauncher:
    """Warp's CPU supports direct launches, but not recorded CUDA stream commands."""

    max_blocks = 0  # DAT uses the full pair count as its CPU loop stride.

    @staticmethod
    def launch(kernel, count, inputs, *, device=None):
        import warp as wp

        def convert(arg):
            if isinstance(arg, tuple):
                return wp.from_torch(arg[0], dtype=arg[1], requires_grad=False)
            if isinstance(arg, torch.Tensor):
                return wp.from_torch(arg, requires_grad=False)
            return arg

        wp.launch(kernel, dim=count, inputs=[convert(arg) for arg in inputs], device="cpu")


class _CpuUnifiedOptimizer:
    """One eager learned-optimizer call and one history scale slot."""

    domain_order = ("unified",)
    is_fused = False

    def __init__(self, network, model):
        self.network = network
        self.n = len(model.rest)
        device = model.rest.device
        # Match upstream Solver: use all tet graph edges, not just boundary edges.
        edges = model.edges if model.graph_edges is None else model.graph_edges
        graph = _build_domain_graph(edges, self.n, device)
        self.domains = ((torch.arange(self.n, device=device), graph,
                         _SafeScaleOptimizer(network)),)

    def __call__(self, *, gradient, history, pinned, graph=None):
        _, local_graph, inner = self.domains[0]
        return inner(gradient=gradient, history=history, pinned=pinned, graph=local_graph)


class _CpuDualDomainOptimizer(DualDomainOptimizer):
    """Reuse the canonical dual arithmetic and expose its exact graphs to OpenCL."""

    domain_order = ("cloth", "tet")

    def __init__(self, network, info, device):
        super().__init__(
            network, info.cloth_edges, info.tet_graph_edges,
            info.num_cloth_verts, info.num_tet_verts, device, use_fused=False,
        )
        self.n = self.nc + self.nt
        safe = _SafeScaleOptimizer(network, min_log_scale=self.min_log_scale,
                                   max_log_scale=self.max_log_scale)
        self.domains = (
            (torch.arange(self.nc, device=self.device), self.graph_c, safe),
            (torch.arange(self.nc, self.n, device=self.device), self.graph_t, safe),
        )


class CpuReferenceSolver:
    """Eager, mode-matched NeDO inference. No mock updates or fallback to CUDA.

    Supply a HybridModelBuilder model and upstream Control (runtime.state.Control).
    The caller owns frame/substep sampling, pin-release rebuilds and checkpoint
    metadata, just as in the GPU runner. Contact snapshots are rebuilt at every
    substep so checkpoints need no unobservable broad-phase cache.
    """

    def __init__(self, runtime, model, body_faces=None, *, config=None, narrow_pairs=True,
                 resident_backend=None, normalization_mode: str = "per_cage"):
        if normalization_mode not in ("dual_domain", "per_cage", "unified"):
            raise ValueError(
                f"normalization_mode must be 'dual_domain', 'per_cage' or 'unified', got {normalization_mode!r}"
            )
        self.narrow_pairs = narrow_pairs
        self._resident_backend = resident_backend
        self.runtime = runtime
        self.model = model
        self.config = config or runtime.config.SolverConfig(dat=True, cuda_graph=False)
        cfg = self.config
        validate_hybrid_solver_config(cfg)
        if cfg.cuda_graph or cfg.reuse_contacts:
            raise ValueError("CPU reference requires cuda_graph=False and reuse_contacts=False")
        if not (0 < cfg.dat_gamma < 1 and 0 < cfg.query_radius < math.inf and
                0 < model.config.dt < math.inf):
            raise ValueError("Invalid CPU DAT or time-step settings")
        _vectors(model.rest, len(model.rest), "rest")
        self.domain_info = model.hybrid_info
        n = len(model.rest)
        if not n:
            raise ValueError("CPU reference requires at least one nonempty optimizer domain")
        if self.domain_info.num_total_verts != n:
            raise ValueError("CPU optimizer domains must cover exactly the model vertices")
        self.network = runtime.network
        self.normalization_mode = normalization_mode
        self.is_dual_domain = normalization_mode == "dual_domain" and self.domain_info.is_hybrid
        self.is_per_cage = normalization_mode == "per_cage"
        if self.is_per_cage:
            self.optimizer = PerCageOptimizer(self.network, self.domain_info, use_fused=False)
            ids = self.domain_info.tet_cage_ids
            self._cage_digest = hashlib.sha256(b"" if ids is None else ids.cpu().numpy().tobytes()).hexdigest()
        elif self.is_dual_domain:
            self.optimizer = _CpuDualDomainOptimizer(self.network, self.domain_info, model.rest.device)
        else:
            # Dual with an absent cloth/tet side follows HybridSolver's unified path.
            self.optimizer = _CpuUnifiedOptimizer(self.network, model)
        self.domain_order = self.optimizer.domain_order
        self.iteration_graph = None
        self.detector = CpuDetector(model, cfg)
        self.dat = runtime.DAT(model, query_radius=cfg.query_radius, gamma=cfg.dat_gamma)
        if resident_backend is not None:
            self.dat._fractions.fill_(1.0)
        base = runtime.Energy(model, cfg)
        base.has_cloth_elasticity = self.domain_info.num_cloth_faces > 0
        self.energy = runtime.TetEnergy(base) if model.tets is not None else base
        self.dat.launcher = base.launcher = self.energy.launcher = _CpuLauncher()
        self.body_query = None
        if body_faces is not None and len(body_faces):
            if (body_faces.ndim != 2 or body_faces.shape[1] != 3 or body_faces.device.type != "cpu"
                    or body_faces.dtype not in (torch.int32, torch.int64) or body_faces.min() < 0):
                raise ValueError("Invalid CPU body triangle indices")
            self.body_query = runtime.BodyContactQuery(body_faces)
            self.body_query.launcher = _CpuLauncher()
            self.body_vertex_minimum = int(body_faces.max()) + 1
        self.pin_ids = model.pinned.nonzero().flatten()
        self.pin_indices = self.pin_ids
        self.control_type = runtime.state.Control
        self.has_pins = bool(len(self.pin_ids))
        self._relative_damping = None

    # The driver, serialization and diagnostics share the same state contract as CUDA.
    save_checkpoint = HybridSolver.save_checkpoint
    load_checkpoint = HybridSolver.load_checkpoint
    pre_roll = HybridSolver.pre_roll
    diagnostics = HybridSolver.diagnostics

    def inference_network(self):
        return self.optimizer

    def step_many(self, state, controls, *, compute_last_energy=False):
        terms = {}
        for i, ctrl in enumerate(controls):
            try:
                terms = self.step(state, ctrl, compute_energy=compute_last_energy and i + 1 == len(controls))
            except Exception as error:
                policy=getattr(self,"_pinch_policy",None)
                if policy is not None and policy.enabled:
                    policy.note_failure(error,state,ctrl)
                raise
        return terms

    def enable_relative_damping(self, softs, nc, perm, rate):
        from .relative_damping import RelativeDamping

        self._relative_damping = RelativeDamping.build(softs, nc, perm, self.model.config.dt, rate)

    def attach_stitch_energy(self, stitch_indices, stitch_ratios, stitch_stiffness,
                             attachment_ids, attachment_stiffness):
        if isinstance(self.energy, self.runtime.StitchEnergy):
            raise ValueError("StitchEnergy is already attached")
        self.energy = self.runtime.StitchEnergy(
            self.energy, stitch_indices, stitch_ratios, float(stitch_stiffness),
            attachment_ids, float(attachment_stiffness),
        )
        self.energy.launcher = _CpuLauncher()

    def make_initial_state(self, positions=None, velocity=None):
        x = self.model.rest if positions is None else positions
        v = torch.zeros_like(x) if velocity is None else velocity
        n = len(self.model.rest)
        x = _vectors(x, n, "positions").detach().clone()
        v = _vectors(v, n, "velocity").detach().clone()
        if self.is_dual_domain or self.is_per_cage:
            scale = x.new_full((1, len(self.domain_order), 3), math.log(self.network.initial_scale))
            history = self.runtime.state.History(torch.zeros_like(x[None]), torch.zeros_like(x[None]), scale)
        else:
            history = self.network.initial_history(x[None])
        return self.runtime.state.State(x, v, history=history)

    def detect(self, x, *, motion_budget=None):
        reference = x.contiguous().clone()
        pairs = self.detector.detect(reference, self.config.query_radius, motion_budget=motion_budget)
        return self.runtime.state.ContactSnapshot(reference, pairs)

    @torch.no_grad()
    def step(self, state, control, *, body_stiffness=None, cloth_stiffness=None, compute_energy=False):
        """Commit a substep only after checking its final positions and signed volumes."""
        model, cfg = self.model, self.config
        dt = model.config.dt
        n = len(model.rest)
        x = _vectors(state.positions, n, "positions")
        v = _vectors(state.velocity, n, "velocity")
        history = state.history
        if history is None or history.log_scale.shape != (1, len(self.domain_order), 3):
            raise ValueError(f"Mismatched {self.normalization_mode} CPU history for {self.domain_order}")
        body = None
        if self.body_query is not None:
            count = len(control.body_next)
            if count < self.body_vertex_minimum:
                raise ValueError("Body topology exceeds available vertices")
            body_next = _vectors(control.body_next, count, "body_next")
            body = self.body_query.query(x, body_next, _vectors(control.body_current, count, "body_current"))
            surface = getattr(self, "_body_surface_contact", None)
            if surface is not None:
                surface.update_planes(x, body_next, self.body_query.faces)
        # Match the upstream moving spring target at this particular substep. In
        # the add-on, standard Ground KKT may wrap StitchEnergy; never let that
        # change whether its attachment receives the current body-space target.
        energy = self.energy
        from .cloth_controls import _GroundComplementarity, _GroundEnergy
        while type(energy) in (_GroundComplementarity, _GroundEnergy):
            energy = energy.base
        attachment_targets = getattr(control, "attachment_targets", None)
        if isinstance(energy, self.runtime.StitchEnergy) and len(energy.attachment_ids):
            energy.targets = _vectors(attachment_targets, len(energy.attachment_ids), "attachment_targets")
        elif attachment_targets is not None and len(attachment_targets):
            raise ValueError("Attachment targets supplied without a configured stitch-attachment energy")
        inertia = x + dt * math.exp(-model.config.damping_rate * dt) * v
        if len(self.pin_ids):
            targets = _vectors(control.pin_targets, len(self.pin_ids), "pin_targets")
            inertia[self.pin_ids] = targets
        target = inertia.clone()
        gravity_step = model.config.gravity * dt * dt
        if cfg.initialization == "gravity":
            target[:, 1] -= gravity_step
        elif cfg.initialization == "adaptive" and state.previous_velocity is not None and gravity_step:
            prev = _vectors(state.previous_velocity, n, "previous_velocity")
            target[:, 1] -= ((prev[:, 1] - v[:, 1]) * dt).clamp(0, gravity_step)
        target[self.pin_ids] = inertia[self.pin_ids]

        if self._relative_damping is not None:
            self._relative_damping.apply(state, inertia, target)
        pinch = getattr(self, "_pinch_policy", None)
        if pinch is not None:
            body = pinch.begin(self, x, control, body, inertia, target)
        stiffness = dict(body_stiffness=body_stiffness, cloth_stiffness=cloth_stiffness)
        if self._resident_backend is not None:
            candidate, history, snapshot = self._resident_backend.substep(
                self, x, inertia, target, history, body,
                body_stiffness, cloth_stiffness, need_snapshot=compute_energy)
        else:
            # Optimize small movements without changing DAT's query radius, step
            # bound or refresh history. A ground wrapper may modify a proposal
            # after this check, so keep the full list in that case.
            budget = None
            if self.narrow_pairs and isinstance(self.dat, self.runtime.DAT):
                budget = min(cfg.query_radius * .025, model.config.cloth_contact_radius * .4)
            if budget is not None and (target - x).norm(dim=-1).max() > budget:
                budget = None
            snapshot = self.detect(x, motion_budget=budget)
            candidate = x
            for _ in range(8 if gravity_step and cfg.initialization != "inertial" else 1):
                projection = self.dat.project(snapshot, target, candidate)
                candidate = projection.positions
                if not projection.needs_refresh[0]:
                    break
                budget = None
                snapshot = self.detect(candidate)

            upper = min(SAFE_MAX_LOG_SCALE, math.log(0.5 * cfg.dat_gamma * cfg.query_radius))
            for _ in range(cfg.iterations):
                gradient = self.energy.gradient(candidate, inertia, x, body,
                                                cloth_pairs=snapshot.contacts, **stiffness)
                if not torch.isfinite(gradient).all():
                    raise FloatingPointError("Nonfinite CPU energy gradient")
                update, next_history = self.optimizer(
                    gradient=gradient[None], history=history, pinned=model.pinned,
                )
                proposal = candidate + update[0]
                proposal[self.pin_ids] = inertia[self.pin_ids]
                if not torch.isfinite(proposal).all() or not torch.isfinite(next_history.log_scale).all():
                    raise FloatingPointError("Nonfinite CPU optimizer update")
                if budget is not None and (proposal - snapshot.reference).norm(dim=-1).max() > budget:
                    # Widen BEFORE projecting. Keep the same reference and budget
                    # for DAT itself, including after an optimizer spike.
                    budget = None
                    snapshot = self.detect(snapshot.reference)
                projection = self.dat.project(snapshot, proposal, candidate)
                history = self.runtime.state.History(
                    next_history.last_gradient, (projection.positions - candidate)[None],
                    next_history.log_scale.clamp(SAFE_MIN_LOG_SCALE, upper),
                )
                candidate = projection.positions
                if projection.needs_refresh[0]:
                    budget = None
                    snapshot = self.detect(candidate)

        try:
            _vectors(candidate, n, "projected positions")
            if model.tets is not None:
                tet = candidate[model.tets].double()
                ratio = torch.linalg.det(tet[:, 1:] - tet[:, :1]) / (6 * model.tet_volume.double())
                if (ratio <= 0).any() or not torch.isfinite(ratio).all():
                    raise FloatingPointError("CPU tetrahedron inverted or degenerate")
            terms = {}
            if compute_energy:
                value, terms = self.energy.evaluate(candidate, inertia, x, body,
                                                     cloth_pairs=snapshot.contacts, **stiffness)
                if not torch.isfinite(value):
                    raise FloatingPointError("Nonfinite CPU energy")
                terms = {name: float(term) for name, term in terms.items()}

            velocity = _vectors((candidate - x) / dt, n, "result velocity")
            if pinch is not None:
                velocity = pinch.finish(self, candidate, velocity, control)
        except BaseException:
            reject=getattr(self._resident_backend,"reject_substep",None)
            if callable(reject):reject()
            raise
        state.previous_velocity, state.velocity = v, velocity
        state.positions, state.history = candidate, history
        state.collision_snapshot = None
        state.frame += 1
        return terms
