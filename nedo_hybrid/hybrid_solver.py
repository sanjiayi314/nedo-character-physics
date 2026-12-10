"""Opus-audited hybrid coupled cloth + tetrahedral solver for NeDO.

Design invariants:
- Lazy-imports ``nedo``, ``warp``, and ``triton`` at runtime so this module imports
  and runs pure-CPU utilities/tests cleanly without CUDA/Warp/Triton installed.
- ``DualDomainOptimizer`` is the DEFAULT optimizer (P0-4): splits ``[0..Nc)`` (cloth)
  and ``[Nc..N)`` (tet) into two ``FusedOptimizer`` instances sharing the exact same
  110K ``LearnedOptimizer`` weights, with independent ``(rms, pool, log_scale, history)``
  and ``history.log_scale`` shape ``(1, 2, 3)`` compatible with ``graph.py:_accept``.
- Enforces ``SolverConfig(dat=True, vt_buffer_size=None, ee_buffer_size=None,
  rest_exclusion_radius=0.0, iterations=30)`` with explicit runtime assertions (P0-2/P2-1).
- Sets ``solver.energy.base.has_cloth_elasticity = True`` (ZERO custom Warp kernels, P0-5);
  when ``StitchEnergy`` is attached, wraps strictly OUTERMOST so ``graph.py:163`` captures
  private ``targets``.
- Implements Pre-Roll Settle (P0-7), per-checkpoint domain diagnostics, exact pure-NumPy
  triangle-triangle intersection counting, and Drive-safe atomic checkpointing (P1-8).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from .hybrid_model import HybridDomainInfo, Model

# Float32-safe lower bound on LearnedOptimizer log_scale:
# exp(-11.0) ~= 1.67e-5 m (~70x float32 ULP at 2 m character height), preventing
# upstream MIN_LOG_SCALE=-20.0 (2e-9 m) from quantizing `proposal - current` to exact 0.0
# during static pose holds and deadlocking the domain permanently on subsequent motion.
SAFE_MIN_LOG_SCALE: float = -11.0


@dataclass(frozen=True)
class _CpuSolverConfig:
    iterations: int = 30
    cuda_graph: bool = True
    reuse_contacts: bool = True
    dat: bool = True
    query_radius: float = 0.02
    dat_gamma: float = 0.85
    initialization: str = "adaptive"
    rest_exclusion_radius: float = 0.0
    filter_rings: int = 2
    edge_eps: float = 1e-5
    vt_buffer_size: int | None = None
    ee_buffer_size: int | None = None
    grid_row_reserve: tuple[int, int] | None = None
    graph_pair_reserve: tuple[int, int] | None = None


@dataclass
class _CpuHistory:
    last_gradient: torch.Tensor
    last_update: torch.Tensor
    log_scale: torch.Tensor

    def detach(self) -> "_CpuHistory":
        return _CpuHistory(self.last_gradient.detach(), self.last_update.detach(), self.log_scale.detach())

    def clone(self) -> "_CpuHistory":
        return _CpuHistory(self.last_gradient.clone(), self.last_update.clone(), self.log_scale.clone())


@dataclass
class _CpuState:
    positions: torch.Tensor
    velocity: torch.Tensor
    previous_velocity: torch.Tensor | None = None
    history: Any = None
    candidate: torch.Tensor | None = None
    inertial: torch.Tensor | None = None
    iteration: int = 0
    frame: int = 0
    collision_snapshot: Any = None
    body_contact: Any = None


@dataclass(frozen=True)
class _CpuMeshGraph:
    neighbors: torch.Tensor
    row_ptr: torch.Tensor

    @classmethod
    def build(cls, edges: torch.Tensor, vertices: int) -> "_CpuMeshGraph":
        sources, destinations = edges
        neighbors = sources[destinations.argsort(stable=True)]
        counts = torch.bincount(destinations, minlength=vertices)
        row_ptr = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
        return cls(neighbors, row_ptr)

    def neighbor_mean(self, values: torch.Tensor) -> torch.Tensor:
        mean = torch.nn.functional.embedding_bag(
            self.neighbors,
            values.flatten(1).float(),
            self.row_ptr,
            mode="mean",
            include_last_offset=True,
        )
        return mean.to(values.dtype).reshape_as(values)


def _get_solver_config_cls():
    try:
        from nedo.config import SolverConfig

        return SolverConfig
    except ImportError:
        return _CpuSolverConfig


def _get_state_and_history_cls():
    try:
        from nedo.state import History, State

        return State, History
    except ImportError:
        return _CpuState, _CpuHistory


def _get_mesh_graph_cls():
    try:
        from nedo.nn.network import MeshGraph

        return MeshGraph
    except ImportError:
        return _CpuMeshGraph


def _build_domain_graph(edges: torch.Tensor, num_verts: int, device: torch.device):
    MeshGraph = _get_mesh_graph_cls()
    loops = torch.arange(num_verts, device=device, dtype=torch.long).expand(2, -1)
    if len(edges) > 0:
        e = edges.to(device=device, dtype=torch.long)
        directed = torch.cat((e.T, e.T.flip(0), loops), dim=1)
    else:
        directed = loops
    return MeshGraph.build(directed, num_verts)


def validate_hybrid_solver_config(config: Any, *, enforce_exact_iterations: bool = False) -> None:
    """Assert Opus-audited P0-2 and P2-1 safety invariants on ``SolverConfig``."""
    if not bool(getattr(config, "dat", False)):
        raise ValueError("HybridSolver requires SolverConfig(dat=True) for zero-interpenetration (P0-2)")
    if getattr(config, "vt_buffer_size", None) is not None:
        raise ValueError(
            f"HybridSolver requires vt_buffer_size=None (got {config.vt_buffer_size!r}) to avoid contact drops (P0-2)"
        )
    if getattr(config, "ee_buffer_size", None) is not None:
        raise ValueError(
            f"HybridSolver requires ee_buffer_size=None (got {config.ee_buffer_size!r}) to avoid contact drops (P0-2)"
        )
    rest_excl = float(getattr(config, "rest_exclusion_radius", 0.0))
    if rest_excl != 0.0:
        raise ValueError(
            f"HybridSolver requires rest_exclusion_radius=0.0 (got {rest_excl}) so tight cloth-tet pairs are never excluded (P2-1)"
        )
    iterations = int(getattr(config, "iterations", 0))
    if enforce_exact_iterations and iterations != 30:
        raise ValueError(f"HybridSolver requires iterations=30 (got {iterations}) (P0-2)")
    if iterations < 30:
        raise ValueError(f"HybridSolver requires iterations >= 30 (default 30, got {iterations}) (P0-2)")


def default_hybrid_solver_config(**overrides) -> Any:
    """Construct and validate the default Opus-audited ``SolverConfig``."""
    SolverConfig = _get_solver_config_cls()
    params = {
        "dat": True,
        "vt_buffer_size": None,
        "ee_buffer_size": None,
        "rest_exclusion_radius": 0.0,
        "iterations": 30,
        "reuse_contacts": True,
    }
    params.update(overrides)
    cfg = SolverConfig(**params)
    validate_hybrid_solver_config(cfg)
    return cfg


def infer_domain_info(model: Model, num_cloth_verts: int | None = None) -> HybridDomainInfo:
    """Retrieve or reconstruct ``HybridDomainInfo`` from a built ``Model``."""
    attached = getattr(model, "hybrid_info", None)
    if isinstance(attached, HybridDomainInfo):
        return attached

    n_total = len(model.rest)
    if num_cloth_verts is None:
        if model.tets is None or len(model.tets) == 0:
            nc = n_total
        else:
            nc = int(model.tets.min().item())
    else:
        nc = int(num_cloth_verts)
    nt = n_total - nc
    if nc < 0 or nt < 0:
        raise ValueError(f"Invalid num_cloth_verts={nc} for total vertices={n_total}")

    g_edges = model.edges if model.graph_edges is None else model.graph_edges
    if len(g_edges) > 0:
        c_mask = (g_edges[:, 0] < nc) & (g_edges[:, 1] < nc)
        t_mask = (g_edges[:, 0] >= nc) & (g_edges[:, 1] >= nc)
        cloth_edges = g_edges[c_mask].contiguous()
        tet_graph_edges = g_edges[t_mask].contiguous()
    else:
        cloth_edges = torch.empty((0, 2), dtype=torch.long, device=model.rest.device)
        tet_graph_edges = torch.empty((0, 2), dtype=torch.long, device=model.rest.device)

    if len(model.faces) > 0:
        num_cloth_faces = int(((model.faces[:, 0] < nc) & (model.faces[:, 1] < nc) & (model.faces[:, 2] < nc)).sum().item())
    else:
        num_cloth_faces = 0
    num_tet_boundary_faces = len(model.faces) - num_cloth_faces

    if len(model.edges) > 0:
        num_cloth_edges = int(((model.edges[:, 0] < nc) & (model.edges[:, 1] < nc)).sum().item())
    else:
        num_cloth_edges = 0
    num_tet_boundary_edges = len(model.edges) - num_cloth_edges

    return HybridDomainInfo(
        num_cloth_verts=nc,
        num_tet_verts=nt,
        num_cloth_faces=num_cloth_faces,
        num_tet_boundary_faces=num_tet_boundary_faces,
        num_cloth_edges=num_cloth_edges,
        num_tet_boundary_edges=num_tet_boundary_edges,
        num_tet_all_edges=len(tet_graph_edges),
        cloth_edges=cloth_edges,
        tet_graph_edges=tet_graph_edges,
    )


class _SafeScaleOptimizer:
    """CUDA-graph-safe wrapper enforcing `log_scale >= min_log_scale` for single-domain/unified runs."""

    def __init__(self, inner: Any, *, min_log_scale: float = SAFE_MIN_LOG_SCALE):
        self.inner = inner
        self.min_log_scale = float(min_log_scale)

    def __call__(self, *, gradient: torch.Tensor, history: Any, pinned: torch.Tensor, graph: Any = None):
        hist_cls = type(history)
        safe_hist = hist_cls(
            history.last_gradient,
            history.last_update,
            history.log_scale.clamp_min(self.min_log_scale).contiguous(),
        )
        update, next_hist = self.inner(
            gradient=gradient,
            pinned=pinned,
            graph=graph,
            history=safe_hist,
        )
        raw_ls = next_hist.log_scale
        clamped_ls = raw_ls.clamp_min(self.min_log_scale)
        scale_fix = torch.exp(clamped_ls - raw_ls)
        safe_update = update * scale_fix
        return safe_update, hist_cls(next_hist.last_gradient, safe_update, clamped_ls)


class DualDomainOptimizer:
    """Default dual-domain learned optimizer for coupled ``[Cloth | Tet]`` meshes (P0-4).

    Splits contiguous vertex slices ``[0..Nc)`` and ``[Nc..N)`` into two independent
    optimizer instances sharing the exact same 110K ``LearnedOptimizer`` checkpoint
    weights, each computing independent ``(rms, pool, log_scale, history)``.

    ``history.log_scale`` has shape ``(B, 2, 3)`` (``(1, 2, 3)`` in inference), where
    slot 0 tracks cloth scale and slot 1 tracks tet scale, matching ``graph.py:_accept``.
    Enforces a float32-safe ``min_log_scale`` floor so static holds never collapse a domain
    into float32 zero-update deadlock.
    """

    def __init__(
        self,
        net: Any,
        edges_c: torch.Tensor,
        edges_t: torch.Tensor,
        nc: int,
        nt: int,
        device: torch.device,
        *,
        use_fused: bool | None = None,
        min_log_scale: float = SAFE_MIN_LOG_SCALE,
    ):
        if nc <= 0 or nt <= 0:
            raise ValueError(f"DualDomainOptimizer requires nc > 0 and nt > 0, got nc={nc}, nt={nt}")
        self.nc = int(nc)
        self.nt = int(nt)
        self.device = torch.device(device)
        self.network = net
        self.min_log_scale = float(min_log_scale)

        local_edges_t = edges_t.to(device=self.device, dtype=torch.long)
        if len(local_edges_t) > 0:
            if int(local_edges_t.min().item()) >= self.nc:
                local_edges_t = local_edges_t - self.nc
            if int(local_edges_t.min().item()) < 0 or int(local_edges_t.max().item()) >= self.nt:
                raise ValueError(
                    f"edges_t indices out of valid tet range after domain offset (nc={self.nc}, nt={self.nt})"
                )

        local_edges_c = edges_c.to(device=self.device, dtype=torch.long)
        if len(local_edges_c) > 0:
            if int(local_edges_c.min().item()) < 0 or int(local_edges_c.max().item()) >= self.nc:
                raise ValueError(f"edges_c indices out of valid cloth range [0, {self.nc})")

        self.graph_c = _build_domain_graph(local_edges_c, self.nc, self.device)
        self.graph_t = _build_domain_graph(local_edges_t, self.nt, self.device)

        fused_cls = None
        if use_fused is not False and self.device.type == "cuda":
            try:
                from nedo.nn.fused import FusedOptimizer

                if FusedOptimizer.supports(net):
                    fused_cls = FusedOptimizer
            except ImportError:
                if use_fused is True:
                    raise

        if fused_cls is not None:
            self.c = fused_cls(net, self.graph_c, self.nc)
            self.t = fused_cls(net, self.graph_t, self.nt)
            self.is_fused = True
        else:
            if use_fused is True:
                raise RuntimeError("use_fused=True requires CUDA and FusedOptimizer-compatible network")
            self.c = None
            self.t = None
            self.is_fused = False

    def __call__(self, *, gradient: torch.Tensor, history: Any, pinned: torch.Tensor, graph: Any = None):
        n = self.nc
        if gradient.shape[1] != self.nc + self.nt:
            raise ValueError(f"Expected {self.nc + self.nt} vertices, got {gradient.shape[1]}")
        if history.log_scale.shape[-2] != 2:
            raise ValueError(
                f"DualDomainOptimizer requires history.log_scale shape (B, 2, 3), got {tuple(history.log_scale.shape)}"
            )

        hist_cls = type(history)
        h_c = hist_cls(
            history.last_gradient[:, :n].contiguous(),
            history.last_update[:, :n].contiguous(),
            history.log_scale[:, 0:1].clamp_min(self.min_log_scale).contiguous(),
        )
        h_t = hist_cls(
            history.last_gradient[:, n:].contiguous(),
            history.last_update[:, n:].contiguous(),
            history.log_scale[:, 1:2].clamp_min(self.min_log_scale).contiguous(),
        )
        g_c = gradient[:, :n].contiguous()
        g_t = gradient[:, n:].contiguous()
        p_c = pinned[:n].contiguous()
        p_t = pinned[n:].contiguous()

        if self.is_fused:
            uc, hc = self.c(gradient=g_c, pinned=p_c, graph=None, history=h_c)
            ut, ht = self.t(gradient=g_t, pinned=p_t, graph=None, history=h_t)
        else:
            uc, hc = self.network(gradient=g_c, pinned=p_c, graph=self.graph_c, history=h_c)
            ut, ht = self.network(gradient=g_t, pinned=p_t, graph=self.graph_t, history=h_t)

        hc_ls = hc.log_scale.clamp_min(self.min_log_scale)
        ht_ls = ht.log_scale.clamp_min(self.min_log_scale)
        uc = uc * torch.exp(hc_ls - hc.log_scale)
        ut = ut * torch.exp(ht_ls - ht.log_scale)

        update = torch.cat((uc, ut), dim=1)
        next_history = hist_cls(
            torch.cat((hc.last_gradient, ht.last_gradient), dim=1),
            update,
            torch.cat((hc_ls, ht_ls), dim=1),
        )
        return update, next_history


def _free_rms_scalar(vectors: torch.Tensor, pinned: torch.Tensor) -> float:
    if len(vectors) == 0:
        return 0.0
    free = ~pinned
    if not bool(free.any()):
        return 0.0
    v = vectors[free].detach().float()
    return float(torch.sqrt(v.square().mean()).item())


def _free_norm_p99(vectors: torch.Tensor, pinned: torch.Tensor) -> float:
    if len(vectors) == 0:
        return 0.0
    free = ~pinned
    if not bool(free.any()):
        return 0.0
    norms = vectors[free].detach().float().norm(dim=-1)
    return float(torch.quantile(norms, 0.99).item())


def compute_domain_diagnostics(
    history: Any | None,
    pinned: torch.Tensor,
    num_cloth_verts: int,
    *,
    dat_fractions: torch.Tensor | None = None,
    gradient: torch.Tensor | None = None,
    update: torch.Tensor | None = None,
) -> dict[str, float]:
    """Compute per-domain gradient RMS, update p99, and DAT truncation statistics."""
    nc = int(num_cloth_verts)
    n_total = len(pinned)
    if gradient is None and history is not None:
        gradient = history.last_gradient[0]
    if update is None and history is not None:
        update = history.last_update[0]

    if gradient is not None:
        cloth_grad_rms = _free_rms_scalar(gradient[:nc], pinned[:nc])
        tet_grad_rms = _free_rms_scalar(gradient[nc:n_total], pinned[nc:n_total])
    else:
        cloth_grad_rms = 0.0
        tet_grad_rms = 0.0

    if cloth_grad_rms > 0.0 and tet_grad_rms > 0.0:
        grad_ratio = tet_grad_rms / cloth_grad_rms
    else:
        grad_ratio = 0.0

    if update is not None:
        cloth_update_p99 = _free_norm_p99(update[:nc], pinned[:nc])
        tet_update_p99 = _free_norm_p99(update[nc:n_total], pinned[nc:n_total])
    else:
        cloth_update_p99 = 0.0
        tet_update_p99 = 0.0

    dat_truncation_ratio = 0.0
    if dat_fractions is not None and dat_fractions.numel() > 0:
        dat_truncation_ratio = float((dat_fractions.detach() < (1.0 - 1e-6)).float().mean().item())

    return {
        "cloth_grad_rms": cloth_grad_rms,
        "tet_grad_rms": tet_grad_rms,
        "grad_ratio": grad_ratio,
        "cloth_update_p99": cloth_update_p99,
        "tet_update_p99": tet_update_p99,
        "dat_truncation_ratio": dat_truncation_ratio,
    }


def _orient2d(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def _point_in_tri_2d(p: np.ndarray, t0: np.ndarray, t1: np.ndarray, t2: np.ndarray, eps: float = 1e-10) -> bool:
    o0 = _orient2d(t0, t1, p)
    o1 = _orient2d(t1, t2, p)
    o2 = _orient2d(t2, t0, p)
    has_pos = (o0 > eps) or (o1 > eps) or (o2 > eps)
    has_neg = (o0 < -eps) or (o1 < -eps) or (o2 < -eps)
    return not (has_pos and has_neg)


def _segments_intersect_2d(a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray, eps: float = 1e-10) -> bool:
    o1 = _orient2d(a0, a1, b0)
    o2 = _orient2d(a0, a1, b1)
    o3 = _orient2d(b0, b1, a0)
    o4 = _orient2d(b0, b1, a1)
    if ((o1 > eps and o2 < -eps) or (o1 < -eps and o2 > eps)) and (
        (o3 > eps and o4 < -eps) or (o3 < -eps and o4 > eps)
    ):
        return True
    return False


def _coplanar_tris_intersect(
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    u0: np.ndarray,
    u1: np.ndarray,
    u2: np.ndarray,
    normal: np.ndarray,
    eps: float = 1e-9,
) -> bool:
    drop = int(np.argmax(np.abs(normal)))
    axes = [ax for ax in (0, 1, 2) if ax != drop]
    t1 = (v0[axes], v1[axes], v2[axes])
    t2 = (u0[axes], u1[axes], u2[axes])

    for i in range(3):
        a0, a1 = t1[i], t1[(i + 1) % 3]
        for j in range(3):
            b0, b1 = t2[j], t2[(j + 1) % 3]
            if _segments_intersect_2d(a0, a1, b0, b1, eps=eps):
                return True

    # Check strict interior containment (excluding grazing boundary touches).
    c1 = (t1[0] + t1[1] + t1[2]) / 3.0
    c2 = (t2[0] + t2[1] + t2[2]) / 3.0
    if _point_in_tri_2d(c1, t2[0], t2[1], t2[2], eps=-eps) or _point_in_tri_2d(c2, t1[0], t1[1], t1[2], eps=-eps):
        return True
    for p in t1:
        if _point_in_tri_2d(p, t2[0], t2[1], t2[2], eps=-eps):
            return True
    for p in t2:
        if _point_in_tri_2d(p, t1[0], t1[1], t1[2], eps=-eps):
            return True
    return False


def _plane_interval_on_line(
    verts: tuple[np.ndarray, np.ndarray, np.ndarray],
    dists: tuple[float, float, float],
    line_dir: np.ndarray,
) -> tuple[float, float] | None:
    pts: list[float] = []
    for k in range(3):
        if dists[k] == 0.0:
            pts.append(float(np.dot(verts[k], line_dir)))
    for a, b in ((0, 1), (1, 2), (2, 0)):
        da, db = dists[a], dists[b]
        if (da > 0.0 and db < 0.0) or (da < 0.0 and db > 0.0):
            t = da / (da - db)
            p = verts[a] + t * (verts[b] - verts[a])
            pts.append(float(np.dot(p, line_dir)))
    if not pts:
        return None
    return min(pts), max(pts)


def _triangles_intersect_exact(
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    u0: np.ndarray,
    u1: np.ndarray,
    u2: np.ndarray,
    eps: float = 1e-9,
) -> bool:
    """Exact double-precision triangle-triangle intersection test (disjoint vertex sets)."""
    n1 = np.cross(v1 - v0, v2 - v0)
    n1_len = float(np.linalg.norm(n1))
    if n1_len < 1e-15:
        return False
    n1 /= n1_len

    du0 = float(np.dot(n1, u0 - v0))
    du1 = float(np.dot(n1, u1 - v0))
    du2 = float(np.dot(n1, u2 - v0))
    if abs(du0) < eps:
        du0 = 0.0
    if abs(du1) < eps:
        du1 = 0.0
    if abs(du2) < eps:
        du2 = 0.0
    if (du0 > 0.0 and du1 > 0.0 and du2 > 0.0) or (du0 < 0.0 and du1 < 0.0 and du2 < 0.0):
        return False

    n2 = np.cross(u1 - u0, u2 - u0)
    n2_len = float(np.linalg.norm(n2))
    if n2_len < 1e-15:
        return False
    n2 /= n2_len

    dv0 = float(np.dot(n2, v0 - u0))
    dv1 = float(np.dot(n2, v1 - u0))
    dv2 = float(np.dot(n2, v2 - u0))
    if abs(dv0) < eps:
        dv0 = 0.0
    if abs(dv1) < eps:
        dv1 = 0.0
    if abs(dv2) < eps:
        dv2 = 0.0
    if (dv0 > 0.0 and dv1 > 0.0 and dv2 > 0.0) or (dv0 < 0.0 and dv1 < 0.0 and dv2 < 0.0):
        return False

    line_dir = np.cross(n1, n2)
    line_len = float(np.linalg.norm(line_dir))
    if line_len < 1e-9:
        # Parallel and not separated -> coplanar.
        return _coplanar_tris_intersect(v0, v1, v2, u0, u1, u2, n1, eps=eps)
    line_dir /= line_len

    iv1 = _plane_interval_on_line((v0, v1, v2), (dv0, dv1, dv2), line_dir)
    if iv1 is None:
        return False
    iv2 = _plane_interval_on_line((u0, u1, u2), (du0, du1, du2), line_dir)
    if iv2 is None:
        return False

    lo = max(iv1[0], iv2[0])
    hi = min(iv1[1], iv2[1])
    return (hi - lo) > eps


def _count_cross_intersections(
    pos: np.ndarray,
    faces_a: np.ndarray,
    faces_b: np.ndarray,
    eps: float = 1e-9,
) -> int:
    if len(faces_a) == 0 or len(faces_b) == 0:
        return 0
    tris_a = pos[faces_a]
    tris_b = pos[faces_b]
    lo_a = tris_a.min(axis=1)
    hi_a = tris_a.max(axis=1)
    lo_b = tris_b.min(axis=1)
    hi_b = tris_b.max(axis=1)

    order_b = np.argsort(lo_b[:, 0])
    lo_b_s = lo_b[order_b]
    hi_b_s = hi_b[order_b]
    faces_b_s = faces_b[order_b]
    tris_b_s = tris_b[order_b]
    lo_bx = lo_b_s[:, 0]
    max_width_b = float((hi_b_s[:, 0] - lo_b_s[:, 0]).max())

    count = 0
    for i in range(len(faces_a)):
        start = int(np.searchsorted(lo_bx, lo_a[i, 0] - max_width_b - eps, side="left"))
        end = int(np.searchsorted(lo_bx, hi_a[i, 0] + eps, side="right"))
        if start >= end:
            continue
        sub_lo = lo_b_s[start:end]
        sub_hi = hi_b_s[start:end]
        overlap = (
            (sub_hi[:, 0] >= lo_a[i, 0] - eps)
            & (sub_lo[:, 1] <= hi_a[i, 1] + eps)
            & (sub_hi[:, 1] >= lo_a[i, 1] - eps)
            & (sub_lo[:, 2] <= hi_a[i, 2] + eps)
            & (sub_hi[:, 2] >= lo_a[i, 2] - eps)
        )
        cand = np.flatnonzero(overlap)
        if cand.size == 0:
            continue
        fa0, fa1, fa2 = faces_a[i]
        v0, v1, v2 = tris_a[i]
        for rel in cand:
            j = start + int(rel)
            fb = faces_b_s[j]
            if fa0 == fb[0] or fa0 == fb[1] or fa0 == fb[2] or fa1 == fb[0] or fa1 == fb[1] or fa1 == fb[2] or fa2 == fb[0] or fa2 == fb[1] or fa2 == fb[2]:
                continue
            u0, u1, u2 = tris_b_s[j]
            if _triangles_intersect_exact(v0, v1, v2, u0, u1, u2, eps=eps):
                count += 1
    return count


def _count_self_intersections(pos: np.ndarray, faces: np.ndarray, eps: float = 1e-9) -> int:
    if len(faces) < 2:
        return 0
    tris = pos[faces]
    lo = tris.min(axis=1)
    hi = tris.max(axis=1)

    order = np.argsort(lo[:, 0])
    lo_s = lo[order]
    hi_s = hi[order]
    faces_s = faces[order]
    tris_s = tris[order]
    lo_x = lo_s[:, 0]

    count = 0
    nf = len(faces_s)
    for i in range(nf - 1):
        end = int(np.searchsorted(lo_x, hi_s[i, 0] + eps, side="right"))
        if end <= i + 1:
            continue
        sub_lo = lo_s[i + 1 : end]
        sub_hi = hi_s[i + 1 : end]
        overlap = (
            (sub_lo[:, 1] <= hi_s[i, 1] + eps)
            & (sub_hi[:, 1] >= lo_s[i, 1] - eps)
            & (sub_lo[:, 2] <= hi_s[i, 2] + eps)
            & (sub_hi[:, 2] >= lo_s[i, 2] - eps)
        )
        cand = np.flatnonzero(overlap)
        if cand.size == 0:
            continue
        fa = faces_s[i]
        fa0, fa1, fa2 = int(fa[0]), int(fa[1]), int(fa[2])
        v0, v1, v2 = tris_s[i]
        for rel in cand:
            j = i + 1 + int(rel)
            fb = faces_s[j]
            # Exclude topologically adjacent triangles sharing any vertex.
            if (
                fa0 == fb[0]
                or fa0 == fb[1]
                or fa0 == fb[2]
                or fa1 == fb[0]
                or fa1 == fb[1]
                or fa1 == fb[2]
                or fa2 == fb[0]
                or fa2 == fb[1]
                or fa2 == fb[2]
            ):
                continue
            u0, u1, u2 = tris_s[j]
            if _triangles_intersect_exact(v0, v1, v2, u0, u1, u2, eps=eps):
                count += 1
    return count


def count_domain_intersections(
    positions: np.ndarray | torch.Tensor,
    cloth_faces: np.ndarray | torch.Tensor,
    tet_boundary_faces: np.ndarray | torch.Tensor,
    *,
    eps: float = 1e-9,
) -> tuple[int, int]:
    """Count exact triangle-triangle intersections in pure NumPy.

    Returns:
        ``(cloth_tet_intersections, cloth_cloth_intersections)``.
        Pairs sharing any vertex are excluded from ``cloth_cloth_intersections``.
    """
    pos_np = (
        positions.detach().cpu().numpy() if isinstance(positions, torch.Tensor) else np.asarray(positions)
    ).astype(np.float64, copy=False)
    cf_np = (
        cloth_faces.detach().cpu().numpy() if isinstance(cloth_faces, torch.Tensor) else np.asarray(cloth_faces)
    ).astype(np.int64, copy=False).reshape(-1, 3)
    tf_np = (
        tet_boundary_faces.detach().cpu().numpy()
        if isinstance(tet_boundary_faces, torch.Tensor)
        else np.asarray(tet_boundary_faces)
    ).astype(np.int64, copy=False).reshape(-1, 3)

    cloth_tet = _count_cross_intersections(pos_np, cf_np, tf_np, eps=eps)
    cloth_cloth = _count_self_intersections(pos_np, cf_np, eps=eps)
    return cloth_tet, cloth_cloth


def save_checkpoint(
    path: str | Path,
    state: Any,
    *,
    frame_index: int,
    pre_roll_done: bool = True,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Atomically save solver ``State`` + ``History`` (including ``(1, 2, 3)`` ``log_scale``) for Drive resume (P1-8)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f"{target.name}.tmp.{os.getpid()}")

    history_payload = None
    if state.history is not None:
        history_payload = {
            "last_gradient": state.history.last_gradient.detach().cpu().contiguous(),
            "last_update": state.history.last_update.detach().cpu().contiguous(),
            "log_scale": state.history.log_scale.detach().cpu().contiguous(),
        }

    payload = {
        "schema_version": 1,
        "frame_index": int(frame_index),
        "state_frame": int(getattr(state, "frame", 0)),
        "pre_roll_done": bool(pre_roll_done),
        "positions": state.positions.detach().cpu().contiguous(),
        "velocity": state.velocity.detach().cpu().contiguous(),
        "previous_velocity": (
            None
            if state.previous_velocity is None
            else state.previous_velocity.detach().cpu().contiguous()
        ),
        "history": history_payload,
        "metadata": dict(metadata or {}),
    }
    try:
        torch.save(payload, tmp_path)
        try:
            os.replace(tmp_path, target)
        except OSError:
            # Fallback for FUSE / Google Drive mounts that occasionally reject rename over existing files.
            torch.save(payload, target)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return target


def validate_checkpoint_metadata(
    loaded: dict[str, Any],
    expected_metadata: dict[str, Any],
    *,
    expected_num_verts: int | None = None,
    expected_log_scale_domains: int | None = None,
) -> None:
    """Verify checkpoint metadata and tensor shapes match the active model/order before resuming."""
    meta = loaded.get("metadata") or {}
    for key, expected_val in expected_metadata.items():
        if key not in meta or meta[key] != expected_val:
            raise ValueError(
                f"Checkpoint metadata mismatch for {key!r}: "
                f"checkpoint={meta.get(key)!r}, expected={expected_val!r}"
            )
    state = loaded.get("state")
    if state is None:
        raise ValueError("Checkpoint missing reconstructed state")
    if expected_num_verts is not None and tuple(state.positions.shape) != (int(expected_num_verts), 3):
        raise ValueError(
            f"Checkpoint positions shape {tuple(state.positions.shape)} != ({int(expected_num_verts)}, 3)"
        )
    if expected_log_scale_domains is not None and state.history is not None:
        ls_shape = tuple(state.history.log_scale.shape)
        if len(ls_shape) < 2 or ls_shape[-2] != int(expected_log_scale_domains):
            raise ValueError(
                f"Checkpoint history.log_scale shape {ls_shape} does not match "
                f"expected domains={int(expected_log_scale_domains)}"
            )


def load_checkpoint(
    path: str | Path,
    device: torch.device | str | None = None,
    *,
    expected_metadata: dict[str, Any] | None = None,
    expected_num_verts: int | None = None,
    expected_log_scale_domains: int | None = None,
) -> dict[str, Any]:
    """Load checkpoint with ``weights_only=True`` and reconstruct ``State`` + ``History`` on ``device``."""
    raw = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(raw, dict) or raw.get("schema_version") != 1:
        raise ValueError(f"Unsupported checkpoint schema in {path}")

    target_device = torch.device("cpu") if device is None else torch.device(device)
    StateCls, HistoryCls = _get_state_and_history_cls()

    history = None
    if raw.get("history") is not None:
        h = raw["history"]
        history = HistoryCls(
            h["last_gradient"].to(target_device).contiguous(),
            h["last_update"].to(target_device).contiguous(),
            h["log_scale"].to(target_device).contiguous(),
        )

    prev_vel = raw.get("previous_velocity")
    state = StateCls(
        positions=raw["positions"].to(target_device).contiguous(),
        velocity=raw["velocity"].to(target_device).contiguous(),
        previous_velocity=None if prev_vel is None else prev_vel.to(target_device).contiguous(),
        history=history,
        frame=int(raw.get("state_frame", 0)),
    )
    result = {
        "state": state,
        "frame_index": int(raw["frame_index"]),
        "pre_roll_done": bool(raw.get("pre_roll_done", True)),
        "metadata": dict(raw.get("metadata") or {}),
    }
    if expected_metadata is not None or expected_num_verts is not None or expected_log_scale_domains is not None:
        validate_checkpoint_metadata(
            result,
            expected_metadata or {},
            expected_num_verts=expected_num_verts,
            expected_log_scale_domains=expected_log_scale_domains,
        )
    return result


_BOUND_SOLVER_CACHE: dict[type, type] = {}


def _bind_upstream_solver(cls: type) -> type:
    if cls in _BOUND_SOLVER_CACHE:
        return _BOUND_SOLVER_CACHE[cls]
    from nedo.solver.solver import Solver as UpstreamSolver

    if issubclass(cls, UpstreamSolver):
        _BOUND_SOLVER_CACHE[cls] = cls
        return cls
    bound = type(cls.__name__, (cls, UpstreamSolver), {"__module__": cls.__module__})
    _BOUND_SOLVER_CACHE[cls] = bound
    return bound


class HybridSolver:
    """NeDO hybrid cloth + tetrahedral solver subclassing upstream ``nedo.solver.solver.Solver`` lazily.

    Enforces:
    - ``SolverConfig(dat=True, vt_buffer_size=None, ee_buffer_size=None,
      rest_exclusion_radius=0.0, iterations=30)`` (P0-2 & P2-1).
    - ``DualDomainOptimizer`` as default normalization mode (P0-4), with ``"unified"``
      kept as an explicit A/B ablation toggle.
    - ``solver.energy.base.has_cloth_elasticity = True`` (zero custom Warp kernels, P0-5).
    - ``StitchEnergy`` strictly outermost when attached (preserving ``graph.py:163``).
    - Pre-Roll Settle (P0-7), domain diagnostics, and atomic checkpointing (P1-8).
    """

    def __new__(cls, *args, **kwargs):
        bound_cls = _bind_upstream_solver(cls)
        return object.__new__(bound_cls)

    def __init__(
        self,
        model: Model,
        network: Any,
        body_faces: torch.Tensor,
        *,
        config: Any = None,
        prescribe_pins: bool = False,
        normalization_mode: str = "dual_domain",
        domain_info: HybridDomainInfo | None = None,
        num_cloth_verts: int | None = None,
    ):
        if normalization_mode not in ("dual_domain", "unified"):
            raise ValueError(
                f"normalization_mode must be 'dual_domain' or 'unified', got {normalization_mode!r}"
            )
        cfg = default_hybrid_solver_config() if config is None else config
        validate_hybrid_solver_config(cfg)

        self.normalization_mode = normalization_mode
        self.domain_info = domain_info or infer_domain_info(model, num_cloth_verts=num_cloth_verts)
        self.is_dual_domain = normalization_mode == "dual_domain" and self.domain_info.is_hybrid

        # Upstream Solver.__init__ invokes self.inference_network() at line 78,
        # so domain_info and is_dual_domain MUST be initialized before super().__init__.
        super().__init__(
            model,
            network,
            body_faces,
            config=cfg,
            prescribe_pins=prescribe_pins,
        )

        # P0-5: Enable cloth stretching + bending on base Energy without any custom Warp kernels.
        # Tet boundary faces have face_area == 0.0 and dm_inverse == eye(2), so stretching() is exact 0.
        if self.domain_info.num_cloth_verts > 0 and self.domain_info.num_cloth_faces > 0:
            self._base_physical_energy().has_cloth_elasticity = True

    def _base_physical_energy(self):
        energy = self.energy
        while hasattr(energy, "base"):
            energy = energy.base
        return energy

    def attach_stitch_energy(
        self,
        stitch_indices: torch.Tensor,
        stitch_ratios: torch.Tensor,
        stitch_stiffness: float,
        attachment_ids: torch.Tensor,
        attachment_stiffness: float,
    ) -> None:
        """Wrap ``StitchEnergy`` strictly outermost so ``graph.py:163`` captures private targets (P0-5)."""
        from nedo.energy import StitchEnergy

        if isinstance(self.energy, StitchEnergy):
            raise RuntimeError("StitchEnergy is already attached as outermost energy wrapper")
        self.energy = StitchEnergy(
            self.energy,
            stitch_indices,
            stitch_ratios,
            float(stitch_stiffness),
            attachment_ids,
            float(attachment_stiffness),
        )
        self.iteration_graph = None
        if self.domain_info.num_cloth_verts > 0 and self.domain_info.num_cloth_faces > 0:
            if not self._base_physical_energy().has_cloth_elasticity:
                raise AssertionError("Base physical energy lost has_cloth_elasticity=True")

    def clamp_log_scale(self, log_scale: torch.Tensor) -> torch.Tensor:
        out = log_scale.clamp_min(SAFE_MIN_LOG_SCALE)
        return out if self.max_log_scale is None else out.clamp_max(self.max_log_scale)

    def inference_network(self):
        version = (id(self.network), tuple(p._version for p in self.network.parameters()))
        if not self.is_dual_domain:
            if self._fused_cache is None or self._fused_cache[0] != version or not isinstance(self._fused_cache[1], _SafeScaleOptimizer):
                base_opt = super().inference_network()
                wrapped = _SafeScaleOptimizer(base_opt, min_log_scale=SAFE_MIN_LOG_SCALE)
                self._fused_cache = (version, wrapped)
                self.iteration_graph = None
            return self._fused_cache[1]

        if self._fused_cache is None or self._fused_cache[0] != version:
            opt = DualDomainOptimizer(
                self.network,
                self.domain_info.cloth_edges,
                self.domain_info.tet_graph_edges,
                self.domain_info.num_cloth_verts,
                self.domain_info.num_tet_verts,
                self.model.rest.device,
                min_log_scale=SAFE_MIN_LOG_SCALE,
            )
            self._fused_cache = (version, opt)
            self.iteration_graph = None
        return self._fused_cache[1]

    def initial_history(self, positions_batched: torch.Tensor):
        """Build initial ``History`` with ``(1, 2, 3)`` ``log_scale`` in dual_domain mode."""
        _, HistoryCls = _get_state_and_history_cls()
        if self.is_dual_domain:
            log_scale = positions_batched.new_full(
                (positions_batched.shape[0], 2, 3),
                math.log(self.network.initial_scale),
            )
            return HistoryCls(
                torch.zeros_like(positions_batched),
                torch.zeros_like(positions_batched),
                log_scale,
            )
        return self.network.initial_history(positions_batched)

    def make_initial_state(
        self,
        positions: torch.Tensor | None = None,
        velocity: torch.Tensor | None = None,
    ):
        """Create a properly initialized ``State`` (including ``(1, 2, 3)`` ``log_scale`` if dual_domain)."""
        StateCls, _ = _get_state_and_history_cls()
        pos = self.model.rest.clone() if positions is None else positions.detach().clone()
        vel = torch.zeros_like(pos) if velocity is None else velocity.detach().clone()
        history = self.initial_history(pos[None])
        return StateCls(positions=pos, velocity=vel, history=history)

    @torch.no_grad()
    def prepare(self, state, control):
        if state.history is None:
            state.history = self.initial_history(state.positions[None])
        elif self.is_dual_domain and state.history.log_scale.shape[1] != 2:
            raise ValueError(
                f"dual_domain mode requires state.history.log_scale shape (1, 2, 3), "
                f"got {tuple(state.history.log_scale.shape)}"
            )
        return super().prepare(state, control)

    @torch.no_grad()
    def pre_roll(
        self,
        state,
        body_frame0: torch.Tensor,
        *,
        pre_roll_seconds: float = 0.6,
        pin_targets: torch.Tensor | None = None,
        attachment_targets: torch.Tensor | None = None,
        chunk_steps: int = 10,
        progress_cb: Callable[[int, int], None] | None = None,
        chunk_hook: Callable[[Any, int], None] | None = None,
    ) -> dict[str, Any]:
        """Hold frame-0 body pose under gravity until soft tissue + cloth reach equilibrium (P0-7).

        Resets ``state.frame = 0`` afterwards while keeping settled ``(positions, velocity, history)``
        so frame 0 output starts smoothly without collapse snap.
        """
        from nedo.state import Control

        dt = float(self.model.config.dt)
        n_steps = int(round(max(float(pre_roll_seconds), 0.0) / dt))
        if n_steps <= 0:
            return {"pre_roll_steps": 0, "pre_roll_seconds": 0.0, "energy": {}}

        if state.history is None:
            state.history = self.initial_history(state.positions[None])

        rest_ref = state.positions.detach().clone()
        control = Control(
            body_current=body_frame0,
            body_next=body_frame0,
            pin_targets=pin_targets,
            attachment_targets=attachment_targets,
        )

        done = 0
        terms: dict[str, float] = {}
        chunk = max(1, int(chunk_steps))
        while done < n_steps:
            batch_n = min(chunk, n_steps - done)
            is_last = (done + batch_n) == n_steps
            terms = self.step_many(state, [control] * batch_n, compute_last_energy=is_last)
            if chunk_hook is not None:
                chunk_hook(state, batch_n)
            done += batch_n
            if progress_cb is not None:
                progress_cb(done, n_steps)

        # Reset formal simulation frame index to 0 and keep resident graph frame synced.
        state.frame = 0
        if self.iteration_graph is not None and self.iteration_graph.resident is not None:
            self.iteration_graph.mark_resident(state)

        disp = (state.positions - rest_ref).norm(dim=-1)
        nc = self.domain_info.num_cloth_verts
        return {
            "pre_roll_steps": n_steps,
            "pre_roll_seconds": round(n_steps * dt, 4),
            "max_disp_from_rest_mm": float(disp.max().item() * 1000.0),
            "cloth_max_disp_mm": float(disp[:nc].max().item() * 1000.0) if nc > 0 else 0.0,
            "tet_max_disp_mm": float(disp[nc:].max().item() * 1000.0) if nc < len(disp) else 0.0,
            "energy": terms,
        }

    @torch.no_grad()
    def diagnostics(
        self,
        state,
        body: torch.Tensor | None = None,
        *,
        check_intersections: bool = False,
        terms: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Collect per-checkpoint hybrid diagnostics including domain RMS/p99, DAT, body depth, and intersections."""
        dat_fracs = getattr(self.dat, "_fractions", None) if self.dat is not None else None
        row: dict[str, Any] = compute_domain_diagnostics(
            state.history,
            self.model.pinned,
            self.domain_info.num_cloth_verts,
            dat_fractions=dat_fracs,
        )
        ratios = self.model.edge_ratios(state.positions)
        row["step"] = int(state.frame)
        row["edge_max"] = float(ratios.max().item()) if ratios.numel() > 0 else 1.0
        row["edge_p99"] = float(torch.quantile(ratios, 0.99).item()) if ratios.numel() > 0 else 1.0

        if self.body_query is not None and body is not None:
            contact = self.body_query.query(state.positions, body)
            gap = ((state.positions[:, None] - contact.collision_points) * contact.collision_normals).sum(-1)
            row["body_max_depth_mm"] = float((-gap).clamp_min(0).max().item() * 1000.0)
        else:
            row["body_max_depth_mm"] = 0.0

        if state.history is not None:
            row["log_scale"] = state.history.log_scale[0].detach().cpu().tolist()

        if terms is not None:
            row["energy"] = dict(terms)

        detector = getattr(self, "detector", None)
        if detector is not None and hasattr(detector, "buffers"):
            for kind, capacity in [
                ("vt", detector.config.vt_buffer_size),
                ("ee", detector.config.ee_buffer_size),
            ]:
                if kind in detector.buffers:
                    counts = detector.buffers[kind][1]
                    row[f"{kind}_max_candidates"] = int(counts.max().item()) if counts.numel() > 0 else 0
                    row[f"{kind}_dropped_last_query"] = (
                        0 if capacity is None else int((counts - capacity).clamp_min(0).sum().item())
                    )

        if check_intersections:
            ncf = self.domain_info.num_cloth_faces
            cloth_tet, cloth_cloth = count_domain_intersections(
                state.positions,
                self.model.faces[:ncf],
                self.model.faces[ncf:],
            )
            row["cloth_tet_intersections"] = cloth_tet
            row["cloth_cloth_intersections"] = cloth_cloth

        return row

    def save_checkpoint(
        self,
        path: str | Path,
        state,
        *,
        frame_index: int,
        pre_roll_done: bool = True,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        meta = dict(metadata or {})
        meta.setdefault("normalization_mode", self.normalization_mode)
        meta.setdefault("num_cloth_verts", self.domain_info.num_cloth_verts)
        meta.setdefault("num_tet_verts", self.domain_info.num_tet_verts)
        return save_checkpoint(
            path,
            state,
            frame_index=frame_index,
            pre_roll_done=pre_roll_done,
            metadata=meta,
        )

    def load_checkpoint(
        self,
        path: str | Path,
        *,
        expected_metadata: dict[str, Any] | None = None,
        validate: bool = True,
    ) -> dict[str, Any]:
        expected = None
        expected_verts = None
        expected_domains = None
        if validate:
            expected = {
                "normalization_mode": self.normalization_mode,
                "num_cloth_verts": self.domain_info.num_cloth_verts,
                "num_tet_verts": self.domain_info.num_tet_verts,
            }
            if expected_metadata:
                expected.update(expected_metadata)
            expected_verts = self.domain_info.num_total_verts
            expected_domains = 2 if self.is_dual_domain else 1

        ckpt = load_checkpoint(
            path,
            device=self.model.rest.device,
            expected_metadata=expected,
            expected_num_verts=expected_verts,
            expected_log_scale_domains=expected_domains,
        )
        if self.iteration_graph is not None:
            self.iteration_graph.resident = None
            self.iteration_graph.snapshot_source = None
        return ckpt
