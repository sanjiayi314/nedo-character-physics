"""Pure-CPU unit tests for hybrid_model, hybrid_solver, and runner (no CUDA/Warp/Triton)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch
from torch import nn

from nedo_hybrid.coords import bl_to_nedo, local_to_world_frames
from nedo_hybrid.hybrid_model import (
    HybridModelBuilder,
    HybridModelBundle,
    Material,
    PhysicsConfig,
    TetMaterial,
    _cpu_contact_filter_keys,
    reorder_hybrid,
)
from nedo_hybrid.hybrid_solver import (
    DualDomainOptimizer,
    _CpuHistory,
    _CpuState,
    compute_domain_diagnostics,
    count_domain_intersections,
    default_hybrid_solver_config,
    load_checkpoint,
    save_checkpoint,
    validate_hybrid_solver_config,
)
from nedo_hybrid.manifest import load_job_npz, save_job_npz, verify_manifest, write_manifest
from nedo_hybrid.pc2 import read_pc2
from nedo_hybrid.runner import (
    _build_soft_free_masks,
    _normalize_soft_external_accel,
    run_job_dir,
    validate_initial_gpu_geometry,
)


# ---------------------------------------------------------------------------
# Synthetic geometry fixtures
# ---------------------------------------------------------------------------


def _make_grid_cloth(nx: int = 4, ny: int = 4, side: float = 0.2, y_height: float = 0.25):
    xs = np.linspace(-side / 2, side / 2, nx, dtype=np.float32)
    zs = np.linspace(-side / 2, side / 2, ny, dtype=np.float32)
    gx, gz = np.meshgrid(xs, zs, indexing="ij")
    verts = np.stack((gx, np.full_like(gx, y_height), gz), axis=-1).reshape(-1, 3)
    tris = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            a = i * ny + j
            b = a + 1
            c = (i + 1) * ny + j
            d = c + 1
            tris.append([a, c, d])
            tris.append([a, d, b])
    return torch.from_numpy(verts), torch.tensor(tris, dtype=torch.long)


def _make_cuboid_tets(nx: int = 2, ny: int = 2, nz: int = 2, cell: float = 0.05, offset=(0.0, 0.0, 0.0)):
    """Kuhn-split tetrahedral cuboid (6 positive-volume tets per cell, interior vertices when n>=2)."""
    ids = np.arange((nx + 1) * (ny + 1) * (nz + 1), dtype=np.int64).reshape(nx + 1, ny + 1, nz + 1)
    gx, gy, gz = np.meshgrid(np.arange(nx + 1), np.arange(ny + 1), np.arange(nz + 1), indexing="ij")
    verts = np.stack((gx, gy, gz), axis=-1).reshape(-1, 3).astype(np.float64) * cell
    verts += np.asarray(offset, dtype=np.float64)[None, :]

    cx, cy, cz = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    cells = np.stack((cx, cy, cz), axis=-1).reshape(-1, 3)
    tets_list = []
    for order in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        cur = cells.copy()
        corners = [cells]
        for ax in order:
            cur = cur.copy()
            cur[:, ax] += 1
            corners.append(cur)
        tets_list.append(np.stack([ids[c[:, 0], c[:, 1], c[:, 2]] for c in corners], axis=1))
    tets = np.concatenate(tets_list, axis=0)
    edges = verts[tets[:, 1:]] - verts[tets[:, :1]]
    flip = np.linalg.det(edges) < 0
    tets[flip] = tets[flip][:, [0, 2, 1, 3]]
    return torch.from_numpy(verts.astype(np.float32)), torch.from_numpy(tets.astype(np.int64))


def _make_closed_box(lo: tuple[float, float, float], hi: tuple[float, float, float]):
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    verts = np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype=np.float32,
    )
    # Outward-wound 12 triangles.
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [1, 2, 6],
            [1, 6, 5],
            [3, 0, 4],
            [3, 4, 7],
        ],
        dtype=np.int32,
    )
    return verts, faces


class _PureTorchLearnedOptimizer(nn.Module):
    """Pure-PyTorch mirror of upstream ``nedo.nn.network.LearnedOptimizer`` for CPU DualDomain tests."""

    def __init__(self, width: int = 32, initial_scale: float = 1e-4):
        super().__init__()
        self.width = width
        self.depth = 1
        self.initial_scale = initial_scale
        self.enc = nn.Sequential(nn.Linear(9, width), nn.SiLU(), nn.Linear(width, width))
        self.proj = nn.Linear(width, width)
        self.dir_head = nn.Linear(width, 3)
        self.scale_head = nn.Linear(width, 3)

    def forward(self, *, gradient, history, pinned, graph):
        mask = pinned[None, :, None]
        raw = gradient.detach().masked_fill(mask, 0.0)
        peak = raw.abs().amax(dim=(1, 2), keepdim=True)
        scaled = raw / torch.where(peak > 0, peak, torch.ones_like(peak))
        count = ((~pinned).sum() * 3).clamp_min(1)
        rms = (peak * (scaled.square().sum(dim=(1, 2), keepdim=True) / count).clamp_min(1e-30).sqrt()).clamp_min(1e-30)
        step = history.log_scale.exp().clamp_min(1e-30)
        feats = torch.cat(
            (
                10.0 * torch.tanh(raw / rms * 0.1),
                10.0 * torch.tanh(history.last_gradient.masked_fill(mask, 0.0) / rms * 0.1),
                10.0 * torch.tanh(history.last_update.masked_fill(mask, 0.0) / step * 0.1),
            ),
            dim=-1,
        )
        h = self.enc(feats[0])
        h = h + self.proj(graph.neighbor_mean(h))
        direction = torch.tanh(self.dir_head(h))[None]
        delta_ls = 2.0 * torch.tanh(self.scale_head(h.mean(dim=0, keepdim=True)[None]) * 0.5) - 1.0
        log_scale = (history.log_scale + delta_ls).clamp_min(-20.0)
        update = log_scale.exp() * direction
        return update, type(history)(raw, update, log_scale)

    def initial_history(self, positions):
        return _CpuHistory(
            torch.zeros_like(positions),
            torch.zeros_like(positions),
            positions.new_full((positions.shape[0], 1, 3), math.log(self.initial_scale)),
        )


# ---------------------------------------------------------------------------
# 1. Pure-CPU import & HybridModelBuilder invariants
# ---------------------------------------------------------------------------


def test_no_warp_or_triton_imported_on_cpu():
    # This checks the import itself, independent of prior explicit Warp CPU solves.
    subprocess.run(
        [sys.executable, "-c", "import sys, nedo_hybrid.hybrid_model, nedo_hybrid.hybrid_solver, "
         "nedo_hybrid.runner; assert not {'warp', 'triton'}.intersection(sys.modules)"],
        cwd=Path(__file__).resolve().parents[1], check=True,
    )


def test_hybrid_model_builder_layout_p0_5_p1_5_p2_3():
    cloth_rest, cloth_faces = _make_grid_cloth(nx=4, ny=4, side=0.2, y_height=0.25)
    tet_rest, tets = _make_cuboid_tets(nx=2, ny=2, nz=2, cell=0.05, offset=(-0.05, 0.0, -0.05))
    nc, nt = len(cloth_rest), len(tet_rest)
    ncf = len(cloth_faces)

    # Split cloth faces into two stretch scales + bending stiffnesses (P1-5).
    stretch_scale = torch.ones(ncf, dtype=torch.float32)
    stretch_scale[ncf // 2 :] = 3.0
    cloth_density = torch.full((ncf,), 0.25, dtype=torch.float32)
    cloth_bending_ke = torch.full((ncf,), 2e-3, dtype=torch.float32)
    cloth_bending_ke[ncf // 2 :] = 6e-3

    # Heterogeneous tet density and stiffness scale.
    tet_density = torch.full((len(tets),), 950.0, dtype=torch.float32)
    tet_density[: len(tets) // 2] = 1100.0
    tet_stiffness_scale = torch.full((len(tets),), 1.0, dtype=torch.float32)
    tet_stiffness_scale[: len(tets) // 2] = 2.5

    pin_mask = torch.zeros(nc + nt, dtype=torch.bool)
    pin_mask[0] = True
    pin_mask[nc] = True

    bundle_unit = HybridModelBundle(
        cloth_rest=cloth_rest,
        cloth_faces=cloth_faces,
        tet_rest=tet_rest,
        tets=tets,
        cloth_density=cloth_density,
        cloth_stretch_scale=torch.ones(ncf),
        cloth_bending_ke=cloth_bending_ke,
        tet_density=tet_density,
        tet_stiffness_scale=tet_stiffness_scale,
        pin_mask=pin_mask,
    )
    bundle_scaled = HybridModelBundle(
        cloth_rest=cloth_rest,
        cloth_faces=cloth_faces,
        tet_rest=tet_rest,
        tets=tets,
        cloth_density=cloth_density,
        cloth_stretch_scale=stretch_scale,
        cloth_bending_ke=cloth_bending_ke,
        tet_density=tet_density,
        tet_stiffness_scale=tet_stiffness_scale,
        pin_mask=pin_mask,
    )

    mat = Material(density=0.2, friction=0.5)
    tmat = TetMaterial(density=1000.0, young_modulus=6000.0, poisson_ratio=0.42, friction=0.5)
    cfg = PhysicsConfig(dt=1 / 150, cloth_contact_radius=0.0015)

    m_unit, info_u = HybridModelBuilder(bundle_unit).build_with_info(mat, tmat, cfg)
    m_scaled, info_s = HybridModelBuilder(bundle_scaled).build_with_info(mat, tmat, cfg)

    # Contiguous layout [Cloth | Tet]
    assert info_s.num_cloth_verts == nc
    assert info_s.num_tet_verts == nt
    assert m_scaled.rest.shape == (nc + nt, 3)
    assert torch.allclose(m_scaled.rest[:nc], cloth_rest)
    assert torch.allclose(m_scaled.rest[nc:], tet_rest)

    # Contiguous face layout [F_cloth | F_tet_boundary]
    assert info_s.num_cloth_faces == ncf
    assert info_s.num_tet_boundary_faces == 48  # 2x2x2 cube has 6 faces * 4 quads * 2 tris = 48
    assert len(m_scaled.faces) == ncf + 48
    assert int(m_scaled.faces[:ncf].max()) < nc
    assert int(m_scaled.faces[ncf:].min()) >= nc

    # P0-5: tet boundary faces have face_area == 0.0 and dm_inverse == eye(2)
    assert torch.all(m_scaled.face_area[ncf:] == 0.0)
    eye2 = torch.eye(2).expand(info_s.num_tet_boundary_faces, 2, 2)
    assert torch.allclose(m_scaled.dm_inverse[ncf:], eye2)

    # P1-5: vertex_mass computed from TRUE area before applying stretch_scale to face_area!
    assert torch.allclose(m_scaled.vertex_mass[:nc], m_unit.vertex_mass[:nc], atol=1e-7)
    assert torch.allclose(m_scaled.face_area[:ncf], m_unit.face_area[:ncf] * stretch_scale, atol=1e-7)

    # Total mass matches analytical cloth area * density + tet volume * density.
    expected_cloth_mass = float(0.2 * 0.2 * 0.25)
    assert abs(float(m_scaled.vertex_mass[:nc].sum()) - expected_cloth_mass) < 1e-5
    expected_tet_mass = float((m_scaled.tet_volume * tet_density).sum())
    assert abs(float(m_scaled.vertex_mass[nc:].sum()) - expected_tet_mass) < 1e-5

    # graph_edges MUST include ALL cloth edges AND ALL tet edges (every cloth vert degree > 1).
    assert m_scaled.graph_edges is not None
    deg = torch.zeros(nc + nt, dtype=torch.long)
    deg.index_add_(0, m_scaled.graph_edges[:, 0], torch.ones(len(m_scaled.graph_edges), dtype=torch.long))
    deg.index_add_(0, m_scaled.graph_edges[:, 1], torch.ones(len(m_scaled.graph_edges), dtype=torch.long))
    assert bool((deg[:nc] > 1).all()), f"Cloth vertex has degree <= 1: {deg[:nc]}"
    assert bool((deg[nc:] >= 3).all()), f"Tet vertex has degree < 3: {deg[nc:]}"
    # Zero cross-domain edges.
    cross = (m_scaled.graph_edges[:, 0] < nc) != (m_scaled.graph_edges[:, 1] < nc)
    assert not bool(cross.any())

    # P2-3: Native contact_filter_keys on merged mesh NEVER filters cross-domain cloth<->tet pairs
    # and NEVER contains interior tet vertices!
    nf = len(m_scaled.faces)
    ne = len(m_scaled.edges)
    vt_v = m_scaled.vertex_triangle_filter // nf
    vt_f = m_scaled.vertex_triangle_filter % nf
    assert not bool(((vt_v < nc) & (vt_f >= ncf)).any()), "Cloth vertex filtered against tet face!"
    assert not bool(((vt_v >= nc) & (vt_f < ncf)).any()), "Tet vertex filtered against cloth face!"

    ee_a = m_scaled.edge_edge_filter // ne
    ee_b = m_scaled.edge_edge_filter % ne
    nce = info_s.num_cloth_edges
    assert not bool(((ee_a < nce) & (ee_b >= nce)).any()), "Cloth edge filtered against tet edge!"
    assert not bool(((ee_a >= nce) & (ee_b < nce)).any()), "Tet edge filtered against cloth edge!"

    # Interior tet vertex (center of 2x2x2 cuboid) must NOT appear in vt_filter so SurfaceDetector works.
    surface_verts = set(m_scaled.faces.unique().tolist())
    assert len(surface_verts) == nc + nt - 1  # 1 interior tet vertex in 2x2x2 cube
    assert set(vt_v.unique().tolist()).issubset(surface_verts)

    # Check global tets indices and dm_inverse identity.
    assert int(m_scaled.tets.min()) >= nc
    assert int(m_scaled.tets.max()) < nc + nt
    corners = m_scaled.rest[m_scaled.tets]
    dm_tet = (corners[:, 1:] - corners[:, :1]).transpose(1, 2)
    prod = m_scaled.tet_dm_inverse @ dm_tet
    assert torch.allclose(prod, torch.eye(3).expand_as(prod), atol=1e-5)


def test_single_domain_bundles_build_cleanly():
    cloth_rest, cloth_faces = _make_grid_cloth(nx=3, ny=3)
    b_cloth = HybridModelBundle(
        cloth_rest=cloth_rest,
        cloth_faces=cloth_faces,
        tet_rest=torch.empty((0, 3)),
        tets=torch.empty((0, 4), dtype=torch.long),
    )
    m_c, info_c = HybridModelBuilder(b_cloth).build_with_info()
    assert m_c.tets is None
    assert info_c.num_cloth_verts == len(cloth_rest)
    assert info_c.num_tet_verts == 0
    assert not info_c.is_hybrid

    tet_rest, tets = _make_cuboid_tets(nx=1, ny=1, nz=1)
    b_tet = HybridModelBundle(
        cloth_rest=torch.empty((0, 3)),
        cloth_faces=torch.empty((0, 3), dtype=torch.long),
        tet_rest=tet_rest,
        tets=tets,
    )
    m_t, info_t = HybridModelBuilder(b_tet).build_with_info()
    assert m_t.tets is not None
    assert info_t.num_cloth_verts == 0
    assert info_t.num_tet_verts == len(tet_rest)
    assert not info_t.is_hybrid


def test_contact_filter_scipy_matches_pure_python_fallback(monkeypatch):
    import nedo_hybrid.hybrid_model as hm

    cloth_rest, cloth_faces = _make_grid_cloth(nx=3, ny=3)
    tet_rest, tets = _make_cuboid_tets(nx=1, ny=1, nz=1, offset=(0.0, -0.1, 0.0))
    bundle = HybridModelBundle(cloth_rest=cloth_rest, cloth_faces=cloth_faces, tet_rest=tet_rest, tets=tets)
    model = HybridModelBuilder(bundle).build()

    vt_sp, ee_sp = _cpu_contact_filter_keys(model.faces, model.edges, len(model.rest), 2)
    monkeypatch.setattr(hm, "_sp_sparse", None)
    vt_py, ee_py = _cpu_contact_filter_keys(model.faces, model.edges, len(model.rest), 2)
    assert torch.equal(vt_sp, vt_py)
    assert torch.equal(ee_sp, ee_py)


# ---------------------------------------------------------------------------
# 2. Per-domain Morton reordering (P1-4)
# ---------------------------------------------------------------------------


def test_reorder_hybrid_preserves_domain_contiguity_and_remaps_all_fields():
    cloth_rest, cloth_faces = _make_grid_cloth(nx=4, ny=4, side=0.25, y_height=0.3)
    tet_rest, tets = _make_cuboid_tets(nx=2, ny=2, nz=2, cell=0.05)
    nc, nt = len(cloth_rest), len(tet_rest)

    # Shuffle original vertex coordinates slightly so Morton permutation is non-trivial.
    gen = torch.Generator().manual_seed(42)
    cloth_shuffle = torch.randperm(nc, generator=gen)
    inv_cs = torch.empty_like(cloth_shuffle)
    inv_cs[cloth_shuffle] = torch.arange(nc)
    cloth_rest = cloth_rest[cloth_shuffle].contiguous()
    cloth_faces = inv_cs[cloth_faces].contiguous()

    tet_shuffle = torch.randperm(nt, generator=gen)
    inv_ts = torch.empty_like(tet_shuffle)
    inv_ts[tet_shuffle] = torch.arange(nt)
    tet_rest = tet_rest[tet_shuffle].contiguous()
    tets = inv_ts[tets].contiguous()

    cloth_density = torch.linspace(0.15, 0.35, len(cloth_faces))
    cloth_stretch = torch.linspace(0.8, 2.0, len(cloth_faces))
    cloth_bend = torch.linspace(1e-3, 5e-3, len(cloth_faces))
    tet_density = torch.linspace(850.0, 1150.0, len(tets))
    tet_scale = torch.linspace(0.5, 2.5, len(tets))

    pin_mask = torch.zeros(nc + nt, dtype=torch.bool)
    pin_mask[[1, 5, 11, nc + 2, nc + 7, nc + 15]] = True
    att_ids = torch.tensor([2, 8, nc + 3, nc + 10], dtype=torch.long)

    # Synthetic barycentric skinning referencing 4 arbitrary tets.
    skin_tets = tets[:4].clone()
    skin_weights = torch.tensor(
        [
            [0.25, 0.25, 0.25, 0.25],
            [0.4, 0.3, 0.2, 0.1],
            [0.1, 0.1, 0.3, 0.5],
            [0.5, 0.2, 0.2, 0.1],
        ],
        dtype=torch.float32,
    )

    bundle = HybridModelBundle(
        cloth_rest=cloth_rest,
        cloth_faces=cloth_faces,
        tet_rest=tet_rest,
        tets=tets,
        cloth_density=cloth_density,
        cloth_stretch_scale=cloth_stretch,
        cloth_bending_ke=cloth_bend,
        tet_density=tet_density,
        tet_stiffness_scale=tet_scale,
        pin_mask=pin_mask,
        attachment_ids=att_ids,
        skin_tets=skin_tets,
        skin_weights=skin_weights,
    )
    orig = bundle.clone()
    orig_rest = orig.rest
    orig_att_pts = orig_rest[orig.attachment_ids]
    orig_skin_pts = (orig.tet_rest[orig.skin_tets] * orig.skin_weights[..., None]).sum(dim=1)
    orig_pin_targets = orig_rest[orig.pin_mask] + torch.tensor([0.01, -0.02, 0.03])

    perm, inv_perm = reorder_hybrid(bundle)

    # Strict domain contiguity preserved!
    assert torch.equal(perm[:nc].sort().values, torch.arange(nc))
    assert torch.equal(perm[nc:].sort().values, torch.arange(nc, nc + nt))
    assert torch.equal(inv_perm[perm], torch.arange(nc + nt))
    assert torch.equal(perm[inv_perm], torch.arange(nc + nt))

    # Exact round-trip recovery of original vertex order.
    assert torch.allclose(bundle.rest[inv_perm], orig_rest)
    assert torch.allclose(bundle.rest[bundle.attachment_ids], orig_att_pts)

    # Skinning reproduces identical 3D points after Morton reorder.
    new_skin_pts = (bundle.tet_rest[bundle.skin_tets] * bundle.skin_weights[..., None]).sum(dim=1)
    assert torch.allclose(new_skin_pts, orig_skin_pts, atol=1e-6)

    # Pin targets remapping stays aligned to every pinned vertex!
    reordered_pins = bundle.reorder_pin_targets(orig_pin_targets)
    expected_pins = bundle.rest[bundle.pin_mask] + torch.tensor([0.01, -0.02, 0.03])
    assert torch.allclose(reordered_pins, expected_pins, atol=1e-6)

    # Reordered bundle still builds cleanly with positive tet volumes & cloth areas.
    model = HybridModelBuilder(bundle).build()
    assert bool((model.tet_volume > 0).all())
    assert bool((model.face_area[: len(cloth_faces)] > 0).all())
    assert abs(float(model.vertex_mass.sum()) - float(HybridModelBuilder(orig).build().vertex_mass.sum())) < 1e-4


# ---------------------------------------------------------------------------
# 3. DualDomainOptimizer P0-4 gradient-dominance isolation proof
# ---------------------------------------------------------------------------


def test_dual_domain_optimizer_isolates_cloth_from_1000x_tet_gradients():
    torch.manual_seed(7)
    cloth_rest, cloth_faces = _make_grid_cloth(nx=3, ny=3)
    tet_rest, tets = _make_cuboid_tets(nx=1, ny=1, nz=1, offset=(0.0, -0.1, 0.0))
    bundle = HybridModelBundle(cloth_rest=cloth_rest, cloth_faces=cloth_faces, tet_rest=tet_rest, tets=tets)
    model, info = HybridModelBuilder(bundle).build_with_info()
    nc, nt = info.num_cloth_verts, info.num_tet_verts

    net = _PureTorchLearnedOptimizer(width=32, initial_scale=1e-4).eval()
    opt = DualDomainOptimizer(
        net,
        info.cloth_edges,
        info.tet_graph_edges,
        nc,
        nt,
        device=torch.device("cpu"),
        use_fused=False,
    )

    pinned = torch.zeros(nc + nt, dtype=torch.bool)
    g_base = torch.randn(1, nc + nt, 3)
    g_base[:, :nc] *= 1e-3  # light cloth gradients
    g_base[:, nc:] *= 1.0  # heavy tet gradients

    g_boosted = g_base.clone()
    g_boosted[:, nc:] *= 1000.0  # 1000x tet mass dominance!

    init_ls = torch.full((1, 2, 3), math.log(1e-4))
    hist = _CpuHistory(torch.zeros_like(g_base), torch.zeros_like(g_base), init_ls.clone())

    u1, h1 = opt(gradient=g_base, history=hist, pinned=pinned)
    u2, h2 = opt(gradient=g_boosted, history=hist, pinned=pinned)

    assert h1.log_scale.shape == (1, 2, 3)
    assert h2.log_scale.shape == (1, 2, 3)
    # Cloth update and cloth log_scale are 100% invariant to 1000x tet gradient scaling!
    assert torch.equal(u1[:, :nc], u2[:, :nc])
    assert torch.equal(h1.log_scale[:, 0:1], h2.log_scale[:, 0:1])
    # Tet and cloth log_scale evolve independently.
    assert not torch.allclose(h1.log_scale[:, 0:1], h1.log_scale[:, 1:2])

    # Rejects incompatible (1, 1, 3) log_scale cleanly.
    bad_hist = _CpuHistory(torch.zeros_like(g_base), torch.zeros_like(g_base), torch.zeros(1, 1, 3))
    with pytest.raises(ValueError, match="log_scale"):
        opt(gradient=g_base, history=bad_hist, pinned=pinned)


def test_dual_domain_and_safe_scale_prevent_float32_underflow_deadlock():
    from nedo_hybrid.hybrid_solver import SAFE_MIN_LOG_SCALE, _SafeScaleOptimizer

    torch.manual_seed(11)
    cloth_rest, cloth_faces = _make_grid_cloth(nx=3, ny=3)
    tet_rest, tets = _make_cuboid_tets(nx=1, ny=1, nz=1, offset=(0.0, -0.1, 0.0))
    bundle = HybridModelBundle(cloth_rest=cloth_rest, cloth_faces=cloth_faces, tet_rest=tet_rest, tets=tets)
    _model, info = HybridModelBuilder(bundle).build_with_info()
    nc, nt = info.num_cloth_verts, info.num_tet_verts

    net = _PureTorchLearnedOptimizer(width=32, initial_scale=1e-4).eval()
    opt = DualDomainOptimizer(
        net,
        info.cloth_edges,
        info.tet_graph_edges,
        nc,
        nt,
        device=torch.device("cpu"),
        use_fused=False,
    )
    pinned = torch.zeros(nc + nt, dtype=torch.bool)
    grad = torch.randn(1, nc + nt, 3)

    # Simulate a deadlocked history whose tet log_scale fell to upstream MIN_LOG_SCALE=-20.0
    dead_ls = torch.tensor([[[-6.0, -6.0, -6.0], [-20.0, -20.0, -20.0]]], dtype=torch.float32)
    hist = _CpuHistory(torch.zeros_like(grad), torch.zeros_like(grad), dead_ls)
    u, h_next = opt(gradient=grad, history=hist, pinned=pinned)

    assert float(h_next.log_scale.min().item()) >= SAFE_MIN_LOG_SCALE - 1e-6
    # Update magnitude on tet domain must be strictly representable above float32 ULP at 1.5 m!
    pos_15 = torch.full_like(u[:, nc:], 1.5)
    assert float(((pos_15 + u[:, nc:]) - pos_15).abs().max().item()) > 0.0

    # Single-domain _SafeScaleOptimizer also enforces SAFE_MIN_LOG_SCALE
    single_opt = _SafeScaleOptimizer(net, min_log_scale=SAFE_MIN_LOG_SCALE)
    dead_single = _CpuHistory(
        torch.zeros(1, nt, 3),
        torch.zeros(1, nt, 3),
        torch.full((1, 1, 3), -20.0, dtype=torch.float32),
    )
    u_s, h_s = single_opt(gradient=grad[:, nc:], history=dead_single, pinned=pinned[nc:], graph=opt.graph_t)
    assert float(h_s.log_scale.min().item()) >= SAFE_MIN_LOG_SCALE - 1e-6
    assert float(u_s.abs().max().item()) > 1e-7


# ---------------------------------------------------------------------------
# 4. SolverConfig P0-2 / P2-1 assertions, diagnostics, intersections, checkpoints
# ---------------------------------------------------------------------------


def test_solver_config_assertions_p0_2_p2_1():
    cfg = default_hybrid_solver_config()
    assert cfg.dat is True
    assert cfg.vt_buffer_size is None
    assert cfg.ee_buffer_size is None
    assert cfg.rest_exclusion_radius == 0.0
    assert cfg.iterations == 30
    validate_hybrid_solver_config(cfg, enforce_exact_iterations=True)

    with pytest.raises(ValueError, match="dat=True"):
        default_hybrid_solver_config(dat=False)
    with pytest.raises(ValueError, match="vt_buffer_size=None"):
        default_hybrid_solver_config(vt_buffer_size=256)
    with pytest.raises(ValueError, match="ee_buffer_size=None"):
        default_hybrid_solver_config(ee_buffer_size=512)
    with pytest.raises(ValueError, match="rest_exclusion_radius=0.0"):
        default_hybrid_solver_config(rest_exclusion_radius=0.005)
    with pytest.raises(ValueError, match="iterations"):
        default_hybrid_solver_config(iterations=15)


def test_domain_diagnostics_and_checkpoint_roundtrip(tmp_path: Path):
    nc, nt = 6, 8
    pinned = torch.zeros(nc + nt, dtype=torch.bool)
    pinned[0] = True
    pinned[nc] = True

    grad = torch.zeros(1, nc + nt, 3)
    grad[0, 1:nc, 0] = 2.0
    grad[0, nc + 1 :, 1] = 20.0
    grad[0, 0, :] = 9999.0  # pinned: must be excluded!

    upd = torch.zeros(1, nc + nt, 3)
    upd[0, 1:nc, 0] = 0.001
    upd[0, nc + 1 :, 1] = 0.004
    log_scale = torch.tensor([[[-9.2, -9.1, -9.0], [-7.5, -7.4, -7.3]]], dtype=torch.float32)

    hist = _CpuHistory(grad, upd, log_scale)
    dat_fracs = torch.ones(nc + nt)
    dat_fracs[:2] = 0.5

    diag = compute_domain_diagnostics(hist, pinned, nc, dat_fractions=dat_fracs)
    assert abs(diag["cloth_grad_rms"] - math.sqrt(4.0 / 3.0)) < 1e-5
    assert abs(diag["tet_grad_rms"] - math.sqrt(400.0 / 3.0)) < 1e-4
    assert abs(diag["grad_ratio"] - 10.0) < 1e-4
    assert abs(diag["cloth_update_p99"] - 0.001) < 1e-6
    assert abs(diag["tet_update_p99"] - 0.004) < 1e-6
    assert abs(diag["dat_truncation_ratio"] - (2.0 / (nc + nt))) < 1e-6

    state = _CpuState(
        positions=torch.randn(nc + nt, 3),
        velocity=torch.randn(nc + nt, 3),
        previous_velocity=torch.randn(nc + nt, 3),
        history=hist,
        frame=150,
    )
    ckpt_path = tmp_path / "resume" / "job_state.pt"
    save_checkpoint(ckpt_path, state, frame_index=30, pre_roll_done=True, metadata={"mode": "dual_domain"})
    loaded = load_checkpoint(ckpt_path, device="cpu")
    assert loaded["frame_index"] == 30
    assert loaded["pre_roll_done"] is True
    assert loaded["state"].frame == 150
    assert loaded["state"].history.log_scale.shape == (1, 2, 3)
    assert torch.allclose(loaded["state"].positions, state.positions)
    assert torch.allclose(loaded["state"].history.log_scale, log_scale)


def test_count_domain_intersections_exact_cases():
    # 1. Parallel separated cloth & tet triangles -> (0, 0)
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.1],
            [1.0, 0.0, 0.1],
            [0.0, 1.0, 0.1],
        ],
        dtype=np.float64,
    )
    assert count_domain_intersections(verts, np.array([[0, 1, 2]]), np.array([[3, 4, 5]])) == (0, 0)

    # 2. Transverse piercing cloth vs tet -> (1, 0)
    verts_pierce = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.2, 0.2, -0.5],
            [0.2, 0.2, 0.5],
            [0.8, 0.2, 0.0],
        ],
        dtype=np.float64,
    )
    assert count_domain_intersections(verts_pierce, np.array([[0, 1, 2]]), np.array([[3, 4, 5]])) == (1, 0)
    # Same piercing pair both in cloth -> (0, 1)
    assert count_domain_intersections(verts_pierce, np.array([[0, 1, 2], [3, 4, 5]]), np.empty((0, 3))) == (0, 1)

    # 3. Adjacent cloth triangles sharing an edge -> (0, 0)
    verts_adj = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.2],
        ],
        dtype=np.float64,
    )
    assert count_domain_intersections(verts_adj, np.array([[0, 1, 2], [1, 3, 2]]), np.empty((0, 3))) == (0, 0)

    # 4. Coplanar overlapping vs coplanar edge-touching only
    verts_cop_overlap = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.2, 0.2, 0.0],
            [1.2, 0.2, 0.0],
            [0.2, 1.2, 0.0],
        ],
        dtype=np.float64,
    )
    assert count_domain_intersections(verts_cop_overlap, np.array([[0, 1, 2]]), np.array([[3, 4, 5]])) == (1, 0)

    verts_cop_touch = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, 1.0, 0.0],
            [0.0, 0.0, 0.0],  # duplicate vertex indices distinct from 0..2
            [1.0, 0.0, 0.0],
            [0.5, -1.0, 0.0],
        ],
        dtype=np.float64,
    )
    assert count_domain_intersections(verts_cop_touch, np.array([[0, 1, 2]]), np.array([[3, 4, 5]])) == (0, 0)


# ---------------------------------------------------------------------------
# 5. End-to-end runner.py mock-solve CLI & Python API verification
# ---------------------------------------------------------------------------


def _build_synthetic_inbox_job(inbox_dir: Path, job_id: str = "test_job_001", num_frames: int = 5):
    inbox_dir.mkdir(parents=True, exist_ok=True)

    # Body collider box in Blender Z-up, translated over time.
    body_bl_0, body_faces = _make_closed_box((-0.15, -0.10, 0.0), (0.15, 0.10, 1.60))
    body_frames_bl = np.empty((num_frames, len(body_bl_0), 3), dtype=np.float32)
    for t in range(num_frames):
        body_frames_bl[t] = body_bl_0 + np.array([0.02 * t, -0.01 * t, 0.005 * t], dtype=np.float32)
    body_frames_nedo = bl_to_nedo(body_frames_bl)

    # Cloth grid in Blender Z-up with 1 duplicate vertex + 1 degenerate triangle to exercise sim_to_orig!
    xs = np.linspace(-0.12, 0.12, 4, dtype=np.float32)
    zs = np.linspace(0.80, 1.20, 4, dtype=np.float32)
    gx, gz = np.meshgrid(xs, zs, indexing="ij")
    cloth_bl_clean = np.stack((gx, np.full_like(gx, 0.14), gz), axis=-1).reshape(-1, 3)
    # Append a duplicate of vertex 0 to test welding + restoration back to N_orig!
    cloth_bl_0 = np.vstack((cloth_bl_clean, cloth_bl_clean[0:1]))
    cloth_faces = []
    for i in range(3):
        for j in range(3):
            a = i * 4 + j
            b = a + 1
            c = (i + 1) * 4 + j
            d = c + 1
            cloth_faces.append([a, c, d])
            cloth_faces.append([a, d, b])
    cloth_faces.append([0, 0, 1])  # degenerate triangle dropped by sanitizer
    cloth_faces_arr = np.array(cloth_faces, dtype=np.int32)

    cloth_pin_mask = np.zeros(len(cloth_bl_0), dtype=bool)
    cloth_pin_mask[cloth_bl_0[:, 2] >= 1.19] = True

    # Non-trivial object world transform (translation + Z rotation) per frame.
    cloth_world_mats = np.empty((num_frames, 4, 4), dtype=np.float32)
    cloth_inv_mats = np.empty((num_frames, 4, 4), dtype=np.float32)
    cloth_frames_bl = np.empty((num_frames, len(cloth_bl_0), 3), dtype=np.float32)
    for t in range(num_frames):
        ang = 0.05 * t
        c_a, s_a = math.cos(ang), math.sin(ang)
        mat = np.array(
            [
                [c_a, -s_a, 0.0, 0.02 * t],
                [s_a, c_a, 0.0, -0.01 * t],
                [0.0, 0.0, 1.0, 0.005 * t],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        cloth_world_mats[t] = mat.astype(np.float32)
        cloth_inv_mats[t] = np.linalg.inv(mat).astype(np.float32)
        cloth_frames_bl[t] = (cloth_bl_0.astype(np.float64) @ mat[:3, :3].T + mat[:3, 3]).astype(np.float32)
    cloth_frames_nedo = bl_to_nedo(cloth_frames_bl)

    # Soft cage in front of body (-Y side in Blender Z-up), enclosing soft target vertices.
    cage_bl_0, cage_faces = _make_closed_box((-0.09, -0.18, 0.95), (0.09, -0.105, 1.25))
    cage_pin_mask = cage_bl_0[:, 1] >= -0.11

    # Target body vertices: 4 inside soft cage (weight=1.0), 4 outside soft cage (weight=0.0).
    tgt_bl_0 = np.array(
        [
            [-0.04, -0.14, 1.05],
            [0.04, -0.14, 1.05],
            [-0.04, -0.14, 1.15],
            [0.04, -0.14, 1.15],
            [-0.14, 0.05, 0.20],
            [0.14, 0.05, 0.20],
            [-0.14, 0.05, 1.50],
            [0.14, 0.05, 1.50],
        ],
        dtype=np.float32,
    )
    tgt_weights = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    tgt_frames_bl = np.empty((num_frames, len(tgt_bl_0), 3), dtype=np.float32)
    tgt_inv_mats = cloth_inv_mats.copy()
    for t in range(num_frames):
        mat = cloth_world_mats[t].astype(np.float64)
        tgt_frames_bl[t] = (tgt_bl_0.astype(np.float64) @ mat[:3, :3].T + mat[:3, 3]).astype(np.float32)
    tgt_frames_nedo = bl_to_nedo(tgt_frames_bl)

    arrays = {
        "body_frames": body_frames_nedo,
        "body_faces": body_faces.astype(np.int32),
        "cloth_0_rest": cloth_frames_nedo[0].copy(),
        "cloth_0_frames": cloth_frames_nedo,
        "cloth_0_faces": cloth_faces_arr,
        "cloth_0_pin_mask": cloth_pin_mask,
        "cloth_0_inv_world": cloth_inv_mats,
        "soft_0_cage_rest": bl_to_nedo(cage_bl_0),
        "soft_0_cage_faces": cage_faces.astype(np.int32),
        "soft_0_pin_mask": cage_pin_mask,
        "soft_0_target_frames": tgt_frames_nedo,
        "soft_0_target_weights": tgt_weights,
        "soft_0_target_inv_world": tgt_inv_mats,
    }
    config = {
        "schema_version": 1,
        "job_id": job_id,
        "fps": 30.0,
        "frame_start": 1,
        "frame_end": num_frames,
        "num_frames": num_frames,
        "solver": {
            "substeps": 5,
            "pre_roll_seconds": 0.6,
            "iterations": 30,
            "normalization_mode": "dual_domain",
            "global_friction": 0.6,
            "global_poisson": 0.42,
            "body_contact_radius": 0.002,
            "cloth_contact_radius": 0.0015,
        },
        "body": {
            "object_name": "Proxy_Body",
            "source_body_name": "Body",
            "num_vertices": int(len(body_bl_0)),
            "num_faces": int(len(body_faces)),
        },
        "cloths": [
            {
                "index": 0,
                "name": "Cape",
                "output_pc2": "cloth_0.pc2",
                "preset": "SPANDEX",
                "density": 0.2,
                "stretch_scale": 1.2,
                "bending_ke": 1e-3,
                "pin_vgroup": "Pin_Cape",
                "num_vertices": int(len(cloth_bl_0)),
                "num_faces": int(len(cloth_faces_arr)),
            }
        ],
        "softs": [
            {
                "index": 0,
                "cage_name": "Soft_Cage",
                "target_body_name": "Body",
                "target_vgroup": "Soft_Chest",
                "pin_vgroup": "Pin_Cage",
                "output_pc2": "soft_0_body.pc2",
                "preset": "SOFT_4KPA",
                "young_modulus": 6000.0,
                "density": 950.0,
                "min_normal_offset": 0.0035,
                "num_cage_vertices": int(len(cage_bl_0)),
                "num_cage_faces": int(len(cage_faces)),
                "num_target_vertices": int(len(tgt_bl_0)),
            }
        ],
    }

    save_job_npz(inbox_dir / "job.npz", arrays, config)
    write_manifest(inbox_dir, ["job.npz"], job_id=job_id, version=1)
    (inbox_dir / "ready.flag").write_text(f"{job_id}\n", encoding="utf-8")
    return {
        "cloth_world_mats": cloth_world_mats,
        "cloth_frames_bl": cloth_frames_bl,
        "cloth_pin_mask": cloth_pin_mask,
        "tgt_frames_bl": tgt_frames_bl,
        "tgt_weights": tgt_weights,
    }


def test_runner_mock_solve_cli_end_to_end(tmp_path: Path):
    job_id = "mock_cli_job_01"
    inbox_dir = tmp_path / "inbox" / job_id
    outbox_dir = tmp_path / "outbox" / job_id
    ref = _build_synthetic_inbox_job(inbox_dir, job_id=job_id, num_frames=5)

    repo_root = Path(__file__).resolve().parent.parent
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "nedo_hybrid.runner",
            "--inbox-dir",
            str(inbox_dir),
            "--outbox-dir",
            str(outbox_dir),
            "--mock-solve",
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"runner CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    assert (outbox_dir / "done.flag").is_file()
    assert (outbox_dir / "manifest.json").is_file()
    assert (outbox_dir / "status.json").is_file()
    assert (outbox_dir / "metrics.json").is_file()

    manifest = verify_manifest(outbox_dir)
    assert manifest["job_id"] == job_id
    names = {e["name"] for e in manifest["files"]}
    assert {"cloth_0.pc2", "soft_0_body.pc2", "metrics.json"}.issubset(names)

    status = json.loads((outbox_dir / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "done"
    assert status["progress"] == 1.0

    metrics = json.loads((outbox_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["mode"] == "mock_solve"
    assert metrics["torch_verified"] is True
    assert metrics["cloth_sanitizer"][0]["duplicate_verts_welded"] == 1
    assert metrics["cloth_sanitizer"][0]["dropped_degenerate_faces"] == 1

    # Verify cloth PC2 restores full N_orig (17 verts) and pinned verts track exact Blender world trajectory!
    c_hdr, c_local = read_pc2(outbox_dir / "cloth_0.pc2")
    assert c_hdr["num_points"] == ref["cloth_frames_bl"].shape[1]
    assert c_hdr["num_samples"] == 5
    assert c_hdr["start_frame"] == 0.0
    assert c_hdr["sample_rate"] == 1.0
    c_world_bl = local_to_world_frames(c_local, ref["cloth_world_mats"])
    pin_err = float(np.max(np.abs(c_world_bl[:, ref["cloth_pin_mask"]] - ref["cloth_frames_bl"][:, ref["cloth_pin_mask"]])))
    assert pin_err < 1e-4, f"Pinned cloth vertices drifted: {pin_err:.3e}"
    # Free cloth vertices actually moved smoothly relative to kinematic base.
    free_diff = float(np.max(np.abs(c_world_bl[:, ~ref["cloth_pin_mask"]] - ref["cloth_frames_bl"][:, ~ref["cloth_pin_mask"]])))
    assert free_diff > 1e-4

    # Verify soft body PC2: outside target_vgroup (weight == 0) has ZERO drift (< 1e-5)!
    s_hdr, s_local = read_pc2(outbox_dir / "soft_0_body.pc2")
    assert s_hdr["num_points"] == ref["tgt_frames_bl"].shape[1]
    assert s_hdr["num_samples"] == 5
    s_world_bl = local_to_world_frames(s_local, ref["cloth_world_mats"])
    outside = ref["tgt_weights"] == 0.0
    outside_drift = float(np.max(np.abs(s_world_bl[:, outside] - ref["tgt_frames_bl"][:, outside])))
    assert outside_drift < 1e-5, f"Outside soft vgroup vertices drifted: {outside_drift:.3e}"


def test_runner_cancel_flag_and_tamper_rejection(tmp_path: Path):
    job_id = "cancel_job_01"
    inbox_dir = tmp_path / "inbox" / job_id
    outbox_dir = tmp_path / "outbox" / job_id
    _build_synthetic_inbox_job(inbox_dir, job_id=job_id, num_frames=3)
    (inbox_dir / "cancel.flag").write_text("cancel\n", encoding="utf-8")

    res = run_job_dir(inbox_dir, outbox_dir, mock_solve=True)
    assert res["state"] == "cancelled"
    assert not (outbox_dir / "done.flag").exists()

    # Tampered job.npz must be rejected before running.
    tamper_in = tmp_path / "inbox" / "tamper_job_01"
    tamper_out = tmp_path / "outbox" / "tamper_job_01"
    _build_synthetic_inbox_job(tamper_in, job_id="tamper_job_01", num_frames=2)
    raw = bytearray((tamper_in / "job.npz").read_bytes())
    raw[-1] ^= 0xFF
    (tamper_in / "job.npz").write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="SHA-256|mismatch"):
        run_job_dir(tamper_in, tamper_out, mock_solve=True)
    assert not (tamper_out / "done.flag").exists()


def test_hybrid_solver_lifecycle_with_mocked_upstream_nedo(monkeypatch, tmp_path: Path):
    """Exercise HybridSolver MRO, DualDomain default, has_cloth_elasticity, StitchEnergy, pre_roll, and diagnostics."""
    import types
    import nedo_hybrid.hybrid_solver as hs

    class _FakeBaseEnergy:
        def __init__(self, model, config):
            self.model = model
            self.has_cloth_elasticity = model.tets is None

    class _FakeTetEnergy:
        def __init__(self, base):
            self.base = base
            self.model = base.model

    class _FakeStitchEnergy:
        def __init__(self, base, indices, ratios, stiffness, attachment_ids, attachment_stiffness):
            self.base = base
            self.indices = indices
            self.ratios = ratios
            self.stiffness = stiffness
            self.attachment_ids = attachment_ids
            self.attachment_stiffness = attachment_stiffness
            self.targets = None

    class _FakeControl:
        def __init__(self, body_current, body_next, pin_targets=None, attachment_targets=None):
            self.body_current = body_current
            self.body_next = body_next
            self.pin_targets = pin_targets
            self.attachment_targets = attachment_targets

    class _FakeDAT:
        def __init__(self, n):
            self._fractions = torch.ones(n, dtype=torch.float32)
            self._fractions[0] = 0.4

    class _FakeUpstreamSolver:
        def __init__(self, model, network, body_faces, *, config=None, prescribe_pins=False):
            self.model = model
            self.network = network
            self.body_faces = body_faces
            self.config = config
            self.prescribe_pins = prescribe_pins
            self.pin_indices = model.pinned.nonzero().flatten()
            self.has_pins = self.pin_indices.numel() > 0
            self._fused_cache = None
            self.iteration_graph = None
            base_energy = _FakeBaseEnergy(model, config)
            self.energy = _FakeTetEnergy(base_energy) if model.tets is not None else base_energy
            self.body_query = None
            self.detector = None
            self.dat = _FakeDAT(len(model.rest))
            self.steps_called = 0
            self.inference_network()

        def inference_network(self):
            return self.network

        def prepare(self, state, control):
            if state.history is None:
                state.history = _CpuHistory(
                    torch.zeros_like(state.positions[None]),
                    torch.zeros_like(state.positions[None]),
                    torch.full((1, 1, 3), math.log(self.network.initial_scale)),
                )

        def step_many(self, state, controls, *, compute_last_energy=False):
            for ctrl in controls:
                self.prepare(state, ctrl)
                grad = torch.randn(1, len(state.positions), 3) * 0.01
                upd, hist = self.inference_network()(
                    gradient=grad, history=state.history, pinned=self.model.pinned, graph=None
                )
                state.positions = state.positions + upd[0]
                state.history = hist
                state.frame += 1
                self.steps_called += 1
            return {"inertia": 0.01} if compute_last_energy else {}

    # Register minimal fake upstream nedo modules in sys.modules cleanly via monkeypatch.
    mod_nedo = types.ModuleType("nedo")
    mod_solver_pkg = types.ModuleType("nedo.solver")
    mod_solver = types.ModuleType("nedo.solver.solver")
    mod_solver.Solver = _FakeUpstreamSolver
    mod_energy = types.ModuleType("nedo.energy")
    mod_energy.StitchEnergy = _FakeStitchEnergy
    mod_state = types.ModuleType("nedo.state")
    mod_state.Control = _FakeControl
    mod_state.State = _CpuState
    mod_state.History = _CpuHistory

    monkeypatch.setitem(sys.modules, "nedo", mod_nedo)
    monkeypatch.setitem(sys.modules, "nedo.solver", mod_solver_pkg)
    monkeypatch.setitem(sys.modules, "nedo.solver.solver", mod_solver)
    monkeypatch.setitem(sys.modules, "nedo.energy", mod_energy)
    monkeypatch.setitem(sys.modules, "nedo.state", mod_state)
    monkeypatch.setattr(hs, "_BOUND_SOLVER_CACHE", {})

    cloth_rest, cloth_faces = _make_grid_cloth(nx=3, ny=3, side=0.2, y_height=0.25)
    tet_rest, tets = _make_cuboid_tets(nx=1, ny=1, nz=1, cell=0.05, offset=(-0.025, 0.0, -0.025))
    bundle = HybridModelBundle(cloth_rest=cloth_rest, cloth_faces=cloth_faces, tet_rest=tet_rest, tets=tets)
    model, info = HybridModelBuilder(bundle).build_with_info(config=PhysicsConfig(dt=0.01))
    net = _PureTorchLearnedOptimizer(width=32, initial_scale=1e-4).eval()
    body_faces = torch.empty((0, 3), dtype=torch.long)

    solver = hs.HybridSolver(model, net, body_faces, normalization_mode="dual_domain", domain_info=info)
    assert isinstance(solver, hs.HybridSolver)
    assert isinstance(solver, _FakeUpstreamSolver)
    assert solver.is_dual_domain is True
    assert isinstance(solver.inference_network(), DualDomainOptimizer)
    # P0-5: has_cloth_elasticity enabled on base physical Energy!
    assert solver.energy.base.has_cloth_elasticity is True

    # P0-5: StitchEnergy wraps strictly OUTERMOST while preserving base has_cloth_elasticity=True!
    solver.attach_stitch_energy(
        torch.empty((0, 3), dtype=torch.long),
        torch.empty(0),
        0.0,
        torch.tensor([0, 1], dtype=torch.long),
        500.0,
    )
    assert isinstance(solver.energy, _FakeStitchEnergy)
    assert solver._base_physical_energy().has_cloth_elasticity is True

    # Initial state has (1, 2, 3) log_scale and Pre-Roll runs expected steps then resets frame=0!
    state = solver.make_initial_state()
    assert state.history.log_scale.shape == (1, 2, 3)
    pr = solver.pre_roll(state, torch.empty((0, 3)), pre_roll_seconds=0.05, chunk_steps=2)
    assert pr["pre_roll_steps"] == 5
    assert solver.steps_called == 5
    assert state.frame == 0

    # Diagnostics include all required keys!
    diag = solver.diagnostics(state, check_intersections=True, terms={"inertia": 0.01})
    for key in (
        "cloth_grad_rms",
        "tet_grad_rms",
        "grad_ratio",
        "cloth_update_p99",
        "tet_update_p99",
        "dat_truncation_ratio",
        "body_max_depth_mm",
        "edge_max",
        "cloth_tet_intersections",
        "cloth_cloth_intersections",
    ):
        assert key in diag, f"Missing diagnostic key {key!r}"
    assert diag["cloth_tet_intersections"] == 0
    assert diag["cloth_cloth_intersections"] == 0

    # Unified mode A/B toggle works cleanly with (1, 1, 3) log_scale.
    solver_u = hs.HybridSolver(model, net, body_faces, normalization_mode="unified", domain_info=info)
    assert solver_u.is_dual_domain is False
    assert isinstance(solver_u.inference_network(), hs._SafeScaleOptimizer)
    assert solver_u.inference_network().inner is net
    assert solver_u.make_initial_state().history.log_scale.shape == (1, 1, 3)

    # Save & load checkpoint through HybridSolver preserves (1, 2, 3) log_scale and validates metadata.
    ckpt_p = tmp_path / "solver_ckpt.pt"
    solver.save_checkpoint(
        ckpt_p,
        state,
        frame_index=12,
        metadata={"perm_sha256": "abc123", "tets_sha256": "def456"},
    )
    resumed = solver.load_checkpoint(
        ckpt_p,
        expected_metadata={"perm_sha256": "abc123", "tets_sha256": "def456"},
    )
    assert resumed["frame_index"] == 12
    assert resumed["state"].history.log_scale.shape == (1, 2, 3)

    # Mismatched perm_sha256 / tets_sha256 / normalization_mode must fail validation cleanly.
    with pytest.raises(ValueError, match="perm_sha256"):
        solver.load_checkpoint(ckpt_p, expected_metadata={"perm_sha256": "WRONG", "tets_sha256": "def456"})
    with pytest.raises(ValueError, match="tets_sha256"):
        solver.load_checkpoint(ckpt_p, expected_metadata={"perm_sha256": "abc123", "tets_sha256": "WRONG"})
    with pytest.raises(ValueError, match="normalization_mode"):
        solver_u.load_checkpoint(ckpt_p)

    # Pre-roll progress_cb cancellation stops early cleanly.
    calls: list[tuple[int, int]] = []

    def _cancel_mid_preroll(done: int, total: int):
        calls.append((done, total))
        raise RuntimeError("cancelled-in-preroll")

    with pytest.raises(RuntimeError, match="cancelled-in-preroll"):
        solver.pre_roll(state, torch.empty((0, 3)), pre_roll_seconds=0.10, chunk_steps=2, progress_cb=_cancel_mid_preroll)
    assert calls == [(2, 10)]


@pytest.mark.parametrize(
    "bad_pc2",
    [
        "../escape.pc2",
        "../../outside.pc2",
        "/abs/path.pc2",
        "sub/nested.pc2",
        "sub\\win.pc2",
        "C:/evil.pc2",
        ".hidden.pc2",
        "not_pc2.txt",
        "",
    ],
)
def test_runner_rejects_output_pc2_path_traversal(tmp_path: Path, bad_pc2: str):
    job_id = "sec_pc2_job"
    inbox_dir = tmp_path / "inbox" / job_id
    outbox_dir = tmp_path / "outbox" / job_id
    _build_synthetic_inbox_job(inbox_dir, job_id=job_id, num_frames=2)

    cfg, arrs = load_job_npz(inbox_dir / "job.npz")
    cfg["cloths"][0]["output_pc2"] = bad_pc2
    save_job_npz(inbox_dir / "job.npz", arrs, cfg)
    write_manifest(inbox_dir, ["job.npz"], job_id=job_id, version=1)

    with pytest.raises(ValueError, match="output_pc2"):
        run_job_dir(inbox_dir, outbox_dir, mock_solve=True)
    assert not (tmp_path / "outbox" / "escape.pc2").exists()
    assert not (outbox_dir / "done.flag").exists()


def test_runner_rejects_duplicate_output_pc2_and_cleans_checkpoints(tmp_path: Path):
    # Duplicate output_pc2 between cloth and soft must fail before solving.
    dup_in = tmp_path / "inbox" / "dup_pc2_job"
    dup_out = tmp_path / "outbox" / "dup_pc2_job"
    _build_synthetic_inbox_job(dup_in, job_id="dup_pc2_job", num_frames=2)
    cfg, arrs = load_job_npz(dup_in / "job.npz")
    cfg["softs"][0]["output_pc2"] = cfg["cloths"][0]["output_pc2"]
    save_job_npz(dup_in / "job.npz", arrs, cfg)
    write_manifest(dup_in, ["job.npz"], job_id="dup_pc2_job", version=1)
    with pytest.raises(ValueError, match="Duplicate output_pc2"):
        run_job_dir(dup_in, dup_out, mock_solve=True)

    # Checkpoint files are cleaned up ONLY after done.flag is written.
    ok_in = tmp_path / "inbox" / "ckpt_clean_job"
    ok_out = tmp_path / "outbox" / "ckpt_clean_job"
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    _build_synthetic_inbox_job(ok_in, job_id="ckpt_clean_job", num_frames=2)
    stale_state = ckpt_dir / "ckpt_clean_job_state.pt"
    stale_frames = ckpt_dir / "ckpt_clean_job_frames.npy"
    stale_state.write_bytes(b"placeholder")
    stale_frames.write_bytes(b"placeholder")

    res = run_job_dir(ok_in, ok_out, mock_solve=True, checkpoint_dir=ckpt_dir)
    assert res["state"] == "done"
    assert (ok_out / "done.flag").is_file()
    assert not stale_state.exists()
    assert not stale_frames.exists()
    assert not (ckpt_dir / "ckpt_clean_job_mesh_cache.npz").exists()


def test_checkpoint_fuse_fallback_and_metadata_validation(monkeypatch, tmp_path: Path):
    import os as _os

    state = _CpuState(
        positions=torch.randn(10, 3),
        velocity=torch.zeros(10, 3),
        history=_CpuHistory(torch.zeros(1, 10, 3), torch.zeros(1, 10, 3), torch.zeros(1, 2, 3)),
        frame=5,
    )
    ckpt_path = tmp_path / "fuse_ckpt.pt"

    def _fail_replace(_src, _dst):
        raise OSError("Simulated FUSE EXDEV/EPERM rename error")

    monkeypatch.setattr(_os, "replace", _fail_replace)
    save_checkpoint(
        ckpt_path,
        state,
        frame_index=3,
        metadata={"normalization_mode": "dual_domain", "perm_sha256": "h1", "tets_sha256": "h2"},
    )
    loaded = load_checkpoint(
        ckpt_path,
        device="cpu",
        expected_metadata={"normalization_mode": "dual_domain", "perm_sha256": "h1", "tets_sha256": "h2"},
        expected_num_verts=10,
        expected_log_scale_domains=2,
    )
    assert loaded["frame_index"] == 3
    assert torch.allclose(loaded["state"].positions, state.positions)

    with pytest.raises(ValueError, match="expected domains=1"):
        load_checkpoint(ckpt_path, expected_log_scale_domains=1)
    with pytest.raises(ValueError, match="positions shape"):
        load_checkpoint(ckpt_path, expected_num_verts=12)


def test_validate_initial_gpu_geometry_fail_fast_intersections_and_body_penetration():
    body_verts, body_faces = _make_closed_box((-0.1, -0.1, -0.1), (0.1, 0.1, 0.1))
    cloth_rest, cloth_faces = _make_grid_cloth(nx=3, ny=3, side=0.1, y_height=0.25)
    tet_rest, tets = _make_cuboid_tets(nx=1, ny=1, nz=1, cell=0.05, offset=(-0.025, 0.12, -0.025))
    bundle = HybridModelBundle(cloth_rest=cloth_rest, cloth_faces=cloth_faces, tet_rest=tet_rest, tets=tets)
    model, info = HybridModelBuilder(bundle).build_with_info()
    ncf = info.num_cloth_faces

    # 1. Clean separated geometry passes.
    rep = validate_initial_gpu_geometry(
        bundle.initial_positions,
        model.faces[:ncf],
        model.faces[ncf:],
        info.num_cloth_verts,
        body_verts,
        body_faces,
    )
    assert rep["initial_intersections"]["cloth_tet_intersections"] == 0
    assert rep["initial_intersections"]["cloth_cloth_intersections"] == 0
    assert rep["cloth_body"]["penetrating_count"] == 0
    assert rep["tet_boundary_body"]["penetrating_count"] == 0

    # 2. Cloth piercing tet fails fast before DAT.
    piercing_pos = bundle.initial_positions.clone()
    piercing_pos[: info.num_cloth_verts, 1] = 0.145  # right through tet cuboid y in [0.12, 0.17]
    with pytest.raises(ValueError, match="interpenetrations"):
        validate_initial_gpu_geometry(
            piercing_pos,
            model.faces[:ncf],
            model.faces[ncf:],
            info.num_cloth_verts,
            body_verts,
            body_faces,
        )

    # 3. Cloth penetrating body fails fast before DAT.
    cloth_in_body = bundle.initial_positions.clone()
    cloth_in_body[: info.num_cloth_verts, 1] = 0.0  # inside body [-0.1, 0.1]^3
    with pytest.raises(ValueError, match="rest cloth penetrates body"):
        validate_initial_gpu_geometry(
            cloth_in_body,
            model.faces[:ncf],
            model.faces[ncf:],
            info.num_cloth_verts,
            body_verts,
            body_faces,
        )

    # 4. Tet boundary penetrating body fails fast before DAT.
    tet_in_body = bundle.initial_positions.clone()
    tet_in_body[info.num_cloth_verts :, 1] -= 0.10  # shifts tet into body y in [0.02, 0.07]
    with pytest.raises(ValueError, match="soft-body boundary penetrates body"):
        validate_initial_gpu_geometry(
            tet_in_body,
            model.faces[:ncf],
            model.faces[ncf:],
            info.num_cloth_verts,
            body_verts,
            body_faces,
        )


# ---------------------------------------------------------------------------
# 6. Optional soft_external_accel & 0-pin free cloth + pre_roll_seconds=0.0
# ---------------------------------------------------------------------------


def _build_two_soft_inbox_job(
    inbox_dir: Path,
    *,
    job_id: str = "two_soft_job",
    num_frames: int = 8,
    pre_roll_seconds: float = 0.25,
    substeps: int = 5,
    cloth_pin_all_false: bool = False,
    flat_cloth: bool = False,
    include_cloth: bool = True,
    include_softs: bool = True,
    soft_external_accel: np.ndarray | None = None,
):
    """Build a static-body inbox job with optional cloth + optional 2 soft cages (left -X, right +X)."""
    inbox_dir.mkdir(parents=True, exist_ok=True)

    # Static body box in Blender Z-up: X in [-0.20, 0.20], Y in [-0.10, 0.10], Z in [0.0, 1.50].
    body_bl_0, body_faces = _make_closed_box((-0.20, -0.10, 0.0), (0.20, 0.10, 1.50))
    body_frames_bl = np.repeat(body_bl_0[None, :, :], num_frames, axis=0)
    body_frames_nedo = bl_to_nedo(body_frames_bl)
    eye4 = np.repeat(np.eye(4, dtype=np.float32)[None, :, :], num_frames, axis=0)

    arrays: dict[str, np.ndarray] = {
        "body_frames": body_frames_nedo,
        "body_faces": body_faces.astype(np.int32),
    }

    cloths_cfg: list[dict] = []
    cloth_frames_bl = np.empty((num_frames, 0, 3), dtype=np.float32)
    cloth_pin_mask = np.empty(0, dtype=bool)
    if include_cloth:
        if flat_cloth:
            # Horizontal flat sheet above the body (Z = 1.62 in Blender -> constant Y in NeDO).
            xs = np.linspace(-0.15, 0.15, 4, dtype=np.float32)
            ys = np.linspace(-0.15, 0.15, 4, dtype=np.float32)
            gx, gy = np.meshgrid(xs, ys, indexing="ij")
            cloth_bl_0 = np.stack((gx, gy, np.full_like(gx, 1.62)), axis=-1).reshape(-1, 3)
        else:
            # Vertical cloth curtain on +Y side (well clear of body and soft cages on -Y side).
            xs = np.linspace(-0.14, 0.14, 4, dtype=np.float32)
            zs = np.linspace(0.95, 1.30, 4, dtype=np.float32)
            gx, gz = np.meshgrid(xs, zs, indexing="ij")
            cloth_bl_0 = np.stack((gx, np.full_like(gx, 0.16), gz), axis=-1).reshape(-1, 3)

        cloth_faces = []
        for i in range(3):
            for j in range(3):
                a = i * 4 + j
                b = a + 1
                c = (i + 1) * 4 + j
                d = c + 1
                cloth_faces.append([a, c, d])
                cloth_faces.append([a, d, b])
        cloth_faces_arr = np.array(cloth_faces, dtype=np.int32)

        if cloth_pin_all_false:
            cloth_pin_mask = np.zeros(len(cloth_bl_0), dtype=bool)
        else:
            cloth_pin_mask = np.zeros(len(cloth_bl_0), dtype=bool)
            cloth_pin_mask[cloth_bl_0[:, 2] >= 1.29] = True

        cloth_frames_bl = np.repeat(cloth_bl_0[None, :, :], num_frames, axis=0)
        cloth_frames_nedo = bl_to_nedo(cloth_frames_bl)
        arrays["cloth_0_rest"] = cloth_frames_nedo[0].copy()
        arrays["cloth_0_frames"] = cloth_frames_nedo
        arrays["cloth_0_faces"] = cloth_faces_arr
        arrays["cloth_0_pin_mask"] = cloth_pin_mask
        arrays["cloth_0_inv_world"] = eye4
        cloths_cfg.append(
            {
                "index": 0,
                "name": "ClothSheet",
                "output_pc2": "cloth_0.pc2",
                "density": 0.16,
                "stretch_scale": 0.9,
                "bending_ke": 1e-4,
                "num_vertices": int(len(cloth_bl_0)),
                "num_faces": int(len(cloth_faces_arr)),
            }
        )

    softs_cfg: list[dict] = []
    soft_refs: list[dict] = []
    if include_softs:
        # Two soft cages on -Y side of body: soft_0 on left (-X), soft_1 on right (+X).
        cage_specs = [
            (0, "Soft_L", (-0.16, -0.19, 1.00), (-0.02, -0.106, 1.22)),
            (1, "Soft_R", (0.02, -0.19, 1.00), (0.16, -0.106, 1.22)),
        ]
        for idx, cname, lo, hi in cage_specs:
            cage_bl_0, cage_faces = _make_closed_box(lo, hi)
            cage_pin_mask = cage_bl_0[:, 1] >= -0.112
            cx = 0.5 * (lo[0] + hi[0])
            tgt_bl_0 = np.array(
                [
                    [cx - 0.03, -0.16, 1.06],
                    [cx + 0.03, -0.16, 1.06],
                    [cx - 0.03, -0.16, 1.16],
                    [cx + 0.03, -0.16, 1.16],
                    [cx - 0.03, 0.05, 0.25],
                    [cx + 0.03, 0.05, 0.25],
                ],
                dtype=np.float32,
            )
            tgt_weights = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0], dtype=np.float32)
            tgt_frames_bl = np.repeat(tgt_bl_0[None, :, :], num_frames, axis=0)
            tgt_frames_nedo = bl_to_nedo(tgt_frames_bl)
            arrays[f"soft_{idx}_cage_rest"] = bl_to_nedo(cage_bl_0)
            arrays[f"soft_{idx}_cage_faces"] = cage_faces.astype(np.int32)
            arrays[f"soft_{idx}_pin_mask"] = cage_pin_mask
            arrays[f"soft_{idx}_target_frames"] = tgt_frames_nedo
            arrays[f"soft_{idx}_target_weights"] = tgt_weights
            arrays[f"soft_{idx}_target_inv_world"] = eye4.copy()
            softs_cfg.append(
                {
                    "index": idx,
                    "cage_name": cname,
                    "target_body_name": "Body",
                    "target_vgroup": f"vg_{cname}",
                    "pin_vgroup": f"pin_{cname}",
                    "output_pc2": f"soft_{idx}_body.pc2",
                    "young_modulus": 6000.0,
                    "density": 950.0,
                    "min_normal_offset": 0.0035,
                    "num_cage_vertices": int(len(cage_bl_0)),
                    "num_cage_faces": int(len(cage_faces)),
                    "num_target_vertices": int(len(tgt_bl_0)),
                }
            )
            soft_refs.append({"tgt_frames_bl": tgt_frames_bl, "tgt_weights": tgt_weights})

    if soft_external_accel is not None:
        arrays["soft_external_accel"] = np.asarray(soft_external_accel, dtype=np.float32)

    config = {
        "schema_version": 1,
        "job_id": job_id,
        "fps": 30.0,
        "frame_start": 1,
        "frame_end": num_frames,
        "num_frames": num_frames,
        "solver": {
            "substeps": substeps,
            "pre_roll_seconds": pre_roll_seconds,
            "iterations": 30,
            "normalization_mode": "dual_domain",
            "global_friction": 0.6,
            "global_poisson": 0.42,
            "body_contact_radius": 0.002,
            "cloth_contact_radius": 0.0015,
        },
        "body": {
            "object_name": "Proxy_Body",
            "source_body_name": "Body",
            "num_vertices": int(len(body_bl_0)),
            "num_faces": int(len(body_faces)),
        },
        "cloths": cloths_cfg,
        "softs": softs_cfg,
    }

    save_job_npz(inbox_dir / "job.npz", arrays, config)
    write_manifest(inbox_dir, ["job.npz"], job_id=job_id, version=1)
    (inbox_dir / "ready.flag").write_text(f"{job_id}\n", encoding="utf-8")
    return {
        "cloth_frames_bl": cloth_frames_bl,
        "cloth_pin_mask": cloth_pin_mask,
        "softs": soft_refs,
    }


def test_normalize_soft_external_accel_validation():
    assert _normalize_soft_external_accel({}, num_frames=5, num_softs=2) is None

    # (T, 3) broadcasts cleanly to (T, S, 3).
    a2 = np.arange(15, dtype=np.float64).reshape(5, 3)
    out2 = _normalize_soft_external_accel({"soft_external_accel": a2}, num_frames=5, num_softs=2)
    assert out2 is not None
    assert out2.dtype == np.float32
    assert out2.shape == (5, 2, 3)
    assert np.allclose(out2[:, 0, :], a2.astype(np.float32))
    assert np.allclose(out2[:, 1, :], a2.astype(np.float32))

    # (T, 3) with 0 softs produces valid empty (T, 0, 3).
    out0 = _normalize_soft_external_accel({"soft_external_accel": a2}, num_frames=5, num_softs=0)
    assert out0 is not None and out0.shape == (5, 0, 3)

    # (T, S, 3) passes through cleanly.
    a3 = np.arange(30, dtype=np.float32).reshape(5, 2, 3)
    out3 = _normalize_soft_external_accel({"soft_external_accel": a3}, num_frames=5, num_softs=2)
    assert out3 is not None and out3.shape == (5, 2, 3)
    assert np.array_equal(out3, a3)

    # Invalid shapes & non-finite values rejected.
    with pytest.raises(ValueError, match="2-D shape"):
        _normalize_soft_external_accel({"soft_external_accel": np.zeros((4, 3), dtype=np.float32)}, 5, 2)
    with pytest.raises(ValueError, match="3-D shape"):
        _normalize_soft_external_accel({"soft_external_accel": np.zeros((5, 1, 3), dtype=np.float32)}, 5, 2)
    with pytest.raises(ValueError, match="3-D shape"):
        _normalize_soft_external_accel({"soft_external_accel": np.zeros((5, 2, 3), dtype=np.float32)}, 5, 0)
    with pytest.raises(ValueError, match="shape"):
        _normalize_soft_external_accel({"soft_external_accel": np.zeros((5,), dtype=np.float32)}, 5, 2)
    bad_nan = np.zeros((5, 3), dtype=np.float32)
    bad_nan[2, 1] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        _normalize_soft_external_accel({"soft_external_accel": bad_nan}, 5, 2)


def test_build_soft_free_masks_exact_morton_mapping_two_softs_and_cloth():
    from types import SimpleNamespace

    cloth_rest, cloth_faces = _make_grid_cloth(nx=4, ny=4, side=0.25, y_height=0.35)
    tet0_rest, tets0 = _make_cuboid_tets(nx=1, ny=1, nz=1, cell=0.05, offset=(-0.08, 0.0, 0.0))
    tet1_rest, tets1 = _make_cuboid_tets(nx=1, ny=1, nz=1, cell=0.05, offset=(0.03, 0.02, -0.02))
    nc, n0, n1 = len(cloth_rest), len(tet0_rest), len(tet1_rest)
    nt = n0 + n1

    tet_rest = torch.cat((tet0_rest, tet1_rest), dim=0)
    tets = torch.cat((tets0, tets1 + n0), dim=0)

    pin_mask = torch.zeros(nc + nt, dtype=torch.bool)
    pin_mask[0] = True
    pin_mask[nc + 0] = True
    pin_mask[nc + 1] = True
    pin_mask[nc + n0 + 0] = True

    bundle = HybridModelBundle(
        cloth_rest=cloth_rest,
        cloth_faces=cloth_faces,
        tet_rest=tet_rest,
        tets=tets,
        pin_mask=pin_mask,
    )
    orig_free_0 = tet0_rest[~pin_mask[nc : nc + n0]].clone()
    orig_free_1 = tet1_rest[~pin_mask[nc + n0 :]].clone()

    perm, _inv_perm = reorder_hybrid(bundle)
    model, _info = HybridModelBuilder(bundle).build_with_info()

    fake_softs = [
        SimpleNamespace(vert_slice=slice(0, n0)),
        SimpleNamespace(vert_slice=slice(n0, n0 + n1)),
    ]
    masks = dict(_build_soft_free_masks(fake_softs, nc, nc + nt, perm, model.pinned))
    assert set(masks.keys()) == {0, 1}
    m0, m1 = masks[0], masks[1]

    # Strict exclusions: NEVER cloth (< nc), NEVER pinned, strictly disjoint.
    assert not bool(m0[:nc].any())
    assert not bool(m1[:nc].any())
    assert not bool((m0 & model.pinned).any())
    assert not bool((m1 & model.pinned).any())
    assert not bool((m0 & m1).any())

    # Union covers all free tet vertices exactly.
    expected_all_free_tet = torch.zeros(nc + nt, dtype=torch.bool)
    expected_all_free_tet[nc:] = ~model.pinned[nc:]
    assert torch.equal(m0 | m1, expected_all_free_tet)

    # Coordinates selected in post-Morton rest buffer match exact pre-Morton free vertices per soft region.
    def _lexsort_np(t: torch.Tensor) -> np.ndarray:
        arr = t.cpu().numpy()
        order = np.lexsort((arr[:, 2], arr[:, 1], arr[:, 0]))
        return arr[order]

    assert np.allclose(_lexsort_np(bundle.rest[m0]), _lexsort_np(orig_free_0), atol=1e-6)
    assert np.allclose(_lexsort_np(bundle.rest[m1]), _lexsort_np(orig_free_1), atol=1e-6)


def test_runner_soft_external_accel_roundtrip_broadcast_and_per_soft_mock_solve(tmp_path: Path):
    num_frames = 8

    # 1. Baseline job with no soft_external_accel.
    base_in = tmp_path / "inbox" / "accel_base"
    base_out = tmp_path / "outbox" / "accel_base"
    ref = _build_two_soft_inbox_job(base_in, job_id="accel_base", num_frames=num_frames)
    res_base = run_job_dir(base_in, base_out, mock_solve=True)
    assert res_base["state"] == "done"
    assert res_base["metrics"]["has_soft_external_accel"] is False
    _, base_cloth = read_pc2(base_out / "cloth_0.pc2")
    _, base_soft0 = read_pc2(base_out / "soft_0_body.pc2")
    _, base_soft1 = read_pc2(base_out / "soft_1_body.pc2")

    # 2. Broadcast shape (T, 3): strong +X acceleration in NeDO world space for frames >= 2.
    accel_bcast = np.zeros((num_frames, 3), dtype=np.float32)
    accel_bcast[2:, 0] = 25.0  # +X in NeDO == +X in Blender
    bcast_in = tmp_path / "inbox" / "accel_bcast"
    bcast_out = tmp_path / "outbox" / "accel_bcast"
    _build_two_soft_inbox_job(
        bcast_in,
        job_id="accel_bcast",
        num_frames=num_frames,
        soft_external_accel=accel_bcast,
    )
    res_bcast = run_job_dir(bcast_in, bcast_out, mock_solve=True)
    assert res_bcast["state"] == "done"
    assert res_bcast["metrics"]["has_soft_external_accel"] is True
    assert (bcast_out / "done.flag").is_file()
    verify_manifest(bcast_out)

    _, bc_cloth = read_pc2(bcast_out / "cloth_0.pc2")
    _, bc_soft0 = read_pc2(bcast_out / "soft_0_body.pc2")
    _, bc_soft1 = read_pc2(bcast_out / "soft_1_body.pc2")

    # Cloth-only vertices are NOT directly pushed by soft_external_accel.
    assert np.allclose(bc_cloth, base_cloth, atol=1e-6)

    # Both soft regions' free vertices move strictly in +X; outside vertices have 0 drift.
    for bc_s, base_s, s_ref in ((bc_soft0, base_soft0, ref["softs"][0]), (bc_soft1, base_soft1, ref["softs"][1])):
        inside = s_ref["tgt_weights"] > 0.0
        outside = ~inside
        dx_inside = bc_s[-1, inside, 0] - base_s[-1, inside, 0]
        assert float(dx_inside.min()) > 0.005, f"Expected +X shift under broadcast accel, got {dx_inside}"
        outside_err = float(np.max(np.abs(bc_s[:, outside] - s_ref["tgt_frames_bl"][:, outside])))
        assert outside_err < 1e-5

    # 3. Per-soft shape (T, 2, 3): soft_0 pushed +X, soft_1 pushed -X independently.
    accel_per = np.zeros((num_frames, 2, 3), dtype=np.float32)
    accel_per[2:, 0, 0] = 25.0
    accel_per[2:, 1, 0] = -25.0
    per_in = tmp_path / "inbox" / "accel_per_soft"
    per_out = tmp_path / "outbox" / "accel_per_soft"
    _build_two_soft_inbox_job(
        per_in,
        job_id="accel_per_soft",
        num_frames=num_frames,
        soft_external_accel=accel_per,
    )
    res_per = run_job_dir(per_in, per_out, mock_solve=True)
    assert res_per["state"] == "done"
    assert res_per["metrics"]["has_soft_external_accel"] is True

    _, per_cloth = read_pc2(per_out / "cloth_0.pc2")
    _, per_soft0 = read_pc2(per_out / "soft_0_body.pc2")
    _, per_soft1 = read_pc2(per_out / "soft_1_body.pc2")

    assert np.allclose(per_cloth, base_cloth, atol=1e-6)
    in0 = ref["softs"][0]["tgt_weights"] > 0.0
    in1 = ref["softs"][1]["tgt_weights"] > 0.0
    assert float((per_soft0[-1, in0, 0] - base_soft0[-1, in0, 0]).min()) > 0.005
    assert float((per_soft1[-1, in1, 0] - base_soft1[-1, in1, 0]).max()) < -0.005
    assert float(np.max(np.abs(per_soft0[:, ~in0] - ref["softs"][0]["tgt_frames_bl"][:, ~in0]))) < 1e-5
    assert float(np.max(np.abs(per_soft1[:, ~in1] - ref["softs"][1]["tgt_frames_bl"][:, ~in1]))) < 1e-5

    # 4. Bad soft_external_accel shape rejected cleanly without writing done.flag.
    bad_in = tmp_path / "inbox" / "accel_bad_shape"
    bad_out = tmp_path / "outbox" / "accel_bad_shape"
    _build_two_soft_inbox_job(
        bad_in,
        job_id="accel_bad_shape",
        num_frames=num_frames,
        soft_external_accel=np.zeros((num_frames, 3, 3), dtype=np.float32),
    )
    with pytest.raises(ValueError, match="soft_external_accel"):
        run_job_dir(bad_in, bad_out, mock_solve=True)
    assert not (bad_out / "done.flag").exists()


def test_runner_zero_pin_free_cloth_and_zero_preroll_end_to_end(tmp_path: Path):
    num_frames = 6

    # 1. Hybrid scene: 0-pin flat horizontal free cloth + pinned soft cages + pre_roll_seconds = 0.0.
    hyb_in = tmp_path / "inbox" / "zero_pin_hybrid"
    hyb_out = tmp_path / "outbox" / "zero_pin_hybrid"
    ref_h = _build_two_soft_inbox_job(
        hyb_in,
        job_id="zero_pin_hybrid",
        num_frames=num_frames,
        pre_roll_seconds=0.0,
        cloth_pin_all_false=True,
        flat_cloth=True,
        include_softs=True,
    )
    res_h = run_job_dir(hyb_in, hyb_out, mock_solve=True)
    assert res_h["state"] == "done"
    assert (hyb_out / "done.flag").is_file()
    verify_manifest(hyb_out)

    c_hdr, c_frames = read_pc2(hyb_out / "cloth_0.pc2")
    assert c_hdr["num_samples"] == num_frames
    assert c_hdr["num_points"] == ref_h["cloth_frames_bl"].shape[1]
    assert np.all(np.isfinite(c_frames))
    # With pre_roll_seconds = 0.0, frame 0 equals exact initial pose and frames > 0 drape in -Z (Blender).
    assert float(np.max(np.abs(c_frames[0] - ref_h["cloth_frames_bl"][0]))) < 1e-5
    dz_drop = c_frames[-1, :, 2] - ref_h["cloth_frames_bl"][-1, :, 2]
    assert float(dz_drop.max()) < -1e-4, f"Expected 0-pin flat cloth to drop in -Z, got {dz_drop}"

    # 2. Pure cloth-only 0-pin scene (solver.has_pins == False globally) + pre_roll_seconds = 0.0.
    cloth_in = tmp_path / "inbox" / "zero_pin_cloth_only"
    cloth_out = tmp_path / "outbox" / "zero_pin_cloth_only"
    ref_c = _build_two_soft_inbox_job(
        cloth_in,
        job_id="zero_pin_cloth_only",
        num_frames=num_frames,
        pre_roll_seconds=0.0,
        cloth_pin_all_false=True,
        flat_cloth=True,
        include_softs=False,
    )
    res_c = run_job_dir(cloth_in, cloth_out, mock_solve=True)
    assert res_c["state"] == "done"
    assert (cloth_out / "done.flag").is_file()
    verify_manifest(cloth_out)
    _, c_only = read_pc2(cloth_out / "cloth_0.pc2")
    assert np.all(np.isfinite(c_only))
    assert float(np.max(np.abs(c_only[0] - ref_c["cloth_frames_bl"][0]))) < 1e-5
    assert float((c_only[-1, :, 2] - ref_c["cloth_frames_bl"][-1, :, 2]).max()) < -1e-4


def test_runner_gpu_solve_soft_external_accel_and_zero_pin_mocked_upstream(monkeypatch, tmp_path: Path):
    """Exercise _run_gpu_solve() with mocked upstream nedo: velocity kicks, CUDA-Graph invalidation, and 0-pin."""
    import types
    import nedo_hybrid.hybrid_solver as hs

    call_log: list[dict] = []

    class _FakeBaseEnergy:
        def __init__(self, model, config):
            self.model = model
            self.has_cloth_elasticity = model.tets is None

    class _FakeTetEnergy:
        def __init__(self, base):
            self.base = base
            self.model = base.model

    class _FakeControl:
        def __init__(self, body_current, body_next, pin_targets=None, attachment_targets=None):
            self.body_current = body_current
            self.body_next = body_next
            self.pin_targets = pin_targets
            self.attachment_targets = attachment_targets

    class _FakeIterationGraph:
        def __init__(self):
            self.resident = ("cached", 0)
            self.snapshot_source = None

        def mark_resident(self, state):
            self.resident = (state, state.frame)

    class _FakeUpstreamSolver:
        def __init__(self, model, network, body_faces, *, config=None, prescribe_pins=False):
            self.model = model
            self.network = network
            self.body_faces = body_faces
            self.config = config
            self.prescribe_pins = prescribe_pins
            self.pin_indices = model.pinned.nonzero().flatten()
            self.has_pins = self.pin_indices.numel() > 0
            self._fused_cache = None
            self.iteration_graph = None
            base_energy = _FakeBaseEnergy(model, config)
            self.energy = _FakeTetEnergy(base_energy) if model.tets is not None else base_energy
            self.body_query = None
            self.detector = None
            self.dat = None
            self.inference_network()
            self.iteration_graph = _FakeIterationGraph()

        def inference_network(self):
            return self.network

        def step_many(self, state, controls, *, compute_last_energy=False):
            dt = float(self.model.config.dt)
            call_log.append(
                {
                    "batch_len": len(controls),
                    "resident_at_entry": self.iteration_graph.resident,
                    "compute_last_energy": compute_last_energy,
                    "vel_snapshot": state.velocity.clone(),
                    "pinned": self.model.pinned.clone(),
                    "pin_targets_is_none": all(c.pin_targets is None for c in controls),
                }
            )
            for ctrl in controls:
                state.positions = state.positions + state.velocity * dt
                if self.has_pins and ctrl.pin_targets is not None:
                    state.positions[self.pin_indices] = ctrl.pin_targets
                # Reset velocity to zero after step so each substep's injected dv is isolated & exact.
                state.velocity = torch.zeros_like(state.velocity)
                state.frame += 1
            self.iteration_graph.mark_resident(state)
            return {"inertia": 0.0} if compute_last_energy else {}

    def _fake_attachment_targets(body_t, att_ids, att_bary, att_off):
        tris = body_t[att_ids]
        pts = (tris * att_bary[..., None]).sum(dim=1)
        return pts + att_off

    class _FakeLearnedOptimizer(_PureTorchLearnedOptimizer):
        def __init__(self, width: int = 32, initial_scale: float = 1e-4):
            super().__init__(width=width, initial_scale=initial_scale)

    mod_nedo = types.ModuleType("nedo")
    mod_config = types.ModuleType("nedo.config")
    mod_config.Material = Material
    mod_config.PhysicsConfig = PhysicsConfig
    mod_config.TetMaterial = TetMaterial
    mod_config.SolverConfig = hs._CpuSolverConfig
    mod_config.resolve_device = lambda: torch.device("cpu")
    mod_config.load_checkpoint = lambda _p: {"config": {"network": {"width": 16}}, "network": {}}
    mod_config.inference_weights = lambda w: w

    mod_nn = types.ModuleType("nedo.nn")
    mod_nn_net = types.ModuleType("nedo.nn.network")
    mod_nn_net.LearnedOptimizer = _FakeLearnedOptimizer
    mod_nn_net.MeshGraph = hs._CpuMeshGraph
    mod_scene = types.ModuleType("nedo.scene")
    mod_scene.attachment_targets = _fake_attachment_targets
    mod_state = types.ModuleType("nedo.state")
    mod_state.Control = _FakeControl
    mod_state.State = _CpuState
    mod_state.History = _CpuHistory
    mod_solver_pkg = types.ModuleType("nedo.solver")
    mod_solver = types.ModuleType("nedo.solver.solver")
    mod_solver.Solver = _FakeUpstreamSolver

    # Allow load_state_dict({}) cleanly on fake optimizer.
    monkeypatch.setattr(_FakeLearnedOptimizer, "load_state_dict", lambda self, _sd: None)
    for name, mod in (
        ("nedo", mod_nedo),
        ("nedo.config", mod_config),
        ("nedo.nn", mod_nn),
        ("nedo.nn.network", mod_nn_net),
        ("nedo.scene", mod_scene),
        ("nedo.state", mod_state),
        ("nedo.solver", mod_solver_pkg),
        ("nedo.solver.solver", mod_solver),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(hs, "_BOUND_SOLVER_CACHE", {})

    fake_weights = tmp_path / "dummy_weights.pt"
    fake_weights.write_bytes(b"mock")

    # Part A: Hybrid 0-pin cloth + 2 pinned softs + per-soft soft_external_accel + pre_roll=0.0.
    num_frames = 5
    substeps = 3
    dt = 1.0 / (30.0 * substeps)
    accel = np.zeros((num_frames, 2, 3), dtype=np.float32)
    accel[2, 0] = [30.0, 0.0, 0.0]  # Only soft_0 active on frame 2
    accel[3, 0] = [0.0, 20.0, 0.0]  # Asymmetric active on frame 3
    accel[3, 1] = [0.0, -20.0, 0.0]
    # Frames 1 and 4 are all zeros -> fast batched step_many path!

    in_a = tmp_path / "inbox" / "gpu_mock_hybrid"
    out_a = tmp_path / "outbox" / "gpu_mock_hybrid"
    _build_two_soft_inbox_job(
        in_a,
        job_id="gpu_mock_hybrid",
        num_frames=num_frames,
        pre_roll_seconds=0.0,
        substeps=substeps,
        cloth_pin_all_false=True,
        flat_cloth=True,
        include_softs=True,
        soft_external_accel=accel,
    )
    res_a = run_job_dir(in_a, out_a, weights_path=fake_weights, mock_solve=False)
    assert res_a["state"] == "done"
    assert res_a["metrics"]["mode"] == "gpu_nedo"
    assert res_a["metrics"]["has_soft_external_accel"] is True
    assert res_a["metrics"]["pre_roll"]["pre_roll_steps"] == 0

    # Frame 1 -> 1 fast batch of 3; Frame 2 -> 3 single steps; Frame 3 -> 3 single steps; Frame 4 -> 1 fast batch of 3.
    batch_lens = [entry["batch_len"] for entry in call_log]
    assert batch_lens == [3, 1, 1, 1, 1, 1, 1, 3]

    # Fast-path frames keep resident cache untouched; active-accel substeps ALWAYS invalidate resident=None!
    assert call_log[0]["resident_at_entry"] is not None
    for entry in call_log[1:7]:
        assert entry["resident_at_entry"] is None
    assert call_log[7]["resident_at_entry"] is not None

    # Verify cloth vertices [0..nc) AND pinned vertices NEVER received any external accel kick.
    nc = int(res_a["metrics"]["model"]["num_cloth_verts"])
    for entry in call_log:
        assert torch.all(entry["vel_snapshot"][:nc] == 0.0)
        assert torch.all(entry["vel_snapshot"][entry["pinned"]] == 0.0)

    # With num_frames=5, diag_stride=max(1, 5//10)=1, every frame is is_diag=True:
    # on active-accel frames, compute_last_energy must be True ONLY on the final substep!
    assert [entry["compute_last_energy"] for entry in call_log] == [
        True,  # frame 1 fast batch
        False, False, True,  # frame 2 substeps 0, 1, 2
        False, False, True,  # frame 3 substeps 0, 1, 2
        True,  # frame 4 fast batch
    ]

    # Verify exact dv magnitude on frame 2 (soft_0 = +30 * dt along X, others 0) and frame 3 (+/-20 * dt along Y).
    f2_vel = call_log[1]["vel_snapshot"][nc:]
    assert torch.any(torch.isclose(f2_vel[:, 0], torch.tensor(30.0 * dt), atol=1e-5))
    assert torch.allclose(f2_vel[:, 1], torch.zeros_like(f2_vel[:, 1]))
    f3_vel = call_log[4]["vel_snapshot"][nc:]
    assert torch.any(torch.isclose(f3_vel[:, 1], torch.tensor(20.0 * dt), atol=1e-5))
    assert torch.any(torch.isclose(f3_vel[:, 1], torch.tensor(-20.0 * dt), atol=1e-5))

    # Part B: Pure cloth-only 0-pin scene (solver.has_pins == False globally) + pre_roll=0.0.
    call_log.clear()
    in_b = tmp_path / "inbox" / "gpu_mock_zero_pin_only"
    out_b = tmp_path / "outbox" / "gpu_mock_zero_pin_only"
    _build_two_soft_inbox_job(
        in_b,
        job_id="gpu_mock_zero_pin_only",
        num_frames=3,
        pre_roll_seconds=0.0,
        substeps=2,
        cloth_pin_all_false=True,
        flat_cloth=True,
        include_softs=False,
    )
    res_b = run_job_dir(in_b, out_b, weights_path=fake_weights, mock_solve=False)
    assert res_b["state"] == "done"
    assert [entry["batch_len"] for entry in call_log] == [2, 2]
    assert all(entry["pin_targets_is_none"] for entry in call_log)

    # Part C: Soft-only scene (nc == 0, bare torso + 2 soft cages + soft_external_accel).
    call_log.clear()
    accel_c = np.zeros((3, 2, 3), dtype=np.float32)
    accel_c[1, 0] = [18.0, 0.0, 0.0]
    accel_c[1, 1] = [-18.0, 0.0, 0.0]
    in_c = tmp_path / "inbox" / "gpu_mock_soft_only"
    out_c = tmp_path / "outbox" / "gpu_mock_soft_only"
    _build_two_soft_inbox_job(
        in_c,
        job_id="gpu_mock_soft_only",
        num_frames=3,
        pre_roll_seconds=0.0,
        substeps=2,
        include_cloth=False,
        include_softs=True,
        soft_external_accel=accel_c,
    )
    res_c = run_job_dir(in_c, out_c, weights_path=fake_weights, mock_solve=False)
    assert res_c["state"] == "done"
    assert res_c["metrics"]["model"]["num_cloth_verts"] == 0
    assert [entry["batch_len"] for entry in call_log] == [1, 1, 2]
    assert call_log[0]["resident_at_entry"] is None
    assert call_log[1]["resident_at_entry"] is None
    assert call_log[2]["resident_at_entry"] is not None
    dt_c = 1.0 / (30.0 * 2)
    assert torch.any(torch.isclose(call_log[0]["vel_snapshot"][:, 0], torch.tensor(18.0 * dt_c), atol=1e-5))
    assert torch.any(torch.isclose(call_log[0]["vel_snapshot"][:, 0], torch.tensor(-18.0 * dt_c), atol=1e-5))
    assert torch.all(call_log[0]["vel_snapshot"][call_log[0]["pinned"]] == 0.0)


def test_soft_viscoelastic_damping_ribcage_relative_and_cloth_untouched():
    """Verify soft_damping decays ONLY free soft-body velocity relative to pinned root, leaving cloth untouched."""
    from types import SimpleNamespace
    from nedo_hybrid.runner import _PreparedSoft, _apply_soft_viscoelastic_damping, _build_soft_damping_masks

    # Layout before Morton perm: 3 cloth verts [0..3), 4 soft verts [3..7) (vert 3 pinned, verts 4..6 free).
    nc = 3
    n_total = 7
    soft_stub = SimpleNamespace(vert_slice=slice(0, 4))
    # Permute cloth [2, 0, 1] and soft [5, 3, 6, 4]
    perm = torch.tensor([2, 0, 1, 5, 3, 6, 4], dtype=torch.long)
    pinned = torch.tensor([False, True, False, False, True, False, False], dtype=torch.bool)
    masks = _build_soft_damping_masks([soft_stub], nc, n_total, perm, pinned)
    assert len(masks) == 1
    free_m, pin_m = masks[0]
    assert not bool(free_m[:nc].any())
    assert not bool(pin_m[:nc].any())
    assert int(free_m.sum().item()) == 3
    assert int(pin_m.sum().item()) == 1

    # Moving character: ribcage root translates at v_pin = [2.0, -0.5, 1.0]; free soft has +[0.0, -1.0, 0.0] wobble.
    v_pin = torch.tensor([2.0, -0.5, 1.0], dtype=torch.float32)
    vel = torch.zeros((n_total, 3), dtype=torch.float32)
    vel[:nc] = torch.tensor([[5.0, 4.0, 3.0], [1.0, 2.0, 3.0], [-2.0, 1.0, 0.5]])
    vel[pin_m] = v_pin
    vel[free_m] = v_pin + torch.tensor([0.0, -1.0, 0.0])
    cloth_vel_before = vel[:nc].clone()

    state = SimpleNamespace(velocity=vel, previous_velocity=vel.clone())
    fake_solver = SimpleNamespace(iteration_graph=SimpleNamespace(resident="cached"))

    rate = 12.0
    dt = 1.0 / 60.0
    _apply_soft_viscoelastic_damping(state, masks, rate, dt, fake_solver)

    expected_decay = math.exp(-rate * dt)
    assert fake_solver.iteration_graph.resident is None
    # Cloth & pinned velocities remain bit-exact untouched
    assert torch.equal(state.velocity[:nc], cloth_vel_before)
    assert torch.allclose(state.velocity[pin_m], v_pin[None, :], atol=1e-6)
    # Free soft preserves bulk ribcage velocity v_pin (zero air drag) and damps only relative wobble
    expected_free = v_pin + torch.tensor([0.0, -1.0 * expected_decay, 0.0])
    assert torch.allclose(state.velocity[free_m], expected_free[None, :], atol=1e-5)
    assert torch.allclose(state.previous_velocity[free_m], expected_free[None, :], atol=1e-5)





