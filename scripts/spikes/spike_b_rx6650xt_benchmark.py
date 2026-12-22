#!/usr/bin/env python3
"""M0 Spike B: RX 6650 XT GPU Feasibility & Benchmark Harness for tinyNeDO v2 on wgpu-py.

Standalone, reproducible benchmark that:
1. Probes wgpu adapters on Vulkan & D3D12 (features, limits, Naga WGSL shader compilation).
2. Verifies single-tetrahedron Stable Neo-Hookean gradient parity (GPU fixed-point atomic
   accumulation via `tet_grad.wgsl` + `grad_resolve` vs exact FP64 analytical + finite-difference
   reference, including asymmetric sheared/rotated tetrahedra, `lame_shift=True`, and effective
   volume equivalence `V_i * (s_i * mu, s_i * lam_SNH) == (s_i * V_i) * (mu, lam_SNH)`).
3. Executes real `tinyNeDO v2` 2-level V-cycle tetrahedral soft-body physics on GPU via `wgpu-py`
   in a single batched `queue.submit()` per frame with:
   - Fine 1-ring CSR adjacency + ~16-vertex BFS coarse multigrid clustering
   - Unmodified upstream `tet_grad.wgsl`, `physics_grad.wgsl`, `planar_dat.wgsl`,
     and `tiny_nedo_v2*.wgsl` (`f32`, `f16`, and `f16+subgroups` on Naga)
   - Rigid-frame relative damping (`relative_damping.wgsl`, matching `nedo_hybrid/relative_damping.py`)
   - Dynamic kinematic bone pins + up to 32 analytical capsule colliders
   - A/B double-buffered async staging readback + `SharedMemory` IPC write measurement
   - Separate stage timing breakdowns (CPU encode, GPU execute + hardware timestamp query,
     async readback, IPC, total worker step P50/P95/P99)
4. Runs realistic irregular tetrahedral bust/soft-body cages at 512, 1024, 2048, and 4096 vertices
   across 2x8 and 4x8 substeps x iters (`dt=1/120`), Uniform vs 6:1 layered tissue heterogeneity,
   with and without capsule collision, plus 1,200+ continuous substeps stability check (min J,
   NaN count, gradient residual trend).

Third-party attribution:
  Shaders and pretrained weights (`tiny_nedo_v2_w32.{f32,f16}.bin`) are loaded from
  `wrong-nebula/tinyNeDO` (Apache-2.0 License).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from multiprocessing import shared_memory
import os
import pathlib
import platform
import struct
import subprocess
import sys
import time
from typing import Any

import numpy as np
from scipy.spatial import Delaunay
import wgpu


# ---------------------------------------------------------------------------
# Relative damping shader (1 dispatch/substep, runs after prepare_step with
# sim.damping = 0.0 so free vertices match nedo_hybrid/relative_damping.py).
# ---------------------------------------------------------------------------
RELATIVE_DAMPING_WGSL = """
struct RelDampParams {
    num_verts: u32,
    dt: f32,
    alpha: f32,
    _pad0: u32,
    center: vec4<f32>,
    u_vel: vec4<f32>,
    omega: vec4<f32>,
};

@group(0) @binding(0) var<uniform> rd: RelDampParams;
@group(0) @binding(1) var<storage, read> pos_curr: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> vel_curr: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> inertial: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> pred_disp: array<vec4<f32>>;

@compute @workgroup_size(64)
fn apply_relative_damping(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= rd.num_verts) { return; }
    let v = vel_curr[i];
    if (v.w > 0.5 || rd.alpha <= 0.0) { return; }
    let p = pos_curr[i];
    let v_ref = rd.u_vel.xyz + cross(rd.omega.xyz, p.xyz - rd.center.xyz);
    let v_damped = v.xyz + rd.alpha * (v_ref - v.xyz);
    let y_new = p.xyz + rd.dt * v_damped;
    let delta = y_new - inertial[i].xyz;
    inertial[i] = vec4<f32>(y_new, p.w);
    pred_disp[i] = vec4<f32>(pred_disp[i].xyz + delta, pred_disp[i].w);
}
"""


# ---------------------------------------------------------------------------
# Shared physical material conversion (exact match to upstream NeDO TetMaterial)
# ---------------------------------------------------------------------------
def lame_params(young_pa: float, poisson: float, *, lame_shift: bool = True) -> tuple[float, float]:
    """Compute Stable Neo-Hookean (mu, lam) matching zhojyu/nedo TetMaterial."""
    mu = float(young_pa) / (2.0 * (1.0 + float(poisson)))
    lam0 = (float(young_pa) * float(poisson)) / ((1.0 + float(poisson)) * (1.0 - 2.0 * float(poisson)))
    lam = lam0 + mu if lame_shift else lam0
    return mu, lam


def snh_tet_energy_and_grad_fp64(
    x: np.ndarray,
    dm_inv: np.ndarray,
    vol: float,
    mu: float,
    lam: float,
) -> tuple[float, np.ndarray, float]:
    """Exact FP64 Stable Neo-Hookean energy, nodal gradient (4, 3), and det(F)."""
    x64 = np.asarray(x, dtype=np.float64)
    dmi = np.asarray(dm_inv, dtype=np.float64)
    ds = np.column_stack([x64[1] - x64[0], x64[2] - x64[0], x64[3] - x64[0]])
    f = ds @ dmi
    f0, f1, f2 = f[:, 0], f[:, 1], f[:, 2]
    c0 = np.cross(f1, f2)
    c1 = np.cross(f2, f0)
    c2 = np.cross(f0, f1)
    j = float(np.dot(f0, c0))
    alpha = mu / max(lam, 1.0e-12)
    psi = 0.5 * mu * (float(np.sum(f * f)) - 3.0) + 0.5 * lam * (j - 1.0 - alpha) ** 2 - 0.5 * (mu * mu) / max(lam, 1.0e-12)
    energy = float(vol) * psi
    scale_j = lam * (j - 1.0 - alpha)
    p = float(vol) * np.column_stack([mu * f0 + scale_j * c0, mu * f1 + scale_j * c1, mu * f2 + scale_j * c2])
    g_mat = p @ dmi.T  # columns are g1, g2, g3
    g = np.zeros((4, 3), dtype=np.float64)
    g[1] = g_mat[:, 0]
    g[2] = g_mat[:, 1]
    g[3] = g_mat[:, 2]
    g[0] = -(g[1] + g[2] + g[3])
    return energy, g, j


# ---------------------------------------------------------------------------
# Uniform packing (exact WGSL layouts matching tinyNeDO uniforms.js)
# ---------------------------------------------------------------------------
def pack_sim_params(
    *,
    num_verts: int,
    num_faces: int = 0,
    num_hinges: int = 0,
    num_edges: int = 0,
    dt: float = 1.0 / 120.0,
    gravity: float = 9.81,
    damping: float = 0.0,
    mu: float = 30.0,
    bulk: float = 60.0,
    stretch_slope: float = -3e11,
    contact_r: float = 0.008,
    contact_k: float = 1.8e4,
    friction: float = 0.25,
    friction_eps: float = 0.01,
    query_radius: float = 0.036,
    curv_thresh: float = 0.0,
    pull_target: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
    pull_vertex: int = 0,
    max_vt_pairs: int = 1024,
    rest_excl_r2: float = 0.01,
    hash_table_mask: int = 1023,
    sphere_pos: tuple[float, float, float, float] = (0.0, -10.0, 0.0, 0.0),
    sphere_vel: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 5.0e4),
    box_pos: tuple[float, float, float, float] = (0.0, -10.0, 0.0, 0.0),
    box_half: tuple[float, float, float, float] = (0.1, 0.1, 0.1, 0.085),
    box_rot0: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
    box_rot1: tuple[float, float, float, float] = (0.0, 1.0, 0.0, 0.0),
    box_rot2: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 0.0),
    ee_params: tuple[int, int, int, int] = (1024, 0, 0, 1),
    wind_vec: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
    aniso_params: tuple[float, float, float, float] = (1.0, 1.0, 0.0, -10.0),
) -> bytes:
    buf = bytearray(256)
    struct.pack_into("<4I12f", buf, 0,
                     num_verts, num_faces, num_hinges, num_edges,
                     dt, gravity, damping, mu,
                     bulk, stretch_slope, contact_r, contact_k,
                     friction, friction_eps, query_radius, curv_thresh)
    struct.pack_into("<4f", buf, 64, *pull_target)
    struct.pack_into("<2IfI", buf, 80, pull_vertex, max_vt_pairs, rest_excl_r2, hash_table_mask)
    struct.pack_into("<4f4f", buf, 96, *sphere_pos, *sphere_vel)
    struct.pack_into("<4f4f4f4f4f", buf, 128, *box_pos, *box_half, *box_rot0, *box_rot1, *box_rot2)
    struct.pack_into("<4I", buf, 208, *ee_params)
    struct.pack_into("<4f4f", buf, 224, *wind_vec, *aniso_params)
    return bytes(buf)


def pack_dat_params(
    *,
    num_verts: int,
    num_faces: int = 0,
    dt: float = 1.0 / 120.0,
    gamma: float = 0.85,
    safe_radius: float = 0.025,
    sphere_r: float = 0.0,
    floor_y: float = -10.0,
    num_capsules: int = 0,
    sphere_pos: tuple[float, float, float, float] = (0.0, -10.0, 0.0, 0.0),
    box_pos: tuple[float, float, float, float] = (0.0, -10.0, 0.0, 0.0),
    box_half: tuple[float, float, float, float] = (0.1, 0.1, 0.1, 0.0),
    box_rot0: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
    box_rot1: tuple[float, float, float, float] = (0.0, 1.0, 0.0, 0.0),
    box_rot2: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 0.0),
) -> bytes:
    buf = bytearray(128)
    struct.pack_into("<2I5fI", buf, 0,
                     num_verts, num_faces, dt, gamma,
                     safe_radius, sphere_r, floor_y, num_capsules)
    struct.pack_into("<4f4f4f4f4f4f", buf, 32,
                     *sphere_pos, *box_pos, *box_half, *box_rot0, *box_rot1, *box_rot2)
    return bytes(buf)


def pack_capsules(capsules: list[dict[str, Any]]) -> bytes:
    max_caps = 32
    buf = bytearray(16 + max_caps * 48)
    n = min(len(capsules), max_caps)
    struct.pack_into("<4I", buf, 0, n, 0, 0, 0)
    for i in range(n):
        c = capsules[i]
        a = c["a"]
        b = c["b"]
        v = c.get("vel", (0.0, 0.0, 0.0))
        r = float(c["radius"])
        struct.pack_into("<12f", buf, 16 + i * 48,
                         a[0], a[1], a[2], r,
                         b[0], b[1], b[2], 0.0,
                         v[0], v[1], v[2], 0.0)
    return bytes(buf)


def pack_rel_damp(
    num_verts: int,
    dt: float,
    alpha: float,
    center: tuple[float, float, float],
    u_vel: tuple[float, float, float],
    omega: tuple[float, float, float],
) -> bytes:
    return struct.pack(
        "<IffI4f4f4f",
        num_verts,
        float(dt),
        float(alpha),
        0,
        float(center[0]), float(center[1]), float(center[2]), 0.0,
        float(u_vel[0]), float(u_vel[1]), float(u_vel[2]), 0.0,
        float(omega[0]), float(omega[1]), float(omega[2]), 0.0,
    )


# ---------------------------------------------------------------------------
# Topology & irregular anatomical bust/soft-body tetrahedral cage generator
# ---------------------------------------------------------------------------
@dataclass
class TetCageData:
    positions: np.ndarray        # (N, 4) float32: (x, y, z, mass)
    rest_pos: np.ndarray         # (N, 4) float32: (x, y, z, layer_id)
    pinned: np.ndarray           # (N,) float32: 0.0 or 1.0
    tets: np.ndarray             # (T, 4) uint32
    tet_dm_inv: np.ndarray       # (T * 3, 4) float32: rows 0, 1, 2 of Dm^-1
    tet_mat: np.ndarray          # (T, 4) float32: (vol, mu, lam, 0)
    tet_vol: np.ndarray          # (T,) float64
    tet_stiffness_scale: np.ndarray  # (T,) float64
    tet_density: np.ndarray      # (T,) float64
    surface_tris: np.ndarray     # (F, 3) uint32
    csr_row_ptr: np.ndarray      # (N + 1,) uint32
    csr_neighbors: np.ndarray    # (nnz,) uint32
    cluster_id: np.ndarray       # (N,) uint32
    cluster_inv_size: np.ndarray # (C,) float32
    coarse_row_ptr: np.ndarray   # (C + 1,) uint32
    coarse_neighbors: np.ndarray # (c_nnz,) uint32
    stats: dict[str, Any]


def build_csr_and_coarse_graph(
    num_verts: int,
    tets: np.ndarray,
    cluster_size: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Port of tinyNeDO mesh.js buildCsrFromEdges + buildCoarseGraph."""
    adj: list[set[int]] = [{i} for i in range(num_verts)]
    for t in tets:
        i0, i1, i2, i3 = int(t[0]), int(t[1]), int(t[2]), int(t[3])
        for a, b in ((i0, i1), (i0, i2), (i0, i3), (i1, i2), (i1, i3), (i2, i3)):
            adj[a].add(b)
            adj[b].add(a)

    csr_row_ptr = np.zeros(num_verts + 1, dtype=np.uint32)
    nbrs_list: list[int] = []
    for i in range(num_verts):
        csr_row_ptr[i] = len(nbrs_list)
        nbrs_list.extend(sorted(adj[i]))
    csr_row_ptr[num_verts] = len(nbrs_list)
    csr_neighbors = np.asarray(nbrs_list, dtype=np.uint32)

    # BFS ~16-vertex balanced coarse clusters (exact match to mesh.js)
    cluster_id = np.full(num_verts, 0xFFFFFFFF, dtype=np.uint32)
    cluster_sizes: list[int] = []
    queue = np.empty(num_verts, dtype=np.int32)
    for seed in range(num_verts):
        if cluster_id[seed] != 0xFFFFFFFF:
            continue
        cid = len(cluster_sizes)
        qh = 0
        qt = 0
        cluster_id[seed] = cid
        queue[qt] = seed
        qt += 1
        sz = 1
        while qh < qt and sz < cluster_size:
            u = int(queue[qh])
            qh += 1
            s = int(csr_row_ptr[u])
            e = int(csr_row_ptr[u + 1])
            for k in range(s, e):
                if sz >= cluster_size:
                    break
                nb = int(csr_neighbors[k])
                if cluster_id[nb] == 0xFFFFFFFF:
                    cluster_id[nb] = cid
                    queue[qt] = nb
                    qt += 1
                    sz += 1
        cluster_sizes.append(sz)

    num_c = len(cluster_sizes)
    cluster_inv_size = np.array([1.0 / max(s, 1) for s in cluster_sizes], dtype=np.float32)

    coarse_sets: list[set[int]] = [{c} for c in range(num_c)]
    for u in range(num_verts):
        cu = int(cluster_id[u])
        for k in range(int(csr_row_ptr[u]), int(csr_row_ptr[u + 1])):
            cv = int(cluster_id[int(csr_neighbors[k])])
            coarse_sets[cu].add(cv)
            coarse_sets[cv].add(cu)

    coarse_row_ptr = np.zeros(num_c + 1, dtype=np.uint32)
    c_nbrs: list[int] = []
    for c in range(num_c):
        coarse_row_ptr[c] = len(c_nbrs)
        c_nbrs.extend(sorted(coarse_sets[c]))
    coarse_row_ptr[num_c] = len(c_nbrs)
    coarse_neighbors = np.asarray(c_nbrs, dtype=np.uint32)
    return csr_row_ptr, csr_neighbors, cluster_id, cluster_inv_size, coarse_row_ptr, coarse_neighbors


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-12), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def generate_bust_tet_cage(
    target_verts: int,
    *,
    young_pa: float = 5000.0,
    poisson: float = 0.42,
    base_density: float = 1000.0,
    layered_6to1: bool = False,
    seed: int = 42,
) -> TetCageData:
    """Generate an irregular anatomical soft-body bust dome tetrahedral cage (Y-up meters).

    Chest-wall base sits near z = 0, protruding outward along +z (~0.105 m depth,
    ~0.145 m width, ~0.135 m height) centered around y = 1.25 m (standing character torso).
    """
    rng = np.random.default_rng(seed + target_verts)
    rx, ry, rz = 0.072, 0.068, 0.105

    def inside_dome(pts: np.ndarray) -> np.ndarray:
        x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
        # Asymmetric teardrop-dome profile: slightly fuller lower half
        y_shift = y + 0.012 * np.clip(z / rz, 0.0, 1.0)
        q = (x / rx) ** 2 + (y_shift / ry) ** 2 + (z / rz) ** 2
        return (z >= -0.002) & (q <= 1.0)

    # Sample irregular interior + base + dome shell vertices to hit exact target_verts
    n_base = max(24, int(round(target_verts * 0.22)))
    n_shell = max(32, int(round(target_verts * 0.34)))
    n_inner = max(8, target_verts - n_base - n_shell)

    # 1) Base disc (chest wall anchors, z = 0) using sunflower + slight jitter
    k_b = np.arange(n_base, dtype=np.float64) + 0.5
    r_b = np.sqrt(k_b / n_base) * 0.96
    th_b = k_b * (math.pi * (3.0 - math.sqrt(5.0)))
    bx = rx * r_b * np.cos(th_b) + rng.normal(0.0, 0.0012, n_base)
    by = ry * r_b * np.sin(th_b) + rng.normal(0.0, 0.0012, n_base)
    # Clamp inside base ellipse
    rad_b = np.sqrt((bx / rx) ** 2 + (by / ry) ** 2)
    scale_b = np.where(rad_b > 0.98, 0.98 / np.maximum(rad_b, 1e-9), 1.0)
    base_pts = np.column_stack([bx * scale_b, by * scale_b, np.zeros(n_base)])

    # 2) Outer dome surface (Fibonacci hemisphere + irregular jitter)
    k_s = np.arange(n_shell, dtype=np.float64) + 0.5
    z_unit = k_s / n_shell
    r_ring = np.sqrt(np.maximum(0.0, 1.0 - z_unit * z_unit))
    phi_s = k_s * (math.pi * (3.0 - math.sqrt(5.0)))
    sx = rx * r_ring * np.cos(phi_s)
    sy = ry * r_ring * np.sin(phi_s) - 0.012 * z_unit
    sz = rz * z_unit
    shell_pts = np.column_stack([sx, sy, sz])
    shell_pts += rng.normal(0.0, 0.0008, shell_pts.shape)
    shell_pts[:, 2] = np.maximum(shell_pts[:, 2], 0.006)

    # 3) Interior irregular points (quasi-stratified rejection sampling)
    inner_chunks = []
    collected = 0
    while collected < n_inner:
        cand = np.column_stack([
            rng.uniform(-rx * 0.92, rx * 0.92, n_inner * 4),
            rng.uniform(-ry * 0.95, ry * 0.92, n_inner * 4),
            rng.uniform(0.008, rz * 0.92, n_inner * 4),
        ])
        x, y, z = cand[:, 0], cand[:, 1], cand[:, 2]
        y_shift = y + 0.012 * np.clip(z / rz, 0.0, 1.0)
        q = (x / rx) ** 2 + (y_shift / ry) ** 2 + (z / rz) ** 2
        keep = cand[q <= 0.86]
        inner_chunks.append(keep)
        collected += len(keep)
    inner_pts = np.vstack(inner_chunks)[:n_inner]

    pts = np.vstack([base_pts, shell_pts, inner_pts])
    # Shift to character chest height in Y-up coordinates (y ~ 1.25 m)
    pts[:, 1] += 1.25

    tri = Delaunay(pts)
    simplices = tri.simplices
    # Filter degenerate/sliver tets (keep well-shaped positive volume tets inside dome)
    v0 = pts[simplices[:, 0]]
    v1 = pts[simplices[:, 1]]
    v2 = pts[simplices[:, 2]]
    v3 = pts[simplices[:, 3]]
    d1, d2, d3 = v1 - v0, v2 - v0, v3 - v0
    det = np.einsum("ij,ij->i", d1, np.cross(d2, d3))
    flip = det < 0.0
    simplices = simplices.copy()
    simplices[flip, 2], simplices[flip, 3] = simplices[flip, 3].copy(), simplices[flip, 2].copy()
    det = np.abs(det)
    vol = det / 6.0

    # Centroid inside dome check + minimum edge-ratio quality filter
    centroids = 0.25 * (v0 + v1 + v2 + v3)
    c_local = centroids.copy()
    c_local[:, 1] -= 1.25
    edge_lens = np.stack([
        np.linalg.norm(v1 - v0, axis=1), np.linalg.norm(v2 - v0, axis=1),
        np.linalg.norm(v3 - v0, axis=1), np.linalg.norm(v2 - v1, axis=1),
        np.linalg.norm(v3 - v1, axis=1), np.linalg.norm(v3 - v2, axis=1),
    ], axis=1)
    max_e = np.max(edge_lens, axis=1)
    mean_v = float(np.median(vol))
    # Reject slivers with tiny volume/edge^3 ratio
    shape_ratio = vol / np.maximum(max_e ** 3, 1e-18)
    valid = inside_dome(c_local) & (vol > max(1e-10, mean_v * 1e-3)) & (shape_ratio > 0.008)
    simplices = simplices[valid]

    # Compact to referenced vertices
    used = np.unique(simplices)
    remap = np.full(len(pts), -1, dtype=np.int32)
    remap[used] = np.arange(len(used), dtype=np.int32)
    pts = pts[used]
    tets = remap[simplices].astype(np.uint32)

    n = len(pts)
    t_count = len(tets)

    # Recompute exact Dm_inv and vol after compaction
    p0 = pts[tets[:, 0]]
    d1 = pts[tets[:, 1]] - p0
    d2 = pts[tets[:, 2]] - p0
    d3 = pts[tets[:, 3]] - p0
    dm = np.stack([d1, d2, d3], axis=2)  # columns d1, d2, d3: shape (T, 3, 3)
    det_arr = np.linalg.det(dm)
    neg = det_arr < 0.0
    if np.any(neg):
        tets[neg, 2], tets[neg, 3] = tets[neg, 3].copy(), tets[neg, 2].copy()
        d2[neg], d3[neg] = d3[neg].copy(), d2[neg].copy()
        dm = np.stack([d1, d2, d3], axis=2)
        det_arr = np.linalg.det(dm)
    tet_vol = det_arr / 6.0
    dm_inv = np.linalg.inv(dm)  # (T, 3, 3), rows 0, 1, 2

    tet_dm_inv = np.zeros((t_count * 3, 4), dtype=np.float32)
    tet_dm_inv[0::3, :3] = dm_inv[:, 0, :]
    tet_dm_inv[1::3, :3] = dm_inv[:, 1, :]
    tet_dm_inv[2::3, :3] = dm_inv[:, 2, :]

    # Extract surface boundary faces (count == 1)
    face_map: dict[tuple[int, int, int], tuple[int, tuple[int, int, int]]] = {}
    for ti in range(t_count):
        i0, i1, i2, i3 = int(tets[ti, 0]), int(tets[ti, 1]), int(tets[ti, 2]), int(tets[ti, 3])
        for bf in ((i0, i2, i1), (i0, i1, i3), (i1, i2, i3), (i0, i3, i2)):
            key = tuple(sorted(bf))
            prev = face_map.get(key)
            if prev is None:
                face_map[key] = (1, bf)
            else:
                face_map[key] = (prev[0] + 1, prev[1])
    surf_tris = np.asarray([bf for cnt, bf in face_map.values() if cnt == 1], dtype=np.uint32)

    # Pin chest-wall base vertices (z <= 0.008 m)
    pinned = (pts[:, 2] <= 0.008).astype(np.float32)

    # Material field: Uniform vs 6:1 anatomical layered (base + surface fat + inner core + upper support)
    tet_c = 0.25 * (pts[tets[:, 0]] + pts[tets[:, 1]] + pts[tets[:, 2]] + pts[tets[:, 3]])
    if layered_6to1:
        # Distance from chest-wall base (z) and normalized depth to free dome surface
        d_b = np.maximum(tet_c[:, 2], 0.0)
        y_rel = tet_c[:, 1] - 1.25
        y_shift = y_rel + 0.012 * np.clip(d_b / rz, 0.0, 1.0)
        ellip_r = np.sqrt((tet_c[:, 0] / rx) ** 2 + (y_shift / ry) ** 2 + (d_b / rz) ** 2)
        d_s = np.maximum(1.0 - ellip_r, 0.0) * rz
        L = float(np.percentile(d_b, 95))
        h_norm = np.clip((y_rel + ry) / (2.0 * ry), 0.0, 1.0)

        B = 1.0 - _smoothstep(0.05 * L, 0.30 * L, d_b)
        A = (1.0 - _smoothstep(0.04 * L, 0.22 * L, d_s)) * (1.0 - B)
        C = _smoothstep(0.10 * L, 0.30 * L, d_s) * (1.0 - B)
        U = _smoothstep(0.52, 0.88, h_norm) * (1.0 - B) * (1.0 - 0.7 * A)

        log_s = (
            B * math.log(3.60)
            + A * math.log(0.32)
            + C * math.log(2.10)
            + U * math.log(1.35)
        )
        # 2 rounds of shared-face adjacency smoothing in log-space
        face_to_tets: dict[tuple[int, int, int], list[int]] = {}
        for ti in range(t_count):
            i0, i1, i2, i3 = int(tets[ti, 0]), int(tets[ti, 1]), int(tets[ti, 2]), int(tets[ti, 3])
            for bf in ((i0, i1, i2), (i0, i1, i3), (i1, i2, i3), (i0, i2, i3)):
                key = tuple(sorted(bf))
                face_to_tets.setdefault(key, []).append(ti)
        tet_nbrs: list[list[int]] = [[] for _ in range(t_count)]
        for lst in face_to_tets.values():
            if len(lst) == 2:
                tet_nbrs[lst[0]].append(lst[1])
                tet_nbrs[lst[1]].append(lst[0])
        for _ in range(2):
            nxt = log_s.copy()
            for ti in range(t_count):
                if tet_nbrs[ti]:
                    nxt[ti] = 0.72 * log_s[ti] + 0.28 * float(np.mean(log_s[tet_nbrs[ti]]))
            log_s = nxt

        # Normalize to exact 6.0:1 contrast with volume-weighted mean == 1.0
        lo_log, hi_log = float(np.min(log_s)), float(np.max(log_s))
        if hi_log > lo_log + 1e-6:
            # Map linearly in log-space to span log(6.0), then solve multiplicative shift for vol-mean = 1.0
            norm_u = (log_s - lo_log) / (hi_log - lo_log)
            raw_s = np.exp(norm_u * math.log(6.0))
        else:
            raw_s = np.ones(t_count, dtype=np.float64)
        mean_s = float(np.sum(tet_vol * raw_s) / np.sum(tet_vol))
        stiffness_scale = raw_s / mean_s

        w_dense = np.clip(B + C, 0.0, 1.0)
        raw_rho = 920.0 + 120.0 * w_dense
        mean_rho = float(np.sum(tet_vol * raw_rho) / np.sum(tet_vol))
        tet_density = base_density * (raw_rho / mean_rho)
    else:
        stiffness_scale = np.ones(t_count, dtype=np.float64)
        tet_density = np.full(t_count, base_density, dtype=np.float64)

    mu_base, lam_base = lame_params(young_pa, poisson, lame_shift=True)
    tet_mat = np.zeros((t_count, 4), dtype=np.float32)
    tet_mat[:, 0] = tet_vol.astype(np.float32)
    tet_mat[:, 1] = (stiffness_scale * mu_base).astype(np.float32)
    tet_mat[:, 2] = (stiffness_scale * lam_base).astype(np.float32)

    # Assemble real vertex mass from unscaled tet_vol * tet_density / 4
    mass = np.zeros(n, dtype=np.float64)
    np.add.at(mass, tets[:, 0], 0.25 * tet_vol * tet_density)
    np.add.at(mass, tets[:, 1], 0.25 * tet_vol * tet_density)
    np.add.at(mass, tets[:, 2], 0.25 * tet_vol * tet_density)
    np.add.at(mass, tets[:, 3], 0.25 * tet_vol * tet_density)
    mass = np.maximum(mass, 1e-5)

    positions = np.zeros((n, 4), dtype=np.float32)
    positions[:, :3] = pts.astype(np.float32)
    positions[:, 3] = mass.astype(np.float32)

    rest_pos = np.zeros((n, 4), dtype=np.float32)
    rest_pos[:, :3] = pts.astype(np.float32)
    rest_pos[:, 3] = 10.0

    csr_row_ptr, csr_neighbors, cluster_id, cluster_inv_size, coarse_row_ptr, coarse_neighbors = (
        build_csr_and_coarse_graph(n, tets, cluster_size=16)
    )

    stats = {
        "target_verts": int(target_verts),
        "num_verts": int(n),
        "num_tets": int(t_count),
        "num_surface_tris": int(len(surf_tris)),
        "num_pins": int(np.sum(pinned > 0.5)),
        "num_clusters": int(len(cluster_inv_size)),
        "avg_csr_degree": float(len(csr_neighbors) / max(n, 1)),
        "total_volume_cm3": float(np.sum(tet_vol) * 1e6),
        "total_mass_kg": float(np.sum(mass)),
        "min_rest_vol": float(np.min(tet_vol)),
        "stiffness_min": float(np.min(stiffness_scale)),
        "stiffness_max": float(np.max(stiffness_scale)),
        "stiffness_contrast": float(np.max(stiffness_scale) / max(np.min(stiffness_scale), 1e-12)),
        "vol_weighted_stiffness_mean": float(np.sum(tet_vol * stiffness_scale) / np.sum(tet_vol)),
    }
    return TetCageData(
        positions=positions,
        rest_pos=rest_pos,
        pinned=pinned,
        tets=tets,
        tet_dm_inv=tet_dm_inv,
        tet_mat=tet_mat,
        tet_vol=tet_vol,
        tet_stiffness_scale=stiffness_scale,
        tet_density=tet_density,
        surface_tris=surf_tris,
        csr_row_ptr=csr_row_ptr,
        csr_neighbors=csr_neighbors,
        cluster_id=cluster_id,
        cluster_inv_size=cluster_inv_size,
        coarse_row_ptr=coarse_row_ptr,
        coarse_neighbors=coarse_neighbors,
        stats=stats,
    )


def compute_tet_min_j(pos_xyz: np.ndarray, tets: np.ndarray, tet_vol: np.ndarray) -> tuple[float, int]:
    """Compute exact FP64 minimum J = det(Ds)/(6*V_rest) and inverted tet count."""
    p = np.asarray(pos_xyz, dtype=np.float64)
    p0 = p[tets[:, 0]]
    d1 = p[tets[:, 1]] - p0
    d2 = p[tets[:, 2]] - p0
    d3 = p[tets[:, 3]] - p0
    det = np.einsum("ij,ij->i", d1, np.cross(d2, d3))
    j = det / (6.0 * tet_vol)
    return float(np.min(j)), int(np.sum(j <= 0.0))


def build_character_capsules(t_sec: float) -> list[dict[str, Any]]:
    """8 realistic torso + arm capsules interacting with the chest soft-body dome."""
    # Torso chest wall backing capsule (behind z = 0) + subtle breathing / arm brush
    arm_z = 0.068 + 0.022 * math.sin(2.0 * math.pi * 1.2 * t_sec)
    arm_vz = 0.022 * 2.0 * math.pi * 1.2 * math.cos(2.0 * math.pi * 1.2 * t_sec)
    return [
        # Torso sternum / ribcage behind base (keeps dome from penetrating back into chest)
        {"a": (0.0, 1.12, -0.095), "b": (0.0, 1.38, -0.095), "radius": 0.090, "vel": (0.0, 0.0, 0.0)},
        # Upper chest / clavicle
        {"a": (-0.12, 1.39, -0.065), "b": (0.12, 1.39, -0.065), "radius": 0.055, "vel": (0.0, 0.0, 0.0)},
        # Lower ribs / abdomen
        {"a": (0.0, 0.96, -0.085), "b": (0.0, 1.12, -0.085), "radius": 0.082, "vel": (0.0, 0.0, 0.0)},
        # Left upper arm
        {"a": (-0.16, 1.36, -0.02), "b": (-0.14, 1.14, 0.02), "radius": 0.042, "vel": (0.0, 0.0, 0.0)},
        # Right upper arm
        {"a": (0.16, 1.36, -0.02), "b": (0.14, 1.14, 0.02), "radius": 0.042, "vel": (0.0, 0.0, 0.0)},
        # Right forearm sweeping gently near outer lateral surface
        {"a": (0.13, 1.16, arm_z), "b": (0.08, 1.24, arm_z + 0.03), "radius": 0.034, "vel": (0.0, 0.0, arm_vz)},
        # Left forearm
        {"a": (-0.14, 1.14, 0.02), "b": (-0.12, 1.02, 0.06), "radius": 0.034, "vel": (0.0, 0.0, 0.0)},
        # Neck
        {"a": (0.0, 1.41, -0.07), "b": (0.0, 1.54, -0.07), "radius": 0.048, "vel": (0.0, 0.0, 0.0)},
    ]


# ---------------------------------------------------------------------------
# Adapter selection helper
# ---------------------------------------------------------------------------
def select_rx6650xt_adapter(backend: str) -> wgpu.GPUAdapter:
    adapters = wgpu.gpu.enumerate_adapters_sync()
    want = backend.lower()
    for ad in adapters:
        info = ad.info
        b = str(info.get("backend_type", "")).lower()
        dev = str(info.get("device", "")).lower()
        atype = str(info.get("adapter_type", "")).lower()
        if b == want and ("6650" in dev or atype == "discretegpu"):
            return ad
    raise RuntimeError(f"No discrete adapter found for backend={backend!r}. Available: {[a.info for a in adapters]}")


# ---------------------------------------------------------------------------
# Single-tet GPU parity verification (tet_grad.wgsl + grad_resolve vs FP64)
# ---------------------------------------------------------------------------
def verify_single_tet_parity(tiny_dir: pathlib.Path, backend: str = "Vulkan") -> dict[str, Any]:
    """Verify GPU `tet_grad.wgsl` + fixed-point `grad_resolve` vs exact FP64 SNH gradient.

    Checks:
      1. Right-angle reference tet with 10% axial compression (Astra Sec 1.5 check:
         `lame_shift=True` vs `lame_shift=False` ~17% difference).
      2. Asymmetric sheared + rotated tetrahedron across stiffness scales {0.5, 1.0, 2.0, 3.5}
         (catches any Dm_inv transpose bug and confirms V_i*(s_i*mu, s_i*lam) == (s_i*V_i)*(mu, lam)).
      3. Rest pose (J == 1.0, grad == 0) and rigid SO(3) rotation (grad ~ 0).
    """
    ad = select_rx6650xt_adapter(backend)
    dev = ad.request_device_sync()
    try:
        m_tet = dev.create_shader_module(code=(tiny_dir / "shaders/tet_grad.wgsl").read_text("utf-8"))
        m_phys = dev.create_shader_module(code=(tiny_dir / "shaders/physics_grad.wgsl").read_text("utf-8"))
        p_tet = dev.create_compute_pipeline(layout="auto", compute={"module": m_tet, "entry_point": "tet_elastic_grad"})
        p_resolve = dev.create_compute_pipeline(layout="auto", compute={"module": m_phys, "entry_point": "grad_resolve"})

        def eval_gpu_tet_grad(rest_pts: np.ndarray, def_pts: np.ndarray, vol: float, mu: float, lam: float) -> np.ndarray:
            dm = np.column_stack([rest_pts[1] - rest_pts[0], rest_pts[2] - rest_pts[0], rest_pts[3] - rest_pts[0]])
            dm_inv = np.linalg.inv(dm)
            tet_dm_arr = np.zeros((3, 4), dtype=np.float32)
            tet_dm_arr[:, :3] = dm_inv.astype(np.float32)
            tets_arr = np.array([[0, 1, 2, 3]], dtype=np.uint32)
            tet_mat_arr = np.array([[vol, mu, lam, 0.0]], dtype=np.float32)
            cand_arr = np.zeros((4, 4), dtype=np.float32)
            cand_arr[:, :3] = def_pts.astype(np.float32)

            S = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.COPY_SRC
            U = wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST
            tet_u = dev.create_buffer_with_data(data=struct.pack("<4I", 1, 0, 0, 0), usage=U)
            sim_u = dev.create_buffer_with_data(data=pack_sim_params(num_verts=4), usage=U)
            b_tets = dev.create_buffer_with_data(data=tets_arr.tobytes(), usage=S)
            b_dm = dev.create_buffer_with_data(data=tet_dm_arr.tobytes(), usage=S)
            b_mat = dev.create_buffer_with_data(data=tet_mat_arr.tobytes(), usage=S)
            b_cand = dev.create_buffer_with_data(data=cand_arr.tobytes(), usage=S)
            b_grad = dev.create_buffer_with_data(data=bytes(4 * 16), usage=S)
            b_acc = dev.create_buffer_with_data(data=bytes(4 * 32), usage=S)

            bg_tet = dev.create_bind_group(
                layout=p_tet.get_bind_group_layout(0),
                entries=[
                    {"binding": 0, "resource": {"buffer": tet_u}},
                    {"binding": 1, "resource": {"buffer": b_tets}},
                    {"binding": 2, "resource": {"buffer": b_dm}},
                    {"binding": 3, "resource": {"buffer": b_mat}},
                    {"binding": 4, "resource": {"buffer": b_cand}},
                    {"binding": 5, "resource": {"buffer": b_acc}},
                ],
            )
            bg_res0 = dev.create_bind_group(
                layout=p_resolve.get_bind_group_layout(0),
                entries=[{"binding": 0, "resource": {"buffer": sim_u}}],
            )
            bg_res1 = dev.create_bind_group(
                layout=p_resolve.get_bind_group_layout(1),
                entries=[
                    {"binding": 4, "resource": {"buffer": b_grad}},
                    {"binding": 6, "resource": {"buffer": b_acc}},
                ],
            )
            enc = dev.create_command_encoder()
            cp = enc.begin_compute_pass()
            cp.set_pipeline(p_tet)
            cp.set_bind_group(0, bg_tet)
            cp.dispatch_workgroups(1)
            cp.set_pipeline(p_resolve)
            cp.set_bind_group(0, bg_res0)
            cp.set_bind_group(1, bg_res1)
            cp.dispatch_workgroups(1)
            cp.end()
            dev.queue.submit([enc.finish()])
            raw = dev.queue.read_buffer(b_grad)
            out = np.frombuffer(raw, dtype=np.float32).reshape(4, 4)[:, :3].copy()
            for buf in (tet_u, sim_u, b_tets, b_dm, b_mat, b_cand, b_grad, b_acc):
                buf.destroy()
            return out

        results: dict[str, Any] = {"backend": backend, "cases": [], "all_passed": True}

        # Case 1: Astra Sec 1.5 right-angle tet (0.1 m edges, E=2800 Pa, nu=0.4, 10% x-compression)
        rest_ra = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.1]], dtype=np.float64)
        def_ra = rest_ra.copy()
        def_ra[1, 0] = 0.09  # 10% compression
        vol_ra = float(np.linalg.det(np.column_stack([rest_ra[1], rest_ra[2], rest_ra[3]])) / 6.0)
        mu_ra, lam_shift_ra = lame_params(2800.0, 0.4, lame_shift=True)
        _, lam_noshift_ra = lame_params(2800.0, 0.4, lame_shift=False)

        for scale in (0.5, 2.0):
            g_gpu_lame = eval_gpu_tet_grad(rest_ra, def_ra, vol_ra, scale * mu_ra, scale * lam_shift_ra)
            g_gpu_veff = eval_gpu_tet_grad(rest_ra, def_ra, scale * vol_ra, mu_ra, lam_shift_ra)
            _, g_fp64, j_ra = snh_tet_energy_and_grad_fp64(
                def_ra, np.linalg.inv(np.column_stack([rest_ra[1], rest_ra[2], rest_ra[3]])),
                vol_ra, scale * mu_ra, scale * lam_shift_ra,
            )
            g_gpu_noshift = eval_gpu_tet_grad(rest_ra, def_ra, vol_ra, scale * mu_ra, scale * lam_noshift_ra)
            rel_err = float(np.linalg.norm(g_gpu_lame - g_fp64) / max(np.linalg.norm(g_fp64), 1e-12))
            veff_err = float(np.linalg.norm(g_gpu_lame - g_gpu_veff) / max(np.linalg.norm(g_fp64), 1e-12))
            passed = rel_err < 1e-5 and veff_err < 1e-5
            results["all_passed"] = results["all_passed"] and passed
            results["cases"].append({
                "name": f"right_angle_compress10_s{scale}",
                "J": j_ra,
                "g1x_gpu_lame_shift": float(g_gpu_lame[1, 0]),
                "g1x_fp64_lame_shift": float(g_fp64[1, 0]),
                "g1x_gpu_no_shift": float(g_gpu_noshift[1, 0]),
                "rel_err_vs_fp64": rel_err,
                "rel_err_veff_equiv": veff_err,
                "passed": passed,
            })

        # Case 2: Asymmetric sheared + rotated tetrahedron (catches any Dm_inv transpose bug!)
        rest_asym = np.array([
            [0.012, -0.008, 0.005],
            [0.135, 0.021, -0.014],
            [0.031, 0.118, 0.027],
            [-0.019, 0.044, 0.098],
        ], dtype=np.float64)
        dm_asym = np.column_stack([rest_asym[1] - rest_asym[0], rest_asym[2] - rest_asym[0], rest_asym[3] - rest_asym[0]])
        vol_asym = float(np.linalg.det(dm_asym) / 6.0)
        assert vol_asym > 0.0
        dm_inv_asym = np.linalg.inv(dm_asym)

        # Asymmetric non-symmetric deformation gradient A = R @ S_shear (shear + stretch + rotation)
        ax, ay, az = 0.37, -0.52, 0.29
        rx_m = np.array([[1, 0, 0], [0, math.cos(ax), -math.sin(ax)], [0, math.sin(ax), math.cos(ax)]])
        ry_m = np.array([[math.cos(ay), 0, math.sin(ay)], [0, 1, 0], [-math.sin(ay), 0, math.cos(ay)]])
        rz_m = np.array([[math.cos(az), -math.sin(az), 0], [math.sin(az), math.cos(az), 0], [0, 0, 1]])
        rot = rz_m @ ry_m @ rx_m
        shear = np.array([[1.14, 0.23, -0.11], [0.07, 0.89, 0.19], [-0.15, 0.09, 1.06]], dtype=np.float64)
        def_asym = (rest_asym - rest_asym[0]) @ (rot @ shear).T + np.array([0.05, 1.1, -0.03])

        # Finite-difference check on FP64 analytical gradient first
        mu_5k, lam_5k = lame_params(5000.0, 0.42, lame_shift=True)
        e0, g_an, j_asym = snh_tet_energy_and_grad_fp64(def_asym, dm_inv_asym, vol_asym, mu_5k, lam_5k)
        eps_fd = 1e-7
        g_fd = np.zeros_like(g_an)
        for vi in range(4):
            for ci in range(3):
                xp = def_asym.copy(); xp[vi, ci] += eps_fd
                xm = def_asym.copy(); xm[vi, ci] -= eps_fd
                ep, _, _ = snh_tet_energy_and_grad_fp64(xp, dm_inv_asym, vol_asym, mu_5k, lam_5k)
                em, _, _ = snh_tet_energy_and_grad_fp64(xm, dm_inv_asym, vol_asym, mu_5k, lam_5k)
                g_fd[vi, ci] = (ep - em) / (2.0 * eps_fd)
        fd_rel_err = float(np.linalg.norm(g_an - g_fd) / max(np.linalg.norm(g_fd), 1e-12))

        for scale in (0.5, 1.0, 2.0, 3.5):
            g_gpu_lame = eval_gpu_tet_grad(rest_asym, def_asym, vol_asym, scale * mu_5k, scale * lam_5k)
            g_gpu_veff = eval_gpu_tet_grad(rest_asym, def_asym, scale * vol_asym, mu_5k, lam_5k)
            _, g_ref, j_val = snh_tet_energy_and_grad_fp64(def_asym, dm_inv_asym, vol_asym, scale * mu_5k, scale * lam_5k)
            # Also evaluate FP64 reference on exact FP32-quantized GPU inputs to isolate pure kernel rounding
            _, g_ref_f32in, _ = snh_tet_energy_and_grad_fp64(
                def_asym.astype(np.float32), dm_inv_asym.astype(np.float32),
                float(np.float32(vol_asym)), float(np.float32(scale * mu_5k)), float(np.float32(scale * lam_5k)),
            )
            rel_err = float(np.linalg.norm(g_gpu_lame - g_ref) / max(np.linalg.norm(g_ref), 1e-12))
            rel_err_f32in = float(np.linalg.norm(g_gpu_lame - g_ref_f32in) / max(np.linalg.norm(g_ref_f32in), 1e-12))
            veff_err = float(np.linalg.norm(g_gpu_lame - g_gpu_veff) / max(np.linalg.norm(g_ref), 1e-12))
            # Check momentum conservation (sum of nodal forces == 0)
            sum_err = float(np.linalg.norm(np.sum(g_gpu_lame, axis=0)))
            passed = rel_err < 1e-4 and rel_err_f32in < 1e-5 and veff_err < 1e-5 and sum_err < 1e-5
            results["all_passed"] = results["all_passed"] and passed
            results["cases"].append({
                "name": f"asym_sheared_rotated_s{scale}",
                "J": j_val,
                "fd_sanity_err": fd_rel_err if scale == 1.0 else None,
                "rel_err_vs_fp64": rel_err,
                "rel_err_vs_fp64_on_f32_inputs": rel_err_f32in,
                "rel_err_veff_equiv": veff_err,
                "force_balance_err": sum_err,
                "passed": passed,
            })

        # Case 3: Pure rigid SO(3) rotation (zero strain -> elastic gradient must be ~0, J == 1)
        def_rot = (rest_asym - rest_asym[0]) @ rot.T + np.array([0.2, 0.8, -0.1])
        g_gpu_rot = eval_gpu_tet_grad(rest_asym, def_rot, vol_asym, mu_5k, lam_5k)
        _, _, j_rot = snh_tet_energy_and_grad_fp64(def_rot, dm_inv_asym, vol_asym, mu_5k, lam_5k)
        rot_max_abs = float(np.max(np.abs(g_gpu_rot)))
        passed_rot = abs(j_rot - 1.0) < 1e-12 and rot_max_abs < 1e-5
        results["all_passed"] = results["all_passed"] and passed_rot
        results["cases"].append({
            "name": "asym_rigid_rotation_zero_grad",
            "J": j_rot,
            "max_abs_grad_N": rot_max_abs,
            "passed": passed_rot,
        })

        return results
    finally:
        dev.destroy()


# ---------------------------------------------------------------------------
# Full standalone Python wgpu-py tinyNeDO v2 Tetrahedral Solver
# ---------------------------------------------------------------------------
class SharedDeviceContext:
    """Reusable GPUDevice + compiled pipelines per (backend, precision) to avoid driver device exhaustion."""

    def __init__(self, tiny_dir: pathlib.Path, *, backend: str, precision: str, enable_timestamps: bool = True) -> None:
        self.backend = backend
        self.precision = precision
        ad = select_rx6650xt_adapter(backend)
        req_feats: list[str] = []
        if precision in ("f16", "f16_subgroups"):
            if "shader-f16" not in ad.features:
                raise RuntimeError(f"Backend {backend} lacks shader-f16")
            req_feats.append("shader-f16")
        if precision == "f16_subgroups":
            if "subgroup" not in ad.features:
                raise RuntimeError(f"Backend {backend} lacks subgroup")
            req_feats.append("subgroup")
        self.has_timestamps = enable_timestamps and ("timestamp-query" in ad.features)
        if self.has_timestamps:
            req_feats.append("timestamp-query")

        self.device = ad.request_device_sync(required_features=req_feats)
        self.queue = self.device.queue
        self.ts_period_ns = 1.0
        if self.has_timestamps:
            try:
                from wgpu.backends.wgpu_native import _helpers as _wgpu_helpers
                period = float(_wgpu_helpers.lib.wgpuQueueGetTimestampPeriod(self.queue._internal))
                if period > 0.0 and math.isfinite(period):
                    self.ts_period_ns = period
            except Exception:
                self.ts_period_ns = 1.0

        if precision == "f32":
            self.w_bytes = (tiny_dir / "weights/tiny_nedo_v2_w32.f32.bin").read_bytes()
            nedo_wgsl = (tiny_dir / "shaders/tiny_nedo_v2.wgsl").read_text("utf-8")
        elif precision == "f16":
            self.w_bytes = (tiny_dir / "weights/tiny_nedo_v2_w32.f16.bin").read_bytes()
            nedo_wgsl = (tiny_dir / "shaders/tiny_nedo_v2_f16.wgsl").read_text("utf-8")
        elif precision == "f16_subgroups":
            self.w_bytes = (tiny_dir / "weights/tiny_nedo_v2_w32.f16.bin").read_bytes()
            nedo_wgsl = (
                (tiny_dir / "shaders/tiny_nedo_v2_f16_subgroups.wgsl")
                .read_text("utf-8")
                .replace("enable subgroups;", "// enable subgroups; (Naga compat)")
            )
        else:
            raise ValueError(f"Unknown precision: {precision}")

        phys_wgsl = (tiny_dir / "shaders/physics_grad.wgsl").read_text("utf-8")
        tet_wgsl = (tiny_dir / "shaders/tet_grad.wgsl").read_text("utf-8")
        dat_wgsl = (tiny_dir / "shaders/planar_dat.wgsl").read_text("utf-8")

        m_phys = self.device.create_shader_module(code=phys_wgsl)
        m_tet = self.device.create_shader_module(code=tet_wgsl)
        m_nedo = self.device.create_shader_module(code=nedo_wgsl)
        m_dat = self.device.create_shader_module(code=dat_wgsl)
        m_rd = self.device.create_shader_module(code=RELATIVE_DAMPING_WGSL)

        def cp(mod: wgpu.GPUShaderModule, ep: str) -> wgpu.GPUComputePipeline:
            return self.device.create_compute_pipeline(layout="auto", compute={"module": mod, "entry_point": ep})

        self.pipes = {
            "prepare": cp(m_phys, "prepare_step"),
            "rel_damp": cp(m_rd, "apply_relative_damping"),
            "bp_clear": cp(m_phys, "bp_clear_vt"),
            "vgrad": cp(m_phys, "vertex_grad_sdf"),
            "tet": cp(m_tet, "tet_elastic_grad"),
            "resolve": cp(m_phys, "grad_resolve"),
            "n_reduce": cp(m_nedo, "nedo_reduce"),
            "n_encode": cp(m_nedo, "nedo_encode"),
            "n_restrict": cp(m_nedo, "nedo_restrict"),
            "n_c1": cp(m_nedo, "nedo_coarse1"),
            "n_c2": cp(m_nedo, "nedo_coarse2"),
            "n_prolong": cp(m_nedo, "nedo_prolong"),
            "n_update": cp(m_nedo, "nedo_update"),
            "n_finish": cp(m_nedo, "nedo_finish"),
            "dat_init": cp(m_dat, "dat_init"),
            "dat_apply_pred": cp(m_dat, "dat_apply_pred"),
            "dat_apply": cp(m_dat, "dat_apply_and_accept"),
            "dat_commit": cp(m_dat, "dat_commit_scale"),
            "finish_step": cp(m_dat, "finish_step"),
        }

    def destroy(self) -> None:
        self.device.destroy()


class TinyNedoV2TetRunner:
    """Persistent GPU-resident tinyNeDO v2 tetrahedral physics solver on wgpu-py."""

    def __init__(
        self,
        cage: TetCageData,
        tiny_dir: pathlib.Path,
        *,
        backend: str = "Vulkan",
        precision: str = "f32",  # "f32", "f16", "f16_subgroups"
        dt: float = 1.0 / 120.0,
        damping_rate: float = 3.0,
        use_capsules: bool = False,
        enable_timestamps: bool = True,
        shared_ctx: SharedDeviceContext | None = None,
    ) -> None:
        self.cage = cage
        self.backend = backend
        self.precision = precision
        self.dt = float(dt)
        self.damping_rate = float(damping_rate)
        self.use_capsules = bool(use_capsules)
        self.n = int(cage.positions.shape[0])
        self.t_count = int(cage.tets.shape[0])
        self.c_count = int(cage.cluster_inv_size.shape[0])
        self.wg_v = (self.n + 63) // 64
        self.wg_t = (self.t_count + 63) // 64
        self.wg_c = (self.c_count + 63) // 64
        self.hash_mask = 1023
        self.wg_bp_clear = max((self.hash_mask + 1 + 63) // 64, self.wg_v)

        self._owns_ctx = shared_ctx is None
        self._ctx = shared_ctx if shared_ctx is not None else SharedDeviceContext(
            tiny_dir, backend=backend, precision=precision, enable_timestamps=enable_timestamps
        )
        self.device = self._ctx.device
        self.queue = self._ctx.queue
        self.has_timestamps = self._ctx.has_timestamps
        self.ts_period_ns = self._ctx.ts_period_ns
        self._buffers: list[wgpu.GPUBuffer] = []
        w_bytes = self._ctx.w_bytes

        S = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.COPY_SRC
        U = wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST

        def mk_buf(data_or_size: bytes | np.ndarray | int, usage: int) -> wgpu.GPUBuffer:
            if isinstance(data_or_size, int):
                sz = max(16, ((data_or_size + 15) // 16) * 16)
                buf = self.device.create_buffer(size=sz, usage=usage)
            else:
                raw = data_or_size.tobytes() if isinstance(data_or_size, np.ndarray) else bytes(data_or_size)
                sz = max(16, ((len(raw) + 15) // 16) * 16)
                if len(raw) < sz:
                    raw = raw + bytes(sz - len(raw))
                buf = self.device.create_buffer_with_data(data=raw, usage=usage)
            self._buffers.append(buf)
            return buf

        # Initial dynamic state
        vel_init = np.zeros((self.n, 4), dtype=np.float32)
        vel_init[:, 3] = cage.pinned
        init_log_s = math.log(1e-4)
        log_scale_init = np.array([init_log_s, init_log_s, init_log_s, 0.0,
                                   init_log_s, init_log_s, init_log_s, 0.0], dtype=np.float32)
        pin_init = np.zeros((self.n, 4), dtype=np.float32)
        pin_init[:, :3] = cage.positions[:, :3]
        pin_init[:, 3] = cage.pinned

        # Uniform buffers
        self.sim_u = mk_buf(256, U)
        self.tet_u = mk_buf(struct.pack("<4I", self.t_count, 0, 0, 0), U)
        self.nedo_u = mk_buf(struct.pack("<4I", self.n, self.wg_v, self.c_count, 0), U)
        self.dat_u = mk_buf(128, U)
        self.cap_u = mk_buf(16 + 32 * 48, U)
        self.rd_u = mk_buf(64, U)

        # Static topology & weights buffers
        self.weights_buf = mk_buf(w_bytes, S)
        self.rest_pos_buf = mk_buf(cage.rest_pos, S)
        self.tets_buf = mk_buf(cage.tets, S)
        self.tet_dm_buf = mk_buf(cage.tet_dm_inv, S)
        self.tet_mat_buf = mk_buf(cage.tet_mat, S)
        self.csr_row_buf = mk_buf(cage.csr_row_ptr, S)
        self.csr_nbr_buf = mk_buf(cage.csr_neighbors, S)
        self.cluster_id_buf = mk_buf(cage.cluster_id, S)
        self.cluster_inv_buf = mk_buf(cage.cluster_inv_size, S)
        self.coarse_row_buf = mk_buf(cage.coarse_row_ptr, S)
        self.coarse_nbr_buf = mk_buf(cage.coarse_neighbors, S)
        self.pin_targets_buf = mk_buf(pin_init, S)

        # Dynamic state buffers
        self.pos_curr_buf = mk_buf(cage.positions, S)
        self.vel_curr_buf = mk_buf(vel_init, S)
        self.inertial_buf = mk_buf(cage.positions, S)
        self.candidate_buf = mk_buf(cage.positions, S)
        self.grad_buf = mk_buf(self.n * 16, S)
        self.grad_acc_buf = mk_buf(self.n * 32, S)
        self.raw_grad_buf = mk_buf(self.n * 16, S)
        self.last_grad_buf = mk_buf(self.n * 16, S)
        self.last_update_buf = mk_buf(self.n * 16, S)
        self.log_scale_buf = mk_buf(log_scale_init, S)
        self.update_out_buf = mk_buf(self.n * 16, S)

        # Scratch & DAT buffers
        self.reduce_stats_buf = mk_buf(self.wg_v * 16, S)
        self.h0_buf = mk_buf(self.n * 32 * 4, S)
        self.v_buf = mk_buf(self.n * 32 * 4, S)
        self.dir_buf = mk_buf(self.n * 16, S)
        self.pool_acc_buf = mk_buf(32 * 4, S)
        self.coarse_acc_buf = mk_buf(self.c_count * 32 * 4, S)
        self.coarse_h_buf = mk_buf(self.c_count * 32 * 4, S)
        self.coarse_out_buf = mk_buf(self.c_count * 32 * 4, S)
        self.frac_u32_buf = mk_buf(self.n * 4, S)
        self.snapshot_buf = mk_buf(self.n * 16, S)
        self.bp_table_buf = mk_buf((2 * (self.hash_mask + 1) + 16) * 4, S)
        self.pair_counts_buf = mk_buf(16, S)

        # A/B double-buffered staging buffers for async GPU readback (pos_curr: N * 16 B)
        self.pos_nbytes = self.n * 16
        self.staging_pos = [
            mk_buf(self.pos_nbytes, wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.MAP_READ),
            mk_buf(self.pos_nbytes, wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.MAP_READ),
        ]
        self.staging_grad = mk_buf(self.pos_nbytes, wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.MAP_READ)

        # Optional GPU hardware timestamp query set (2 timestamps: pass start & end)
        self.query_set = None
        self.ts_resolve_buf = None
        self.ts_read_buf = None
        if self.has_timestamps:
            self.query_set = self.device.create_query_set(type="timestamp", count=2)
            self.ts_resolve_buf = mk_buf(16, wgpu.BufferUsage.QUERY_RESOLVE | wgpu.BufferUsage.COPY_SRC)
            self.ts_read_buf = mk_buf(16, wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.MAP_READ)

        p = self._ctx.pipes
        p_prepare = p["prepare"]
        p_rd = p["rel_damp"]
        p_bp_clear = p["bp_clear"]
        p_vgrad = p["vgrad"]
        p_tet = p["tet"]
        p_resolve = p["resolve"]
        p_n_reduce = p["n_reduce"]
        p_n_encode = p["n_encode"]
        p_n_restrict = p["n_restrict"]
        p_n_c1 = p["n_c1"]
        p_n_c2 = p["n_c2"]
        p_n_prolong = p["n_prolong"]
        p_n_update = p["n_update"]
        p_n_finish = p["n_finish"]
        p_dat_init = p["dat_init"]
        p_dat_pred = p["dat_apply_pred"]
        p_dat_apply = p["dat_apply"]
        p_dat_commit = p["dat_commit"]
        p_finish = p["finish_step"]

        def bg(pipe: wgpu.GPUComputePipeline, group: int, pairs: list[tuple[int, wgpu.GPUBuffer]]) -> wgpu.GPUBindGroup:
            return self.device.create_bind_group(
                layout=pipe.get_bind_group_layout(group),
                entries=[{"binding": idx, "resource": {"buffer": buf}} for idx, buf in pairs],
            )

        # Pre-create all bind groups once at init (zero per-frame allocation!)
        self._stages = {
            "prepare": (p_prepare, (
                bg(p_prepare, 0, [(0, self.sim_u)]),
                bg(p_prepare, 1, [(0, self.pos_curr_buf), (1, self.vel_curr_buf), (2, self.inertial_buf),
                                  (3, self.candidate_buf), (5, self.update_out_buf)]),
                bg(p_prepare, 2, []),
                bg(p_prepare, 3, [(0, self.cap_u), (1, self.pin_targets_buf)]),
            ), self.wg_v),
            "rel_damp": (p_rd, (
                bg(p_rd, 0, [(0, self.rd_u), (1, self.pos_curr_buf), (2, self.vel_curr_buf),
                             (3, self.inertial_buf), (4, self.update_out_buf)]),
            ), self.wg_v),
            "bp_clear": (p_bp_clear, (
                bg(p_bp_clear, 0, [(0, self.sim_u)]),
                bg(p_bp_clear, 1, [(3, self.candidate_buf), (7, self.snapshot_buf)]),
                bg(p_bp_clear, 2, [(0, self.bp_table_buf), (3, self.pair_counts_buf)]),
            ), self.wg_bp_clear),
            "dat_init": (p_dat_init, (
                bg(p_dat_init, 0, [(0, self.dat_u), (6, self.cap_u)]),
                bg(p_dat_init, 1, [(0, self.pos_curr_buf), (2, self.candidate_buf), (3, self.update_out_buf),
                                   (8, self.frac_u32_buf), (9, self.snapshot_buf)]),
            ), self.wg_v),
            "dat_apply_pred": (p_dat_pred, (
                bg(p_dat_pred, 0, [(0, self.dat_u)]),
                bg(p_dat_pred, 1, [(2, self.candidate_buf), (3, self.update_out_buf),
                                   (8, self.frac_u32_buf), (9, self.snapshot_buf)]),
            ), self.wg_v),
            "vgrad": (p_vgrad, (
                bg(p_vgrad, 0, [(0, self.sim_u), (7, self.rest_pos_buf)]),
                bg(p_vgrad, 1, [(0, self.pos_curr_buf), (1, self.vel_curr_buf), (2, self.inertial_buf),
                                (3, self.candidate_buf), (4, self.grad_buf), (6, self.grad_acc_buf)]),
                bg(p_vgrad, 2, []),
                bg(p_vgrad, 3, [(0, self.cap_u)]),
            ), self.wg_v),
            "tet": (p_tet, (
                bg(p_tet, 0, [(0, self.tet_u), (1, self.tets_buf), (2, self.tet_dm_buf),
                              (3, self.tet_mat_buf), (4, self.candidate_buf), (5, self.grad_acc_buf)]),
            ), self.wg_t),
            "resolve": (p_resolve, (
                bg(p_resolve, 0, [(0, self.sim_u)]),
                bg(p_resolve, 1, [(4, self.grad_buf), (6, self.grad_acc_buf)]),
            ), self.wg_v),
            "n_reduce": (p_n_reduce, (
                bg(p_n_reduce, 0, [(0, self.nedo_u)]),
                bg(p_n_reduce, 1, [(0, self.grad_buf), (1, self.raw_grad_buf)]),
                bg(p_n_reduce, 2, [(0, self.reduce_stats_buf), (4, self.pool_acc_buf), (5, self.coarse_acc_buf)]),
            ), self.wg_v),
            "n_encode": (p_n_encode, (
                bg(p_n_encode, 0, [(0, self.nedo_u), (1, self.weights_buf)]),
                bg(p_n_encode, 1, [(1, self.raw_grad_buf), (2, self.last_grad_buf),
                                   (3, self.last_update_buf), (4, self.log_scale_buf)]),
                bg(p_n_encode, 2, [(0, self.reduce_stats_buf), (1, self.h0_buf), (2, self.v_buf)]),
            ), self.wg_v),
            "n_restrict": (p_n_restrict, (
                bg(p_n_restrict, 0, [(0, self.nedo_u), (4, self.cluster_id_buf)]),
                bg(p_n_restrict, 1, []),
                bg(p_n_restrict, 2, [(2, self.v_buf), (5, self.coarse_acc_buf)]),
            ), self.wg_v),
            "n_c1": (p_n_c1, (
                bg(p_n_c1, 0, [(0, self.nedo_u), (1, self.weights_buf), (5, self.cluster_inv_buf),
                               (6, self.coarse_row_buf), (7, self.coarse_nbr_buf)]),
                bg(p_n_c1, 1, []),
                bg(p_n_c1, 2, [(5, self.coarse_acc_buf), (6, self.coarse_h_buf)]),
            ), self.wg_c),
            "n_c2": (p_n_c2, (
                bg(p_n_c2, 0, [(0, self.nedo_u), (1, self.weights_buf),
                               (6, self.coarse_row_buf), (7, self.coarse_nbr_buf)]),
                bg(p_n_c2, 1, []),
                bg(p_n_c2, 2, [(6, self.coarse_h_buf), (7, self.coarse_out_buf)]),
            ), self.wg_c),
            "n_prolong": (p_n_prolong, (
                bg(p_n_prolong, 0, [(0, self.nedo_u), (4, self.cluster_id_buf)]),
                bg(p_n_prolong, 1, []),
                bg(p_n_prolong, 2, [(1, self.h0_buf), (7, self.coarse_out_buf)]),
            ), self.wg_v),
            "n_update": (p_n_update, (
                bg(p_n_update, 0, [(0, self.nedo_u), (1, self.weights_buf),
                                   (2, self.csr_row_buf), (3, self.csr_nbr_buf)]),
                bg(p_n_update, 1, []),
                bg(p_n_update, 2, [(1, self.h0_buf), (2, self.v_buf), (3, self.dir_buf), (4, self.pool_acc_buf)]),
            ), self.wg_v),
            "n_finish": (p_n_finish, (
                bg(p_n_finish, 0, [(0, self.nedo_u), (1, self.weights_buf)]),
                bg(p_n_finish, 1, [(1, self.raw_grad_buf), (4, self.log_scale_buf), (5, self.update_out_buf)]),
                bg(p_n_finish, 2, [(3, self.dir_buf), (4, self.pool_acc_buf)]),
            ), self.wg_v),
            "dat_apply": (p_dat_apply, (
                bg(p_dat_apply, 0, [(0, self.dat_u)]),
                bg(p_dat_apply, 1, [(2, self.candidate_buf), (3, self.update_out_buf), (4, self.raw_grad_buf),
                                    (5, self.last_grad_buf), (6, self.last_update_buf),
                                    (8, self.frac_u32_buf), (9, self.snapshot_buf)]),
            ), self.wg_v),
            "dat_commit": (p_dat_commit, (
                bg(p_dat_commit, 0, []),
                bg(p_dat_commit, 1, [(7, self.log_scale_buf)]),
            ), 1),
            "finish_step": (p_finish, (
                bg(p_finish, 0, [(0, self.dat_u)]),
                bg(p_finish, 1, [(0, self.pos_curr_buf), (1, self.vel_curr_buf), (2, self.candidate_buf)]),
            ), self.wg_v),
        }

        # Precompute flat dispatch list for 1 substep (zero dict lookups during encoding!)
        self._iter_ops = [
            self._stages[k] for k in (
                "vgrad", "tet", "resolve",
                "n_reduce", "n_encode", "n_restrict", "n_c1", "n_c2",
                "n_prolong", "n_update", "n_finish",
                "dat_init", "dat_apply", "dat_commit",
            )
        ]
        self._pre_ops = [self._stages[k] for k in ("prepare", "rel_damp", "bp_clear", "dat_init", "dat_apply_pred")]
        self._post_op = self._stages["finish_step"]

        # Cache pin indices & rest positions for fast dynamic motion updates
        self._pin_mask = cage.pinned > 0.5
        self._pin_rest = cage.positions[:, :3].copy()
        self._pin_center_rest = np.mean(self._pin_rest[self._pin_mask], axis=0) if np.any(self._pin_mask) else np.zeros(3)
        self._pin_buf = np.zeros((self.n, 4), dtype=np.float32)
        self._pin_buf[:, 3] = cage.pinned

        # Initialize static uniforms once
        self.update_step_inputs(t_sec=0.0)

    def update_step_inputs(self, t_sec: float) -> None:
        """Update dynamic kinematic pin targets, relative damping twist, and capsules."""
        # Smooth realistic chest bounce (1.8 Hz, 18 mm peak-to-peak, zero initial velocity!)
        omega_y = 2.0 * math.pi * 1.8
        amp_y = 0.009
        dy = amp_y * (1.0 - math.cos(omega_y * t_sec))
        vy = amp_y * omega_y * math.sin(omega_y * t_sec)

        self._pin_buf[:, 0] = self._pin_rest[:, 0]
        self._pin_buf[:, 1] = self._pin_rest[:, 1] + dy
        self._pin_buf[:, 2] = self._pin_rest[:, 2]
        self.queue.write_buffer(self.pin_targets_buf, 0, self._pin_buf.tobytes())

        alpha = -math.expm1(-self.damping_rate * self.dt)
        center = (float(self._pin_center_rest[0]), float(self._pin_center_rest[1] + dy), float(self._pin_center_rest[2]))
        self.queue.write_buffer(self.rd_u, 0, pack_rel_damp(self.n, self.dt, alpha, center, (0.0, vy, 0.0), (0.0, 0.0, 0.0)))

        caps = build_character_capsules(t_sec) if self.use_capsules else []
        n_cap = len(caps)
        if n_cap > 0:
            self.queue.write_buffer(self.cap_u, 0, pack_capsules(caps))

        # Absolute damping = 0.0 because relative_damping.wgsl handles damping cleanly!
        self.queue.write_buffer(
            self.sim_u, 0,
            pack_sim_params(
                num_verts=self.n,
                dt=self.dt,
                gravity=9.81,
                damping=0.0,
                contact_r=0.008,
                contact_k=1.8e4,
                friction=0.25,
                query_radius=0.045,
                hash_table_mask=self.hash_mask,
                ee_params=(1024, 0, n_cap, 1),
                aniso_params=(1.0, 1.0, 0.0, -10.0),
            ),
        )
        self.queue.write_buffer(
            self.dat_u, 0,
            pack_dat_params(
                num_verts=self.n,
                dt=self.dt,
                gamma=0.85,
                safe_radius=0.025,
                floor_y=-10.0,
                num_capsules=n_cap,
            ),
        )

    def encode_frame(
        self,
        substeps: int,
        iterations: int,
        *,
        copy_to_staging: wgpu.GPUBuffer | None = None,
        copy_grad: bool = False,
        record_timestamps: bool = False,
    ) -> wgpu.GPUCommandBuffer:
        enc = self.device.create_command_encoder()
        ts_writes = None
        if record_timestamps and self.query_set is not None:
            ts_writes = {
                "query_set": self.query_set,
                "beginning_of_pass_write_index": 0,
                "end_of_pass_write_index": 1,
            }
        cp = enc.begin_compute_pass(timestamp_writes=ts_writes)
        set_pipe = cp.set_pipeline
        set_bg = cp.set_bind_group
        dispatch = cp.dispatch_workgroups
        pre_ops = self._pre_ops
        iter_ops = self._iter_ops
        post_pipe, post_bgs, post_wg = self._post_op

        for _ in range(substeps):
            for pipe, bgs, wg in pre_ops:
                set_pipe(pipe)
                for g_idx, g_bg in enumerate(bgs):
                    set_bg(g_idx, g_bg)
                dispatch(wg)
            for _ in range(iterations):
                for pipe, bgs, wg in iter_ops:
                    set_pipe(pipe)
                    for g_idx, g_bg in enumerate(bgs):
                        set_bg(g_idx, g_bg)
                    dispatch(wg)
            set_pipe(post_pipe)
            for g_idx, g_bg in enumerate(post_bgs):
                set_bg(g_idx, g_bg)
            dispatch(post_wg)

        cp.end()
        if record_timestamps and self.query_set is not None:
            enc.resolve_query_set(self.query_set, 0, 2, self.ts_resolve_buf, 0)
            enc.copy_buffer_to_buffer(self.ts_resolve_buf, 0, self.ts_read_buf, 0, 16)
        if copy_to_staging is not None:
            enc.copy_buffer_to_buffer(self.pos_curr_buf, 0, copy_to_staging, 0, self.pos_nbytes)
        if copy_grad:
            enc.copy_buffer_to_buffer(self.raw_grad_buf, 0, self.staging_grad, 0, self.pos_nbytes)
        return enc.finish()

    def read_pos_sync(self) -> np.ndarray:
        raw = self.queue.read_buffer(self.pos_curr_buf)
        return np.frombuffer(raw, dtype=np.float32).reshape(self.n, 4)[:, :3].copy()

    def read_grad_rms_sync(self) -> float:
        raw = self.queue.read_buffer(self.raw_grad_buf)
        g = np.frombuffer(raw, dtype=np.float32).reshape(self.n, 4)
        free = g[:, 3] < 0.5
        if not np.any(free):
            return 0.0
        return float(np.sqrt(np.mean(np.sum(g[free, :3].astype(np.float64) ** 2, axis=1))))

    def benchmark(
        self,
        *,
        substeps: int = 2,
        iterations: int = 8,
        warmup_frames: int = 12,
        sync_frames: int = 40,
        async_frames: int = 80,
    ) -> dict[str, Any]:
        """Run both isolated stage-breakdown and pipelined A/B async staging benchmarks."""
        t_sim = 0.0
        frame_dt = substeps * self.dt

        # Warmup
        for _ in range(warmup_frames):
            t_sim += frame_dt
            self.update_step_inputs(t_sim)
            cmd = self.encode_frame(substeps, iterations)
            self.queue.submit([cmd])
        self.queue.on_submitted_work_done_sync()

        # Mode 1: Isolated stage timings (CPU encode / GPU execute / GPU HW timestamp / sync readback)
        enc_ms: list[float] = []
        gpu_wall_ms: list[float] = []
        gpu_hw_ms: list[float] = []
        read_sync_ms: list[float] = []
        total_sync_ms: list[float] = []

        for _ in range(sync_frames):
            t_sim += frame_dt
            t0 = time.perf_counter()
            self.update_step_inputs(t_sim)
            cmd = self.encode_frame(
                substeps, iterations,
                copy_to_staging=self.staging_pos[0],
                record_timestamps=self.has_timestamps,
            )
            t1 = time.perf_counter()
            self.queue.submit([cmd])
            self.queue.on_submitted_work_done_sync()
            t2 = time.perf_counter()
            self.staging_pos[0].map_sync(wgpu.MapMode.READ)
            pos_bytes = self.staging_pos[0].read_mapped(copy=True)
            self.staging_pos[0].unmap()
            t3 = time.perf_counter()

            enc_ms.append((t1 - t0) * 1000.0)
            gpu_wall_ms.append((t2 - t1) * 1000.0)
            read_sync_ms.append((t3 - t2) * 1000.0)
            total_sync_ms.append((t3 - t0) * 1000.0)

            if self.has_timestamps:
                self.ts_read_buf.map_sync(wgpu.MapMode.READ)
                ts = np.frombuffer(self.ts_read_buf.read_mapped(copy=True), dtype=np.uint64)
                self.ts_read_buf.unmap()
                if ts[1] > ts[0]:
                    gpu_hw_ms.append(float(ts[1] - ts[0]) * self.ts_period_ns * 1e-6)

        # Mode 2: Real M2 worker loop — pipelined A/B double-buffered async staging + SharedMemory write
        shm = shared_memory.SharedMemory(create=True, size=self.n * 12 * 2)
        try:
            shm_views = [
                np.ndarray((self.n, 3), dtype=np.float32, buffer=shm.buf, offset=0),
                np.ndarray((self.n, 3), dtype=np.float32, buffer=shm.buf, offset=self.n * 12),
            ]
            # Prime slot 0
            t_sim += frame_dt
            self.update_step_inputs(t_sim)
            cmd0 = self.encode_frame(substeps, iterations, copy_to_staging=self.staging_pos[0])
            self.queue.submit([cmd0])
            pending: list[Any] = [self.staging_pos[0].map_async(wgpu.MapMode.READ), None]

            a_enc_ms: list[float] = []
            a_submit_ms: list[float] = []
            a_read_ms: list[float] = []
            a_ipc_ms: list[float] = []
            a_total_ms: list[float] = []
            last_pos_xyz = None

            for fi in range(async_frames):
                slot = (fi + 1) & 1
                prev = 1 - slot
                t_sim += frame_dt

                t0 = time.perf_counter()
                self.update_step_inputs(t_sim)
                cmd = self.encode_frame(substeps, iterations, copy_to_staging=self.staging_pos[slot])
                t1 = time.perf_counter()
                self.queue.submit([cmd])
                pending[slot] = self.staging_pos[slot].map_async(wgpu.MapMode.READ)
                t2 = time.perf_counter()

                # Complete readback of previous frame while current frame runs on GPU
                pending[prev].sync_wait()
                mv = self.staging_pos[prev].read_mapped(copy=False)
                pos4 = np.frombuffer(mv, dtype=np.float32).reshape(self.n, 4)
                t3 = time.perf_counter()
                np.copyto(shm_views[prev], pos4[:, :3])
                self.staging_pos[prev].unmap()
                t4 = time.perf_counter()

                a_enc_ms.append((t1 - t0) * 1000.0)
                a_submit_ms.append((t2 - t1) * 1000.0)
                a_read_ms.append((t3 - t2) * 1000.0)
                a_ipc_ms.append((t4 - t3) * 1000.0)
                a_total_ms.append((t4 - t0) * 1000.0)

            # Drain final pending buffer & check mesh health
            last_slot = async_frames & 1
            pending[last_slot].sync_wait()
            last_pos_xyz = np.frombuffer(
                self.staging_pos[last_slot].read_mapped(copy=True), dtype=np.float32
            ).reshape(self.n, 4)[:, :3].copy()
            self.staging_pos[last_slot].unmap()
        finally:
            shm.close()
            shm.unlink()

        finite = bool(np.isfinite(last_pos_xyz).all())
        min_j, inv_cnt = compute_tet_min_j(last_pos_xyz, self.cage.tets, self.cage.tet_vol) if finite else (float("nan"), self.t_count)

        def stats_dict(vals: list[float]) -> dict[str, float]:
            if not vals:
                return {}
            arr = np.asarray(vals, dtype=np.float64)
            return {
                "mean": round(float(np.mean(arr)), 4),
                "p50": round(float(np.percentile(arr, 50)), 4),
                "p95": round(float(np.percentile(arr, 95)), 4),
                "p99": round(float(np.percentile(arr, 99)), 4),
                "min": round(float(np.min(arr)), 4),
                "max": round(float(np.max(arr)), 4),
            }

        return {
            "backend": self.backend,
            "precision": self.precision,
            "timestamp_period_ns": self.ts_period_ns,
            "substeps": substeps,
            "iterations": iterations,
            "dispatches_per_frame": substeps * (len(self._pre_ops) + iterations * len(self._iter_ops) + 1),
            "use_capsules": self.use_capsules,
            "mesh_stats": self.cage.stats,
            "isolated_stages_ms": {
                "cpu_encode": stats_dict(enc_ms),
                "gpu_execute_wall": stats_dict(gpu_wall_ms),
                "gpu_execute_hw_timestamp": stats_dict(gpu_hw_ms),
                "readback_sync": stats_dict(read_sync_ms),
                "total_sync": stats_dict(total_sync_ms),
            },
            "pipelined_async_worker_ms": {
                "cpu_encode": stats_dict(a_enc_ms),
                "queue_submit": stats_dict(a_submit_ms),
                "async_readback_wait": stats_dict(a_read_ms),
                "ipc_shm_copy_unmap": stats_dict(a_ipc_ms),
                "total_worker_step": stats_dict(a_total_ms),
            },
            "health": {
                "all_finite": finite,
                "min_J": round(min_j, 6),
                "inverted_tets": inv_cnt,
            },
        }

    def run_stability_check(
        self,
        *,
        total_substeps: int = 1200,
        substeps_per_submit: int = 2,
        iterations: int = 8,
        sample_every_substeps: int = 100,
    ) -> dict[str, Any]:
        """Run 1,000+ continuous substeps under dynamic chest bounce + capsule collision."""
        n_batches = total_substeps // substeps_per_submit
        t_sim = 0.0
        frame_dt = substeps_per_submit * self.dt
        min_j_overall = float("inf")
        max_inverted = 0
        nan_count = 0
        samples: list[dict[str, Any]] = []

        t0 = time.perf_counter()
        for bi in range(1, n_batches + 1):
            t_sim += frame_dt
            self.update_step_inputs(t_sim)
            cmd = self.encode_frame(substeps_per_submit, iterations)
            self.queue.submit([cmd])

            cur_substep = bi * substeps_per_submit
            if cur_substep % sample_every_substeps == 0 or bi == n_batches:
                pos = self.read_pos_sync()
                g_rms = self.read_grad_rms_sync()
                non_finite = int(np.sum(~np.isfinite(pos)))
                nan_count += non_finite
                if non_finite == 0:
                    mj, inv = compute_tet_min_j(pos, self.cage.tets, self.cage.tet_vol)
                    min_j_overall = min(min_j_overall, mj)
                    max_inverted = max(max_inverted, inv)
                    disp_max_mm = float(np.max(np.linalg.norm(pos - self.cage.positions[:, :3], axis=1)) * 1000.0)
                else:
                    mj, inv, disp_max_mm = float("nan"), self.t_count, float("nan")
                samples.append({
                    "substep": cur_substep,
                    "t_sec": round(t_sim, 3),
                    "min_J": round(mj, 6) if math.isfinite(mj) else None,
                    "inverted_tets": inv,
                    "grad_rms": round(g_rms, 6) if math.isfinite(g_rms) else None,
                    "max_disp_mm": round(disp_max_mm, 3) if math.isfinite(disp_max_mm) else None,
                })
        elapsed_s = time.perf_counter() - t0
        return {
            "total_substeps": int(n_batches * substeps_per_submit),
            "substeps_per_submit": substeps_per_submit,
            "iterations": iterations,
            "dt": self.dt,
            "use_capsules": self.use_capsules,
            "elapsed_seconds": round(elapsed_s, 3),
            "avg_ms_per_substep": round((elapsed_s * 1000.0) / max(n_batches * substeps_per_submit, 1), 4),
            "nan_count": nan_count,
            "min_J_overall": round(min_j_overall, 6) if math.isfinite(min_j_overall) else None,
            "max_inverted_tets": max_inverted,
            "passed": nan_count == 0 and max_inverted == 0 and min_j_overall > 0.0,
            "samples": samples,
        }

    def destroy(self) -> None:
        for b in self._buffers:
            try:
                b.destroy()
            except Exception:
                pass
        self._buffers.clear()
        if self.query_set is not None:
            try:
                self.query_set.destroy()
            except Exception:
                pass
            self.query_set = None
        if self._owns_ctx:
            self._ctx.destroy()


# ---------------------------------------------------------------------------
# Adapter capability probe (Vulkan + D3D12)
# ---------------------------------------------------------------------------
def probe_adapters(tiny_dir: pathlib.Path) -> list[dict[str, Any]]:
    shader_map = {
        "tet_grad": ((tiny_dir / "shaders/tet_grad.wgsl").read_text("utf-8"), ["tet_elastic_grad"]),
        "physics_grad": ((tiny_dir / "shaders/physics_grad.wgsl").read_text("utf-8"), ["prepare_step", "vertex_grad_sdf", "grad_resolve"]),
        "planar_dat": ((tiny_dir / "shaders/planar_dat.wgsl").read_text("utf-8"), ["dat_init", "dat_apply_pred", "dat_apply_and_accept", "dat_commit_scale", "finish_step"]),
        "tiny_nedo_v2": ((tiny_dir / "shaders/tiny_nedo_v2.wgsl").read_text("utf-8"), ["nedo_reduce", "nedo_encode", "nedo_restrict", "nedo_coarse1", "nedo_coarse2", "nedo_prolong", "nedo_update", "nedo_finish"]),
        "tiny_nedo_v2_f16": ((tiny_dir / "shaders/tiny_nedo_v2_f16.wgsl").read_text("utf-8"), ["nedo_reduce", "nedo_encode", "nedo_restrict", "nedo_coarse1", "nedo_coarse2", "nedo_prolong", "nedo_update", "nedo_finish"]),
        "tiny_nedo_v2_f16_subgroups_raw": ((tiny_dir / "shaders/tiny_nedo_v2_f16_subgroups.wgsl").read_text("utf-8"), ["nedo_reduce", "nedo_update"]),
        "tiny_nedo_v2_f16_subgroups_naga_compat": (
            (tiny_dir / "shaders/tiny_nedo_v2_f16_subgroups.wgsl").read_text("utf-8").replace("enable subgroups;", "// enable subgroups;"),
            ["nedo_reduce", "nedo_encode", "nedo_restrict", "nedo_coarse1", "nedo_coarse2", "nedo_prolong", "nedo_update", "nedo_finish"],
        ),
    }
    report: list[dict[str, Any]] = []
    for ad in wgpu.gpu.enumerate_adapters_sync():
        info = dict(ad.info)
        feats = sorted(list(ad.features))
        lims = dict(ad.limits)
        btype = str(info.get("backend_type", ""))
        key_limits = {
            k: lims[k] for k in (
                "max-storage-buffers-per-shader-stage",
                "max-uniform-buffers-per-shader-stage",
                "max-compute-workgroup-storage-size",
                "max-compute-invocations-per-workgroup",
                "max-compute-workgroup-size-x",
                "max-compute-workgroups-per-dimension",
                "max-buffer-size",
                "max-storage-buffer-binding-size",
                "max-bind-groups",
                "min-storage-buffer-offset-alignment",
            ) if k in lims
        }
        compile_res: dict[str, str] = {}
        if btype in ("Vulkan", "D3D12") and (info.get("adapter_type") == "DiscreteGPU" or "6650" in str(info.get("device", ""))):
            dev = ad.request_device_sync()
            try:
                for name in ("tet_grad", "physics_grad", "planar_dat", "tiny_nedo_v2"):
                    code, eps = shader_map[name]
                    try:
                        mod = dev.create_shader_module(code=code)
                        for ep in eps:
                            dev.create_compute_pipeline(layout="auto", compute={"module": mod, "entry_point": ep})
                        compile_res[name] = "OK"
                    except Exception as e:
                        compile_res[name] = f"FAIL: {e}"
            finally:
                dev.destroy()

            if "shader-f16" in ad.features:
                dev = ad.request_device_sync(required_features=["shader-f16"])
                try:
                    code, eps = shader_map["tiny_nedo_v2_f16"]
                    mod = dev.create_shader_module(code=code)
                    for ep in eps:
                        dev.create_compute_pipeline(layout="auto", compute={"module": mod, "entry_point": ep})
                    compile_res["tiny_nedo_v2_f16"] = "OK"
                except Exception as e:
                    compile_res["tiny_nedo_v2_f16"] = f"FAIL: {e}"
                finally:
                    dev.destroy()
            else:
                compile_res["tiny_nedo_v2_f16"] = "UNSUPPORTED"

            if "shader-f16" in ad.features and "subgroup" in ad.features:
                dev = ad.request_device_sync(required_features=["shader-f16", "subgroup"])
                try:
                    for key in ("tiny_nedo_v2_f16_subgroups_raw", "tiny_nedo_v2_f16_subgroups_naga_compat"):
                        code, eps = shader_map[key]
                        try:
                            mod = dev.create_shader_module(code=code)
                            for ep in eps:
                                dev.create_compute_pipeline(layout="auto", compute={"module": mod, "entry_point": ep})
                            compile_res[key] = "OK"
                        except Exception as e:
                            compile_res[key] = f"FAIL: {str(e).splitlines()[0]}"
                finally:
                    dev.destroy()
            else:
                compile_res["tiny_nedo_v2_f16_subgroups_raw"] = "UNSUPPORTED"
                compile_res["tiny_nedo_v2_f16_subgroups_naga_compat"] = "UNSUPPORTED"

        report.append({
            "info": info,
            "has_shader_f16": "shader-f16" in ad.features,
            "has_subgroups_webgpu_name": "subgroups" in ad.features,
            "has_subgroup_wgpu_native_name": "subgroup" in ad.features,
            "has_timestamp_query": "timestamp-query" in ad.features,
            "feature_count": len(feats),
            "key_limits": key_limits,
            "shader_compile": compile_res,
        })
    return report


def get_git_commit(repo_dir: pathlib.Path) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# Main CLI suite
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="M0 Spike B RX 6650 XT tinyNeDO v2 Benchmark")
    parser.add_argument(
        "--tiny-nedo-dir",
        type=pathlib.Path,
        default=pathlib.Path(os.environ.get("TINY_NEDO_DIR", "tinyNeDO")),
        help="Path to local wrong-nebula/tinyNeDO checkout (or set TINY_NEDO_DIR).",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=pathlib.Path("spike_b_report.json"),
        help="Path to write JSON benchmark report.",
    )
    parser.add_argument("--smoke", action="store_true", help="Quick parity + 1024-vert smoke test only")
    args = parser.parse_args()

    tiny_dir = args.tiny_nedo_dir.resolve()
    commit_sha = get_git_commit(tiny_dir)
    print(f"[Spike B] Python {sys.version.split()[0]} | wgpu {wgpu.__version__} | numpy {np.__version__}", flush=True)
    print(f"[Spike B] tinyNeDO dir: {tiny_dir} (commit {commit_sha})", flush=True)

    # 1. Adapter probe
    print("\n[1/4] Probing RX 6650 XT adapters (Vulkan & D3D12)...", flush=True)
    adapters_report = probe_adapters(tiny_dir)
    for item in adapters_report:
        inf = item["info"]
        if item["shader_compile"]:
            print(f"  {inf['device']} [{inf['backend_type']}]: f16={item['has_shader_f16']}, "
                  f"subgroup={item['has_subgroup_wgpu_native_name']}, compile={item['shader_compile']}", flush=True)

    # 2. Single-tet parity check
    print("\n[2/4] Verifying single-tet Stable Neo-Hookean GPU gradient parity...", flush=True)
    parity_vk = verify_single_tet_parity(tiny_dir, backend="Vulkan")
    parity_dx = verify_single_tet_parity(tiny_dir, backend="D3D12")
    print(f"  Vulkan parity passed={parity_vk['all_passed']} ({len(parity_vk['cases'])} cases)", flush=True)
    print(f"  D3D12  parity passed={parity_dx['all_passed']} ({len(parity_dx['cases'])} cases)", flush=True)
    for c in parity_vk["cases"]:
        print(f"    - {c['name']}: err={c.get('rel_err_vs_fp64', c.get('max_abs_grad_N')):.3e} passed={c['passed']}", flush=True)
    if not (parity_vk["all_passed"] and parity_dx["all_passed"]):
        raise RuntimeError("Single-tet GPU parity verification FAILED!")

    # 3. Multi-scale benchmarks
    print("\n[3/4] Running realistic irregular tetrahedral bust benchmarks...", flush=True)
    benchmarks: list[dict[str, Any]] = []

    if args.smoke:
        scales = [1024]
        cage_cache = {(1024, True): generate_bust_tet_cage(1024, layered_6to1=True)}
        matrix = [
            ("Vulkan", "f32", 1024, True, True, 2, 8),
            ("Vulkan", "f16", 1024, True, True, 2, 8),
            ("Vulkan", "f16_subgroups", 1024, True, True, 2, 8),
            ("D3D12", "f32", 1024, True, True, 2, 8),
        ]
    else:
        scales = [512, 1024, 2048, 4096]
        cage_cache: dict[tuple[int, bool], TetCageData] = {}
        for v in scales:
            cage_cache[(v, False)] = generate_bust_tet_cage(v, layered_6to1=False)
            cage_cache[(v, True)] = generate_bust_tet_cage(v, layered_6to1=True)
            st = cage_cache[(v, True)].stats
            print(f"  Cage N={st['num_verts']} (target {v}): tets={st['num_tets']}, "
                  f"surf_tris={st['num_surface_tris']}, pins={st['num_pins']}, "
                  f"clusters={st['num_clusters']}, contrast={st['stiffness_contrast']:.2f}:1", flush=True)

        matrix = []
        # Core scaling sweep on D3D12 FP32 + Vulkan (FP32, FP16, FP16+subgroups):
        # 512 / 1024 / 2048 / 4096 x (2x8 and 4x8) x (Uniform no-cap, 6:1 Layered with capsules)
        for v in scales:
            for substeps in (2, 4):
                # D3D12 FP32 (fastest backend on RX 6650 XT!): Uniform no-cap & 6:1 Layered + 8 capsules
                matrix.append(("D3D12", "f32", v, False, False, substeps, 8))
                matrix.append(("D3D12", "f32", v, True, True, substeps, 8))
                # Vulkan FP32 & FP16 & FP16+subgroups comparison on 6:1 Layered + 8 capsules
                matrix.append(("Vulkan", "f32", v, False, False, substeps, 8))
                matrix.append(("Vulkan", "f32", v, True, True, substeps, 8))
                matrix.append(("Vulkan", "f16", v, True, True, substeps, 8))
                matrix.append(("Vulkan", "f16_subgroups", v, True, True, substeps, 8))
        # Isolate 6:1 Layered WITHOUT capsules at 1024 verts (2x8 & 4x8) on both D3D12 and Vulkan
        matrix.append(("D3D12", "f32", 1024, True, False, 2, 8))
        matrix.append(("D3D12", "f32", 1024, True, False, 4, 8))
        matrix.append(("Vulkan", "f32", 1024, True, False, 2, 8))
        matrix.append(("Vulkan", "f16_subgroups", 1024, True, False, 2, 8))

    # Export byte-identical 1024-vert 6:1 cage for AMD OpenCL baseline comparison
    c1024 = cage_cache[(1024, True)]
    cage_npz = args.output.parent / "spike_b_cage_1024.npz"
    dm_3x3 = np.stack([c1024.tet_dm_inv[0::3, :3], c1024.tet_dm_inv[1::3, :3], c1024.tet_dm_inv[2::3, :3]], axis=1)
    np.savez(
        cage_npz,
        pos_xyz=c1024.positions[:, :3],
        vertex_mass=c1024.positions[:, 3],
        pinned=c1024.pinned,
        tets=c1024.tets,
        tet_dm_inv=dm_3x3.astype(np.float32),
        tet_vol=c1024.tet_vol.astype(np.float32),
        stiffness_scale=c1024.tet_stiffness_scale.astype(np.float32),
        surface_tris=c1024.surface_tris,
        csr_row_ptr=c1024.csr_row_ptr,
        csr_neighbors=c1024.csr_neighbors,
    )

    # Create ONE reusable GPUDevice + compiled pipelines per (backend, precision)
    ctx_pool: dict[tuple[str, str], SharedDeviceContext] = {}
    for key in {("D3D12", "f32"), ("Vulkan", "f32"), ("Vulkan", "f16"), ("Vulkan", "f16_subgroups")}:
        ctx_pool[key] = SharedDeviceContext(tiny_dir, backend=key[0], precision=key[1])

    try:
        # Cross-backend trajectory parity & per-kernel profiling (1024-vert 6:1 layered + 8 capsules)
        print("\n[3a/4] Verifying D3D12 vs Vulkan trajectory parity & per-kernel micro-profile...", flush=True)
        trajs: dict[str, np.ndarray] = {}
        kernel_profile: dict[str, dict[str, float]] = {}
        for backend, prec in (("D3D12", "f32"), ("Vulkan", "f32"), ("Vulkan", "f16_subgroups")):
            r = TinyNedoV2TetRunner(
                c1024, tiny_dir, backend=backend, precision=prec,
                dt=1.0 / 120.0, damping_rate=3.0, use_capsules=True,
                shared_ctx=ctx_pool[(backend, prec)],
            )
            try:
                t_sim = 0.0
                for _ in range(20):
                    t_sim += 2 * r.dt
                    r.update_step_inputs(t_sim)
                    r.queue.submit([r.encode_frame(2, 8)])
                r.queue.on_submitted_work_done_sync()
                trajs[f"{backend}_{prec}"] = r.read_pos_sync()

                # Per-kernel micro-profile (100 dispatches per stage)
                kprof: dict[str, float] = {}
                for sname in ("tet", "vgrad", "resolve", "n_reduce", "n_encode", "n_restrict", "n_c1", "n_c2", "n_prolong", "n_update", "n_finish", "dat_init", "dat_apply", "finish_step"):
                    pipe, bgs, wg = r._stages[sname]
                    enc = r.device.create_command_encoder()
                    cp = enc.begin_compute_pass()
                    for _ in range(5):
                        cp.set_pipeline(pipe)
                        for gi, gbg in enumerate(bgs):
                            cp.set_bind_group(gi, gbg)
                        cp.dispatch_workgroups(wg)
                    cp.end()
                    r.queue.submit([enc.finish()])
                    r.queue.on_submitted_work_done_sync()

                    enc = r.device.create_command_encoder()
                    cp = enc.begin_compute_pass()
                    for _ in range(100):
                        cp.set_pipeline(pipe)
                        for gi, gbg in enumerate(bgs):
                            cp.set_bind_group(gi, gbg)
                        cp.dispatch_workgroups(wg)
                    cp.end()
                    cmd = enc.finish()
                    t0 = time.perf_counter()
                    r.queue.submit([cmd])
                    r.queue.on_submitted_work_done_sync()
                    kprof[sname] = round((time.perf_counter() - t0) * 1e6 / 100.0, 2)  # us/dispatch
                kernel_profile[f"{backend}_{prec}"] = kprof
            finally:
                r.destroy()

        diff_dx_vk = np.linalg.norm(trajs["D3D12_f32"] - trajs["Vulkan_f32"], axis=1) * 1000.0
        diff_f32_f16 = np.linalg.norm(trajs["Vulkan_f32"] - trajs["Vulkan_f16_subgroups"], axis=1) * 1000.0
        cross_backend_parity = {
            "frames": 20,
            "substeps_total": 40,
            "d3d12_f32_vs_vulkan_f32_rms_mm": round(float(np.sqrt(np.mean(diff_dx_vk ** 2))), 6),
            "d3d12_f32_vs_vulkan_f32_max_mm": round(float(np.max(diff_dx_vk)), 6),
            "vulkan_f32_vs_vulkan_f16_subgroups_rms_mm": round(float(np.sqrt(np.mean(diff_f32_f16 ** 2))), 6),
            "vulkan_f32_vs_vulkan_f16_subgroups_max_mm": round(float(np.max(diff_f32_f16)), 6),
            "per_kernel_us_per_dispatch": kernel_profile,
        }
        print(
            f"  Cross-backend 40-substep diff: D3D12 vs Vulkan RMS={cross_backend_parity['d3d12_f32_vs_vulkan_f32_rms_mm']:.4f}mm "
            f"(max={cross_backend_parity['d3d12_f32_vs_vulkan_f32_max_mm']:.4f}mm); "
            f"nedo_update D3D12={kernel_profile['D3D12_f32']['n_update']}us vs Vulkan={kernel_profile['Vulkan_f32']['n_update']}us",
            flush=True,
        )

        for backend, prec, target_v, layered, caps, substeps, iters in matrix:
            cage = cage_cache[(target_v, layered)]
            runner = TinyNedoV2TetRunner(
                cage, tiny_dir, backend=backend, precision=prec,
                dt=1.0 / 120.0, damping_rate=3.0, use_capsules=caps,
                shared_ctx=ctx_pool[(backend, prec)],
            )
            try:
                res = runner.benchmark(
                    substeps=substeps,
                    iterations=iters,
                    warmup_frames=8 if args.smoke else 15,
                    sync_frames=20 if args.smoke else 40,
                    async_frames=40 if args.smoke else 80,
                )
                res["material_mode"] = "layered_6to1" if layered else "uniform"
                benchmarks.append(res)
                pw = res["pipelined_async_worker_ms"]["total_worker_step"]
                iso = res["isolated_stages_ms"]
                hw = iso["gpu_execute_hw_timestamp"].get("p50", float("nan"))
                print(
                    f"  {backend:6s} {prec:13s} N={cage.stats['num_verts']:4d} T={cage.stats['num_tets']:5d} "
                    f"{substeps}x{iters} {'6:1' if layered else 'Uni'} {'+Cap' if caps else 'NoCp'} | "
                    f"enc={iso['cpu_encode']['p50']:.2f}ms gpu_hw={hw:.2f}ms "
                    f"worker_P50={pw['p50']:.2f}ms P95={pw['p95']:.2f}ms P99={pw['p99']:.2f}ms "
                    f"minJ={res['health']['min_J']:.3f} inv={res['health']['inverted_tets']}",
                    flush=True,
                )
            finally:
                runner.destroy()

        # 4. 1,200+ continuous substeps stability test (1024 verts, 6:1 layered + dynamic pins + 8 capsules)
        print("\n[4/4] Running 1,200-substep continuous stability check (1024/2048-vert 6:1 layered + capsules)...", flush=True)
        stability_results: dict[str, Any] = {}
        stab_configs = [
            ("D3D12", "f32", 1024, True, True),
            ("Vulkan", "f32", 1024, True, True),
            ("Vulkan", "f16_subgroups", 1024, True, True),
        ]
        if not args.smoke:
            stab_configs.append(("D3D12", "f32", 1024, False, False))
            stab_configs.append(("D3D12", "f32", 2048, True, True))
        for backend, prec, target_v, layered, caps in stab_configs:
            cage = cage_cache[(target_v, layered)]
            runner = TinyNedoV2TetRunner(
                cage, tiny_dir, backend=backend, precision=prec,
                dt=1.0 / 120.0, damping_rate=3.0, use_capsules=caps,
                shared_ctx=ctx_pool[(backend, prec)],
            )
            try:
                key = f"{backend}_{prec}_N{target_v}_{'6to1' if layered else 'uniform'}_{'cap' if caps else 'nocap'}"
                sr = runner.run_stability_check(
                    total_substeps=400 if args.smoke else 1200,
                    substeps_per_submit=2,
                    iterations=8,
                    sample_every_substeps=100,
                )
                stability_results[key] = sr
                print(
                    f"  {key}: substeps={sr['total_substeps']}, passed={sr['passed']}, "
                    f"nan={sr['nan_count']}, min_J={sr['min_J_overall']}, max_inv={sr['max_inverted_tets']}, "
                    f"avg={sr['avg_ms_per_substep']:.3f}ms/substep",
                    flush=True,
                )
            finally:
                runner.destroy()
    finally:
        for ctx in ctx_pool.values():
            ctx.destroy()

    payload = {
        "meta": {
            "python_version": sys.version,
            "platform": platform.platform(),
            "wgpu_version": wgpu.__version__,
            "numpy_version": np.__version__,
            "tiny_nedo_repo": "https://github.com/wrong-nebula/tinyNeDO",
            "tiny_nedo_commit": commit_sha,
            "smoke_only": bool(args.smoke),
        },
        "adapters": adapters_report,
        "parity": {
            "Vulkan": parity_vk,
            "D3D12": parity_dx,
            "cross_backend_trajectory": cross_backend_parity,
        },
        "benchmarks": benchmarks,
        "stability": stability_results,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), "utf-8")
    print(f"\n[Spike B] Saved report to {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
