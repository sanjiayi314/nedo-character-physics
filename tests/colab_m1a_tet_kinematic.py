"""Colab GPU M1a verification: soft tetrahedral hemisphere on oscillating kinematic plate.

Constructs a soft hemisphere tet mesh (E=6000 Pa, nu=0.42, rho=950 kg/m^3) with a
>= 6 mm thick cylindrical rim (10 mm default) sitting 3.5 mm above a watertight
kinematic rigid plate (P0-3 geometric clearance g = body_contact_radius + 1.5 mm).
Bottom-layer + lower-rim vertices are pinned via `attachment_targets(body_next, ...)`
to the oscillating plate.

Runs 0.6 s static pre-roll settle (P0-7) followed by 2.0 s oscillation using
upstream `Solver(dat=True, iterations=30, vt_buffer_size=None, ee_buffer_size=None,
rest_exclusion_radius=0.0)` and asserts:
  - all positions and velocities remain finite,
  - `body_max_depth_mm < body_contact_radius * 1000`,
  - `edge_max < 2.0`.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def build_watertight_plate(
    side: float = 0.30,
    thickness: float = 0.04,
    subdivisions: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a closed watertight rigid box whose top face lies on y = 0.0 (pure NumPy)."""
    n = max(1, int(subdivisions))
    half = side * 0.5
    xs = np.linspace(-half, half, n + 1)
    zs = np.linspace(-half, half, n + 1)
    ys = np.array([-thickness, 0.0], dtype=np.float64)

    # Build deduplicated boundary grid vertices of the subdivided box.
    vert_map: dict[tuple[int, int, int], int] = {}
    verts: list[tuple[float, float, float]] = []

    def vid(ix: int, iy: int, iz: int) -> int:
        key = (ix, iy, iz)
        idx = vert_map.get(key)
        if idx is None:
            idx = len(verts)
            vert_map[key] = idx
            verts.append((float(xs[ix]), float(ys[iy]), float(zs[iz])))
        return idx

    faces: list[tuple[int, int, int]] = []

    def add_quad(a: int, b: int, c: int, d: int) -> None:
        faces.append((a, b, c))
        faces.append((a, c, d))

    # Top face (iy = 1, y = 0.0, outward normal +Y)
    for ix in range(n):
        for iz in range(n):
            add_quad(vid(ix, 1, iz), vid(ix, 1, iz + 1), vid(ix + 1, 1, iz + 1), vid(ix + 1, 1, iz))
    # Bottom face (iy = 0, y = -thickness, outward normal -Y)
    for ix in range(n):
        for iz in range(n):
            add_quad(vid(ix, 0, iz), vid(ix + 1, 0, iz), vid(ix + 1, 0, iz + 1), vid(ix, 0, iz + 1))
    # +X side (ix = n) and -X side (ix = 0)
    for iz in range(n):
        add_quad(vid(n, 0, iz), vid(n, 1, iz), vid(n, 1, iz + 1), vid(n, 0, iz + 1))
        add_quad(vid(0, 0, iz), vid(0, 0, iz + 1), vid(0, 1, iz + 1), vid(0, 1, iz))
    # +Z side (iz = n) and -Z side (iz = 0)
    for ix in range(n):
        add_quad(vid(ix, 0, n), vid(ix + 1, 0, n), vid(ix + 1, 1, n), vid(ix, 1, n))
        add_quad(vid(ix, 0, 0), vid(ix, 1, 0), vid(ix + 1, 1, 0), vid(ix + 1, 0, 0))

    v_arr = np.asarray(verts, dtype=np.float32)
    f_arr = np.asarray(faces, dtype=np.int64)

    # Verify positive outward signed volume and closed manifold (every edge shared by 2 faces).
    v0 = v_arr[f_arr[:, 0]].astype(np.float64)
    v1 = v_arr[f_arr[:, 1]].astype(np.float64)
    v2 = v_arr[f_arr[:, 2]].astype(np.float64)
    vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
    if vol < 0.0:
        f_arr = f_arr[:, [0, 2, 1]].copy()
        vol = -vol
    assert abs(vol - (side * side * thickness)) < 1e-6, f"Unexpected plate volume: {vol}"
    return v_arr, f_arr


def build_hemisphere_with_rim_surface(
    radius: float = 0.08,
    rim_height: float = 0.010,
    base_clearance: float = 0.0035,
    n_lon: int = 28,
    n_lat: int = 8,
    n_radial: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a closed watertight hemisphere-with-rim surface mesh in Y-up coordinates.

    Bottom disk lies at `y = base_clearance` (3.5 mm above y=0), cylindrical rim
    rises by `rim_height` (>= 6 mm, default 10 mm) to eliminate thin-wedge slivers
    (P0-3), and spherical dome rises above `y = base_clearance + rim_height`.
    """
    if rim_height < 0.006:
        raise ValueError(f"rim_height must be >= 6 mm (0.006 m), got {rim_height}")

    y_base = base_clearance
    y_rim = base_clearance + rim_height
    angles = np.linspace(0.0, 2.0 * math.pi, n_lon, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    verts: list[np.ndarray] = []
    # Index 0: bottom center
    verts.append(np.array([[0.0, y_base, 0.0]], dtype=np.float64))

    # Concentric rings on bottom disk: r_1 .. r_{n_radial} (= radius)
    ring_starts: list[int] = []
    for k in range(1, n_radial + 1):
        r = radius * (k / n_radial)
        ring_starts.append(sum(len(v) for v in verts))
        ring = np.stack([r * cos_a, np.full(n_lon, y_base), r * sin_a], axis=-1)
        verts.append(ring)

    # Top of cylindrical rim (r = radius, y = y_rim)
    ring_starts.append(sum(len(v) for v in verts))
    verts.append(np.stack([radius * cos_a, np.full(n_lon, y_rim), radius * sin_a], axis=-1))

    # Spherical dome rings from phi in (0, pi/2)
    for k in range(1, n_lat):
        phi = (math.pi * 0.5) * (k / n_lat)
        r = radius * math.cos(phi)
        y = y_rim + radius * math.sin(phi)
        ring_starts.append(sum(len(v) for v in verts))
        verts.append(np.stack([r * cos_a, np.full(n_lon, y), r * sin_a], axis=-1))

    # Top apex
    apex_idx = sum(len(v) for v in verts)
    verts.append(np.array([[0.0, y_rim + radius, 0.0]], dtype=np.float64))

    vertices = np.concatenate(verts, axis=0).astype(np.float32)
    faces: list[tuple[int, int, int]] = []

    # Bottom disk center fan (outward normal = -Y)
    r0 = ring_starts[0]
    for i in range(n_lon):
        j = (i + 1) % n_lon
        faces.append((0, r0 + i, r0 + j))

    # Bottom disk annuli + cylindrical rim + dome quads
    for ring_idx in range(len(ring_starts) - 1):
        a0 = ring_starts[ring_idx]
        b0 = ring_starts[ring_idx + 1]
        for i in range(n_lon):
            j = (i + 1) % n_lon
            # Outward winding (consistent with bottom normal -Y -> side +r -> top +Y)
            faces.append((a0 + i, b0 + i, b0 + j))
            faces.append((a0 + i, b0 + j, a0 + j))

    # Top apex fan (outward normal = +Y)
    top_ring = ring_starts[-1]
    for i in range(n_lon):
        j = (i + 1) % n_lon
        faces.append((top_ring + i, apex_idx, top_ring + j))

    faces_arr = np.asarray(faces, dtype=np.int64)

    # Verify outward winding via signed volume; flip if needed.
    v0 = vertices[faces_arr[:, 0]].astype(np.float64)
    v1 = vertices[faces_arr[:, 1]].astype(np.float64)
    v2 = vertices[faces_arr[:, 2]].astype(np.float64)
    signed_vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
    if signed_vol < 0.0:
        faces_arr = faces_arr[:, [0, 2, 1]].copy()
        signed_vol = -signed_vol
    assert signed_vol > 0.0, f"Degenerate hemisphere surface mesh (volume={signed_vol})"
    return vertices, faces_arr


def build_ogrid_hemisphere_tets(
    radius: float = 0.08,
    rim_height: float = 0.010,
    base_clearance: float = 0.0035,
    m: int = 4,
    nr: int = 3,
    ny: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a conformal, zero-sliver O-grid tetrahedral hemisphere with cylindrical rim.

    Used automatically if external tetrahedralizers (`wildmeshing`/`pytetwild`) are
    unavailable and Delaunay fallback leaves flat-disk boundary slivers.
    """
    from nedo_hybrid.tet_builder import ensure_positive_tet_volumes

    if rim_height < 0.006:
        raise ValueError(f"rim_height must be >= 6 mm (0.006 m), got {rim_height}")

    s = 0.44
    pts2: list[tuple[float, float]] = []
    pt_map: dict[tuple[float, float], int] = {}

    def add_pt(x: float, z: float) -> int:
        key = (round(float(x), 7), round(float(z), 7))
        idx = pt_map.get(key)
        if idx is None:
            idx = len(pts2)
            pt_map[key] = idx
            pts2.append((float(x), float(z)))
        return idx

    quads: list[tuple[int, int, int, int]] = []
    us = np.linspace(-s, s, m + 1)
    sq = [[add_pt(us[i], us[j]) for j in range(m + 1)] for i in range(m + 1)]
    for i in range(m):
        for j in range(m):
            quads.append((sq[i][j], sq[i + 1][j], sq[i + 1][j + 1], sq[i][j + 1]))

    sides = [
        ((-math.pi / 4, math.pi / 4), lambda t: (s, s * t)),
        ((math.pi / 4, 3 * math.pi / 4), lambda t: (-s * t, s)),
        ((3 * math.pi / 4, 5 * math.pi / 4), lambda t: (-s, -s * t)),
        ((5 * math.pi / 4, 7 * math.pi / 4), lambda t: (s * t, -s)),
    ]
    ts = np.linspace(-1.0, 1.0, m + 1)
    rs = np.linspace(0.0, 1.0, nr + 1)
    for (a0, a1), edge_fn in sides:
        grid = []
        for ir in range(nr + 1):
            row = []
            lam = float(rs[ir])
            for it in range(m + 1):
                ix, iz = edge_fn(float(ts[it]))
                ang = a0 + (a1 - a0) * (it / m)
                ox, oz = math.cos(ang), math.sin(ang)
                row.append(add_pt((1.0 - lam) * ix + lam * ox, (1.0 - lam) * iz + lam * oz))
            grid.append(row)
        for ir in range(nr):
            for it in range(m):
                quads.append((grid[ir][it], grid[ir + 1][it], grid[ir + 1][it + 1], grid[ir][it + 1]))

    pts2_arr = np.asarray(pts2, dtype=np.float64)
    r2 = np.clip(pts2_arr[:, 0] ** 2 + pts2_arr[:, 1] ** 2, 0.0, 1.0)
    heights = rim_height + radius * np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))

    n2 = len(pts2_arr)
    ws = np.linspace(0.0, 1.0, ny + 1)
    layers = [
        np.stack([radius * pts2_arr[:, 0], base_clearance + ws[iy] * heights, radius * pts2_arr[:, 1]], axis=-1)
        for iy in range(ny + 1)
    ]
    verts_list: list[np.ndarray] = list(np.concatenate(layers, axis=0))

    def split_quad(a: int, b: int, c: int, d: int) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
        m_id = min(a, b, c, d)
        if m_id in (a, c):
            return ((a, b, c), (a, c, d))
        return ((a, b, d), (b, c, d))

    tets: list[tuple[int, int, int, int]] = []
    for iy in range(ny):
        b0 = iy * n2
        b1 = (iy + 1) * n2
        for q0, q1, q2, q3 in quads:
            h = [b0 + q0, b0 + q1, b0 + q2, b0 + q3, b1 + q0, b1 + q1, b1 + q2, b1 + q3]
            cid = len(verts_list)
            verts_list.append(np.mean([verts_list[k] for k in h], axis=0))
            hex_quads = (
                (h[0], h[3], h[2], h[1]),
                (h[4], h[5], h[6], h[7]),
                (h[0], h[1], h[5], h[4]),
                (h[1], h[2], h[6], h[5]),
                (h[2], h[3], h[7], h[6]),
                (h[3], h[0], h[4], h[7]),
            )
            for q in hex_quads:
                for t0, t1, t2 in split_quad(*q):
                    tets.append((t0, t1, t2, cid))

    v_arr = np.asarray(verts_list, dtype=np.float32)
    t_arr = ensure_positive_tet_volumes(v_arr, np.asarray(tets, dtype=np.int64))
    return v_arr, t_arr


def build_soft_hemisphere_tets(
    radius: float = 0.08,
    rim_height: float = 0.010,
    base_clearance: float = 0.0035,
    edge_length_r: float = 0.12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Tetrahedralize the soft hemisphere-with-rim cage and build its bottom+rim pin mask."""
    from nedo_hybrid.tet_builder import (
        check_tet_quality,
        ensure_positive_tet_volumes,
        tetrahedralize_cage,
    )

    cage_verts, cage_faces = build_hemisphere_with_rim_surface(
        radius=radius,
        rim_height=rim_height,
        base_clearance=base_clearance,
    )
    tet_verts, tets = tetrahedralize_cage(cage_verts, cage_faces, edge_length_r=edge_length_r)
    tets = ensure_positive_tet_volumes(tet_verts, tets)
    quality = check_tet_quality(tet_verts, tets)

    if not quality.get("passed", False):
        tet_verts, tets = build_ogrid_hemisphere_tets(
            radius=radius,
            rim_height=rim_height,
            base_clearance=base_clearance,
        )
        quality = check_tet_quality(tet_verts, tets)

    # Pin bottom layer (within 2.5 mm of y_base) and lower outer rim ring
    # so soft dome + upper rim oscillate freely above the rigid plate.
    r_xz = np.sqrt(tet_verts[:, 0] ** 2 + tet_verts[:, 2] ** 2)
    on_bottom = tet_verts[:, 1] <= (base_clearance + 0.0025)
    on_lower_rim = (r_xz >= radius - 0.004) & (tet_verts[:, 1] <= base_clearance + rim_height * 0.5)
    pin_mask = (on_bottom | on_lower_rim).astype(bool)

    if not pin_mask.any() or pin_mask.all():
        raise RuntimeError(
            f"Invalid hemisphere pin_mask: pinned={int(pin_mask.sum())}/{len(pin_mask)}"
        )
    return tet_verts.astype(np.float32), tets.astype(np.int64), pin_mask, quality


def plate_offset_at(
    sim_time: float,
    pre_roll_seconds: float,
    *,
    amp_y: float = 0.020,
    amp_x: float = 0.012,
    freq_y: float = 2.0,
    freq_x: float = 1.5,
    ramp_seconds: float = 0.2,
) -> tuple[float, float, float]:
    """Smooth rigid translation for kinematic plate: stationary during pre-roll, smoothstep oscillation after."""
    t_osc = sim_time - pre_roll_seconds
    if t_osc <= 0.0:
        return (0.0, 0.0, 0.0)
    u = min(1.0, t_osc / max(ramp_seconds, 1e-6))
    ramp = u * u * (3.0 - 2.0 * u)
    dx = ramp * amp_x * math.sin(2.0 * math.pi * freq_x * t_osc)
    dy = ramp * amp_y * math.sin(2.0 * math.pi * freq_y * t_osc)
    return (dx, dy, 0.0)


def run_m1a_test(
    weights_path: Path,
    *,
    pre_roll_seconds: float = 0.6,
    osc_seconds: float = 2.0,
    iterations: int = 30,
    dt: float = 1.0 / 300.0,
    young_modulus: float = 6000.0,
    poisson_ratio: float = 0.42,
    density: float = 950.0,
    body_contact_radius: float = 0.002,
    base_clearance: float = 0.0035,
    rim_height: float = 0.010,
    edge_length_r: float = 0.12,
    batch_size: int = 10,
) -> dict[str, Any]:
    import torch
    from nedo.config import (
        PhysicsConfig,
        SolverConfig,
        TetMaterial,
        inference_weights,
        load_checkpoint,
        resolve_device,
    )
    from nedo.model import TetModelBuilder
    from nedo.nn.network import LearnedOptimizer
    from nedo.scene import attachment_targets
    from nedo.solver.solver import Solver
    from nedo.state import Control, State
    from nedo_hybrid.tet_builder import compute_body_attachments

    device = resolve_device()

    plate_verts_np, plate_faces_np = build_watertight_plate()
    tet_verts_np, tets_np, pin_mask_np, quality = build_soft_hemisphere_tets(
        rim_height=rim_height,
        base_clearance=base_clearance,
        edge_length_r=edge_length_r,
    )

    att_body_ids_np, att_bary_np, att_offsets_np = compute_body_attachments(
        tet_verts_np,
        pin_mask_np,
        plate_verts_np,
        plate_faces_np,
        min_normal_offset=base_clearance,
    )

    rest = torch.as_tensor(tet_verts_np, dtype=torch.float32, device=device)
    tets = torch.as_tensor(tets_np, dtype=torch.long, device=device)
    pin_mask = torch.as_tensor(pin_mask_np, dtype=torch.bool, device=device)
    plate_rest = torch.as_tensor(plate_verts_np, dtype=torch.float32, device=device)
    plate_faces = torch.as_tensor(plate_faces_np, dtype=torch.long, device=device)

    att_body_ids = torch.as_tensor(att_body_ids_np, dtype=torch.long, device=device)
    att_bary = torch.as_tensor(att_bary_np, dtype=torch.float32, device=device)
    att_offsets = torch.as_tensor(att_offsets_np, dtype=torch.float32, device=device)

    tet_mat = TetMaterial(
        density=density,
        young_modulus=young_modulus,
        poisson_ratio=poisson_ratio,
        friction=0.6,
    )
    physics = PhysicsConfig(
        dt=dt,
        gravity=9.81,
        body_contact_radius=body_contact_radius,
        cloth_contact_radius=0.0015,
    )
    solver_cfg = SolverConfig(
        iterations=iterations,
        dat=True,
        cuda_graph=True,
        vt_buffer_size=None,
        ee_buffer_size=None,
        rest_exclusion_radius=0.0,
    )

    assert solver_cfg.dat is True
    assert solver_cfg.vt_buffer_size is None and solver_cfg.ee_buffer_size is None
    assert solver_cfg.rest_exclusion_radius == 0.0

    model = TetModelBuilder(rest, tets, pinned=pin_mask).build(
        tet_mat, physics, filter_rings=solver_cfg.filter_rings
    )

    weights = inference_weights(load_checkpoint(weights_path.resolve()))
    network = LearnedOptimizer(**weights["config"]["network"]).to(device).eval()
    network.load_state_dict(weights["network"])

    solver = Solver(model, network, plate_faces, config=solver_cfg, prescribe_pins=False)

    pre_roll_steps = int(round(pre_roll_seconds / dt))
    osc_steps = int(round(osc_seconds / dt))
    total_steps = pre_roll_steps + osc_steps

    state = State(rest.clone(), torch.zeros_like(rest))
    prev_body = plate_rest.clone()

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    max_depth_mm_overall = 0.0
    max_edge_overall = 1.0
    sag_after_preroll_mm = 0.0
    apex_id = int(np.argmax(tet_verts_np[:, 1]))

    step = 0
    while step < total_steps:
        next_step = min(step + max(1, batch_size), total_steps)
        controls = []
        for frame in range(step + 1, next_step + 1):
            t = frame * dt
            dx, dy, dz = plate_offset_at(t, pre_roll_seconds)
            body = plate_rest + plate_rest.new_tensor([dx, dy, dz])
            pins = attachment_targets(body, att_body_ids, att_bary, att_offsets)
            controls.append(Control(prev_body, body, pins, None))
            prev_body = body

        with torch.no_grad():
            solver.step_many(state, controls, compute_last_energy=(next_step == total_steps))

        if step < pre_roll_steps <= next_step:
            sag_after_preroll_mm = float((rest[apex_id, 1] - state.positions[apex_id, 1]).item() * 1000.0)

        # Periodic health checks
        if next_step % 30 == 0 or next_step == total_steps:
            assert torch.isfinite(state.positions).all(), f"Non-finite positions at step {next_step}"
            assert torch.isfinite(state.velocity).all(), f"Non-finite velocity at step {next_step}"
            ratios = model.edge_ratios(state.positions)
            max_edge_overall = max(max_edge_overall, float(ratios.max().item()))
            contact = solver.body_query.query(state.positions, prev_body)
            gap = ((state.positions[:, None] - contact.collision_points) * contact.collision_normals).sum(-1)
            depth_mm = float((-gap).clamp_min(0.0).max().item() * 1000.0)
            max_depth_mm_overall = max(max_depth_mm_overall, depth_mm)

        step = next_step

    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    peak_alloc_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)

    finite = bool(torch.isfinite(state.positions).all() and torch.isfinite(state.velocity).all())
    depth_limit_mm = body_contact_radius * 1000.0

    result = {
        "milestone": "M1a",
        "gpu": torch.cuda.get_device_name(device),
        "num_tet_vertices": int(len(rest)),
        "num_tets": int(len(tets)),
        "num_pinned": int(pin_mask.sum().item()),
        "tet_quality": quality,
        "pre_roll_seconds": pre_roll_seconds,
        "osc_seconds": osc_seconds,
        "total_steps": total_steps,
        "wall_seconds": round(elapsed, 4),
        "steps_per_sec": round(total_steps / max(elapsed, 1e-9), 2),
        "peak_vram_allocated_mb": round(peak_alloc_mb, 2),
        "preroll_apex_sag_mm": round(sag_after_preroll_mm, 3),
        "body_max_depth_mm": round(max_depth_mm_overall, 4),
        "body_contact_radius_mm": round(depth_limit_mm, 4),
        "edge_max": round(max_edge_overall, 5),
        "finite": finite,
    }

    assert finite, "M1a FAILED: non-finite positions or velocities!"
    assert max_depth_mm_overall < depth_limit_mm, (
        f"M1a FAILED: body_max_depth_mm={max_depth_mm_overall:.4f} >= "
        f"body_contact_radius_mm={depth_limit_mm:.4f}"
    )
    assert max_edge_overall < 2.0, f"M1a FAILED: edge_max={max_edge_overall:.4f} >= 2.0"
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Colab GPU M1a verification (soft tet hemisphere + kinematic plate).")
    parser.add_argument("--weights", type=Path, required=True, help="Path to upstream NeDO checkpoint (.pt)")
    parser.add_argument("--pre-roll", type=float, default=0.6, help="Pre-roll settle seconds (default: 0.6).")
    parser.add_argument("--osc-seconds", type=float, default=2.0, help="Oscillation duration seconds (default: 2.0).")
    parser.add_argument("--iterations", type=int, default=30, help="Solver iterations per substep (default: 30).")
    parser.add_argument("--edge-length-r", type=float, default=0.12, help="Relative tet edge length (default: 0.12).")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional path to write JSON summary.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.weights.is_file():
        print(f"[M1a] ERROR: weights checkpoint not found: {args.weights}", file=sys.stderr)
        return 1

    print("[M1a] Running soft hemisphere tet + oscillating kinematic plate verification ...", flush=True)
    res = run_m1a_test(
        args.weights,
        pre_roll_seconds=args.pre_roll,
        osc_seconds=args.osc_seconds,
        iterations=args.iterations,
        edge_length_r=args.edge_length_r,
    )
    print(
        f"[M1a] PASS: wall={res['wall_seconds']:.2f}s | steps/s={res['steps_per_sec']:.1f} | "
        f"vram={res['peak_vram_allocated_mb']:.1f}MB | sag={res['preroll_apex_sag_mm']:.2f}mm | "
        f"body_max_depth={res['body_max_depth_mm']:.4f}mm (<{res['body_contact_radius_mm']:.1f}mm) | "
        f"edge_max={res['edge_max']:.4f}",
        flush=True,
    )
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
