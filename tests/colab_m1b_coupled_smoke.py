"""Colab GPU M1b coupled smoke verification: soft tet hemisphere + tight elastic cloth dome.

Places a tight elastic cloth dome (`3.0 mm` clearance, `cloth_contact_radius=0.0015 m`)
over the `6 kPa` soft tetrahedral hemisphere (`E=6000 Pa, nu=0.42, rho=950`, sitting
`3.5 mm` above an oscillating watertight rigid plate) and solves them together using
`HybridModelBuilder` + `reorder_hybrid` + `HybridSolver`.

Supports `--mode dual_domain` (default, P0-4 `DualDomainOptimizer`) and `--mode unified`
for A/B ablation comparison. Runs 0.6 s Pre-Roll Settle (P0-7) + 2.0 s oscillation
with `SolverConfig(dat=True, iterations=30, vt_buffer_size=None, ee_buffer_size=None,
rest_exclusion_radius=0.0)` and asserts (in default strict mode):
  - `cloth_tet_intersections == 0`
  - `cloth_cloth_intersections == 0`
  - `edge_max < 2.0`
  - `body_max_depth_mm < body_contact_radius * 1000`
  - finite positions & velocities

Also reports DAT truncation ratio, `cloth_grad_rms`, `tet_grad_rms`, `grad_ratio`,
`cloth_update_p99`, `tet_update_p99`, wall-clock time, and peak CUDA VRAM (MB).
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

from tests.colab_m1a_tet_kinematic import (
    build_soft_hemisphere_tets,
    build_watertight_plate,
    plate_offset_at,
)


def build_tight_cloth_dome(
    radius: float = 0.08,
    rim_height: float = 0.010,
    base_clearance: float = 0.0035,
    cloth_clearance: float = 0.003,
    n_lon: int = 40,
    n_lat: int = 14,
    n_skirt: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a manifold tight elastic cloth dome sitting `cloth_clearance` (3 mm) outside the soft hemisphere.

    Returns `(vertices float32[Nc, 3], faces int64[Fc, 3], pin_mask bool[Nc])`.
    Bottom skirt ring sits at `y = base_clearance + 0.001` (4.5 mm above the rigid plate)
    and is pinned to the oscillating plate so the dome stays stretched over the soft tissue.
    """
    r_cloth = radius + cloth_clearance
    y_cloth_bottom = base_clearance + 0.001  # 4.5 mm > body_contact_radius (2.0 mm)
    y_rim = base_clearance + rim_height

    angles = np.linspace(0.0, 2.0 * math.pi, n_lon, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    rings: list[np.ndarray] = []
    # Cylindrical skirt rings from y_cloth_bottom up to y_rim (inclusive)
    skirt_ys = np.linspace(y_cloth_bottom, y_rim, n_skirt + 1)
    for y_val in skirt_ys:
        rings.append(np.stack([r_cloth * cos_a, np.full(n_lon, y_val), r_cloth * sin_a], axis=-1))

    # Spherical dome rings above y_rim for phi in (0, pi/2)
    for k in range(1, n_lat):
        phi = (math.pi * 0.5) * (k / n_lat)
        r = r_cloth * math.cos(phi)
        y = y_rim + r_cloth * math.sin(phi)
        rings.append(np.stack([r * cos_a, np.full(n_lon, y), r * sin_a], axis=-1))

    apex = np.array([[0.0, y_rim + r_cloth, 0.0]], dtype=np.float64)
    vertices = np.concatenate(rings + [apex], axis=0).astype(np.float32)
    apex_idx = len(vertices) - 1

    faces: list[tuple[int, int, int]] = []
    num_rings = len(rings)
    for r_idx in range(num_rings - 1):
        a0 = r_idx * n_lon
        b0 = (r_idx + 1) * n_lon
        for i in range(n_lon):
            j = (i + 1) % n_lon
            # Outward-pointing normals (+r on skirt, +normal on dome)
            faces.append((a0 + i, b0 + i, b0 + j))
            faces.append((a0 + i, b0 + j, a0 + j))

    top_ring = (num_rings - 1) * n_lon
    for i in range(n_lon):
        j = (i + 1) % n_lon
        faces.append((top_ring + i, apex_idx, top_ring + j))

    faces_arr = np.asarray(faces, dtype=np.int64)

    # Pin only the bottom hem ring of the tight cloth dome
    pin_mask = np.zeros(len(vertices), dtype=bool)
    pin_mask[:n_lon] = True

    # Ensure positive face areas and outward normal orientation at apex
    v0 = vertices[faces_arr[:, 0]].astype(np.float64)
    v1 = vertices[faces_arr[:, 1]].astype(np.float64)
    v2 = vertices[faces_arr[:, 2]].astype(np.float64)
    cross = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(cross, axis=-1)
    assert float(areas.min()) > 1e-10, f"Degenerate cloth dome triangle area: {areas.min():.3e}"
    apex_normals_y = cross[-n_lon:, 1]
    if float(apex_normals_y.mean()) < 0.0:
        faces_arr = faces_arr[:, [0, 2, 1]].copy()

    return vertices, faces_arr, pin_mask


def run_m1b_test(
    weights_path: Path,
    *,
    mode: str = "dual_domain",
    pre_roll_seconds: float = 0.6,
    osc_seconds: float = 2.0,
    iterations: int = 30,
    dt: float = 1.0 / 300.0,
    young_modulus: float = 6000.0,
    poisson_ratio: float = 0.42,
    tet_density: float = 950.0,
    body_contact_radius: float = 0.002,
    cloth_contact_radius: float = 0.0015,
    base_clearance: float = 0.0035,
    cloth_clearance: float = 0.003,
    rim_height: float = 0.010,
    edge_length_r: float = 0.12,
    batch_size: int = 10,
    check_every_steps: int = 60,
    strict_assert: bool = True,
) -> dict[str, Any]:
    import torch
    from nedo.config import (
        Material,
        PhysicsConfig,
        TetMaterial,
        inference_weights,
        load_checkpoint,
        resolve_device,
    )
    from nedo.nn.network import LearnedOptimizer
    from nedo.scene import attachment_targets
    from nedo.state import Control
    from nedo_hybrid.hybrid_model import HybridModelBuilder, HybridModelBundle, reorder_hybrid
    from nedo_hybrid.hybrid_solver import (
        HybridSolver,
        count_domain_intersections,
        default_hybrid_solver_config,
    )
    from nedo_hybrid.tet_builder import compute_body_attachments, extract_tet_boundary_faces

    device = resolve_device()

    # 1. Build geometry: watertight rigid plate, soft hemisphere tets, and tight elastic cloth dome
    plate_verts_np, plate_faces_np = build_watertight_plate()
    tet_verts_np, tets_np, tet_pin_np, tet_quality = build_soft_hemisphere_tets(
        rim_height=rim_height,
        base_clearance=base_clearance,
        edge_length_r=edge_length_r,
    )
    cloth_verts_np, cloth_faces_np, cloth_pin_np = build_tight_cloth_dome(
        rim_height=rim_height,
        base_clearance=base_clearance,
        cloth_clearance=cloth_clearance,
    )

    # Sanity-check rest state has zero intersections before simulation starts
    nc = len(cloth_verts_np)
    tet_b_faces_global = extract_tet_boundary_faces(tets_np) + nc
    rest_all_np = np.concatenate((cloth_verts_np, tet_verts_np), axis=0)
    rest_ct, rest_cc = count_domain_intersections(rest_all_np, cloth_faces_np, tet_b_faces_global)
    assert rest_ct == 0 and rest_cc == 0, (
        f"Rest geometry already intersects: cloth_tet={rest_ct}, cloth_cloth={rest_cc}"
    )

    # 2. Compute P0-3 body attachments for pinned cloth hem + pinned tet base/rim
    att_c_ids, att_c_bary, att_c_off = compute_body_attachments(
        cloth_verts_np, cloth_pin_np, plate_verts_np, plate_faces_np, min_normal_offset=base_clearance
    )
    att_t_ids, att_t_bary, att_t_off = compute_body_attachments(
        tet_verts_np, tet_pin_np, plate_verts_np, plate_faces_np, min_normal_offset=base_clearance
    )
    att_body_ids = torch.as_tensor(np.concatenate((att_c_ids, att_t_ids), axis=0), dtype=torch.long, device=device)
    att_bary = torch.as_tensor(np.concatenate((att_c_bary, att_t_bary), axis=0), dtype=torch.float32, device=device)
    att_offsets = torch.as_tensor(np.concatenate((att_c_off, att_t_off), axis=0), dtype=torch.float32, device=device)

    pin_mask_np = np.concatenate((cloth_pin_np, tet_pin_np), axis=0)

    # 3. Assemble HybridModelBundle & perform per-domain Morton reordering (P1-4)
    bundle = HybridModelBundle(
        cloth_rest=torch.as_tensor(cloth_verts_np, dtype=torch.float32, device=device),
        cloth_faces=torch.as_tensor(cloth_faces_np, dtype=torch.long, device=device),
        tet_rest=torch.as_tensor(tet_verts_np, dtype=torch.float32, device=device),
        tets=torch.as_tensor(tets_np, dtype=torch.long, device=device),
        pin_mask=torch.as_tensor(pin_mask_np, dtype=torch.bool, device=device),
    )
    reorder_hybrid(bundle)

    cloth_mat = Material(
        density=0.22,
        tri_ke=15.0,
        tri_ka=25.0,
        edge_ke=1e-3,
        friction=0.6,
    )
    tet_mat = TetMaterial(
        density=tet_density,
        young_modulus=young_modulus,
        poisson_ratio=poisson_ratio,
        friction=0.6,
    )
    physics = PhysicsConfig(
        dt=dt,
        gravity=9.81,
        body_contact_radius=body_contact_radius,
        cloth_contact_radius=cloth_contact_radius,
    )
    solver_cfg = default_hybrid_solver_config(
        iterations=iterations,
        cuda_graph=True,
        reuse_contacts=True,
    )

    model, domain_info = HybridModelBuilder(bundle).build_with_info(
        cloth_material=cloth_mat,
        tet_material=tet_mat,
        config=physics,
        filter_rings=solver_cfg.filter_rings,
        global_friction=0.6,
    )

    # 4. Load upstream 110K LearnedOptimizer weights & construct HybridSolver
    weights = inference_weights(load_checkpoint(weights_path.resolve()))
    network = LearnedOptimizer(**weights["config"]["network"]).to(device).eval()
    network.load_state_dict(weights["network"])

    plate_rest = torch.as_tensor(plate_verts_np, dtype=torch.float32, device=device)
    plate_faces = torch.as_tensor(plate_faces_np, dtype=torch.long, device=device)

    solver = HybridSolver(
        model,
        network,
        plate_faces,
        config=solver_cfg,
        prescribe_pins=False,
        normalization_mode=mode,
        domain_info=domain_info,
    )

    def pin_targets_for(body_tensor: torch.Tensor) -> torch.Tensor:
        raw = attachment_targets(body_tensor, att_body_ids, att_bary, att_offsets)
        return bundle.reorder_pin_targets(raw)

    state = solver.make_initial_state()
    if mode == "dual_domain":
        assert tuple(state.history.log_scale.shape) == (1, 2, 3), (
            f"Expected dual_domain log_scale (1, 2, 3), got {tuple(state.history.log_scale.shape)}"
        )

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    # 5. Pre-Roll Settle (0.6s static frame-0 hold under gravity, P0-7)
    preroll_stats = solver.pre_roll(
        state,
        plate_rest,
        pre_roll_seconds=pre_roll_seconds,
        pin_targets=pin_targets_for(plate_rest),
        chunk_steps=batch_size,
    )

    preroll_diag = solver.diagnostics(state, plate_rest, check_intersections=True)

    # 6. 2.0s Oscillation rollout with periodic diagnostics + intersection checks
    osc_steps = int(round(osc_seconds / dt))
    prev_body = plate_rest.clone()

    max_cloth_tet = int(preroll_diag["cloth_tet_intersections"])
    max_cloth_cloth = int(preroll_diag["cloth_cloth_intersections"])
    max_body_depth_mm = float(preroll_diag["body_max_depth_mm"])
    max_edge_max = float(preroll_diag["edge_max"])
    dat_ratios: list[float] = [float(preroll_diag["dat_truncation_ratio"])]
    last_diag = preroll_diag

    step = 0
    while step < osc_steps:
        next_step = min(step + max(1, batch_size), osc_steps)
        controls = []
        for frame in range(step + 1, next_step + 1):
            t_osc = frame * dt
            # Pass pre_roll_seconds=0.0 since pre-roll is already completed
            dx, dy, dz = plate_offset_at(t_osc, pre_roll_seconds=0.0)
            body = plate_rest + plate_rest.new_tensor([dx, dy, dz])
            pins = pin_targets_for(body)
            controls.append(Control(prev_body, body, pins, None))
            prev_body = body

        is_check = (next_step % check_every_steps == 0) or (next_step == osc_steps)
        with torch.no_grad():
            terms = solver.step_many(state, controls, compute_last_energy=is_check)

        if is_check:
            diag = solver.diagnostics(state, prev_body, check_intersections=True, terms=terms)
            last_diag = diag
            max_cloth_tet = max(max_cloth_tet, int(diag["cloth_tet_intersections"]))
            max_cloth_cloth = max(max_cloth_cloth, int(diag["cloth_cloth_intersections"]))
            max_body_depth_mm = max(max_body_depth_mm, float(diag["body_max_depth_mm"]))
            max_edge_max = max(max_edge_max, float(diag["edge_max"]))
            dat_ratios.append(float(diag["dat_truncation_ratio"]))
            print(
                f"[M1b:{mode}] step={next_step:4d}/{osc_steps} | "
                f"ct={diag['cloth_tet_intersections']} cc={diag['cloth_cloth_intersections']} | "
                f"edge_max={diag['edge_max']:.4f} | depth={diag['body_max_depth_mm']:.3f}mm | "
                f"dat_trunc={diag['dat_truncation_ratio']:.4f} | "
                f"grad_rms(c/t)={diag['cloth_grad_rms']:.3e}/{diag['tet_grad_rms']:.3e} | "
                f"upd_p99(c/t)={diag['cloth_update_p99']:.3e}/{diag['tet_update_p99']:.3e}",
                flush=True,
            )

        step = next_step

    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    peak_alloc_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    finite = bool(torch.isfinite(state.positions).all() and torch.isfinite(state.velocity).all())

    depth_limit_mm = body_contact_radius * 1000.0
    total_steps = int(preroll_stats["pre_roll_steps"]) + osc_steps
    passed = (
        finite
        and max_cloth_tet == 0
        and max_cloth_cloth == 0
        and max_edge_max < 2.0
        and max_body_depth_mm < depth_limit_mm
    )

    result = {
        "milestone": "M1b",
        "mode": mode,
        "gpu": torch.cuda.get_device_name(device),
        "num_cloth_verts": int(domain_info.num_cloth_verts),
        "num_tet_verts": int(domain_info.num_tet_verts),
        "num_cloth_faces": int(domain_info.num_cloth_faces),
        "num_tet_boundary_faces": int(domain_info.num_tet_boundary_faces),
        "num_tets": int(len(tets_np)),
        "tet_quality": tet_quality,
        "pre_roll": preroll_stats,
        "osc_seconds": osc_seconds,
        "total_steps": total_steps,
        "wall_seconds": round(elapsed, 4),
        "steps_per_sec": round(total_steps / max(elapsed, 1e-9), 2),
        "peak_vram_allocated_mb": round(peak_alloc_mb, 2),
        "finite": finite,
        "cloth_tet_intersections": max_cloth_tet,
        "cloth_cloth_intersections": max_cloth_cloth,
        "body_max_depth_mm": round(max_body_depth_mm, 4),
        "body_contact_radius_mm": round(depth_limit_mm, 4),
        "edge_max": round(max_edge_max, 5),
        "dat_truncation_ratio": round(float(np.mean(dat_ratios)), 6),
        "final_dat_truncation_ratio": round(float(last_diag["dat_truncation_ratio"]), 6),
        "cloth_grad_rms": float(last_diag["cloth_grad_rms"]),
        "tet_grad_rms": float(last_diag["tet_grad_rms"]),
        "grad_ratio": float(last_diag["grad_ratio"]),
        "cloth_update_p99": float(last_diag["cloth_update_p99"]),
        "tet_update_p99": float(last_diag["tet_update_p99"]),
        "log_scale": last_diag.get("log_scale"),
        "passed": passed,
    }

    if strict_assert:
        assert finite, f"M1b ({mode}) FAILED: non-finite state!"
        assert max_cloth_tet == 0, f"M1b ({mode}) FAILED: cloth_tet_intersections={max_cloth_tet} != 0"
        assert max_cloth_cloth == 0, f"M1b ({mode}) FAILED: cloth_cloth_intersections={max_cloth_cloth} != 0"
        assert max_edge_max < 2.0, f"M1b ({mode}) FAILED: edge_max={max_edge_max:.4f} >= 2.0"
        assert max_body_depth_mm < depth_limit_mm, (
            f"M1b ({mode}) FAILED: body_max_depth_mm={max_body_depth_mm:.4f} >= {depth_limit_mm:.4f}"
        )

    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Colab GPU M1b coupled smoke verification (soft tet hemisphere + tight cloth dome)."
    )
    parser.add_argument("--weights", type=Path, required=True, help="Path to upstream NeDO checkpoint (.pt)")
    parser.add_argument(
        "--mode",
        choices=("dual_domain", "unified"),
        default="dual_domain",
        help="Optimizer normalization mode: 'dual_domain' (default) or 'unified' (A/B ablation).",
    )
    parser.add_argument("--pre-roll", type=float, default=0.6, help="Pre-roll settle seconds (default: 0.6).")
    parser.add_argument("--osc-seconds", type=float, default=2.0, help="Oscillation seconds (default: 2.0).")
    parser.add_argument("--iterations", type=int, default=30, help="Solver iterations per substep (default: 30).")
    parser.add_argument("--edge-length-r", type=float, default=0.12, help="Relative tet edge length (default: 0.12).")
    parser.add_argument(
        "--no-strict-assert",
        action="store_true",
        help="Record pass/fail in JSON without raising AssertionError (useful for unified A/B runs).",
    )
    parser.add_argument("--output-json", type=Path, default=None, help="Optional path to write JSON summary.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.weights.is_file():
        print(f"[M1b] ERROR: weights checkpoint not found: {args.weights}", file=sys.stderr)
        return 1

    print(
        f"[M1b] Running coupled soft hemisphere + tight cloth dome smoke test (mode={args.mode}) ...",
        flush=True,
    )
    res = run_m1b_test(
        args.weights,
        mode=args.mode,
        pre_roll_seconds=args.pre_roll,
        osc_seconds=args.osc_seconds,
        iterations=args.iterations,
        edge_length_r=args.edge_length_r,
        strict_assert=not args.no_strict_assert,
    )
    tag = "PASS" if res["passed"] else "FAIL"
    print(
        f"[M1b:{args.mode}] {tag}: wall={res['wall_seconds']:.2f}s | vram={res['peak_vram_allocated_mb']:.1f}MB | "
        f"ct={res['cloth_tet_intersections']} cc={res['cloth_cloth_intersections']} | "
        f"edge_max={res['edge_max']:.4f} | depth={res['body_max_depth_mm']:.4f}mm | "
        f"dat_trunc={res['dat_truncation_ratio']:.4f} | "
        f"grad_rms(c/t)={res['cloth_grad_rms']:.3e}/{res['tet_grad_rms']:.3e} | "
        f"upd_p99(c/t)={res['cloth_update_p99']:.3e}/{res['tet_update_p99']:.3e}",
        flush=True,
    )
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2), flush=True)
    return 0 if (res["passed"] or args.no_strict_assert) else 1


if __name__ == "__main__":
    raise SystemExit(main())
