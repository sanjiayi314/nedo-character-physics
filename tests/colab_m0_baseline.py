"""Colab GPU M0 baseline verification against upstream zhojyu/nedo.

Runs self-contained procedural upstream scenes (`cloth_sphere` and/or
`layered_beam` from `examples/scenes.py`, requiring zero external Dropbox
downloads) using upstream `Solver` and reports wall-clock time, FPS, peak
CUDA memory (MB), `edge_max`, and finite-state checks.

Example (inside micromamba `nedo` env):
    python tests/colab_m0_baseline.py \\
        --weights /content/nedo/checkpoints/2026-12-05.pt \\
        --scene both
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np


def _build_cloth_sphere_plan(duration_scale: float = 1.0) -> dict[str, Any]:
    return {
        "scene": {
            "type": "cloth_sphere",
            "resolution": 41,
            "side": 0.6,
            "sphere_radius": 0.15,
            "height": 0.05,
            "layers": 2,
            "layer_rotation_step_degrees": 15.0,
            "layer_gap": 0.008,
            "sphere_subdivisions": 3,
            "ground_side": 1.5,
            "ground_thickness": 0.05,
            "settle_seconds": 0.4 * duration_scale,
            "rotation_seconds": 0.4 * duration_scale,
            "hold_seconds": 0.2 * duration_scale,
        },
        "material": {
            "density": 0.2,
            "tri_ke": 10.0,
            "tri_ka": 20.0,
            "edge_ke": 1e-3,
            "friction": 0.6,
        },
    }


def _build_layered_beam_plan(duration_scale: float = 1.0) -> dict[str, Any]:
    return {
        "scene": {
            "type": "layered_beam",
            "cells": [16, 4, 4],
            "cell_size": 0.02,
            "bands": 4,
            "band_densities": [950.0, 1100.0],
            "band_young": [100000.0, 500000.0],
            "duration": 0.6 * duration_scale,
            "vertical": False,
        },
        "material": {
            "density": 950.0,
            "young_modulus": 100000.0,
            "poisson_ratio": 0.42,
            "friction": 0.6,
        },
    }


def run_upstream_baseline(
    scene_name: str,
    weights_path: Path,
    *,
    iterations: int = 30,
    dt: float = 1.0 / 300.0,
    duration_scale: float = 1.0,
    max_steps: int | None = None,
    batch_size: int = 10,
) -> dict[str, Any]:
    import torch
    from examples.scenes import generated_scene
    from infer import reorder_scene
    from nedo.config import (
        Material,
        PhysicsConfig,
        SolverConfig,
        TetMaterial,
        inference_weights,
        load_checkpoint,
        resolve_device,
    )
    from nedo.model import ModelBuilder, TetModelBuilder
    from nedo.nn.network import LearnedOptimizer
    from nedo.solver.solver import Solver
    from nedo.state import Control, State

    device = resolve_device()
    if scene_name == "cloth_sphere":
        plan = _build_cloth_sphere_plan(duration_scale=duration_scale)
    elif scene_name == "layered_beam":
        plan = _build_layered_beam_plan(duration_scale=duration_scale)
    else:
        raise ValueError(f"Unsupported scene_name: {scene_name!r}")

    physics = PhysicsConfig(dt=dt)
    solver_cfg = SolverConfig(
        iterations=iterations,
        dat=True,
        cuda_graph=True,
        vt_buffer_size=None,
        ee_buffer_size=None,
        rest_exclusion_radius=0.0,
    )

    scene = generated_scene(plan, Path("."), physics.dt, device)
    reorder_scene(scene)

    weights = inference_weights(load_checkpoint(weights_path.resolve()))
    network = LearnedOptimizer(**weights["config"]["network"]).to(device).eval()
    network.load_state_dict(weights["network"])

    if scene.tets is not None:
        tet_mat = TetMaterial(**plan["material"])
        model = TetModelBuilder(
            scene.rest,
            scene.tets,
            pinned=scene.pin_mask,
            tet_density=scene.tet_density,
            tet_stiffness_scale=scene.tet_stiffness_scale,
        ).build(tet_mat, physics, filter_rings=solver_cfg.filter_rings)
    else:
        cloth_mat = Material(**plan["material"])
        model = ModelBuilder(
            scene.rest,
            scene.faces,
            pinned=scene.pin_mask,
            stitches=(scene.stitch_indices, scene.stitch_ratios),
        ).build(cloth_mat, physics, filter_rings=solver_cfg.filter_rings)

    solver = Solver(
        model,
        network,
        scene.body_faces,
        config=solver_cfg,
        prescribe_pins=scene.prescribe_before_step,
    )

    total_steps = int(np.floor(float(scene.times[-1] - scene.times[0]) / dt + 1e-7))
    if max_steps is not None:
        total_steps = min(total_steps, max_steps)

    state = State(scene.positions.clone(), scene.velocity.clone())
    prev_body = scene.body_at(0.0)

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    step = 0
    while step < total_steps:
        next_step = min(step + max(1, batch_size), total_steps)
        controls = []
        for frame in range(step + 1, next_step + 1):
            t = frame * dt
            body = scene.body_at(t)
            pins = scene.pins_at(t).to(device) if solver.has_pins else None
            controls.append(Control(prev_body, body, pins, None))
            prev_body = body
        with torch.no_grad():
            solver.step_many(state, controls, compute_last_energy=(next_step == total_steps))
        step = next_step

    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    peak_alloc_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    peak_reserved_mb = torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0)

    finite = bool(torch.isfinite(state.positions).all() and torch.isfinite(state.velocity).all())
    ratios = model.edge_ratios(state.positions)
    edge_max = float(ratios.max().item()) if ratios.numel() else 1.0
    edge_p99 = float(torch.quantile(ratios, 0.99).item()) if ratios.numel() else 1.0

    body_max_depth_mm = 0.0
    if solver.body_query is not None:
        contact = solver.body_query.query(state.positions, prev_body)
        gap = ((state.positions[:, None] - contact.collision_points) * contact.collision_normals).sum(-1)
        body_max_depth_mm = float((-gap).clamp_min(0.0).max().item() * 1000.0)

    steps_per_sec = total_steps / max(elapsed, 1e-9)
    sim_seconds = total_steps * dt
    fps_30_equiv = (sim_seconds * 30.0) / max(elapsed, 1e-9)

    result = {
        "scene": scene_name,
        "gpu": torch.cuda.get_device_name(device),
        "num_vertices": int(len(model.rest)),
        "num_faces": int(len(model.faces)),
        "num_tets": int(len(model.tets)) if model.tets is not None else 0,
        "steps": int(total_steps),
        "sim_seconds": round(sim_seconds, 4),
        "wall_seconds": round(elapsed, 4),
        "steps_per_sec": round(steps_per_sec, 2),
        "render_fps_30hz_equiv": round(fps_30_equiv, 2),
        "peak_vram_allocated_mb": round(peak_alloc_mb, 2),
        "peak_vram_reserved_mb": round(peak_reserved_mb, 2),
        "edge_max": round(edge_max, 5),
        "edge_p99": round(edge_p99, 5),
        "body_max_depth_mm": round(body_max_depth_mm, 4),
        "finite": finite,
    }

    assert finite, f"M0 baseline {scene_name} produced non-finite state!"
    assert edge_max < 3.0, f"M0 baseline {scene_name} excessive stretch: edge_max={edge_max:.4f}"
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Colab GPU M0 baseline verification (upstream NeDO).")
    parser.add_argument("--weights", type=Path, required=True, help="Path to upstream NeDO checkpoint (.pt)")
    parser.add_argument(
        "--scene",
        choices=("cloth_sphere", "layered_beam", "both"),
        default="both",
        help="Procedural upstream scene(s) to benchmark (default: both).",
    )
    parser.add_argument("--iterations", type=int, default=30, help="Solver iterations per substep (default: 30).")
    parser.add_argument("--duration-scale", type=float, default=1.0, help="Scale scene duration for quick smoke runs.")
    parser.add_argument("--max-steps", type=int, default=None, help="Optional cap on number of substeps.")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional path to write JSON summary.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.weights.is_file():
        print(f"[M0] ERROR: weights checkpoint not found: {args.weights}", file=sys.stderr)
        return 1

    scenes = ["cloth_sphere", "layered_beam"] if args.scene == "both" else [args.scene]
    results = []
    for name in scenes:
        print(f"[M0] Running upstream procedural baseline: {name} ...", flush=True)
        res = run_upstream_baseline(
            name,
            args.weights,
            iterations=args.iterations,
            duration_scale=args.duration_scale,
            max_steps=args.max_steps,
        )
        results.append(res)
        print(
            f"[M0] PASS {name}: wall={res['wall_seconds']:.2f}s | "
            f"steps/s={res['steps_per_sec']:.1f} | 30Hz-FPS={res['render_fps_30hz_equiv']:.2f} | "
            f"peak_vram={res['peak_vram_allocated_mb']:.1f}MB (res={res['peak_vram_reserved_mb']:.1f}MB) | "
            f"edge_max={res['edge_max']:.4f}",
            flush=True,
        )

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps({"milestone": "M0", "results": results}, indent=2), encoding="utf-8")

    print(json.dumps({"milestone": "M0", "status": "pass", "results": results}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
