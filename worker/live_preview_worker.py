# SPDX-License-Identifier: Apache-2.0
"""Standalone resident GPU worker for M2 Blender Live Preview (`tinyNeDO v2` on `wgpu`).

Design invariants:
- Pure Python stdlib at top-level import so ``--help`` works in any interpreter and
  ``--check-env`` reports structured JSON even when ``wgpu`` or ``numpy`` is absent.
- Windows AMD optimization (verified in M0 Spike B on RX 6650 XT): explicitly prefers
  ``D3D12`` over ``Vulkan`` on Windows AMD GPUs (``vendor_id == 0x1002`` or AMD/Radeon
  adapter name) for ~7.1x faster execution (3.06 ms vs 21.64 ms), while keeping automatic
  best-adapter selection on NVIDIA, Apple Metal, and Linux Vulkan plus ``--backend`` override.
- Single persistent ``GPUDevice`` for the entire worker lifetime (never recreated across
  ``PARAMS`` hot-updates or ``RESET``).
- Multi-cage batched dispatch (e.g. ``Bust_L + Bust_R``) with independent per-cage
  rigid-frame ``relative_damping.wgsl`` (``sim.damping = 0.0``), per-cage
  ``gravity_scale`` compensation, per-tet ``tet_mat = (V_i, s_i * mu, s_i * lam_SNH, 0)``,
  per-substep pin & capsule linear interpolation in a single ``queue.submit()``,
  A/B async staging readback, and automatic inversion/NaN guard.
- Includes ``--backend mock`` pure-NumPy elastic fallback for headless/CI lifecycle tests.
"""

from __future__ import annotations

import argparse
from collections import deque
import ipaddress
import json
import math
import os
from pathlib import Path
import platform
import selectors
import signal
import socket
import struct
import sys
import time
from typing import Any

# Ensure parent repo root (or `_bundled_runtime` root) is importable regardless of CWD.
_RUNTIME_ROOT = Path(__file__).resolve().parent.parent
if str(_RUNTIME_ROOT) not in sys.path:
    sys.path.insert(0, str(_RUNTIME_ROOT))

_VALID_BACKENDS = ("auto", "d3d12", "vulkan", "metal", "mock")
_MAX_SUBSTEPS = 8
_MAX_CAGES = 32
_MAX_CAPSULES = 32
_DEFAULT_TELEPORT_THRESHOLD_M = 0.25
_FIRST_POSE_SNAP_THRESHOLD_M = 0.15
_MAX_FRAME_JUMP = 3
_GRAVITY_M_S2 = 9.81

_REQUIRED_ASSETS = (
    "NOTICE",
    "tiny_nedo_v2_w32.f32.bin",
    "tiny_nedo_v2_w32.manifest.json",
    "tet_grad.wgsl",
    "physics_grad.wgsl",
    "planar_dat.wgsl",
    "tiny_nedo_v2.wgsl",
    "relative_damping.wgsl",
    "volume_guard.wgsl",
)
_EXPECTED_WEIGHTS_BYTES = 45088


def _assets_dir() -> Path:
    return _RUNTIME_ROOT / "nedo_hybrid" / "live_assets"


def _check_assets() -> tuple[bool, str]:
    adir = _assets_dir()
    if not adir.is_dir():
        return False, f"Live assets directory missing: {adir}"
    for name in _REQUIRED_ASSETS:
        p = adir / name
        if not p.is_file():
            return False, f"Missing live preview asset: {name}"
    w_size = (adir / "tiny_nedo_v2_w32.f32.bin").stat().st_size
    if w_size != _EXPECTED_WEIGHTS_BYTES:
        return False, f"tiny_nedo_v2_w32.f32.bin size {w_size} != {_EXPECTED_WEIGHTS_BYTES}"
    return True, "ok"


# ---------------------------------------------------------------------------
# Adapter discovery & Windows AMD D3D12 preference
# ---------------------------------------------------------------------------


def _is_amd_adapter(info: dict[str, Any]) -> bool:
    try:
        if int(info.get("vendor_id", 0)) == 0x1002:
            return True
    except (TypeError, ValueError):
        pass
    text = f"{info.get('device', '')} {info.get('vendor', '')} {info.get('description', '')}".lower()
    return ("amd" in text) or ("radeon" in text) or ("advanced micro devices" in text)


def _is_cpu_adapter(info: dict[str, Any]) -> bool:
    atype = str(info.get("adapter_type", "")).lower()
    dev = str(info.get("device", "")).lower()
    return (
        atype == "cpu"
        or "basic render" in dev
        or "llvmpipe" in dev
        or "swiftshader" in dev
    )


def select_wgpu_adapter(backend: str = "auto") -> tuple[Any, dict[str, Any]]:
    """Select the optimal ``wgpu.GPUAdapter`` (Windows AMD explicitly prefers D3D12)."""
    import wgpu

    want = str(backend or "auto").strip().lower()
    if want not in ("auto", "d3d12", "vulkan", "metal"):
        raise ValueError(f"Unsupported GPU backend {backend!r}")

    adapters = list(wgpu.gpu.enumerate_adapters_sync())
    if not adapters:
        raise RuntimeError("No wgpu adapters enumerated on this machine")

    # Skip OpenGL compatibility adapters unless explicitly no modern API exists
    modern = [a for a in adapters if str(a.info.get("backend_type", "")).lower() in ("d3d12", "vulkan", "metal")]
    pool = modern if modern else adapters

    if want != "auto":
        matched = [a for a in pool if str(a.info.get("backend_type", "")).lower() == want]
        if not matched:
            avail = [f"{a.info.get('device', '?')} ({a.info.get('backend_type', '?')})" for a in adapters]
            raise RuntimeError(f"Requested backend={want!r} unavailable. Available: {avail}")
        pool = matched

    non_cpu = [a for a in pool if not _is_cpu_adapter(a.info)]
    candidates = non_cpu if non_cpu else pool

    sys_name = platform.system()

    def _score(ad: Any) -> tuple[int, int, int, int]:
        info = ad.info
        b = str(info.get("backend_type", "")).lower()
        atype = str(info.get("adapter_type", "")).lower()
        is_discrete = 2 if atype == "discretegpu" else (1 if atype == "integratedgpu" else 0)
        is_not_cpu = 0 if _is_cpu_adapter(info) else 1
        is_amd = _is_amd_adapter(info)

        if want != "auto":
            backend_pref = 3 if b == want else 0
        elif sys_name == "Windows":
            if is_amd:
                # Spike B proven: D3D12 is 7.1x faster than Vulkan on Windows AMD RDNA2/3!
                backend_pref = 3 if b == "d3d12" else (2 if b == "vulkan" else 1)
            else:
                backend_pref = 3 if b == "vulkan" else (2 if b == "d3d12" else 1)
        elif sys_name == "Darwin":
            backend_pref = 3 if b == "metal" else 1
        else:
            backend_pref = 3 if b == "vulkan" else (2 if b == "d3d12" else 1)

        return (is_not_cpu, is_discrete, backend_pref, 1 if is_amd and sys_name == "Windows" and b == "d3d12" else 0)

    best = max(candidates, key=_score)
    return best, dict(best.info)


def check_environment(backend: str = "auto") -> dict[str, Any]:
    """Probe runtime environment, vendored assets, and GPU shader compilation."""
    assets_ok, assets_reason = _check_assets()
    want = str(backend or "auto").strip().lower()
    base: dict[str, Any] = {
        "ok": False,
        "backend": want,
        "adapter": "",
        "vendor_id": 0,
        "adapter_type": "",
        "features": [],
        "reason": "",
        "python_version": sys.version.split()[0],
        "wgpu_version": "",
        "assets_ok": assets_ok,
    }
    try:
        import numpy as np  # noqa: F401
    except Exception as exc:
        base["reason"] = f"numpy unavailable: {exc}"
        return base

    if want == "mock":
        base.update(
            {
                "ok": True,
                "backend": "mock",
                "adapter": "CPU Mock Elastic Fallback",
                "adapter_type": "CPU",
                "features": [],
                "reason": "ok",
            }
        )
        return base

    if not assets_ok:
        base["reason"] = assets_reason
        return base

    try:
        import wgpu
    except Exception as exc:
        base["reason"] = f"wgpu unavailable: {exc}"
        return base

    base["wgpu_version"] = str(getattr(wgpu, "__version__", ""))
    try:
        adapter, info = select_wgpu_adapter(want)
        device = adapter.request_device_sync()
        try:
            adir = _assets_dir()
            for sh_name in (
                "tet_grad.wgsl",
                "physics_grad.wgsl",
                "planar_dat.wgsl",
                "tiny_nedo_v2.wgsl",
                "relative_damping.wgsl",
                "volume_guard.wgsl",
            ):
                device.create_shader_module(code=(adir / sh_name).read_text(encoding="utf-8"))
        finally:
            device.destroy()

        base.update(
            {
                "ok": True,
                "backend": str(info.get("backend_type", "")).lower(),
                "adapter": str(info.get("device", "")),
                "vendor_id": int(info.get("vendor_id", 0) or 0),
                "adapter_type": str(info.get("adapter_type", "")),
                "features": sorted(str(f) for f in adapter.features),
                "reason": "ok",
            }
        )
        return base
    except Exception as exc:
        base["reason"] = f"GPU probe failed: {exc}"
        return base


# ---------------------------------------------------------------------------
# WGSL Uniform & Topology Graph Builders (lazy-imported numpy)
# ---------------------------------------------------------------------------


def _align_up(n: int, align: int = 256) -> int:
    return (int(n) + align - 1) & ~(align - 1)


def _build_csr_and_coarse_graph(num_verts: int, tets: Any, cluster_size: int = 16) -> tuple[Any, ...]:
    """Build fine 1-ring CSR adjacency & ~16-vert BFS coarse multigrid clusters (matches tinyNeDO mesh.js)."""
    import numpy as np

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


def _pack_sim_params(
    *,
    num_verts: int,
    dt: float,
    gravity: float,
    damping: float = 0.0,
    contact_r: float = 0.008,
    contact_k: float = 1.8e4,
    friction: float = 0.25,
    friction_eps: float = 0.01,
    query_radius: float = 0.045,
    pull_target: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
    pull_vertex: int = 0,
    pinch_radius: float = 0.085,
    hash_table_mask: int = 1023,
    num_capsules: int = 0,
    use_pin_targets: int = 1,
    floor_y: float = -1000.0,
    sdf_stiffness: float = 5.0e4,
) -> bytes:
    buf = bytearray(256)
    struct.pack_into(
        "<4I12f",
        buf,
        0,
        num_verts,
        0,
        0,
        0,
        float(dt),
        float(gravity),
        float(damping),
        30.0,
        60.0,
        -3e11,
        float(contact_r),
        float(contact_k),
        float(friction),
        float(friction_eps),
        float(query_radius),
        0.0,
    )
    struct.pack_into("<4f", buf, 64, *pull_target)
    struct.pack_into("<2IfI", buf, 80, int(pull_vertex), 1024, 0.01, int(hash_table_mask))
    struct.pack_into("<4f4f", buf, 96, 0.0, floor_y, 0.0, 0.0, 0.0, 0.0, 0.0, float(sdf_stiffness))
    struct.pack_into(
        "<4f4f4f4f4f",
        buf,
        128,
        0.0,
        floor_y,
        0.0,
        0.0,
        0.1,
        0.1,
        0.1,
        float(pinch_radius),
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
    )
    struct.pack_into("<4I", buf, 208, 1024, 0, int(num_capsules), int(use_pin_targets))
    struct.pack_into("<4f4f", buf, 224, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, float(floor_y))
    return bytes(buf)


def _pack_dat_params(
    *,
    num_verts: int,
    dt: float,
    safe_radius: float = 0.05,
    gamma: float = 0.85,
    floor_y: float = -1000.0,
    num_capsules: int = 0,
) -> bytes:
    buf = bytearray(128)
    struct.pack_into(
        "<2I5fI",
        buf,
        0,
        int(num_verts),
        0,
        float(dt),
        float(gamma),
        float(safe_radius),
        0.0,
        float(floor_y),
        int(num_capsules),
    )
    struct.pack_into(
        "<4f4f4f4f4f4f",
        buf,
        32,
        0.0,
        floor_y,
        0.0,
        0.0,
        0.0,
        floor_y,
        0.0,
        0.0,
        0.1,
        0.1,
        0.1,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
    )
    return bytes(buf)


def _pack_capsules_uniform(capsules_arr: Any, n_caps: int) -> bytes:
    buf = bytearray(16 + _MAX_CAPSULES * 48)
    n = min(int(n_caps), _MAX_CAPSULES)
    struct.pack_into("<4I", buf, 0, n, 0, 0, 0)
    for i in range(n):
        row = capsules_arr[i]
        struct.pack_into(
            "<12f",
            buf,
            16 + i * 48,
            float(row[0]),
            float(row[1]),
            float(row[2]),
            float(row[6]),
            float(row[3]),
            float(row[4]),
            float(row[5]),
            0.0,
            float(row[7]),
            float(row[8]),
            float(row[9]),
            0.0,
        )
    return bytes(buf)


def _pack_rel_damp_set(
    num_verts: int,
    num_cages: int,
    dt: float,
    cage_entries: list[tuple[tuple[float, float, float], float, tuple[float, float, float], float, tuple[float, float, float]]],
) -> bytes:
    """Pack ``RelDampSet`` uniform (1552 B) for ``relative_damping.wgsl``.

    Each entry is ``(center, alpha, u_vel, g_comp, omega)``.
    """
    buf = bytearray(16 + _MAX_CAGES * 48)
    n_c = min(int(num_cages), _MAX_CAGES)
    struct.pack_into("<IIfI", buf, 0, int(num_verts), n_c, float(dt), 0)
    for ci in range(n_c):
        center, alpha, u_vel, g_comp, omega = cage_entries[ci]
        struct.pack_into(
            "<12f",
            buf,
            16 + ci * 48,
            float(center[0]),
            float(center[1]),
            float(center[2]),
            float(alpha),
            float(u_vel[0]),
            float(u_vel[1]),
            float(u_vel[2]),
            float(g_comp),
            float(omega[0]),
            float(omega[1]),
            float(omega[2]),
            0.0,
        )
    return bytes(buf)


# ---------------------------------------------------------------------------
# Verified Safe-State Selection Helper (shared by GPU & Mock solvers)
# ---------------------------------------------------------------------------


def _select_safe_cage_state(
    model: Any,
    target_pins: Any,
    last_safe_pos: Any,
    last_safe_pins: Any,
    *,
    prefer_last_safe: bool,
    compute_kinematic_cages: Any,
    validate_cage_state: Any,
    np: Any,
) -> tuple[Any, Any, float, int, str]:
    """Return a verified finite, non-inverted cage state ``(pos, pins, min_j, inv, mode)``.

    Every candidate is validated via ``validate_cage_state`` AFTER any pin overwrite,
    guaranteeing no inverted or non-finite geometry is ever committed or returned.
    """
    p_count = int(model.num_pins)
    pins_arr = np.asarray(target_pins, dtype=np.float32)
    pins_valid_shape = (p_count == 0) or (pins_arr.shape == (p_count, 3) and bool(np.isfinite(pins_arr).all()))

    if prefer_last_safe and pins_valid_shape:
        safe_pin_delta = (
            float(np.max(np.linalg.norm(pins_arr - last_safe_pins, axis=1)))
            if p_count > 0
            else 0.0
        )
        if safe_pin_delta < 0.02:
            cand = last_safe_pos.copy()
            if p_count > 0:
                cand[model.pin_indices] = pins_arr
            ok, min_j, inv = validate_cage_state(cand, model.tets, model.tet_volume, min_j_floor=0.02)
            if ok:
                return cand, pins_arr.copy(), float(min_j), int(inv), "last_safe_updated"

    if pins_valid_shape:
        kin_exact = compute_kinematic_cages(model, pins_arr, exact_pins=True)
        ok, min_j, inv = validate_cage_state(kin_exact, model.tets, model.tet_volume, min_j_floor=0.0)
        if ok:
            return kin_exact, pins_arr.copy(), float(min_j), int(inv), "kinematic_exact"

        kin_rigid = compute_kinematic_cages(model, pins_arr, exact_pins=False)
        ok, min_j, inv = validate_cage_state(kin_rigid, model.tets, model.tet_volume, min_j_floor=0.0)
        if ok:
            safe_pins = kin_rigid[model.pin_indices].copy() if p_count > 0 else np.empty((0, 3), dtype=np.float32)
            return kin_rigid, safe_pins, float(min_j), int(inv), "kinematic_rigid"

    ok, min_j, inv = validate_cage_state(last_safe_pos, model.tets, model.tet_volume, min_j_floor=0.0)
    if ok:
        return last_safe_pos.copy(), last_safe_pins.copy(), float(min_j), int(inv), "last_safe_preserved"

    rest = model.rest_positions.copy()
    ok, min_j, inv = validate_cage_state(rest, model.tets, model.tet_volume, min_j_floor=0.0)
    if not ok:
        raise RuntimeError(
            f"Fatal solver error: all recovery candidates including rest geometry are invalid "
            f"(min_J={min_j}, inverted={inv})"
        )
    return rest, model.rest_pin_positions(), float(min_j), int(inv), "rest_fallback"


def _recover_failed_cages(solver, pos, pins, kin, bad_vertices):
    """Localize a failed frame, merge only bad slices, then verify the committed state."""
    model, np = solver.model, solver._np
    failed = []
    for ci, (start, end) in enumerate(model.cage_vert_slices):
        a, b = model.cage_tet_slices[ci]
        ok, _, _ = solver._validate_cage_state(
            pos[start:end], model.tets[a:b] - start, model.tet_volume[a:b]
        )
        if (not ok or bad_vertices[start:end].any() or not np.isfinite(kin[start:end]).all()
                or np.linalg.norm(pos[start:end] - kin[start:end], axis=1).max() > 2.0):
            failed.append(ci)

    safe, targets, _, _, mode = _select_safe_cage_state(
        model, pins, solver.last_safe_pos, solver.last_safe_pins, prefer_last_safe=True,
        compute_kinematic_cages=solver._compute_kinematic_cages,
        validate_cage_state=solver._validate_cage_state, np=np,
    )
    # An unlocalizable global fault also requires restoring the complete state.
    if not failed:
        failed = list(range(model.num_cages))
    pos, pins, kin = pos.copy(), pins.copy(), kin.copy()
    for ci in failed:
        v = slice(*model.cage_vert_slices[ci])
        p = slice(*model.cage_pin_slices[ci])
        pos[v], pins[p] = safe[v], targets[p]
        if mode not in ("kinematic_exact", "last_safe_updated") or not np.isfinite(kin[v]).all():
            kin[v] = safe[v]
    ok, min_j, inv = solver._validate_cage_state(pos, model.tets, model.tet_volume)
    if not ok:
        raise RuntimeError(f"Invalid merged cage recovery (min_J={min_j}, inverted={inv})")
    return pos, pins, kin, min_j, inv, failed


# ---------------------------------------------------------------------------
# Resident GPU Solver (`TinyNedoGpuSolver`)
# ---------------------------------------------------------------------------


_LIVE_GPU_J_FLOOR = 0.18

def _live_gpu_tet_j(pos_xyz, tets, volumes, np):
    """FP64 per-tet Jacobians of the actual FP32 state, not a minimum proxy."""
    p=np.asarray(pos_xyz,dtype=np.float64)
    t=np.asarray(tets)
    v=np.asarray(volumes,dtype=np.float64)
    out=np.full(len(t),np.nan,dtype=np.float64)
    if p.ndim!=2 or p.shape[1]!=3 or t.ndim!=2 or t.shape[1]!=4 or v.shape!=(len(t),):
        return out
    if np.any(t<0) or np.any(t>=len(p)):
        return out
    # A corrupt point invalidates only its actual incident cells. Other cages
    # retain their independent FP64 evidence; no NaN enters the calculation.
    corners=p[t]
    finite=np.isfinite(corners).all(axis=(1,2)) & np.isfinite(v) & (v>0)
    d=corners[finite,1:]-corners[finite,:1]
    out[finite]=np.einsum("ij,ij->i",d[:,0],np.cross(d[:,1],d[:,2]))/(6.0*v[finite])
    return out

def _live_gpu_discrete_ok(pos_xyz, model, np):
    j=_live_gpu_tet_j(pos_xyz,model.tets,model.tet_volume,np)
    return bool(np.isfinite(j).all() and np.all(j>=_LIVE_GPU_J_FLOOR)),j

def _live_gpu_transition(old_pos,new_pos,model,np):
    before=_live_gpu_tet_j(old_pos,model.tets,model.tet_volume,np)
    after=_live_gpu_tet_j(new_pos,model.tets,model.tet_volume,np)
    # Strict no-worse prevents a per-frame epsilon from accumulating below floor.
    # The arithmetic is FP64 on the exactly stored FP32 endpoints; the GPU uses
    # its own additional positive proof margin before publishing.
    bad=~np.isfinite(before)|~np.isfinite(after)|(before<=0)|(after<np.minimum(before,_LIVE_GPU_J_FLOOR))
    return before,after,bad

def _live_gpu_pin_lag(pos_xyz,target_pins,model,np):
    if not model.num_pins:return 0.0
    q=np.asarray(target_pins,dtype=np.float64)
    p=np.asarray(pos_xyz,dtype=np.float64)[model.pin_indices]
    if q.shape!=p.shape or not np.isfinite(q).all():return None
    return float(np.max(np.linalg.norm(p-q,axis=1)))

def _live_gpu_min_json(j,np):
    return float(j.min()) if len(j) and np.isfinite(j).all() else (1.0 if not len(j) else None)

_LIVE_GPU_RECOVERY_SEPARATION_M = 0.045  # actual default query radius, > 8mm contact reach

def _live_gpu_recovery_bernstein(prior,merged,model,np):
    """Conservative FP64 cubic witness for the discrete prior->merged segment."""
    t=model.tets
    p=np.asarray(prior,np.float64)[t]
    q=np.asarray(merged,np.float64)[t]
    v=6.0*np.asarray(model.tet_volume,np.float64)
    if not np.isfinite(p).all() or not np.isfinite(q).all() or not np.isfinite(v).all() or np.any(v<=0):
        return False
    a,b,c=np.moveaxis(p[:,1:]-p[:,:1],1,0)
    delta=q-p
    da,db,dc=np.moveaxis(delta[:,1:]-delta[:,:1],1,0)
    det=lambda x,y,z:np.einsum("ij,ij->i",x,np.cross(y,z))
    c0=det(a,b,c);c1=det(da,b,c)+det(a,db,c)+det(a,b,dc)
    c2=det(da,db,c)+det(da,b,dc)+det(a,db,dc);c3=det(da,db,dc)
    b1=c1/3.0;b2=2.0*c1/3.0+c2/3.0;b3=c1+c2+c3
    norm=lambda x:np.linalg.norm(x,axis=1)
    scale=np.maximum.reduce([norm(a)+norm(da),norm(b)+norm(db),norm(c)+norm(dc)])
    extent=norm(p[:,0])+norm(delta[:,0])+scale+1e-30
    err=128.0*np.finfo(np.float64).eps*np.maximum(scale*scale*extent,1e-30)
    unchanged=np.all(da==0,axis=1)&np.all(db==0,axis=1)&np.all(dc==0,axis=1)
    full_floor=np.minimum.reduce([c0,c0+b1,c0+b2,c0+b3])>=_LIVE_GPU_J_FLOOR*v+err
    # Relative Bernstein differences have B0 exactly zero: the remaining
    # controls above the rounding bound prove no-worse, including subfloor J.
    no_worse=np.minimum.reduce([b1,b2,b3])>=err
    return bool(np.isfinite(c0).all() and np.all(c0>err) and np.all(unchanged|full_floor|no_worse))

def _live_gpu_partial_recovery(prior,pos,grad,kin,model,np):
    """Discard corrupt local endpoints; certify only the discrete merged segment.

    No assertion is made about discarded, possibly non-finite GPU trajectories.
    Caller must independently certify no shared external/optimizer fault.
    """
    p=np.asarray(prior,np.float32);q=np.asarray(pos,np.float32);g=np.asarray(grad);k=np.asarray(kin)
    n=len(p);t=model.tets
    if q.shape!=p.shape or k.shape!=p.shape or g.shape!=(n,4) or not np.isfinite(p).all():
        return None
    if len(model.cage_vert_slices)!=model.num_cages or len(model.cage_tet_slices)!=model.num_cages:
        return None
    before,after,bad_j=_live_gpu_transition(p,q,model,np)
    if not np.isfinite(before).all() or np.any(before<=0):
        return None
    failed=[];kept=[];v_cursor=0;t_cursor=0
    for ci,((v0,v1),(t0,t1)) in enumerate(zip(model.cage_vert_slices,model.cage_tet_slices)):
        if not (v0==v_cursor and v0<v1<=n and t0==t_cursor and t0<t1<=len(t)
                and np.all(t[t0:t1]>=v0) and np.all(t[t0:t1]<v1)):
            return None
        v_cursor=v1;t_cursor=t1
        sl=slice(v0,v1);free=~model.pin_mask[sl]
        invalid=(bool(bad_j[t0:t1].any()) or not np.isfinite(q[sl]).all()
            or not np.isfinite(k[sl]).all() or not np.isfinite(g[sl][free]).all())
        if not invalid:
            invalid=bool(np.max(np.abs(q[sl]))>1e4 or np.max(np.linalg.norm(q[sl].astype(np.float64)-k[sl].astype(np.float64),axis=1))>2.0)
        (failed if invalid else kept).append(ci)
    if v_cursor!=n or t_cursor!=len(t) or not failed or not kept:
        return None
    merged=q.copy();merged_kin=k.copy()
    for ci in failed:
        sl=slice(*model.cage_vert_slices[ci]);merged[sl]=p[sl];merged_kin[sl]=p[sl]
    _,_,bad=_live_gpu_transition(p,merged,model,np)
    if bad.any() or not np.isfinite(merged).all() or not np.isfinite(merged_kin).all():
        return None
    if not _live_gpu_recovery_bernstein(p,merged,model,np):
        return None
    # World floor is fixed at -1000 in both real packers; convex endpoint
    # envelope keeps the entire discrete segment above it with query margin.
    if min(float(p[:,1].min()),float(merged[:,1].min()))<=-1000.0+_LIVE_GPU_RECOVERY_SEPARATION_M:
        return None
    hulls=[]
    for v0,v1 in model.cage_vert_slices:
        hull=np.concatenate([p[v0:v1],merged[v0:v1]],axis=0).astype(np.float64)
        hulls.append((hull.min(axis=0),hull.max(axis=0)))
    min_gap=float("inf")
    for i in failed:
        for j in kept:
            lo,hi=hulls[i];ol,oh=hulls[j]
            gap=float(np.max(np.maximum(lo-oh,ol-hi)))
            margin=128.0*np.finfo(np.float64).eps*max(1.0,float(np.max(np.abs(np.r_[lo,hi,ol,oh]))))
            if gap<=_LIVE_GPU_RECOVERY_SEPARATION_M+margin:return None
            min_gap=min(min_gap,gap)
    return merged,merged_kin,failed,min_gap

class TinyNedoGpuSolver:
    """Persistent GPU-resident multi-cage ``tinyNeDO v2`` soft-body solver on ``wgpu``."""

    def __init__(self, model: Any, *, backend: str = "auto") -> None:
        import numpy as np
        import wgpu

        from nedo_hybrid.live_protocol import (
            compute_kinematic_cages,
            compute_tet_min_j,
            fit_rigid_velocity_np,
            recompute_live_model_materials,
            stage_live_model_materials,
            validate_cage_state,
        )

        self._np = np
        self._wgpu = wgpu
        self._compute_kinematic_cages = compute_kinematic_cages
        self._compute_tet_min_j = compute_tet_min_j
        self._fit_rigid_velocity_np = fit_rigid_velocity_np
        self._recompute_materials = recompute_live_model_materials
        self._stage_materials = stage_live_model_materials
        self._validate_cage_state = validate_cage_state

        self.model = model
        self.n = int(model.num_verts)
        self.t_count = int(model.num_tets)
        self.p_count = int(model.num_pins)
        self.num_cages = int(model.num_cages)
        self.hash_mask = 1023

        ok_rest, min_j_rest, inv_rest = validate_cage_state(
            model.rest_positions, model.tets, model.tet_volume, min_j_floor=0.0
        )
        if not ok_rest or not _live_gpu_discrete_ok(model.rest_positions,model,np)[0]:
            raise ValueError(
                f"Invalid rest cage geometry on GPU solver init (min_J={min_j_rest:.4g}, inverted={inv_rest})"
            )
        self._init_min_j = float(min_j_rest)

        adapter, info = select_wgpu_adapter(backend)
        self.adapter_info = info
        self.backend_name = str(info.get("backend_type", "")).lower()
        self.adapter_name = str(info.get("device", ""))

        # Single persistent GPUDevice for the entire worker lifetime!
        self.device = adapter.request_device_sync()
        self.queue = self.device.queue
        self.device_creations = 1
        self._buffers: list[Any] = []

        adir = _assets_dir()
        w_bytes = (adir / "tiny_nedo_v2_w32.f32.bin").read_bytes()
        m_phys = self.device.create_shader_module(code=(adir / "physics_grad.wgsl").read_text("utf-8"))
        m_tet = self.device.create_shader_module(code=(adir / "tet_grad.wgsl").read_text("utf-8"))
        m_nedo = self.device.create_shader_module(code=(adir / "tiny_nedo_v2.wgsl").read_text("utf-8"))
        m_dat = self.device.create_shader_module(code=(adir / "planar_dat.wgsl").read_text("utf-8"))
        m_rd = self.device.create_shader_module(code=(adir / "relative_damping.wgsl").read_text("utf-8"))

        def mk_pipe(mod: Any, ep: str) -> Any:
            return self.device.create_compute_pipeline(layout="auto", compute={"module": mod, "entry_point": ep})

        pipes = {
            "prepare": mk_pipe(m_phys, "prepare_step"),
            "rel_damp": mk_pipe(m_rd, "apply_relative_damping"),
            "bp_clear": mk_pipe(m_phys, "bp_clear_vt"),
            "vgrad": mk_pipe(m_phys, "vertex_grad_sdf"),
            "tet": mk_pipe(m_tet, "tet_elastic_grad"),
            "resolve": mk_pipe(m_phys, "grad_resolve"),
            "n_reduce": mk_pipe(m_nedo, "nedo_reduce"),
            "n_encode": mk_pipe(m_nedo, "nedo_encode"),
            "n_restrict": mk_pipe(m_nedo, "nedo_restrict"),
            "n_c1": mk_pipe(m_nedo, "nedo_coarse1"),
            "n_c2": mk_pipe(m_nedo, "nedo_coarse2"),
            "n_prolong": mk_pipe(m_nedo, "nedo_prolong"),
            "n_update": mk_pipe(m_nedo, "nedo_update"),
            "n_scale": mk_pipe(m_nedo, "nedo_scale"),
            "n_finish": mk_pipe(m_nedo, "nedo_finish"),
            "dat_init": mk_pipe(m_dat, "dat_init"),
            "dat_apply_pred": mk_pipe(m_dat, "dat_apply_pred"),
            "dat_apply": mk_pipe(m_dat, "dat_apply_and_accept"),
            "dat_commit": mk_pipe(m_dat, "dat_commit_scale"),
            "finish_step": mk_pipe(m_dat, "finish_step"),
        }

        # Build fine CSR & coarse V-cycle graph once at INIT
        (
            csr_row_ptr,
            csr_neighbors,
            cluster_id,
            cluster_inv_size,
            coarse_row_ptr,
            coarse_neighbors,
        ) = _build_csr_and_coarse_graph(self.n, model.tets, cluster_size=16)

        self.c_count = int(len(cluster_inv_size))
        self.wg_v = (self.n + 63) // 64
        self.wg_t = (self.t_count + 63) // 64
        self.wg_c = (self.c_count + 63) // 64
        self.wg_bp_clear = max((self.hash_mask + 1 + 63) // 64, self.wg_v)

        S = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.COPY_SRC
        U = wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST
        XFER = wgpu.BufferUsage.COPY_SRC | wgpu.BufferUsage.COPY_DST

        def mk_buf(data_or_size: Any, usage: int) -> Any:
            if isinstance(data_or_size, int):
                sz = max(16, ((data_or_size + 15) // 16) * 16)
                buf = self.device.create_buffer(size=sz, usage=usage)
            else:
                raw = data_or_size.tobytes() if hasattr(data_or_size, "tobytes") else bytes(data_or_size)
                sz = max(16, ((len(raw) + 15) // 16) * 16)
                if len(raw) < sz:
                    raw = raw + bytes(sz - len(raw))
                buf = self.device.create_buffer_with_data(data=raw, usage=usage)
            self._buffers.append(buf)
            return buf

        # Prepare GPU static geometry arrays
        pinned_f32 = model.pin_mask.astype(np.float32)
        self._pinned_f32 = pinned_f32

        pos_init = np.zeros((self.n, 4), dtype=np.float32)
        pos_init[:, :3] = model.rest_positions
        pos_init[:, 3] = model.vertex_mass

        rest_pos = np.zeros((self.n, 4), dtype=np.float32)
        rest_pos[:, :3] = model.rest_positions
        # Store cage_id in rest_pos.w so interactive finger pinch stays isolated to one cage!
        rest_pos[:, 3] = model.vertex_cage_ids.astype(np.float32)

        vel_init = np.zeros((self.n, 4), dtype=np.float32)
        vel_init[:, 3] = pinned_f32

        pin_init = np.zeros((self.n, 4), dtype=np.float32)
        pin_init[:, :3] = model.rest_positions
        pin_init[:, 3] = pinned_f32

        tet_dm_inv_gpu = np.zeros((self.t_count * 3, 4), dtype=np.float32)
        tet_dm_inv_gpu[0::3, :3] = model.tet_dm_inv[:, 0, :]
        tet_dm_inv_gpu[1::3, :3] = model.tet_dm_inv[:, 1, :]
        tet_dm_inv_gpu[2::3, :3] = model.tet_dm_inv[:, 2, :]

        tet_mat = model.build_tet_mat()
        tets_u32 = np.ascontiguousarray(model.tets, dtype=np.uint32)
        vert_cage_u32 = np.ascontiguousarray(model.vertex_cage_ids, dtype=np.uint32)

        init_ls = math.log(1e-4)
        self._log_scale_init = np.array(
            [init_ls, init_ls, init_ls, 0.0, init_ls, init_ls, init_ls, 0.0],
            dtype=np.float32,
        )

        # Uniform buffers
        self.sim_u = mk_buf(256, U)
        self.tet_u = mk_buf(struct.pack("<4I", self.t_count, 0, 0, 0), U)
        self.nedo_u = mk_buf(struct.pack("<4I", self.n, self.wg_v, self.c_count, 0), U)
        self.dat_u = mk_buf(128, U)
        self.cap_u = mk_buf(16 + _MAX_CAPSULES * 48, U)
        self.rd_u = mk_buf(16 + _MAX_CAGES * 48, U)

        # Batched per-substep upload buffers for single-submit linear interpolation
        self._pin_nbytes = self.n * 16
        self._pin_stride = _align_up(self._pin_nbytes, 256)
        self._rd_nbytes = 16 + _MAX_CAGES * 48
        self._rd_stride = _align_up(self._rd_nbytes, 256)
        self._cap_nbytes = 16 + _MAX_CAPSULES * 48
        self._cap_stride = _align_up(self._cap_nbytes, 256)

        self.pin_upload_buf = mk_buf(_MAX_SUBSTEPS * self._pin_stride, XFER)
        self.rd_upload_buf = mk_buf(_MAX_SUBSTEPS * self._rd_stride, XFER)
        self.cap_upload_buf = mk_buf(_MAX_SUBSTEPS * self._cap_stride, XFER)

        # Static topology & weights buffers
        self.weights_buf = mk_buf(w_bytes, S)
        self.rest_pos_buf = mk_buf(rest_pos, S)
        self.vert_cage_buf = mk_buf(vert_cage_u32, S)
        self.tets_buf = mk_buf(tets_u32, S)
        self.tet_dm_buf = mk_buf(tet_dm_inv_gpu, S)
        self.tet_mat_buf = mk_buf(tet_mat, S)
        self.csr_row_buf = mk_buf(csr_row_ptr, S)
        self.csr_nbr_buf = mk_buf(csr_neighbors, S)
        self.cluster_id_buf = mk_buf(cluster_id, S)
        self.cluster_inv_buf = mk_buf(cluster_inv_size, S)
        self.coarse_row_buf = mk_buf(coarse_row_ptr, S)
        self.coarse_nbr_buf = mk_buf(coarse_neighbors, S)
        self.pin_targets_buf = mk_buf(pin_init, S)

        # Dynamic state buffers
        self.pos_curr_buf = mk_buf(pos_init, S)
        self.vel_curr_buf = mk_buf(vel_init, S)
        self.inertial_buf = mk_buf(pos_init, S)
        self.candidate_buf = mk_buf(pos_init, S)
        self.grad_buf = mk_buf(self.n * 16, S)
        self.grad_acc_buf = mk_buf(self.n * 32, S)
        self.raw_grad_buf = mk_buf(self.n * 16, S)
        self.last_grad_buf = mk_buf(self.n * 16, S)
        self.last_update_buf = mk_buf(self.n * 16, S)
        self.log_scale_buf = mk_buf(self._log_scale_init, S)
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

        # A/B double-buffered combined staging buffers (pos_curr + raw_grad in one map_async!)
        self.pos_nbytes = self.n * 16
        self._staging_stride = _align_up(self.pos_nbytes, 256)
        self._orientation_offset = self._staging_stride + self.pos_nbytes
        self._staging_total = self._orientation_offset + 32
        self.orientation_status_buf = mk_buf(32, S)
        self.staging_ab = [
            mk_buf(self._staging_total, wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.MAP_READ),
            mk_buf(self._staging_total, wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.MAP_READ),
        ]
        self._staging_cursor = 0

        def bg(pipe: Any, group: int, pairs: list[tuple[int, Any]]) -> Any:
            return self.device.create_bind_group(
                layout=pipe.get_bind_group_layout(group),
                entries=[{"binding": idx, "resource": {"buffer": buf}} for idx, buf in pairs],
            )

        # Jacobi projection of compressed tets before velocity is committed.
        # Corner indices are grouped once, with no per-substep CPU readback.
        guard = self.device.create_shader_module(code=(adir / "volume_guard.wgsl").read_text("utf-8"))
        project = mk_pipe(guard, "project_volume")
        gather = mk_pipe(guard, "gather_volume_proposal")
        corners = tets_u32.ravel()
        offsets = np.r_[0, np.bincount(corners, minlength=self.n).cumsum()].astype(np.uint32)
        changes = mk_buf(len(corners) * 16, S)
        project_bg = bg(project, 0, [
            (0, self.tets_buf), (1, self.tet_mat_buf), (2, self.pos_curr_buf),
            (3, self.candidate_buf), (4, changes),
        ])
        gather_bg = bg(gather, 0, [
            (3, self.candidate_buf), (4, changes), (5, mk_buf(offsets, S)),
            (6, mk_buf(np.argsort(corners, kind="stable").astype(np.uint32), S)),
            (7, self.update_out_buf),
        ])
        volume_pair = [(project, (project_bg,), self.wg_t), (gather, (gather_bg,), self.wg_v)]

        p = pipes
        stages = {
            "prepare": (
                p["prepare"],
                (
                    bg(p["prepare"], 0, [(0, self.sim_u)]),
                    bg(
                        p["prepare"],
                        1,
                        [
                            (0, self.pos_curr_buf),
                            (1, self.vel_curr_buf),
                            (2, self.inertial_buf),
                            (3, self.candidate_buf),
                            (5, self.update_out_buf),
                        ],
                    ),
                    bg(p["prepare"], 2, []),
                    bg(p["prepare"], 3, [(0, self.cap_u), (1, self.pin_targets_buf)]),
                ),
                self.wg_v,
            ),
            "rel_damp": (
                p["rel_damp"],
                (
                    bg(
                        p["rel_damp"],
                        0,
                        [
                            (0, self.rd_u),
                            (1, self.vert_cage_buf),
                            (2, self.pos_curr_buf),
                            (3, self.vel_curr_buf),
                            (4, self.inertial_buf),
                            (5, self.update_out_buf),
                        ],
                    ),
                ),
                self.wg_v,
            ),
            "bp_clear": (
                p["bp_clear"],
                (
                    bg(p["bp_clear"], 0, [(0, self.sim_u)]),
                    bg(p["bp_clear"], 1, [(3, self.candidate_buf), (7, self.snapshot_buf)]),
                    bg(p["bp_clear"], 2, [(0, self.bp_table_buf), (3, self.pair_counts_buf)]),
                ),
                self.wg_bp_clear,
            ),
            "dat_init": (
                p["dat_init"],
                (
                    bg(p["dat_init"], 0, [(0, self.dat_u), (6, self.cap_u)]),
                    bg(
                        p["dat_init"],
                        1,
                        [
                            (0, self.pos_curr_buf),
                            (2, self.candidate_buf),
                            (3, self.update_out_buf),
                            (8, self.frac_u32_buf),
                            (9, self.snapshot_buf),
                        ],
                    ),
                ),
                self.wg_v,
            ),
            "dat_apply_pred": (
                p["dat_apply_pred"],
                (
                    bg(p["dat_apply_pred"], 0, [(0, self.dat_u)]),
                    bg(
                        p["dat_apply_pred"],
                        1,
                        [
                            (2, self.candidate_buf),
                            (3, self.update_out_buf),
                            (8, self.frac_u32_buf),
                            (9, self.snapshot_buf),
                        ],
                    ),
                ),
                self.wg_v,
            ),
            "vgrad": (
                p["vgrad"],
                (
                    bg(p["vgrad"], 0, [(0, self.sim_u), (7, self.rest_pos_buf)]),
                    bg(
                        p["vgrad"],
                        1,
                        [
                            (0, self.pos_curr_buf),
                            (1, self.vel_curr_buf),
                            (2, self.inertial_buf),
                            (3, self.candidate_buf),
                            (4, self.grad_buf),
                            (6, self.grad_acc_buf),
                        ],
                    ),
                    bg(p["vgrad"], 2, []),
                    bg(p["vgrad"], 3, [(0, self.cap_u)]),
                ),
                self.wg_v,
            ),
            "tet": (
                p["tet"],
                (
                    bg(
                        p["tet"],
                        0,
                        [
                            (0, self.tet_u),
                            (1, self.tets_buf),
                            (2, self.tet_dm_buf),
                            (3, self.tet_mat_buf),
                            (4, self.candidate_buf),
                            (5, self.grad_acc_buf),
                        ],
                    ),
                ),
                self.wg_t,
            ),
            "resolve": (
                p["resolve"],
                (
                    bg(p["resolve"], 0, [(0, self.sim_u)]),
                    bg(p["resolve"], 1, [(4, self.grad_buf), (6, self.grad_acc_buf)]),
                ),
                self.wg_v,
            ),
            "n_reduce": (
                p["n_reduce"],
                (
                    bg(p["n_reduce"], 0, [(0, self.nedo_u)]),
                    bg(p["n_reduce"], 1, [(0, self.grad_buf), (1, self.raw_grad_buf)]),
                    bg(
                        p["n_reduce"],
                        2,
                        [(0, self.reduce_stats_buf), (4, self.pool_acc_buf), (5, self.coarse_acc_buf)],
                    ),
                ),
                self.wg_v,
            ),
            "n_encode": (
                p["n_encode"],
                (
                    bg(p["n_encode"], 0, [(0, self.nedo_u), (1, self.weights_buf)]),
                    bg(
                        p["n_encode"],
                        1,
                        [
                            (1, self.raw_grad_buf),
                            (2, self.last_grad_buf),
                            (3, self.last_update_buf),
                            (4, self.log_scale_buf),
                        ],
                    ),
                    bg(p["n_encode"], 2, [(0, self.reduce_stats_buf), (1, self.h0_buf), (2, self.v_buf)]),
                ),
                self.wg_v,
            ),
            "n_restrict": (
                p["n_restrict"],
                (
                    bg(p["n_restrict"], 0, [(0, self.nedo_u), (4, self.cluster_id_buf)]),
                    bg(p["n_restrict"], 1, []),
                    bg(p["n_restrict"], 2, [(2, self.v_buf), (5, self.coarse_acc_buf)]),
                ),
                self.wg_v,
            ),
            "n_c1": (
                p["n_c1"],
                (
                    bg(
                        p["n_c1"],
                        0,
                        [
                            (0, self.nedo_u),
                            (1, self.weights_buf),
                            (5, self.cluster_inv_buf),
                            (6, self.coarse_row_buf),
                            (7, self.coarse_nbr_buf),
                        ],
                    ),
                    bg(p["n_c1"], 1, []),
                    bg(p["n_c1"], 2, [(5, self.coarse_acc_buf), (6, self.coarse_h_buf)]),
                ),
                self.wg_c,
            ),
            "n_c2": (
                p["n_c2"],
                (
                    bg(
                        p["n_c2"],
                        0,
                        [
                            (0, self.nedo_u),
                            (1, self.weights_buf),
                            (6, self.coarse_row_buf),
                            (7, self.coarse_nbr_buf),
                        ],
                    ),
                    bg(p["n_c2"], 1, []),
                    bg(p["n_c2"], 2, [(6, self.coarse_h_buf), (7, self.coarse_out_buf)]),
                ),
                self.wg_c,
            ),
            "n_prolong": (
                p["n_prolong"],
                (
                    bg(p["n_prolong"], 0, [(0, self.nedo_u), (4, self.cluster_id_buf)]),
                    bg(p["n_prolong"], 1, []),
                    bg(p["n_prolong"], 2, [(1, self.h0_buf), (7, self.coarse_out_buf)]),
                ),
                self.wg_v,
            ),
            "n_update": (
                p["n_update"],
                (
                    bg(
                        p["n_update"],
                        0,
                        [
                            (0, self.nedo_u),
                            (1, self.weights_buf),
                            (2, self.csr_row_buf),
                            (3, self.csr_nbr_buf),
                        ],
                    ),
                    bg(p["n_update"], 1, []),
                    bg(
                        p["n_update"],
                        2,
                        [(1, self.h0_buf), (2, self.v_buf), (3, self.dir_buf), (4, self.pool_acc_buf)],
                    ),
                ),
                self.wg_v,
            ),
            "n_scale": (
                p["n_scale"],
                (
                    bg(p["n_scale"], 0, [(0, self.nedo_u), (1, self.weights_buf)]),
                    bg(p["n_scale"], 1, [(4, self.log_scale_buf)]),
                    bg(p["n_scale"], 2, [(4, self.pool_acc_buf)]),
                ),
                1,
            ),
            "n_finish": (
                p["n_finish"],
                (
                    bg(p["n_finish"], 0, [(0, self.nedo_u)]),
                    bg(
                        p["n_finish"],
                        1,
                        [(1, self.raw_grad_buf), (4, self.log_scale_buf), (5, self.update_out_buf)],
                    ),
                    bg(p["n_finish"], 2, [(3, self.dir_buf)]),
                ),
                self.wg_v,
            ),
            "dat_apply": (
                p["dat_apply"],
                (
                    bg(p["dat_apply"], 0, [(0, self.dat_u)]),
                    bg(
                        p["dat_apply"],
                        1,
                        [
                            (2, self.candidate_buf),
                            (3, self.update_out_buf),
                            (4, self.raw_grad_buf),
                            (5, self.last_grad_buf),
                            (6, self.last_update_buf),
                            (8, self.frac_u32_buf),
                            (9, self.snapshot_buf),
                        ],
                    ),
                ),
                self.wg_v,
            ),
            "dat_commit": (
                p["dat_commit"],
                (bg(p["dat_commit"], 0, []), bg(p["dat_commit"], 1, [(7, self.log_scale_buf)])),
                1,
            ),
            "finish_step": (
                p["finish_step"],
                (
                    bg(p["finish_step"], 0, [(0, self.dat_u)]),
                    bg(
                        p["finish_step"],
                        1,
                        [(0, self.pos_curr_buf), (1, self.vel_curr_buf), (2, self.candidate_buf)],
                    ),
                ),
                self.wg_v,
            ),
        }

        # Build precise auto-layout bindings for the new optional proof entries.
        def proof_stage(entry, g0, g1, g2, wg):
            pipe = mk_pipe(m_dat, entry)
            return (pipe, (bg(pipe, 0, g0), bg(pipe, 1, g1), bg(pipe, 2, g2)), wg)
        status = [(2, self.orientation_status_buf)]
        vert_trial = [(2, self.candidate_buf), (3, self.update_out_buf)]
        proof = [
            proof_stage("orientation_reset", [], [], status, 1),
            proof_stage("dat_freeze_trial", [(0,self.dat_u)], vert_trial + [(8,self.frac_u32_buf),(9,self.snapshot_buf)], status,self.wg_v),
            proof_stage("orientation_reduce", [], vert_trial, [(0,self.tets_buf),(1,self.tet_mat_buf),*status],self.wg_t),
            proof_stage("orientation_verify", [], vert_trial, [(0,self.tets_buf),(1,self.tet_mat_buf),*status],self.wg_t),
        ]
        recovery_proof = proof[:2] + [
            proof_stage("orientation_reduce_recovery", [], vert_trial, [(0,self.tets_buf),(1,self.tet_mat_buf),*status],self.wg_t),
            proof_stage("orientation_verify_recovery", [], vert_trial, [(0,self.tets_buf),(1,self.tet_mat_buf),*status],self.wg_t),
        ]
        record_actual = proof_stage("orientation_record_actual", [], [], status, 1)
        proof.append(record_actual)
        recovery_proof.append(record_actual)
        pred_proven = proof_stage("dat_apply_pred_proven", [(0,self.dat_u)], vert_trial,status,self.wg_v)
        accept_proven = proof_stage("dat_apply_and_accept_proven",[(0,self.dat_u)],vert_trial+[(4,self.raw_grad_buf),(5,self.last_grad_buf),(6,self.last_update_buf)],status,self.wg_v)
        commit_proven = proof_stage("dat_commit_scale_proven",[],[(7,self.log_scale_buf)],status,1)
        self._pre_ops = [stages[k] for k in ("prepare", "rel_damp", "bp_clear", "dat_init")] + proof + [pred_proven]
        self._iter_ops = [
            stages[k]
            for k in (
                "vgrad",
                "tet",
                "resolve",
                "n_reduce",
                "n_encode",
                "n_restrict",
                "n_c1",
                "n_c2",
                "n_prolong",
                "n_update",
                "n_scale",
                "n_finish",
                "dat_init",
            )
        ] + proof + [accept_proven,commit_proven]
        self._volume_ops = (volume_pair + [stages["dat_init"]] + recovery_proof + [pred_proven]) * 3
        self._post_op = stages["finish_step"]

        # Host-side simulation tracking & safety state
        self._pin_template = np.zeros((self.n, 4), dtype=np.float32)
        self._pin_template[:, :3] = model.rest_positions
        self._pin_template[:, 3] = pinned_f32
        self._zeros_n4 = np.zeros((self.n, 4), dtype=np.float32)
        self._vel_zero = np.zeros((self.n, 4), dtype=np.float32)
        self._vel_zero[:, 3] = pinned_f32

        self.prev_pins = model.rest_pin_positions()
        self.prev_capsules: Any | None = None
        self.prev_frame: int | None = None
        self.has_stepped = False
        self.last_safe_pos = model.rest_positions.copy()
        self.last_safe_pins = self.prev_pins.copy()
        self._uploaded_vertex_mass = model.vertex_mass.copy()
        self._gpu_state_corrupted = False
        self.param_rev = 0
        self.frames_completed = 0
        self.substeps_total = 0
        self.recoveries_total = 0
        self.param_updates_total = 0
        self.resets_total = 0
        self.warnings: deque[str] = deque(maxlen=64)
        self._last_worker_ms = 0.0
        self._last_min_j = float(self._init_min_j)
        self._last_grad_rms = 0.0
        self._orientation_diag = {"kind":"init", "continuous_proof":False}

    def _upload_state(self, xyz: Any, pin_targets: Any | None = None, cages: list[int] | None = None) -> None:
        np = self._np
        pos4 = np.zeros((self.n, 4), dtype=np.float32)
        pos4[:, :3] = np.asarray(xyz, dtype=np.float32)
        pos4[:, 3] = self.model.vertex_mass
        pin_buf = self._pin_template.copy()
        pin_buf[:, :3] = pos4[:, :3]
        if pin_targets is not None and self.p_count > 0:
            pin_buf[self.model.pin_indices, :3] = np.asarray(pin_targets, dtype=np.float32)
        if cages is None or len(cages) == self.num_cages:
            spans = [(0, self.n)]
            self.queue.write_buffer(self.log_scale_buf, 0, self._log_scale_init.tobytes())
            self._uploaded_vertex_mass = self.model.vertex_mass.copy()
        else:
            spans = [self.model.cage_vert_slices[ci] for ci in cages]
        for start, end in spans:
            offset = start * pos4.strides[0]
            raw_pos = pos4[start:end].tobytes()
            for buf in (self.pos_curr_buf, self.inertial_buf, self.candidate_buf):
                self.queue.write_buffer(buf, offset, raw_pos)
            self.queue.write_buffer(self.vel_curr_buf, offset, self._vel_zero[start:end].tobytes())
            self.queue.write_buffer(self.pin_targets_buf, offset, pin_buf[start:end].tobytes())
            for buf in (self.last_grad_buf, self.last_update_buf, self.raw_grad_buf):
                self.queue.write_buffer(buf, offset, self._zeros_n4[start:end].tobytes())

    def reset(self, pin_targets: Any | None = None) -> tuple[bool, str]:
        if self._gpu_state_corrupted:
            raise RuntimeError("Fatal GPU solver error: GPU material state is corrupted after failed upload")
        np = self._np
        if pin_targets is not None and self.p_count == 0:
            try:
                pins_check = np.asarray(pin_targets, dtype=np.float32)
            except Exception as exc:
                return False, f"Reset pin_targets invalid: {exc}"
            if pins_check.size != 0:
                return False, f"Reset pin_targets must be empty for 0-pin model, got shape {pins_check.shape}"
        if pin_targets is not None and self.p_count > 0:
            try:
                pins_arr = np.asarray(pin_targets, dtype=np.float32)
                if pins_arr.shape != (self.p_count, 3):
                    return False, f"Reset pin_targets shape {pins_arr.shape} != ({self.p_count}, 3)"
                if not np.isfinite(pins_arr).all():
                    return False, "Reset pin_targets contains non-finite values"
                init_xyz = self._compute_kinematic_cages(self.model, pins_arr, exact_pins=True)
            except Exception as exc:
                return False, f"Reset pin_targets invalid: {exc}"
            ok, min_j, inv = self._validate_cage_state(
                init_xyz, self.model.tets, self.model.tet_volume, min_j_floor=0.0
            )
            if not ok or not _live_gpu_discrete_ok(init_xyz,self.model,np)[0]:
                msg = f"Reset pin_targets violates J>=0.18 discrete guard (min_J={min_j:.4g}, inverted={inv})"
                self.warnings.append(msg)
                return False, msg
            next_pins = pins_arr.copy()
        else:
            init_xyz = self.model.rest_positions.copy()
            next_pins = self.model.rest_pin_positions()
            ok, min_j, inv = self._validate_cage_state(
                init_xyz, self.model.tets, self.model.tet_volume, min_j_floor=0.0
            )
            if not ok or not _live_gpu_discrete_ok(init_xyz,self.model,np)[0]:
                msg = f"Invalid rest cage: J>=0.18 discrete guard not satisfied (min_J={min_j:.4g}, inverted={inv})"
                self.warnings.append(msg)
                return False, msg

        next_pins=init_xyz[self.model.pin_indices].copy()
        self._orientation_diag={"kind":"explicit_reset","continuous_proof":False,
                                "min_j":float(min_j),"accepted":True}
        self._upload_state(init_xyz, next_pins if self.p_count > 0 else None)
        self.prev_pins = next_pins
        self.last_safe_pos = init_xyz.copy()
        self.last_safe_pins = next_pins.copy()
        self.prev_capsules = None
        self.prev_frame = None
        self.has_stepped = False
        self.resets_total += 1
        self._last_min_j = float(min_j)
        self._last_grad_rms = 0.0
        return True, "ok"

    def update_params(
        self,
        params: dict[str, Any],
        *,
        param_rev: int,
        cage_index: int | None = None,
    ) -> dict[str, Any]:
        np = self._np
        if self._gpu_state_corrupted:
            raise RuntimeError("Fatal GPU solver error: GPU material state is corrupted after failed rollback")
        if type(param_rev) is not int:
            raise ValueError(f"param_rev must be an int, got {param_rev!r}")
        rev_int = int(param_rev)
        if rev_int <= self.param_rev:
            raise ValueError(f"Non-increasing param_rev {rev_int} <= current {self.param_rev}")
        # Stage candidate arrays WITHOUT mutating self.model until GPU uploads succeed!
        tet_mat, new_mass, _mass_dirty, summaries, commit_fn = self._stage_materials(
            self.model, params, cage_index=cage_index
        )
        tet_mat_bytes = tet_mat.tobytes()
        mass_needs_upload = not np.array_equal(new_mass, self._uploaded_vertex_mass)
        orig_pos_bytes: bytes | None = None
        new_pos_bytes: bytes | None = None
        if mass_needs_upload:
            try:
                raw = self.queue.read_buffer(self.pos_curr_buf)
                orig_pos_bytes = bytes(raw)
                pos4 = np.frombuffer(orig_pos_bytes, dtype=np.float32).reshape(self.n, 4).copy()
                pos4[:, 3] = new_mass
                new_pos_bytes = pos4.tobytes()
            except Exception as read_exc:
                raise RuntimeError(
                    f"Fatal GPU readback failure during PARAMS update ({type(read_exc).__name__}): {read_exc}"
                ) from read_exc

        # Protect BOTH GPU buffer writes in one transaction; any upload or rollback failure is FATAL
        # (wrapped in RuntimeError so worker never converts partial GPU failure into negative PARAMS_ACK)
        pos_written = False
        try:
            if new_pos_bytes is not None:
                self.queue.write_buffer(self.pos_curr_buf, 0, new_pos_bytes)
                pos_written = True
            self.queue.write_buffer(self.tet_mat_buf, 0, tet_mat_bytes)
        except Exception as upload_exc:
            self._gpu_state_corrupted = True
            if pos_written and orig_pos_bytes is not None:
                try:
                    self.queue.write_buffer(self.pos_curr_buf, 0, orig_pos_bytes)
                except Exception as restore_exc:
                    raise RuntimeError(
                        f"Fatal GPU PARAMS rollback failure after {type(upload_exc).__name__} "
                        f"({upload_exc}); restore failed ({type(restore_exc).__name__}): {restore_exc}"
                    ) from restore_exc
            raise RuntimeError(
                f"Fatal GPU buffer upload failure during PARAMS update ({type(upload_exc).__name__}): {upload_exc}"
            ) from upload_exc
        commit_fn()
        if mass_needs_upload:
            self._uploaded_vertex_mass = new_mass.copy()
        self.param_rev = rev_int
        self.param_updates_total += 1
        return {
            "param_rev": self.param_rev,
            "device_creations": self.device_creations,
            "substeps_per_frame": int(self.model.substeps_per_frame),
            "iterations": int(self.model.iterations),
            "cages": summaries,
        }

    def _postprocess_readback(
        self,
        pos_xyz: Any,
        grad4: Any,
        target_pins: Any,
        kin_cage: Any,
        out_flags: int,
        proof_invalid: bool = False,
        recovery_context: bool | None = None,
    ) -> tuple[Any, Any, Any, float, int, float, float, int, str | None]:
        """Validate actual endpoints; direct CPU callers with context None attest
        no external colliders or unresolved resident optimizer state. Native step
        supplies an explicit context and checks resident shared scale on faults.
        """
        from nedo_hybrid.live_protocol import OUT_FLAG_INVERSION_RECOVERED

        np = self._np
        warning_msg: str | None = None
        pos_ok, min_j, inverted_tets = self._validate_cage_state(
            pos_xyz, self.model.tets, self.model.tet_volume, min_j_floor=0.0
        )
        prior=self.last_safe_pos.copy()
        before_j,after_j,bad_j=_live_gpu_transition(prior,pos_xyz,self.model,np)
        self._orientation_diag={"kind":"continuous", "continuous_proof":False,
            "before_min_j":_live_gpu_min_json(before_j,np), "proposed_min_j":_live_gpu_min_json(after_j,np),
            "cpu_violation_count":int(bad_j.sum()), "preexisting_subfloor_count":int((before_j<_LIVE_GPU_J_FLOOR).sum())}
        kin_ref = kin_cage
        if pos_ok and np.isfinite(kin_ref).all():
            max_disp = float(np.max(np.linalg.norm(pos_xyz - kin_ref, axis=1)))
        else:
            max_disp = float("inf")

        # Authoritative CPU topology mask + check ALL 4 readback components (catches [NaN, NaN, NaN, NaN])
        free_mask = ~self.model.pin_mask
        free_grad = grad4[free_mask]
        if len(free_grad) == 0:
            grad_ok = True
            grad_rms = 0.0
        elif not bool(np.isfinite(free_grad).all()):
            grad_ok = False
            grad_rms = float("nan")
        else:
            xyz = free_grad[:, :3].astype(np.float64)
            grad_rms = float(np.sqrt(np.mean(np.sum(xyz * xyz, axis=1))))
            grad_ok = bool(math.isfinite(grad_rms))

        if proof_invalid or bad_j.any() or (not pos_ok) or (not grad_ok) or (not math.isfinite(max_disp)) or (max_disp > 2.0):
            self.recoveries_total += 1
            out_flags |= OUT_FLAG_INVERSION_RECOVERED
            # A local discrete correction is allowed only after disjoint swept
            # endpoint and per-cell Bernstein proof, no external colliders, and
            # no unresolved global state. Native scale read is fault-only.
            shared_ok=False
            if not proof_invalid and recovery_context is not False:
                if recovery_context is None:
                    shared_ok=True  # explicit CPU-only direct-call contract
                else:
                    try:
                        scale=np.frombuffer(self.queue.read_buffer(self.log_scale_buf),dtype=np.float32)
                        shared_ok=(scale.shape==(8,) and bool(np.isfinite(scale).all())
                            and bool(np.all((scale.reshape(2,4)[:,:3]>=-11.5)&(scale.reshape(2,4)[:,:3]<=.5)))
                            and bool(np.all(scale.reshape(2,4)[:,3]==0.0)))
                    except Exception:
                        shared_ok=False
            partial=_live_gpu_partial_recovery(prior,pos_xyz,grad4,kin_cage,self.model,np) if shared_ok else None
            kept_history_verified=None
            if partial is not None and recovery_context is True:
                # Shared scale finiteness is insufficient: retained optimizer
                # history must also be actual, complete and finite. These two
                # COPY_SRC reads are fault-only; healthy normal frames never read.
                try:
                    kept=np.ones(len(prior),dtype=bool)
                    for ci in partial[2]:
                        kept[slice(*self.model.cage_vert_slices[ci])]=False
                    kept_history_verified=True
                    for buf in (self.last_grad_buf,self.last_update_buf):
                        history=np.frombuffer(self.queue.read_buffer(buf),dtype=np.float32)
                        if history.shape!=(len(prior)*4,) or not np.isfinite(history.reshape(-1,4)[kept]).all():
                            kept_history_verified=False
                    if not kept_history_verified:
                        partial=None
                except Exception:
                    kept_history_verified=False
                    partial=None
            self._orientation_diag["kept_history_verified"]=kept_history_verified
            if partial is not None:
                merged,merged_kin,failed,min_gap=partial
                okay,min_j,inverted_tets=self._validate_cage_state(merged,self.model.tets,self.model.tet_volume)
                if okay:
                    safe_pins=merged[self.model.pin_indices].copy()
                    self._upload_state(merged,safe_pins if self.p_count else None,failed)
                    self.last_safe_pos=merged.copy();self.last_safe_pins=safe_pins.copy()
                    grad=grad4[:,:3].astype(np.float64).copy()
                    for ci in failed:
                        grad[slice(*self.model.cage_vert_slices[ci])]=0.0
                    grad_rms=float(np.sqrt(np.mean(np.sum(grad[free_mask]**2,axis=1)))) if free_mask.any() else 0.0
                    max_disp=float(np.max(np.linalg.norm(merged.astype(np.float64)-merged_kin.astype(np.float64),axis=1)))
                    warning_msg=f"Discrete partial recovery: restored prior cages={failed}; retained independently proved endpoints."
                    self.warnings.append(warning_msg)
                    self._orientation_diag.update({"accepted":False,"partial_accepted":True,
                        "failed_cages":list(failed),"discrete_recovery_bernstein":True,
                        "discrete_recovery_separation_m":min_gap})
                    return merged,merged_kin,safe_pins,float(min_j),int(inverted_tets),max_disp,grad_rms,out_flags,warning_msg
            # The prior actual endpoint is the only complete known-safe frame.
            # No pin overwrite or unproved local cage splice may enter here.
            ok, min_j, inverted_tets=self._validate_cage_state(prior,self.model.tets,self.model.tet_volume)
            if not ok or not np.isfinite(before_j).all() or np.any(before_j<=0):
                raise RuntimeError("No verified prior state for orientation recovery")
            pos_xyz=prior
            safe_pins=prior[self.model.pin_indices].copy()
            kin_ref=prior.copy()
            warning_msg=("Continuous orientation/health guard rejected actual frame: "
                         f"proof_invalid={proof_invalid}, tet_regressions={int(bad_j.sum())}, "
                         f"pos_ok={pos_ok}, grad_ok={grad_ok}; restored previous verified state.")
            self.warnings.append(warning_msg)
            self._upload_state(pos_xyz,safe_pins if self.p_count else None)
            self.last_safe_pos=pos_xyz.copy()
            self.last_safe_pins=safe_pins.copy()
            self._orientation_diag["accepted"]=False
            return pos_xyz,kin_ref,safe_pins,float(min_j),int(inverted_tets),0.0,0.0,out_flags,warning_msg

        committed_pins=pos_xyz[self.model.pin_indices].copy()
        self.last_safe_pos=pos_xyz.copy()
        self.last_safe_pins=committed_pins.copy()
        self._orientation_diag["accepted"]=True
        self._orientation_diag["continuous_proof"]=True
        return pos_xyz,kin_ref,committed_pins,float(min_j),int(inverted_tets),max_disp,grad_rms,out_flags,None

    def step(self, pose: Any) -> dict[str, Any]:
        """Advance simulation for one ``LivePoseInput`` and return output dict."""
        if self._gpu_state_corrupted:
            raise RuntimeError("Fatal GPU solver error: GPU material state is corrupted after failed rollback")
        from nedo_hybrid.live_protocol import (
            DT_MODE_INTERACTIVE_CLOCK,
            DT_MODE_RESET_JUMP,
            DT_MODE_TIMELINE_STEP,
            OUT_FLAG_GRAB_ACTIVE,
            OUT_FLAG_INVERSION_RECOVERED,
            OUT_FLAG_RESET_APPLIED,
        )

        np = self._np
        wgpu = self._wgpu
        t0 = time.perf_counter()

        target_pins = np.asarray(pose.pin_targets, dtype=np.float32)
        kin_cage = self._compute_kinematic_cages(self.model, target_pins)
        out_flags = 0

        # Teleport / timeline-jump detection
        max_pin_jump = (
            float(np.max(np.linalg.norm(target_pins - self.prev_pins, axis=1)))
            if self.p_count > 0
            else 0.0
        )
        need_reset = pose.dt_mode == DT_MODE_RESET_JUMP
        if not need_reset and not self.has_stepped and max_pin_jump > _FIRST_POSE_SNAP_THRESHOLD_M:
            need_reset = True
        if not need_reset and pose.dt_mode == DT_MODE_TIMELINE_STEP and self.prev_frame is not None:
            df = int(pose.frame) - int(self.prev_frame)
            if df < 0 or df > _MAX_FRAME_JUMP or max_pin_jump > _DEFAULT_TELEPORT_THRESHOLD_M:
                need_reset = True
        if not need_reset and pose.dt_mode == DT_MODE_INTERACTIVE_CLOCK and max_pin_jump > _DEFAULT_TELEPORT_THRESHOLD_M:
            need_reset = True

        if need_reset:
            kin_ok, kin_min_j, kin_inv = self._validate_cage_state(
                kin_cage, self.model.tets, self.model.tet_volume, min_j_floor=0.0
            )
            warning_msg: str | None = None
            flags = OUT_FLAG_RESET_APPLIED
            healthy,_=_live_gpu_discrete_ok(kin_cage,self.model,np)
            if kin_ok and healthy:
                safe_pos=kin_cage
                safe_kin=kin_cage
                safe_pins=safe_pos[self.model.pin_indices].copy()
                min_j_out=float(kin_min_j)
                inv_out=int(kin_inv)
                mode="healthy_discrete_target"
            else:
                self.recoveries_total+=1
                flags|=OUT_FLAG_INVERSION_RECOVERED
                rigid=self._compute_kinematic_cages(self.model,target_pins,exact_pins=False)
                rigid_ok,_=_live_gpu_discrete_ok(rigid,self.model,np)
                if rigid_ok:
                    safe_pos=rigid
                    mode="healthy_rigid_discrete_fallback"
                else:
                    safe_pos=self.last_safe_pos.copy()
                    mode="prior_verified_endpoint_preserved"
                okay,min_j_out,inv_out=self._validate_cage_state(safe_pos,self.model.tets,self.model.tet_volume)
                if not okay:raise RuntimeError("No verified discrete fallback")
                safe_pins=safe_pos[self.model.pin_indices].copy()
                safe_kin=safe_pos.copy()
                warning_msg=f"RESET_JUMP target rejected by J>=0.18 guard (J={kin_min_j:.6g}); {mode}; not a continuous proof"
                self.warnings.append(warning_msg)
            self._orientation_diag={"kind":"discrete_jump","continuous_proof":False,
                "mode":mode,"min_j":float(min_j_out),
                "accepted_target":mode=="healthy_discrete_target",
                "accepted_pin_lag_m":_live_gpu_pin_lag(safe_pos,target_pins,self.model,np)}

            self._upload_state(safe_pos, safe_pins if self.p_count > 0 else None)
            self.prev_pins = safe_pins.copy()
            self.prev_capsules = pose.capsules.copy() if pose.num_capsules > 0 else None
            self.prev_frame = int(pose.frame)
            self.has_stepped = True
            self.last_safe_pos = safe_pos.copy()
            self.last_safe_pins = safe_pins.copy()
            self.frames_completed += 1
            worker_ms = (time.perf_counter() - t0) * 1000.0
            self._last_worker_ms = worker_ms
            self._last_min_j = float(min_j_out)
            self._last_grad_rms = 0.0
            return {
                "cage_positions": safe_pos,
                "kin_cage_positions": safe_kin,
                "min_j": float(min_j_out),
                "inverted_tets": int(inv_out),
                "substeps_run": 0,
                "max_disp_m": 0.0,
                "grad_rms": 0.0,
                "worker_ms": worker_ms,
                "flags": flags,
                "warning": warning_msg,
            }

        # Substep count & fixed-step dt calculation
        phys_dt = float(self.model.physics_dt)
        if math.isfinite(pose.dt_frame) and pose.dt_frame > 1e-6:
            req_dt = min(max(float(pose.dt_frame), 1.0 / 240.0), _MAX_SUBSTEPS * phys_dt)
            n_sub = max(1, min(_MAX_SUBSTEPS, int(round(req_dt / phys_dt))))
            dt_sub = req_dt / float(n_sub)
        else:
            # Omitted duration (0.0 sentinel): run exact committed substeps_per_frame at physics_dt
            n_sub = max(1, min(_MAX_SUBSTEPS, int(self.model.substeps_per_frame)))
            dt_sub = phys_dt
            req_dt = float(n_sub) * dt_sub

        # Effective base gravity + per-cage gravity_scale compensation
        max_gscale = max((float(c.gravity_scale) for c in self.model.cages), default=1.0)
        sim_gravity = _GRAVITY_M_S2 * max_gscale

        # Prepare per-substep linearly interpolated pins, rigid-frame damping, and capsules
        pin_upload = bytearray(n_sub * self._pin_stride)
        rd_upload = bytearray(n_sub * self._rd_stride)
        n_caps = min(int(pose.num_capsules), _MAX_CAPSULES)
        cap_upload = bytearray(n_sub * self._cap_stride) if n_caps > 0 else None

        can_interp_caps = (
            n_caps > 0
            and self.prev_capsules is not None
            and len(self.prev_capsules) == n_caps
        )

        max_sub_pin_step = max_pin_jump / float(n_sub) if n_sub > 0 else 0.0
        safe_radius = max(0.05, max_sub_pin_step * 1.5 + 0.025)

        # Linear interpolation gives a constant twist for a translating
        # anchor set. Avoid repeated robust least-squares fits in that case.
        translations = []
        frame_delta = target_pins - self.prev_pins
        for p0, p1 in self.model.cage_pin_slices:
            motion = frame_delta[p0:p1]
            if len(motion) and np.max(np.abs(motion - motion[0])) < 2e-7:
                translations.append(motion.mean(axis=0, dtype=np.float64) / req_dt)
            else:
                translations.append(None)

        for s in range(n_sub):
            a0 = float(s) / float(n_sub)
            a1 = float(s + 1) / float(n_sub)
            if self.p_count > 0:
                p_prev = self.prev_pins + a0 * (target_pins - self.prev_pins)
                p_next = self.prev_pins + a1 * (target_pins - self.prev_pins)
                v_pin = (p_next - p_prev) / dt_sub
                pin_buf = self._pin_template.copy()
                pin_buf[self.model.pin_indices, :3] = p_next
            else:
                p_prev = target_pins
                v_pin = target_pins
                pin_buf = self._pin_template

            raw_pin = pin_buf.tobytes()
            pin_upload[s * self._pin_stride : s * self._pin_stride + len(raw_pin)] = raw_pin

            # Fit per-cage independent rigid-frame twist for relative_damping.wgsl
            rd_entries = []
            for ci, cage in enumerate(self.model.cages):
                p0, p1 = self.model.cage_pin_slices[ci]
                alpha_c = -math.expm1(-float(cage.soft_damping) * dt_sub) if cage.soft_damping > 0.0 else 0.0
                g_comp_c = (sim_gravity - _GRAVITY_M_S2 * float(cage.gravity_scale)) * (dt_sub * dt_sub)
                if translations[ci] is not None:
                    rd_entries.append(((0.0, 0.0, 0.0), alpha_c, translations[ci], g_comp_c, (0.0, 0.0, 0.0)))
                elif p1 > p0:
                    c_pts = p_prev[p0:p1]
                    c_vels = v_pin[p0:p1]
                    c_w = self.model.pin_weights[p0:p1]
                    center_c, u_c, omega_c, _well = self._fit_rigid_velocity_np(c_pts, c_vels, c_w)
                    rd_entries.append(
                        (
                            (float(center_c[0]), float(center_c[1]), float(center_c[2])),
                            float(alpha_c),
                            (float(u_c[0]), float(u_c[1]), float(u_c[2])),
                            float(g_comp_c),
                            (float(omega_c[0]), float(omega_c[1]), float(omega_c[2])),
                        )
                    )
                else:
                    # 0-pin free-flying cage: zero world-frame damping while preserving gravity compensation
                    rd_entries.append(((0.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0), float(g_comp_c), (0.0, 0.0, 0.0)))

            raw_rd = _pack_rel_damp_set(self.n, self.num_cages, dt_sub, rd_entries)
            rd_upload[s * self._rd_stride : s * self._rd_stride + len(raw_rd)] = raw_rd

            if n_caps > 0 and cap_upload is not None:
                if can_interp_caps:
                    prev_c = self.prev_capsules[:n_caps]
                    curr_c = pose.capsules[:n_caps]
                    c_interp = curr_c.copy()
                    # Interpolate ONLY geometry (p0, p1, radius); preserve consistent interval velocity
                    c_interp[:, :7] = prev_c[:, :7] + a1 * (curr_c[:, :7] - prev_c[:, :7])
                    c_vel_in = curr_c[:, 7:10]
                    missing_vel = np.max(np.abs(c_vel_in), axis=1) < 1e-8
                    if np.any(missing_vel):
                        mid_prev = 0.5 * (prev_c[:, 0:3] + prev_c[:, 3:6])
                        mid_next = 0.5 * (curr_c[:, 0:3] + curr_c[:, 3:6])
                        est_vel = (mid_next[missing_vel] - mid_prev[missing_vel]) / req_dt
                        spd = np.linalg.norm(est_vel, axis=1, keepdims=True)
                        est_vel = np.where(spd > 8.0, est_vel * (8.0 / np.maximum(spd, 1e-9)), est_vel)
                        c_interp[missing_vel, 7:10] = est_vel.astype(np.float32)
                else:
                    c_interp = pose.capsules[:n_caps]
                raw_cap = _pack_capsules_uniform(c_interp, n_caps)
                cap_upload[s * self._cap_stride : s * self._cap_stride + len(raw_cap)] = raw_cap

        # Optional interactive Gaussian finger pinch / grab
        grab_active = (
            pose.grab_stiffness > 0.0
            and 0 <= pose.grab_vertex < self.n
            and all(math.isfinite(c) for c in pose.grab_target)
        )
        if grab_active:
            pull_target = (
                float(pose.grab_target[0]),
                float(pose.grab_target[1]),
                float(pose.grab_target[2]),
                float(pose.grab_stiffness),
            )
            pull_vertex = int(pose.grab_vertex)
            out_flags |= OUT_FLAG_GRAB_ACTIVE
        else:
            pull_target = (0.0, 0.0, 0.0, 0.0)
            pull_vertex = 0

        # Upload uniforms & batched substep arrays once before encoding
        self.queue.write_buffer(self.pin_upload_buf, 0, bytes(pin_upload))
        self.queue.write_buffer(self.rd_upload_buf, 0, bytes(rd_upload))
        if n_caps > 0 and cap_upload is not None:
            self.queue.write_buffer(self.cap_upload_buf, 0, bytes(cap_upload))

        self.queue.write_buffer(
            self.sim_u,
            0,
            _pack_sim_params(
                num_verts=self.n,
                dt=dt_sub,
                gravity=sim_gravity,
                damping=0.0,  # ALWAYS 0.0: relative_damping.wgsl owns per-cage damping!
                pull_target=pull_target,
                pull_vertex=pull_vertex,
                pinch_radius=max(0.03, float(pose.grab_radius)),
                hash_table_mask=self.hash_mask,
                num_capsules=n_caps,
                use_pin_targets=1 if self.p_count > 0 else 0,
            ),
        )
        self.queue.write_buffer(
            self.dat_u,
            0,
            _pack_dat_params(
                num_verts=self.n,
                dt=dt_sub,
                safe_radius=safe_radius,
                num_capsules=n_caps,
            ),
        )

        # Single command encoder & single queue.submit() for ALL substeps + A/B async staging copy
        st_slot = self._staging_cursor
        self._staging_cursor = 1 - self._staging_cursor
        st_buf = self.staging_ab[st_slot]

        self.queue.write_buffer(self.orientation_status_buf, 0, struct.pack("<8I",0,0,0,0,0x3f800000,0,0xffffffff,0))
        enc = self.device.create_command_encoder()
        pre_ops = self._pre_ops
        iter_ops = self._iter_ops
        post_pipe, post_bgs, post_wg = self._post_op
        iters = int(self.model.iterations)

        caps_stationary = (
            n_caps == 0
            or (not can_interp_caps)
            or np.array_equal(self.prev_capsules[:n_caps], pose.capsules[:n_caps])
        )
        stationary = (max_pin_jump < 1e-7) and caps_stationary
        if n_sub == 1 or stationary:
            enc.copy_buffer_to_buffer(self.pin_upload_buf, 0, self.pin_targets_buf, 0, self._pin_nbytes)
            enc.copy_buffer_to_buffer(self.rd_upload_buf, 0, self.rd_u, 0, self._rd_nbytes)
            if n_caps > 0:
                enc.copy_buffer_to_buffer(self.cap_upload_buf, 0, self.cap_u, 0, self._cap_nbytes)

            cp = enc.begin_compute_pass()
            set_pipe = cp.set_pipeline
            set_bg = cp.set_bind_group
            dispatch = cp.dispatch_workgroups
            for _ in range(n_sub):
                for pipe, bgs, wg in pre_ops:
                    set_pipe(pipe)
                    for g_idx, g_bg in enumerate(bgs):
                        set_bg(g_idx, g_bg)
                    dispatch(wg)
                for _ in range(iters):
                    for pipe, bgs, wg in iter_ops:
                        set_pipe(pipe)
                        for g_idx, g_bg in enumerate(bgs):
                            set_bg(g_idx, g_bg)
                        dispatch(wg)
                for pipe, bgs, wg in self._volume_ops:
                    set_pipe(pipe)
                    for g_idx, g_bg in enumerate(bgs):
                        set_bg(g_idx, g_bg)
                    dispatch(wg)
                set_pipe(post_pipe)
                for g_idx, g_bg in enumerate(post_bgs):
                    set_bg(g_idx, g_bg)
                dispatch(post_wg)
            cp.end()
        else:
            for s in range(n_sub):
                enc.copy_buffer_to_buffer(
                    self.pin_upload_buf, s * self._pin_stride, self.pin_targets_buf, 0, self._pin_nbytes
                )
                enc.copy_buffer_to_buffer(self.rd_upload_buf, s * self._rd_stride, self.rd_u, 0, self._rd_nbytes)
                if n_caps > 0:
                    enc.copy_buffer_to_buffer(
                        self.cap_upload_buf, s * self._cap_stride, self.cap_u, 0, self._cap_nbytes
                    )

                cp = enc.begin_compute_pass()
                set_pipe = cp.set_pipeline
                set_bg = cp.set_bind_group
                dispatch = cp.dispatch_workgroups
                for pipe, bgs, wg in pre_ops:
                    set_pipe(pipe)
                    for g_idx, g_bg in enumerate(bgs):
                        set_bg(g_idx, g_bg)
                    dispatch(wg)
                for _ in range(iters):
                    for pipe, bgs, wg in iter_ops:
                        set_pipe(pipe)
                        for g_idx, g_bg in enumerate(bgs):
                            set_bg(g_idx, g_bg)
                        dispatch(wg)
                for pipe, bgs, wg in self._volume_ops:
                    set_pipe(pipe)
                    for g_idx, g_bg in enumerate(bgs):
                        set_bg(g_idx, g_bg)
                    dispatch(wg)
                set_pipe(post_pipe)
                for g_idx, g_bg in enumerate(post_bgs):
                    set_bg(g_idx, g_bg)
                dispatch(post_wg)
                cp.end()

        enc.copy_buffer_to_buffer(self.pos_curr_buf, 0, st_buf, 0, self.pos_nbytes)
        enc.copy_buffer_to_buffer(self.raw_grad_buf, 0, st_buf, self._staging_stride, self.pos_nbytes)
        enc.copy_buffer_to_buffer(self.orientation_status_buf, 0, st_buf, self._orientation_offset, 32)
        self.queue.submit([enc.finish()])

        # Single async map & readback on A/B staging slot
        fut = st_buf.map_async(wgpu.MapMode.READ)
        fut.sync_wait()
        raw_ab = st_buf.read_mapped(copy=True)
        st_buf.unmap()
        pos_xyz = np.frombuffer(raw_ab, dtype=np.float32, count=self.n * 4, offset=0).reshape(self.n, 4)[:, :3].copy()
        grad4 = np.frombuffer(raw_ab, dtype=np.float32, count=self.n * 4, offset=self._staging_stride).reshape(self.n, 4).copy()

        orientation=np.frombuffer(raw_ab,dtype=np.uint32,count=8,offset=self._orientation_offset)
        # Health check & actual per-tet FP64 transition validation
        (
            pos_xyz,
            kin_ref,
            committed_pins,
            min_j,
            inverted_tets,
            max_disp,
            grad_rms,
            out_flags,
            warning_msg,
        ) = self._postprocess_readback(
            pos_xyz, grad4, target_pins, kin_cage, out_flags, bool(orientation[1] or orientation[2]),
            recovery_context=(n_caps==0 and (self.prev_capsules is None or len(self.prev_capsules)==0)),
        )

        self._orientation_diag.update({
            "last_trial_alpha":float(orientation[0:1].view(np.float32)[0]),
            "frame_min_actual_alpha":float(orientation[4:5].view(np.float32)[0]),
            "invalid_trial":bool(orientation[1]),"invalid_tet":bool(orientation[2]),
            "limiting_tet_hits":int(orientation[3]),"held_trial_count":int(orientation[5]),
            "uncertain_tet_hits":int(orientation[7]),
            "first_qualifying_limiting_tet":None if int(orientation[6])==0xffffffff else int(orientation[6]),
            "accepted_pin_lag_m":_live_gpu_pin_lag(pos_xyz,target_pins,self.model,np),
            "accepted_min_j":float(min_j),
        })
        if min_j < 0.18 and not warning_msg:
            warning_msg = "Continuous orientation: pre-existing subfloor cell remains; normal proposals held unless recovery is proved."
            self.warnings.append(warning_msg)
        self.last_safe_pins = committed_pins.copy()
        self.prev_pins = committed_pins.copy()
        self.prev_capsules = pose.capsules[:n_caps].copy() if n_caps > 0 else None
        self.prev_frame = int(pose.frame)
        self.has_stepped = True
        self.frames_completed += 1
        self.substeps_total += n_sub
        worker_ms = (time.perf_counter() - t0) * 1000.0
        self._last_worker_ms = worker_ms
        self._last_min_j = float(min_j)
        self._last_grad_rms = float(grad_rms)

        return {
            "cage_positions": pos_xyz,
            "kin_cage_positions": kin_ref,
            "min_j": float(min_j),
            "inverted_tets": int(inverted_tets),
            "substeps_run": int(n_sub),
            "max_disp_m": float(max_disp),
            "grad_rms": self._last_grad_rms,
            "worker_ms": worker_ms,
            "flags": out_flags,
            "warning": warning_msg,
        }

    def stats(self) -> dict[str, Any]:
        return {
            "backend": self.backend_name,
            "adapter": self.adapter_name,
            "device_creations": self.device_creations,
            "num_verts": self.n,
            "num_tets": self.t_count,
            "num_pins": self.p_count,
            "num_cages": self.num_cages,
            "param_rev": self.param_rev,
            "frames_completed": self.frames_completed,
            "substeps_total": self.substeps_total,
            "recoveries_total": self.recoveries_total,
            "param_updates_total": self.param_updates_total,
            "resets_total": self.resets_total,
            "last_worker_ms": round(self._last_worker_ms, 4),
            "last_min_j": round(self._last_min_j, 6),
            "last_grad_rms": round(self._last_grad_rms, 6),
            "orientation": dict(self._orientation_diag),
            "warnings": list(self.warnings)[-8:],
        }

    def destroy(self) -> None:
        for buf in self._buffers:
            try:
                buf.destroy()
            except Exception:
                pass
        self._buffers.clear()
        try:
            self.device.destroy()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Zero-GPU Deterministic Elastic Fallback (`MockTetLiveSolver`)
# ---------------------------------------------------------------------------


class MockTetLiveSolver:
    """Zero-GPU pure-NumPy elastic soft-body fallback for CI and GPU-less machines."""

    def __init__(self, model: Any) -> None:
        import numpy as np

        from nedo_hybrid.live_protocol import (
            compute_kinematic_cages,
            compute_tet_min_j,
            recompute_live_model_materials,
            validate_cage_state,
        )

        self._np = np
        self._compute_kinematic_cages = compute_kinematic_cages
        self._compute_tet_min_j = compute_tet_min_j
        self._recompute_materials = recompute_live_model_materials
        self._validate_cage_state = validate_cage_state

        self.model = model
        self.n = int(model.num_verts)
        self.t_count = int(model.num_tets)
        self.p_count = int(model.num_pins)
        self.num_cages = int(model.num_cages)
        self.backend_name = "mock"
        self.adapter_name = "CPU Mock Elastic Fallback"
        self.device_creations = 0

        ok_rest, min_j_rest, inv_rest = validate_cage_state(
            model.rest_positions, model.tets, model.tet_volume, min_j_floor=0.0
        )
        if not ok_rest:
            raise ValueError(
                f"Invalid rest cage geometry on Mock solver init (min_J={min_j_rest:.4g}, inverted={inv_rest})"
            )
        self._init_min_j = float(min_j_rest)

        # Per-vertex softness factor (O(V) chunked distance — never allocates V x P x 3!)
        self._free_w = np.zeros(self.n, dtype=np.float32)
        for ci in range(self.num_cages):
            v0, v1 = model.cage_vert_slices[ci]
            verts_c = model.rest_positions[v0:v1]
            pins_c = model.pin_mask[v0:v1]
            if np.any(pins_c) and np.any(~pins_c):
                v64 = verts_c.astype(np.float64)
                p64 = verts_c[pins_c].astype(np.float64)
                d2_min = np.full(len(v64), np.inf, dtype=np.float64)
                for vs in range(0, len(v64), 128):
                    vc = v64[vs : vs + 128]
                    cmin = d2_min[vs : vs + 128]
                    for ps in range(0, len(p64), 256):
                        pc = p64[ps : ps + 256]
                        diff = vc[:, None, :] - pc[None, :, :]
                        d2 = np.sum(diff * diff, axis=2)
                        np.minimum(cmin, np.min(d2, axis=1), out=cmin)
                d_min = np.sqrt(d2_min)
                d_max = max(float(np.max(d_min)), 1e-4)
                t_w = np.clip(d_min / d_max, 0.0, 1.0)
                # Smoothstep taper damps near-pin boundary shear while keeping full apex travel.
                w = t_w * t_w * (3.0 - 2.0 * t_w)
                w[pins_c] = 0.0
                self._free_w[v0:v1] = w.astype(np.float32)
            else:
                self._free_w[v0:v1] = (~pins_c).astype(np.float32)

        self._disp = np.zeros((self.n, 3), dtype=np.float64)
        self._vel = np.zeros((self.n, 3), dtype=np.float64)
        self._prev_kin = model.rest_positions.astype(np.float64).copy()
        self._prev_kin_vel = np.zeros((self.n, 3), dtype=np.float64)
        self.prev_pins = model.rest_pin_positions()
        self.last_safe_pos = model.rest_positions.copy()
        self.last_safe_pins = self.prev_pins.copy()
        self.prev_frame: int | None = None
        self.has_stepped = False

        self.param_rev = 0
        self.frames_completed = 0
        self.substeps_total = 0
        self.recoveries_total = 0
        self.param_updates_total = 0
        self.resets_total = 0
        self.warnings: deque[str] = deque(maxlen=64)
        self._last_worker_ms = 0.0
        self._last_min_j = float(self._init_min_j)

    def reset(self, pin_targets: Any | None = None) -> tuple[bool, str]:
        np = self._np
        if pin_targets is not None and self.p_count == 0:
            try:
                pins_check = np.asarray(pin_targets, dtype=np.float32)
            except Exception as exc:
                return False, f"Reset pin_targets invalid: {exc}"
            if pins_check.size != 0:
                return False, f"Reset pin_targets must be empty for 0-pin model, got shape {pins_check.shape}"
        if pin_targets is not None and self.p_count > 0:
            try:
                pins_arr = np.asarray(pin_targets, dtype=np.float32)
                if pins_arr.shape != (self.p_count, 3):
                    return False, f"Reset pin_targets shape {pins_arr.shape} != ({self.p_count}, 3)"
                if not np.isfinite(pins_arr).all():
                    return False, "Reset pin_targets contains non-finite values"
                init_xyz = self._compute_kinematic_cages(self.model, pins_arr, exact_pins=True)
            except Exception as exc:
                return False, f"Reset pin_targets invalid: {exc}"
            ok, min_j, inv = self._validate_cage_state(
                init_xyz, self.model.tets, self.model.tet_volume, min_j_floor=0.0
            )
            if not ok:
                msg = f"Reset pin_targets produced invalid/inverted cage (min_J={min_j:.4g}, inverted={inv})"
                self.warnings.append(msg)
                return False, msg
            next_pins = pins_arr.copy()
        else:
            init_xyz = self.model.rest_positions.copy()
            next_pins = self.model.rest_pin_positions()
            ok, min_j, inv = self._validate_cage_state(
                init_xyz, self.model.tets, self.model.tet_volume, min_j_floor=0.0
            )
            if not ok:
                msg = f"Invalid rest cage geometry (min_J={min_j:.4g}, inverted={inv})"
                self.warnings.append(msg)
                return False, msg

        self._disp.fill(0.0)
        self._vel.fill(0.0)
        self._prev_kin = init_xyz.astype(np.float64)
        self._prev_kin_vel.fill(0.0)
        self.prev_pins = next_pins
        self.last_safe_pos = init_xyz.copy()
        self.last_safe_pins = next_pins.copy()
        self.prev_frame = None
        self.has_stepped = False
        self.resets_total += 1
        self._last_min_j = float(min_j)
        return True, "ok"

    def update_params(
        self,
        params: dict[str, Any],
        *,
        param_rev: int,
        cage_index: int | None = None,
    ) -> dict[str, Any]:
        if type(param_rev) is not int:
            raise ValueError(f"param_rev must be an int, got {param_rev!r}")
        rev_int = int(param_rev)
        if rev_int <= self.param_rev:
            raise ValueError(f"Non-increasing param_rev {rev_int} <= current {self.param_rev}")
        _tet_mat, _mass, _changed, summaries = self._recompute_materials(
            self.model, params, cage_index=cage_index
        )
        self.param_rev = rev_int
        self.param_updates_total += 1
        return {
            "param_rev": self.param_rev,
            "device_creations": 0,
            "substeps_per_frame": int(self.model.substeps_per_frame),
            "iterations": int(self.model.iterations),
            "cages": summaries,
        }

    def step(self, pose: Any) -> dict[str, Any]:
        from nedo_hybrid.live_protocol import (
            DT_MODE_RESET_JUMP,
            DT_MODE_TIMELINE_STEP,
            OUT_FLAG_FALLBACK_MOCK,
            OUT_FLAG_GRAB_ACTIVE,
            OUT_FLAG_INVERSION_RECOVERED,
            OUT_FLAG_RESET_APPLIED,
        )

        np = self._np
        t0 = time.perf_counter()

        target_pins = np.asarray(pose.pin_targets, dtype=np.float32)
        kin_cage = self._compute_kinematic_cages(self.model, target_pins)
        kin64 = kin_cage.astype(np.float64)
        out_flags = OUT_FLAG_FALLBACK_MOCK

        max_pin_jump = (
            float(np.max(np.linalg.norm(target_pins - self.prev_pins, axis=1)))
            if self.p_count > 0
            else 0.0
        )
        need_reset = pose.dt_mode == DT_MODE_RESET_JUMP
        if not need_reset and pose.dt_mode == DT_MODE_TIMELINE_STEP and self.prev_frame is not None:
            df = int(pose.frame) - int(self.prev_frame)
            if df < 0 or df > _MAX_FRAME_JUMP or max_pin_jump > _DEFAULT_TELEPORT_THRESHOLD_M:
                need_reset = True

        if need_reset:
            kin_ok, kin_min_j, kin_inv = self._validate_cage_state(
                kin_cage, self.model.tets, self.model.tet_volume, min_j_floor=0.0
            )
            warning_msg: str | None = None
            flags = out_flags | OUT_FLAG_RESET_APPLIED
            if kin_ok:
                safe_pos = kin_cage
                safe_kin = kin_cage
                safe_pins = target_pins.copy()
                min_j_out = float(kin_min_j)
                inv_out = int(kin_inv)
            else:
                self.recoveries_total += 1
                flags |= OUT_FLAG_INVERSION_RECOVERED
                warning_msg = (
                    f"Mock RESET_JUMP pin_targets produced invalid/inverted cage "
                    f"(min_J={kin_min_j:.4g}, inverted={kin_inv}); recovered rigid safe state"
                )
                self.warnings.append(warning_msg)
                safe_pos, safe_pins, min_j_out, inv_out, _mode = _select_safe_cage_state(
                    self.model,
                    target_pins,
                    self.last_safe_pos,
                    self.last_safe_pins,
                    prefer_last_safe=False,
                    compute_kinematic_cages=self._compute_kinematic_cages,
                    validate_cage_state=self._validate_cage_state,
                    np=np,
                )
                safe_kin = safe_pos.copy()

            self._disp.fill(0.0)
            self._vel.fill(0.0)
            self._prev_kin = safe_pos.astype(np.float64)
            self._prev_kin_vel.fill(0.0)
            self.prev_pins = safe_pins.copy()
            self.last_safe_pos = safe_pos.copy()
            self.last_safe_pins = safe_pins.copy()
            self.prev_frame = int(pose.frame)
            self.has_stepped = True
            self.frames_completed += 1
            worker_ms = (time.perf_counter() - t0) * 1000.0
            self._last_worker_ms = worker_ms
            self._last_min_j = float(min_j_out)
            return {
                "cage_positions": safe_pos,
                "kin_cage_positions": safe_kin,
                "min_j": float(min_j_out),
                "inverted_tets": int(inv_out),
                "substeps_run": 0,
                "max_disp_m": 0.0,
                "grad_rms": 0.0,
                "worker_ms": worker_ms,
                "flags": flags,
                "warning": warning_msg,
            }

        phys_dt = float(self.model.physics_dt)
        if math.isfinite(pose.dt_frame) and pose.dt_frame > 1e-6:
            req_dt = min(max(float(pose.dt_frame), 1.0 / 240.0), _MAX_SUBSTEPS * phys_dt)
            n_sub = max(1, min(_MAX_SUBSTEPS, int(round(req_dt / phys_dt))))
            dt_sub = req_dt / float(n_sub)
        else:
            n_sub = max(1, min(_MAX_SUBSTEPS, int(self.model.substeps_per_frame)))
            dt_sub = phys_dt
            req_dt = float(n_sub) * dt_sub

        kin_vel = (kin64 - self._prev_kin) / req_dt
        kin_acc = np.clip((kin_vel - self._prev_kin_vel) / req_dt, -40.0, 40.0)
        self._prev_kin = kin64.copy()
        self._prev_kin_vel = kin_vel.copy()

        grab_active = (
            pose.grab_stiffness > 0.0
            and 0 <= pose.grab_vertex < self.n
            and all(math.isfinite(c) for c in pose.grab_target)
        )
        if grab_active:
            out_flags |= OUT_FLAG_GRAB_ACTIVE

        for ci, cage in enumerate(self.model.cages):
            v0, v1 = self.model.cage_vert_slices[ci]
            w = self._free_w[v0:v1, None].astype(np.float64)
            # Effective spring stiffness proportional to Young's modulus / density
            k_eff = 260.0 * (float(cage.young_modulus_pa) / 5000.0) * (1000.0 / max(float(cage.density), 100.0))
            preset_bias = 1.08 if cage.tissue_preset == "NATURAL_SOFT" else (
                0.88 if cage.tissue_preset == "ATHLETIC_FIRM" else (1.03 if cage.tissue_preset == "ANATOMICAL_LAYERED" else 1.0)
            )
            decay = math.exp(-max(0.5, float(cage.soft_damping)) * dt_sub)
            g_vec = np.array([0.0, -_GRAVITY_M_S2 * float(cage.gravity_scale), 0.0], dtype=np.float64)
            d_c = self._disp[v0:v1]
            v_c = self._vel[v0:v1]
            acc_ext = (g_vec[None, :] - kin_acc[v0:v1]) * preset_bias
            has_grab_c = bool(grab_active and v0 <= pose.grab_vertex < v1)
            k_eff_stable = min(k_eff, 1.4 / max(dt_sub * dt_sub, 1e-8))
            max_amp = (0.035 if has_grab_c else 0.024) * w
            for _ in range(n_sub):
                # Apply softness weight `w` to external forcing (not restoring stiffness), so
                # equilibrium displacement tapers smoothly to 0 at pinned verts without shear spikes.
                acc = acc_ext * w - k_eff_stable * d_c
                if has_grab_c:
                    g_tgt = np.asarray(pose.grab_target, dtype=np.float64)
                    r_off = self.model.rest_positions[v0:v1].astype(np.float64) - self.model.rest_positions[pose.grab_vertex].astype(np.float64)
                    d2 = np.sum(r_off * r_off, axis=1, keepdims=True)
                    sigma = max(0.03, float(pose.grab_radius)) * 0.48
                    gw = np.exp(-d2 / (2.0 * sigma * sigma)) * (d2 < (max(0.03, float(pose.grab_radius)) ** 2))
                    acc = acc + (min(float(pose.grab_stiffness), 500.0) * gw * w) * ((g_tgt[None, :] - kin64[v0:v1]) - d_c)
                v_c = (v_c + dt_sub * acc) * decay
                d_c = np.clip(d_c + dt_sub * v_c, -max_amp, max_amp)
            self._disp[v0:v1] = d_c
            self._vel[v0:v1] = v_c

        pos_xyz = (kin64 + self._disp).astype(np.float32)
        if self.p_count > 0:
            pos_xyz[self.model.pin_indices] = target_pins

        # Project free vertices outside capsules if active
        if pose.num_capsules > 0:
            free_idx = np.flatnonzero(~self.model.pin_mask)
            if len(free_idx) > 0:
                pts = pos_xyz[free_idx].astype(np.float64)
                for cap in pose.capsules[: pose.num_capsules]:
                    a = cap[0:3].astype(np.float64)
                    b = cap[3:6].astype(np.float64)
                    r = float(cap[6])
                    if r <= 0.0:
                        continue
                    ab = b - a
                    ab2 = float(np.dot(ab, ab))
                    t = np.clip(((pts - a[None, :]) @ ab) / max(ab2, 1e-12), 0.0, 1.0) if ab2 > 1e-12 else np.zeros(len(pts))
                    q = a[None, :] + t[:, None] * ab[None, :]
                    rel = pts - q
                    dist = np.linalg.norm(rel, axis=1)
                    inside = dist < r
                    if np.any(inside):
                        rel_in = rel[inside]
                        dist_in = dist[inside]
                        if ab2 > 1e-12:
                            axis = ab / math.sqrt(ab2)
                            ref = (
                                np.array([1.0, 0.0, 0.0], dtype=np.float64)
                                if abs(axis[0]) < 0.9
                                else np.array([0.0, 1.0, 0.0], dtype=np.float64)
                            )
                            perp = np.cross(axis, ref)
                            perp_len = float(np.linalg.norm(perp))
                            fallback_nrm = (
                                perp / perp_len if perp_len > 1e-12 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
                            )
                        else:
                            fallback_nrm = np.array([0.0, 1.0, 0.0], dtype=np.float64)
                        nrm = np.empty_like(rel_in)
                        non_deg = dist_in >= 1e-8
                        if np.any(non_deg):
                            nrm[non_deg] = rel_in[non_deg] / dist_in[non_deg, None]
                        if np.any(~non_deg):
                            nrm[~non_deg] = fallback_nrm
                        pts[inside] = q[inside] + nrm * r
                pos_xyz[free_idx] = pts.astype(np.float32)
                self._disp[free_idx] = pts - kin64[free_idx]

        warning_msg: str | None = None
        kin_ref = kin_cage
        committed_pins = target_pins
        pos_ok, min_j, inverted_tets = self._validate_cage_state(
            pos_xyz, self.model.tets, self.model.tet_volume, min_j_floor=0.0
        )
        state_finite = bool(np.isfinite(self._disp).all()) and bool(np.isfinite(self._vel).all())
        if (not pos_ok) and state_finite and bool(np.isfinite(pos_xyz).all()):
            # Try bounded per-cage displacement scale-back (0.5, 0.25) before a full kin_ref reset.
            scaled_any = False
            for ci, (v0, v1) in enumerate(self.model.cage_vert_slices):
                t0_c, t1_c = self.model.cage_tet_slices[ci]
                c_ok, _, _ = self._validate_cage_state(
                    pos_xyz[v0:v1],
                    self.model.tets[t0_c:t1_c] - v0,
                    self.model.tet_volume[t0_c:t1_c],
                    min_j_floor=0.0,
                )
                if c_ok:
                    continue
                p0_c, p1_c = self.model.cage_pin_slices[ci]
                pin_idx_c = self.model.pin_indices[p0_c:p1_c] - v0 if p1_c > p0_c else None
                for alpha in (0.5, 0.25):
                    cand_disp = self._disp[v0:v1] * alpha
                    cand_pos = (kin64[v0:v1] + cand_disp).astype(np.float32)
                    if pin_idx_c is not None and len(pin_idx_c) > 0:
                        cand_pos[pin_idx_c] = target_pins[p0_c:p1_c]
                    a_ok, _, _ = self._validate_cage_state(
                        cand_pos,
                        self.model.tets[t0_c:t1_c] - v0,
                        self.model.tet_volume[t0_c:t1_c],
                        min_j_floor=0.0,
                    )
                    if a_ok:
                        self._disp[v0:v1] = cand_disp
                        self._vel[v0:v1] *= alpha
                        pos_xyz[v0:v1] = cand_pos
                        scaled_any = True
                        break
            if scaled_any:
                pos_ok, min_j, inverted_tets = self._validate_cage_state(
                    pos_xyz, self.model.tets, self.model.tet_volume, min_j_floor=0.0
                )
        if (not pos_ok) or (not state_finite):
            self.recoveries_total += 1
            out_flags |= OUT_FLAG_INVERSION_RECOVERED
            warning_msg = f"Mock inversion/NaN guard triggered (min_J={min_j:.4g}, inverted={inverted_tets})"
            bad_state = ~(np.isfinite(self._disp).all(axis=1) & np.isfinite(self._vel).all(axis=1))
            pos_xyz, committed_pins, kin_ref, min_j, inverted_tets, failed = _recover_failed_cages(
                self, pos_xyz, target_pins, kin_cage, bad_state
            )
            for ci in failed:
                v = slice(*self.model.cage_vert_slices[ci])
                self._disp[v] = pos_xyz[v] - kin_ref[v]
                self._vel[v] = 0.0
                self._prev_kin[v] = kin_ref[v]
                self._prev_kin_vel[v] = 0.0
            warning_msg += f"; recovered safe state (cages={failed})"
            self.warnings.append(warning_msg)
        self.last_safe_pos = pos_xyz.copy()
        self.last_safe_pins = committed_pins.copy()

        max_disp = float(np.max(np.linalg.norm(pos_xyz - kin_ref, axis=1)))
        self.prev_pins = committed_pins.copy()
        self.prev_frame = int(pose.frame)
        self.has_stepped = True
        self.frames_completed += 1
        self.substeps_total += n_sub
        worker_ms = (time.perf_counter() - t0) * 1000.0
        self._last_worker_ms = worker_ms
        self._last_min_j = float(min_j)
        return {
            "cage_positions": pos_xyz,
            "kin_cage_positions": kin_ref,
            "min_j": float(min_j),
            "inverted_tets": int(inverted_tets),
            "substeps_run": int(n_sub),
            "max_disp_m": float(max_disp),
            "grad_rms": 0.0,
            "worker_ms": worker_ms,
            "flags": out_flags,
            "warning": warning_msg,
        }

    def stats(self) -> dict[str, Any]:
        return {
            "backend": self.backend_name,
            "adapter": self.adapter_name,
            "device_creations": 0,
            "num_verts": self.n,
            "num_tets": self.t_count,
            "num_pins": self.p_count,
            "num_cages": self.num_cages,
            "param_rev": self.param_rev,
            "frames_completed": self.frames_completed,
            "substeps_total": self.substeps_total,
            "recoveries_total": self.recoveries_total,
            "param_updates_total": self.param_updates_total,
            "resets_total": self.resets_total,
            "last_worker_ms": round(self._last_worker_ms, 4),
            "last_min_j": round(self._last_min_j, 6),
            "last_grad_rms": 0.0,
            "warnings": list(self.warnings)[-8:],
        }

    def destroy(self) -> None:
        return None


# ---------------------------------------------------------------------------
# Event-Driven Loopback TCP + Double-Buffered SHM Resident Worker
# ---------------------------------------------------------------------------


def _is_loopback_host(host: str) -> bool:
    text = str(host or "").strip().lower()
    if not text:
        return False
    if text == "localhost":
        return True
    try:
        return bool(ipaddress.ip_address(text).is_loopback)
    except ValueError:
        return False


class LivePreviewWorker:
    """Resident TCP JSONL + double-buffered SHM worker hosting GPU or Mock solver."""

    def __init__(
        self,
        *,
        host: str,
        port: int,
        token: str,
        shm_name: str,
        backend: str = "auto",
    ) -> None:
        if not _is_loopback_host(host):
            raise ValueError(f"Non-loopback host rejected: {host!r}")
        self.host = str(host)
        self.port = int(port)
        self.token = str(token)
        self.shm_name = str(shm_name)
        self.backend = str(backend or "auto").strip().lower()

        self.sock: socket.socket | None = None
        self._sel: selectors.BaseSelector | None = None
        self.shm: Any | None = None
        self.layout: Any | None = None
        self.solver: Any | None = None

        self.state = "IDLE"
        self.out_slot_owner: list[int | None] = [None, None]
        self.next_out_slot = 0
        self.pending_pose: Any | None = None
        self.pending_pose_epoch: int = 0
        self.last_executed_seq: int = 0
        self.reset_epoch: int = 0
        self.recv_buf = bytearray()
        self.send_buf = bytearray()
        self._stop_requested = False

    def _update_selector_interest(self) -> None:
        if self._sel is None or self.sock is None:
            return
        events = selectors.EVENT_READ | (selectors.EVENT_WRITE if self.send_buf else 0)
        try:
            self._sel.modify(self.sock, events)
        except (KeyError, ValueError, OSError):
            pass

    def _flush_send_buf(self, *, blocking_timeout_s: float = 0.0) -> bool:
        if self.sock is None:
            return False
        deadline = time.perf_counter() + float(blocking_timeout_s) if blocking_timeout_s > 0.0 else 0.0
        while self.send_buf:
            try:
                sent = self.sock.send(self.send_buf)
            except BlockingIOError:
                if blocking_timeout_s > 0.0 and time.perf_counter() < deadline:
                    time.sleep(0.0005)
                    continue
                self._update_selector_interest()
                return True
            except (BrokenPipeError, ConnectionResetError, OSError):
                return False
            if sent <= 0:
                return False
            del self.send_buf[:sent]
        self._update_selector_interest()
        return True

    def _send_json(self, payload: dict[str, Any], *, blocking_timeout_s: float = 0.0) -> None:
        from nedo_hybrid.live_protocol import MAX_OUTBOUND_QUEUE_BYTES, encode_jsonl

        assert self.sock is not None
        raw = encode_jsonl(payload)
        if len(self.send_buf) + len(raw) > MAX_OUTBOUND_QUEUE_BYTES:
            raise RuntimeError("Worker outbound control queue overflow")
        self.send_buf.extend(raw)
        if not self._flush_send_buf(blocking_timeout_s=blocking_timeout_s):
            raise ConnectionResetError("Host control socket closed during send")

    def _acquire_free_out_slot(self) -> int | None:
        for offset in range(2):
            idx = (self.next_out_slot + offset) % 2
            if self.out_slot_owner[idx] is None:
                self.next_out_slot = (idx + 1) % 2
                return idx
        return None

    def _process_pose(self, pose: Any, *, released_in_slot: int, pose_epoch: int) -> None:
        assert self.shm is not None and self.layout is not None and self.solver is not None
        if pose_epoch != self.reset_epoch or int(pose.seq) <= self.last_executed_seq:
            if released_in_slot >= 0:
                self._send_json({"type": "RELEASE_IN", "in_slot": released_in_slot, "seq": int(pose.seq)})
            return

        out_slot = self._acquire_free_out_slot()
        if out_slot is None:
            # Latest-frame overwrite policy if both output slots are currently held by host
            if self.pending_pose is None or int(pose.seq) > int(self.pending_pose.seq):
                self.pending_pose = pose
                self.pending_pose_epoch = pose_epoch
            if released_in_slot >= 0:
                self._send_json({"type": "RELEASE_IN", "in_slot": released_in_slot, "seq": int(pose.seq)})
            return

        res = self.solver.step(pose)
        checksum = self.layout.write_output_slot(
            self.shm.buf,
            out_slot,
            seq=pose.seq,
            frame=pose.frame,
            param_rev=self.solver.param_rev,
            flags=res["flags"],
            inverted_tets=res["inverted_tets"],
            substeps_run=res["substeps_run"],
            min_j=res["min_j"],
            worker_ms=res["worker_ms"],
            max_disp_m=res["max_disp_m"],
            grad_rms=res["grad_rms"],
            recoveries_total=self.solver.recoveries_total,
            sim_time=pose.sim_time,
            cage_positions=res["cage_positions"],
            kin_cage_positions=res["kin_cage_positions"],
        )
        self.out_slot_owner[out_slot] = int(pose.seq)
        self.last_executed_seq = int(pose.seq)
        if res.get("warning"):
            self._send_json({"type": "WARNING", "reason": str(res["warning"]), "seq": int(pose.seq)})

        msg: dict[str, Any] = {
            "type": "FRAME_READY",
            "seq": int(pose.seq),
            "frame": int(pose.frame),
            "out_slot": out_slot,
            "param_rev": self.solver.param_rev,
            "reset_epoch": self.reset_epoch,
            "worker_ms": round(float(res["worker_ms"]), 4),
            "min_j": round(float(res["min_j"]), 5),
            "inverted_tets": int(res["inverted_tets"]),
            "max_disp_m": round(float(res["max_disp_m"]), 6),
            "checksum": int(checksum),
        }
        if released_in_slot >= 0:
            msg["released_in_slot"] = released_in_slot
            msg["released_in_seq"] = int(pose.seq)
        self._send_json(msg)

    def _with_req_id(self, payload: dict[str, Any], req_id: Any) -> dict[str, Any]:
        if req_id is not None:
            payload["req_id"] = req_id
        return payload

    def _handle_message(self, msg: dict[str, Any]) -> bool:
        from nedo_hybrid.live_protocol import (
            CONTROL_PROTOCOL_VERSION,
            LiveShmLayout,
            NUM_SLOTS,
            load_live_model_npz,
            open_shared_memory,
        )

        mtype = msg.get("type")
        req_id = msg.get("req_id")

        if mtype == "INIT":
            if self.solver is not None:
                self._send_json(self._with_req_id({"type": "ERROR", "reason": "Worker already initialized"}, req_id))
                return True
            proto_ver = msg.get("protocol_version")
            if type(proto_ver) is not int or proto_ver != CONTROL_PROTOCOL_VERSION:
                self._send_json(
                    self._with_req_id(
                        {"type": "ERROR", "reason": f"Missing or unsupported protocol_version {proto_ver!r}"},
                        req_id,
                    )
                )
                return False
            req_gen = msg.get("generation")
            if type(req_gen) is not int or req_gen <= 0:
                self._send_json(
                    self._with_req_id({"type": "ERROR", "reason": "INIT requires explicit integer generation"}, req_id)
                )
                return False
            req_hash = msg.get("topology_hash")
            if not isinstance(req_hash, str) or len(req_hash) != 64:
                self._send_json(
                    self._with_req_id(
                        {"type": "ERROR", "reason": "INIT requires explicit 64-char SHA-256 topology_hash"},
                        req_id,
                    )
                )
                return False
            raw_model_path = msg.get("model_npz_path")
            if not isinstance(raw_model_path, str) or not raw_model_path:
                self._send_json(
                    self._with_req_id({"type": "ERROR", "reason": "INIT requires string model_npz_path"}, req_id)
                )
                return False
            shm_name = str(msg.get("shm_name") or self.shm_name)
            model_path = Path(raw_model_path)
            req_backend = str(msg.get("backend") or self.backend).strip().lower()
            model = load_live_model_npz(model_path)
            self.shm = open_shared_memory(name=shm_name, create=False, track=False)
            self.layout = LiveShmLayout.read_and_validate_global_header(self.shm.buf)
            if self.layout.num_slots != NUM_SLOTS:
                raise ValueError(f"Unsupported SHM num_slots={self.layout.num_slots} (expected {NUM_SLOTS})")
            if req_gen != self.layout.generation:
                raise ValueError(
                    f"SHM generation {self.layout.generation} != INIT generation {req_gen}"
                )
            if req_hash != model.topology_hash:
                raise ValueError("Model topology_hash mismatch vs INIT request")
            if self.layout.n_cage != model.num_verts or self.layout.n_pins != model.num_pins:
                raise ValueError(
                    f"SHM dims ({self.layout.n_cage}, {self.layout.n_pins}) != "
                    f"model dims ({model.num_verts}, {model.num_pins})"
                )
            if req_backend == "mock":
                self.solver = MockTetLiveSolver(model)
            else:
                self.solver = TinyNedoGpuSolver(model, backend=req_backend)

            self.state = "READY"
            self._send_json(
                self._with_req_id(
                    {
                        "type": "INIT_ACK",
                        "ok": True,
                        "backend": self.solver.backend_name,
                        "adapter": self.solver.adapter_name,
                        "device_creations": self.solver.device_creations,
                        "n_cage": model.num_verts,
                        "n_tets": model.num_tets,
                        "n_pins": model.num_pins,
                        "num_cages": model.num_cages,
                        "shm_bytes": self.layout.total_bytes,
                        "generation": self.layout.generation,
                        "topology_hash": model.topology_hash,
                        "worker_pid": os.getpid(),
                        "python_version": sys.version.split()[0],
                    },
                    req_id,
                )
            )
            return True

        if mtype == "START":
            if self.solver is None:
                self._send_json(self._with_req_id({"type": "ERROR", "reason": "START received before INIT"}, req_id))
                return True
            self.state = "RUNNING"
            self._send_json(self._with_req_id({"type": "STATE", "state": self.state}, req_id))
            return True

        if mtype == "PAUSE":
            self.state = "PAUSED"
            self.pending_pose = None
            self._send_json(self._with_req_id({"type": "STATE", "state": self.state}, req_id))
            return True

        if mtype == "RESUME":
            if self.solver is not None:
                self.state = "RUNNING"
            self.pending_pose = None
            self._send_json(self._with_req_id({"type": "STATE", "state": self.state}, req_id))
            return True

        if mtype == "RESET":
            req_epoch = msg.get("reset_epoch")
            if req_epoch is not None:
                self.reset_epoch = max(self.reset_epoch + 1, int(req_epoch))
            else:
                self.reset_epoch += 1
            self.pending_pose = None
            if self.solver is not None:
                pins = msg.get("pin_targets")
                ok, reason = self.solver.reset(pins)
            else:
                ok, reason = False, "RESET received before INIT"
            self._send_json(
                self._with_req_id(
                    {
                        "type": "RESET_ACK",
                        "ok": bool(ok),
                        "reset_epoch": self.reset_epoch,
                        "reason": str(reason),
                    },
                    req_id,
                )
            )
            return True

        if mtype == "PARAMS":
            if self.solver is None:
                self._send_json(self._with_req_id({"type": "ERROR", "reason": "PARAMS received before INIT"}, req_id))
                return True
            try:
                raw_params = msg.get("params")
                if raw_params is None:
                    params: dict[str, Any] = {}
                elif isinstance(raw_params, dict):
                    params = dict(raw_params)
                else:
                    raise ValueError("PARAMS 'params' field must be a JSON object")
                # Allow flat top-level parameter fields for caller convenience
                for k, v in msg.items():
                    if k not in ("type", "param_rev", "params", "cage_index", "req_id"):
                        params.setdefault(k, v)
                raw_rev = msg.get("param_rev", self.solver.param_rev + 1)
                if type(raw_rev) is not int:
                    raise ValueError(f"param_rev must be an int, got {raw_rev!r}")
                ack = self.solver.update_params(
                    params,
                    param_rev=raw_rev,
                    cage_index=msg.get("cage_index"),
                )
            except (ValueError, TypeError, OverflowError) as exc:
                self._send_json(
                    self._with_req_id(
                        {
                            "type": "PARAMS_ACK",
                            "ok": False,
                            "param_rev": self.solver.param_rev,
                            "reason": str(exc),
                        },
                        req_id,
                    )
                )
                return True
            self._send_json(self._with_req_id({"type": "PARAMS_ACK", "ok": True, **ack}, req_id))
            return True

        if mtype == "POSE":
            if self.shm is None or self.layout is None or self.solver is None:
                self._send_json(self._with_req_id({"type": "ERROR", "reason": "POSE received before INIT"}, req_id))
                return True
            in_slot = int(msg["in_slot"])
            expected_seq = int(msg["seq"])
            pose_epoch = int(msg.get("reset_epoch", self.reset_epoch))
            pose = self.layout.read_input_slot(self.shm.buf, in_slot)
            if pose.seq != expected_seq:
                self._send_json(
                    {
                        "type": "ERROR",
                        "reason": f"Input slot {in_slot} seq mismatch: {pose.seq} != {expected_seq}",
                    }
                )
                return False
            if (
                self.state == "RUNNING"
                and pose_epoch == self.reset_epoch
                and int(pose.seq) > self.last_executed_seq
            ):
                self._process_pose(pose, released_in_slot=in_slot, pose_epoch=pose_epoch)
            else:
                self._send_json({"type": "RELEASE_IN", "in_slot": in_slot, "seq": int(pose.seq)})
            return True

        if mtype == "RELEASE_OUT":
            out_slot = msg.get("out_slot")
            rel_seq = msg.get("seq")
            rel_gen = msg.get("generation")
            if (
                self.layout is None
                or type(rel_gen) is not int
                or rel_gen != self.layout.generation
                or type(out_slot) is not int
                or not (0 <= out_slot < 2)
                or type(rel_seq) is not int
            ):
                return True
            owner = self.out_slot_owner[out_slot]
            if owner is None or rel_seq != owner:
                return True
            self.out_slot_owner[out_slot] = None
            if self.pending_pose is not None and self.state == "RUNNING":
                pending = self.pending_pose
                p_epoch = self.pending_pose_epoch
                self.pending_pose = None
                if p_epoch == self.reset_epoch and int(pending.seq) > self.last_executed_seq:
                    self._process_pose(pending, released_in_slot=-1, pose_epoch=p_epoch)
            return True

        if mtype == "PING":
            self._send_json(self._with_req_id({"type": "PONG", "ts": msg.get("ts"), "state": self.state}, req_id))
            return True

        if mtype == "GET_STATS":
            payload = self.solver.stats() if self.solver is not None else {"state": self.state}
            self._send_json(self._with_req_id({"type": "STATS", "state": self.state, **payload}, req_id))
            return True

        if mtype == "STOP":
            self.state = "STOPPING"
            self._send_json(self._with_req_id({"type": "STOP_ACK", "ok": True}, req_id))
            return False

        self._send_json(self._with_req_id({"type": "ERROR", "reason": f"Unknown command: {mtype!r}"}, req_id))
        return True

    def run(self) -> int:
        import numpy as np

        from nedo_hybrid.live_protocol import (
            CONTROL_PROTOCOL_VERSION,
            MAX_JSONL_LINE_BYTES,
            MAX_RECV_BUF_BYTES,
            decode_jsonl,
        )

        def _on_signal(_signum: int, _frame: Any) -> None:
            self._stop_requested = True

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, _on_signal)
            except (ValueError, OSError):
                pass

        sel = selectors.DefaultSelector()
        self._sel = sel
        try:
            sock = socket.create_connection((self.host, self.port), timeout=10.0)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.sock = sock
            self._send_json(
                {
                    "type": "HELLO",
                    "protocol_version": CONTROL_PROTOCOL_VERSION,
                    "token": self.token,
                    "pid": os.getpid(),
                    "python_version": sys.version.split()[0],
                    "python_major_minor": f"{sys.version_info.major}.{sys.version_info.minor}",
                    "numpy_version": np.__version__,
                },
                blocking_timeout_s=5.0,
            )
            sock.setblocking(False)
            init_events = selectors.EVENT_READ | (selectors.EVENT_WRITE if self.send_buf else 0)
            sel.register(sock, init_events)

            running = True
            while running and not self._stop_requested:
                events = sel.select(timeout=0.5)
                if not events:
                    continue
                for _key, mask in events:
                    if mask & selectors.EVENT_WRITE:
                        if not self._flush_send_buf():
                            running = False
                            break
                    if not (mask & selectors.EVENT_READ):
                        continue
                    try:
                        chunk = sock.recv(65536)
                    except BlockingIOError:
                        continue
                    except (ConnectionResetError, BrokenPipeError, OSError):
                        running = False
                        break
                    if not chunk:
                        running = False
                        break
                    if len(self.recv_buf) + len(chunk) > MAX_RECV_BUF_BYTES:
                        try:
                            self._send_json(
                                {"type": "ERROR", "reason": "Inbound receive buffer exceeded safety limit"}
                            )
                        except Exception:
                            pass
                        running = False
                        break
                    self.recv_buf.extend(chunk)
                    while True:
                        nl = self.recv_buf.find(b"\n")
                        if nl < 0:
                            if len(self.recv_buf) > MAX_JSONL_LINE_BYTES:
                                try:
                                    self._send_json(
                                        {
                                            "type": "ERROR",
                                            "reason": f"Unterminated JSONL line exceeds {MAX_JSONL_LINE_BYTES} bytes",
                                        }
                                    )
                                except Exception:
                                    pass
                                running = False
                            break
                        if nl > MAX_JSONL_LINE_BYTES:
                            try:
                                self._send_json(
                                    {
                                        "type": "ERROR",
                                        "reason": f"JSONL line exceeds {MAX_JSONL_LINE_BYTES} bytes",
                                    }
                                )
                            except Exception:
                                pass
                            running = False
                            break
                        raw_line = bytes(self.recv_buf[:nl])
                        del self.recv_buf[: nl + 1]
                        if not raw_line.strip():
                            continue
                        try:
                            msg = decode_jsonl(raw_line)
                            if not self._handle_message(msg):
                                running = False
                                break
                        except Exception as exc:
                            try:
                                self._send_json({"type": "ERROR", "reason": str(exc)})
                            except Exception:
                                pass
                            running = False
                            break
            if self.send_buf and self.sock is not None:
                self._flush_send_buf(blocking_timeout_s=0.5)
            return 0
        finally:
            self._sel = None
            try:
                sel.close()
            except Exception:
                pass
            if self.solver is not None:
                try:
                    self.solver.destroy()
                except Exception:
                    pass
                self.solver = None
            if self.shm is not None:
                try:
                    self.shm.close()
                except Exception:
                    pass
                self.shm = None
            if self.sock is not None:
                try:
                    self.sock.close()
                except Exception:
                    pass
                self.sock = None


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Standalone resident GPU worker for NeDO Character Physics M2 Live Preview."
    )
    parser.add_argument(
        "--check-env",
        action="store_true",
        help="Probe wgpu adapter, shader compilation, and vendored assets; print JSON and exit.",
    )
    parser.add_argument(
        "--backend",
        choices=_VALID_BACKENDS,
        default="auto",
        help="Compute backend: auto (prefers D3D12 on Windows AMD), d3d12, vulkan, metal, or mock.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Loopback TCP host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=0, help="Host TCP control port.")
    parser.add_argument("--shm-name", default="", help="SharedMemory block name created by host.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(sys.argv[1:] if argv is None else argv)
    if args.check_env:
        report = check_environment(backend=args.backend)
        print(json.dumps(report, separators=(",", ":"), ensure_ascii=False), flush=True)
        return 0 if report.get("ok") else 1

    if not _is_loopback_host(args.host):
        print(
            f"ERROR: --host must be a loopback address (127.x.y.z, ::1, or localhost), got {args.host!r}.",
            file=sys.stderr,
        )
        return 2

    token = os.environ.get("NEDO_LIVE_TOKEN", "")
    if args.port <= 0 or not token or not token.isascii() or not args.shm_name:
        print(
            "ERROR: --port, --shm-name, and ASCII NEDO_LIVE_TOKEN env var are required unless --check-env is set.",
            file=sys.stderr,
        )
        return 2

    worker = LivePreviewWorker(
        host=args.host,
        port=args.port,
        token=token,
        shm_name=args.shm_name,
        backend=args.backend,
    )
    return worker.run()


if __name__ == "__main__":
    raise SystemExit(main())
