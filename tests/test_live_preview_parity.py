# SPDX-License-Identifier: Apache-2.0
"""M2 Live Preview protocol, multi-cage worker lifecycle, and real GPU physics parity tests.

Runs in two modes:
- Standard Python (no ``wgpu`` required): validates pure-stdlib worker import,
  vendored Apache-2.0 asset integrity, 64B-aligned double-buffered SHM (`NDLP` v1),
  zero-pickle ``PreparedLiveModel`` NPZ roundtrip, Windows AMD D3D12 adapter
  selection logic, multi-cage (`Bust_L` + `Bust_R`) IPC roundtrip, hot ``PARAMS``
  updates, ``PAUSE``/``RESUME``/``RESET``/teleport guard, and abrupt crash cleanup
  using ``--backend mock``.
- GPU Python (when ``wgpu`` is installed, e.g. isolated preview venv on RX 6650 XT):
  additionally executes the Real GPU Physics Parity Gate comparing ``tinyNeDO v2``
  on GPU against an exact FP64 Stable Neo-Hookean implicit Euler reference solver
  for both ``UNIFORM`` and ``ANATOMICAL_LAYERED`` tissue fields:
    * Static gravity sag diff <= 5%
    * Dominant oscillation frequency diff <= 5%
    * First rebound peak diff <= 10%
    * Collision-free dynamic RMS diff <= 2% of cage characteristic length
    * 0 inverted tets (min_J > 0), 0 NaNs over 500+ continuous substeps
    * Hot parameter updates without recreating GPUDevice or stalling.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from multiprocessing import shared_memory
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKER_SCRIPT = REPO_ROOT / "worker" / "live_preview_worker.py"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from nedo_hybrid.coords import bl_to_nedo, nedo_to_bl
from nedo_hybrid.live_protocol import (
    DT_MODE_INTERACTIVE_CLOCK,
    DT_MODE_RESET_JUMP,
    DT_MODE_TIMELINE_STEP,
    MAX_JSONL_LINE_BYTES,
    OUT_FLAG_GRAB_ACTIVE,
    OUT_FLAG_INVERSION_RECOVERED,
    OUT_FLAG_RESET_APPLIED,
    CapsuleRestDef,
    LivePoseInput,
    LivePreviewClient,
    LivePreviewError,
    LiveProtocolValidationError,
    LiveShmLayout,
    LiveWorkerCrashedError,
    PreparedLiveCage,
    build_prepared_live_model,
    compute_tet_min_j,
    decode_jsonl,
    encode_jsonl,
    fit_rigid_transform_np,
    fit_rigid_velocity_np,
    live_assets_dir,
    load_live_model_npz,
    open_shared_memory,
    pack_capsules_array,
    probe_worker_env,
    recompute_live_model_materials,
    save_live_model_npz,
)
from nedo_hybrid.tissue_field import (
    TissueConfig,
    compute_snh_tet_energy_fp64,
    compute_snh_tet_gradient_fp64,
    compute_tissue_field,
    lame_parameters,
)

HAS_WGPU = importlib.util.find_spec("wgpu") is not None
HAS_SCIPY = importlib.util.find_spec("scipy") is not None


# ---------------------------------------------------------------------------
# Deterministic tetrahedral bust dome mesh generator (pure NumPy or SciPy)
# ---------------------------------------------------------------------------


def _build_grid_dome_cage(
    *,
    name: str = "Bust_L",
    center_nedo: tuple[float, float, float] = (0.0, 1.25, 0.0),
    nx: int = 5,
    ny: int = 5,
    nz: int = 4,
    rx: float = 0.068,
    ry: float = 0.064,
    rz: float = 0.100,
    young_modulus_pa: float = 5000.0,
    poisson_ratio: float = 0.42,
    density: float = 1000.0,
    soft_damping: float = 4.0,
    gravity_scale: float = 1.0,
    tissue_preset: str = "UNIFORM",
) -> PreparedLiveCage:
    """Build a well-shaped positive-volume tetrahedral bust dome (zero SciPy dependency).

    Uses a 5-tet-per-hex decomposition warped smoothly into an anatomical dome
    protruding along +Z from a pinned chest-wall base at z = 0 (NeDO Y-up meters).
    """
    cx, cy, cz = center_nedo
    u = np.linspace(-1.0, 1.0, nx, dtype=np.float64)
    v = np.linspace(-1.0, 1.0, ny, dtype=np.float64)
    w = np.linspace(0.0, 1.0, nz, dtype=np.float64)

    verts_list: list[tuple[float, float, float]] = []
    idx_map = np.empty((nx, ny, nz), dtype=np.int64)
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                ux, vy, wz = u[ix], v[iy], w[iz]
                # Elliptical disk map (squircle -> smooth disk) tapered toward apex
                r_sq = ux * ux + vy * vy
                if r_sq > 1e-12:
                    sx = ux * math.sqrt(max(1.0 - 0.5 * vy * vy, 0.25))
                    sy = vy * math.sqrt(max(1.0 - 0.5 * ux * ux, 0.25))
                else:
                    sx, sy = 0.0, 0.0
                taper = math.sqrt(max(1.0 - 0.72 * (wz**1.6), 0.16))
                x = cx + rx * sx * taper
                # Subtle anatomical teardrop fullness toward lower half
                y = cy + ry * sy * taper - 0.008 * wz
                z = cz + rz * wz * (1.0 - 0.18 * (sx * sx + sy * sy))
                idx_map[ix, iy, iz] = len(verts_list)
                verts_list.append((x, y, z))

    verts = np.asarray(verts_list, dtype=np.float32)

    # Parity-alternating 5-tet decomposition ensures watertight matching diagonals
    tets_list: list[tuple[int, int, int, int]] = []
    for ix in range(nx - 1):
        for iy in range(ny - 1):
            for iz in range(nz - 1):
                c000 = int(idx_map[ix, iy, iz])
                c100 = int(idx_map[ix + 1, iy, iz])
                c010 = int(idx_map[ix, iy + 1, iz])
                c110 = int(idx_map[ix + 1, iy + 1, iz])
                c001 = int(idx_map[ix, iy, iz + 1])
                c101 = int(idx_map[ix + 1, iy, iz + 1])
                c011 = int(idx_map[ix, iy + 1, iz + 1])
                c111 = int(idx_map[ix + 1, iy + 1, iz + 1])
                if (ix + iy + iz) % 2 == 0:
                    cells = (
                        (c000, c100, c110, c101),
                        (c000, c110, c010, c011),
                        (c000, c011, c101, c001),
                        (c110, c011, c101, c111),
                        (c000, c110, c011, c101),
                    )
                else:
                    cells = (
                        (c100, c110, c010, c111),
                        (c000, c100, c010, c001),
                        (c100, c001, c111, c101),
                        (c010, c001, c111, c011),
                        (c100, c010, c001, c111),
                    )
                tets_list.extend(cells)

    tets = np.asarray(tets_list, dtype=np.int64)
    # Orient strictly positive
    v64 = verts.astype(np.float64)
    p0 = v64[tets[:, 0]]
    det = np.einsum("ij,ij->i", v64[tets[:, 1]] - p0, np.cross(v64[tets[:, 2]] - p0, v64[tets[:, 3]] - p0))
    neg = det < 0.0
    if np.any(neg):
        tets[neg] = tets[neg][:, [0, 2, 1, 3]]

    # Pin chest-wall base layer (iz == 0)
    pin_mask = np.zeros(len(verts), dtype=bool)
    pin_mask[idx_map[:, :, 0].ravel()] = True

    return PreparedLiveCage(
        name=name,
        vertices=verts,
        tets=tets,
        pin_mask=pin_mask,
        young_modulus_pa=young_modulus_pa,
        poisson_ratio=poisson_ratio,
        density=density,
        soft_damping=soft_damping,
        gravity_scale=gravity_scale,
        tissue_preset=tissue_preset,
    )


def _build_delaunay_bust_cage(
    target_verts: int = 260,
    *,
    name: str = "Bust_L",
    young_modulus_pa: float = 5000.0,
    poisson_ratio: float = 0.42,
    density: float = 1000.0,
    soft_damping: float = 4.0,
    tissue_preset: str = "UNIFORM",
    seed: int = 42,
) -> PreparedLiveCage:
    """Build an irregular anatomical bust dome via SciPy Delaunay (matches Spike B geometry)."""
    from scipy.spatial import Delaunay

    rng = np.random.default_rng(seed + target_verts)
    rx, ry, rz = 0.072, 0.068, 0.105

    def inside_dome(pts: np.ndarray) -> np.ndarray:
        x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
        y_shift = y + 0.012 * np.clip(z / rz, 0.0, 1.0)
        q = (x / rx) ** 2 + (y_shift / ry) ** 2 + (z / rz) ** 2
        return (z >= -0.002) & (q <= 1.0)

    n_base = max(24, int(round(target_verts * 0.22)))
    n_shell = max(32, int(round(target_verts * 0.34)))
    n_inner = max(8, target_verts - n_base - n_shell)

    k_b = np.arange(n_base, dtype=np.float64) + 0.5
    r_b = np.sqrt(k_b / n_base) * 0.96
    th_b = k_b * (math.pi * (3.0 - math.sqrt(5.0)))
    bx = rx * r_b * np.cos(th_b) + rng.normal(0.0, 0.001, n_base)
    by = ry * r_b * np.sin(th_b) + rng.normal(0.0, 0.001, n_base)
    rad_b = np.sqrt((bx / rx) ** 2 + (by / ry) ** 2)
    scale_b = np.where(rad_b > 0.98, 0.98 / np.maximum(rad_b, 1e-9), 1.0)
    base_pts = np.column_stack([bx * scale_b, by * scale_b, np.zeros(n_base)])

    k_s = np.arange(n_shell, dtype=np.float64) + 0.5
    z_unit = k_s / n_shell
    r_ring = np.sqrt(np.maximum(0.0, 1.0 - z_unit * z_unit))
    phi_s = k_s * (math.pi * (3.0 - math.sqrt(5.0)))
    shell_pts = np.column_stack([
        rx * r_ring * np.cos(phi_s),
        ry * r_ring * np.sin(phi_s) - 0.012 * z_unit,
        rz * z_unit,
    ])
    shell_pts += rng.normal(0.0, 0.0007, shell_pts.shape)
    shell_pts[:, 2] = np.maximum(shell_pts[:, 2], 0.006)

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
    pts[:, 1] += 1.25

    simplices = Delaunay(pts).simplices.copy()
    v0, v1, v2, v3 = pts[simplices[:, 0]], pts[simplices[:, 1]], pts[simplices[:, 2]], pts[simplices[:, 3]]
    det = np.einsum("ij,ij->i", v1 - v0, np.cross(v2 - v0, v3 - v0))
    flip = det < 0.0
    simplices[flip, 2], simplices[flip, 3] = simplices[flip, 3].copy(), simplices[flip, 2].copy()
    vol = np.abs(det) / 6.0
    centroids = 0.25 * (v0 + v1 + v2 + v3)
    c_local = centroids.copy()
    c_local[:, 1] -= 1.25
    edge_lens = np.stack([
        np.linalg.norm(v1 - v0, axis=1), np.linalg.norm(v2 - v0, axis=1),
        np.linalg.norm(v3 - v0, axis=1), np.linalg.norm(v2 - v1, axis=1),
        np.linalg.norm(v3 - v1, axis=1), np.linalg.norm(v3 - v2, axis=1),
    ], axis=1)
    max_e = np.max(edge_lens, axis=1)
    shape_ratio = vol / np.maximum(max_e ** 3, 1e-18)
    valid = inside_dome(c_local) & (vol > max(1e-10, float(np.median(vol)) * 1e-3)) & (shape_ratio > 0.008)
    simplices = simplices[valid]

    used = np.unique(simplices)
    remap = np.full(len(pts), -1, dtype=np.int64)
    remap[used] = np.arange(len(used), dtype=np.int64)
    pts = pts[used]
    tets = remap[simplices]
    pin_mask = pts[:, 2] <= 0.008

    return PreparedLiveCage(
        name=name,
        vertices=pts.astype(np.float32),
        tets=tets.astype(np.int64),
        pin_mask=pin_mask,
        young_modulus_pa=young_modulus_pa,
        poisson_ratio=poisson_ratio,
        density=density,
        soft_damping=soft_damping,
        gravity_scale=1.0,
        tissue_preset=tissue_preset,
    )


# ---------------------------------------------------------------------------
# Exact FP64 Implicit Euler Stable Neo-Hookean Reference Solver
# ---------------------------------------------------------------------------


class ExactFp64SnhReferenceSolver:
    """Exact FP64 Backward Euler solver minimizing the identical discrete IP as NeDO & tinyNeDO v2.

    Solves ``min_x sum_{free} (m_i/(2 dt^2)) ||x_i - y_i||^2 + m_i g x_{i,y} + U_SNH(x)``
    to machine tolerance using exact FP64 ``compute_snh_tet_energy_fp64`` /
    ``compute_snh_tet_gradient_fp64``, identical ``lame_parameters(..., lame_shift=True)``,
    identical ``tet_stiffness_scale`` / ``tet_density`` / ``vertex_mass``, and identical
    rigid-frame ``RelativeDamping``.
    """

    def __init__(self, model) -> None:
        from scipy.optimize import minimize

        self._minimize = minimize
        self.model = model
        self.n = model.num_verts
        self.tets = model.tets.astype(np.int64)
        self.tet_vol = model.tet_volume.astype(np.float64)
        self.dm_inv = np.linalg.inv(
            np.stack(
                (
                    model.rest_positions[self.tets[:, 1]].astype(np.float64)
                    - model.rest_positions[self.tets[:, 0]].astype(np.float64),
                    model.rest_positions[self.tets[:, 2]].astype(np.float64)
                    - model.rest_positions[self.tets[:, 0]].astype(np.float64),
                    model.rest_positions[self.tets[:, 3]].astype(np.float64)
                    - model.rest_positions[self.tets[:, 0]].astype(np.float64),
                ),
                axis=-1,
            )
        )
        self.mass = model.vertex_mass.astype(np.float64)
        self.pin_mask = model.pin_mask.astype(bool)
        self.free_idx = np.flatnonzero(~self.pin_mask)
        self.pin_idx = model.pin_indices.astype(np.int64)

        # Per-tet mu & lam (exact lame_shift=True)
        self.mu_tet = np.empty(model.num_tets, dtype=np.float64)
        self.lam_tet = np.empty(model.num_tets, dtype=np.float64)
        for ci, cage in enumerate(model.cages):
            t0, t1 = model.cage_tet_slices[ci]
            mu_c, lam_c = lame_parameters(cage.young_modulus_pa, cage.poisson_ratio, lame_shift=True)
            s = model.tet_stiffness_scale[t0:t1].astype(np.float64)
            self.mu_tet[t0:t1] = s * mu_c
            self.lam_tet[t0:t1] = s * lam_c

        self.x = model.rest_positions.astype(np.float64).copy()
        self.v = np.zeros((self.n, 3), dtype=np.float64)
        self.prev_pins = model.rest_pin_positions().astype(np.float64)

    def step_substep(self, pin_targets: np.ndarray, dt: float) -> np.ndarray:
        tgt_pins = np.asarray(pin_targets, dtype=np.float64)
        v_pin = (tgt_pins - self.prev_pins) / dt if len(self.pin_idx) > 0 else np.empty((0, 3))

        # Per-cage rigid-frame relative damping (identical to relative_damping.wgsl)
        y = self.x.copy()
        gravity_y = np.zeros(self.n, dtype=np.float64)
        for ci, cage in enumerate(self.model.cages):
            v0, v1 = self.model.cage_vert_slices[ci]
            p0, p1 = self.model.cage_pin_slices[ci]
            gravity_y[v0:v1] = 9.81 * float(cage.gravity_scale)
            alpha = -math.expm1(-float(cage.soft_damping) * dt) if cage.soft_damping > 0.0 else 0.0
            if alpha > 0.0 and p1 > p0:
                center, u_vel, omega, _ = fit_rigid_velocity_np(
                    self.prev_pins[p0:p1], v_pin[p0:p1], self.model.pin_weights[p0:p1]
                )
                pts_c = self.x[v0:v1]
                v_ref = u_vel[None, :] + np.cross(omega[None, :], pts_c - center[None, :])
                v_damped = self.v[v0:v1] + alpha * (v_ref - self.v[v0:v1])
            else:
                v_damped = self.v[v0:v1]
            y[v0:v1] = self.x[v0:v1] + dt * v_damped

        x_work = self.x.copy()
        if len(self.pin_idx) > 0:
            x_work[self.pin_idx] = tgt_pins

        free = self.free_idx
        m_free = self.mass[free]
        y_free = y[free]
        g_free = gravity_y[free]
        inv_dt2 = 1.0 / (dt * dt)

        def fun_and_grad(x_flat: np.ndarray) -> tuple[float, np.ndarray]:
            xf = x_flat.reshape(-1, 3)
            x_work[free] = xf
            diff = xf - y_free
            e_in = 0.5 * inv_dt2 * float(np.sum(m_free[:, None] * (diff * diff)))
            e_g = float(np.sum(m_free * g_free * xf[:, 1]))
            e_el = compute_snh_tet_energy_fp64(
                x_work, None, self.tets, self.dm_inv, self.tet_vol, self.mu_tet, self.lam_tet
            )
            g_el = compute_snh_tet_gradient_fp64(
                x_work, None, self.tets, self.dm_inv, self.tet_vol, self.mu_tet, self.lam_tet
            )
            g_tot = (m_free * inv_dt2)[:, None] * diff + g_el[free]
            g_tot[:, 1] += m_free * g_free
            return e_in + e_g + e_el, g_tot.ravel()

        x0 = y_free.copy()
        x0[:, 1] -= g_free * (dt * dt)
        res = self._minimize(
            fun_and_grad,
            x0.ravel(),
            method="L-BFGS-B",
            jac=True,
            options={"ftol": 1e-15, "gtol": 1e-9, "maxiter": 200},
        )
        assert res.success, f"FP64 reference L-BFGS-B failed: {res.message}"
        assert math.isfinite(float(res.fun)) and np.isfinite(res.x).all()
        assert float(np.max(np.abs(res.jac))) < 1e-4, f"FP64 reference residual grad too large: {np.max(np.abs(res.jac))}"
        x_next = x_work.copy()
        x_next[free] = res.x.reshape(-1, 3)
        self.v = (x_next - self.x) / dt
        self.x = x_next
        self.prev_pins = tgt_pins.copy()
        return self.x.copy()


def _dominant_frequency_hz(signal: np.ndarray, dt: float, *, f_min: float = 0.5, f_max: float = 25.0) -> float:
    """Estimate dominant oscillation frequency in Hz via zero-padded Hann-windowed FFT."""
    y = np.asarray(signal, dtype=np.float64)
    y = y - np.mean(y)
    if len(y) < 16 or float(np.std(y)) < 1e-9:
        return 0.0
    win = np.hanning(len(y))
    n_fft = max(8192, 1 << (len(y) - 1).bit_length() + 4)
    spec = np.abs(np.fft.rfft(y * win, n=n_fft))
    freqs = np.fft.rfftfreq(n_fft, d=dt)
    band = (freqs >= f_min) & (freqs <= f_max)
    idx = int(np.argmax(spec[band]))
    return float(freqs[band][idx])


def _assert_shm_unlinked(shm_name: str) -> None:
    """Assert OS SharedMemory object is truly closed/unlinked across Windows & POSIX."""
    if not shm_name:
        return
    with pytest.raises(FileNotFoundError):
        shm = open_shared_memory(name=shm_name, create=False, track=False)
        shm.close()


# ---------------------------------------------------------------------------
# 1. Pure-stdlib import, CLI help, and Apache-2.0 asset provenance
# ---------------------------------------------------------------------------


def test_worker_pure_stdlib_import_and_cli_help() -> None:
    proc = subprocess.run(
        [sys.executable, "-B", str(WORKER_SCRIPT), "--help"],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr
    for flag in ("--check-env", "--backend", "--host", "--port", "--shm-name"):
        assert flag in proc.stdout
    assert "--token" not in proc.stdout

    probe_code = "\n".join(
        [
            "import sys",
            f"sys.path.insert(0, {str(REPO_ROOT)!r})",
            "import worker.live_preview_worker as lpw",
            "for mod in ('numpy', 'scipy', 'wgpu', 'torch'):",
            "    assert mod not in sys.modules, f'{mod} eagerly imported'",
            "print('PURE_STDLIB_OK')",
        ]
    )
    proc_imp = subprocess.run([sys.executable, "-B", "-c", probe_code], capture_output=True, text=True, timeout=15)
    assert proc_imp.returncode == 0, proc_imp.stderr
    assert "PURE_STDLIB_OK" in proc_imp.stdout

    env_rep = probe_worker_env(sys.executable, backend="mock")
    assert env_rep["ok"] is True
    assert env_rep["backend"] == "mock"
    assert env_rep["assets_ok"] is True


def test_live_assets_provenance_and_manifest() -> None:
    adir = live_assets_dir()
    notice = (adir / "NOTICE").read_text(encoding="utf-8")
    for token in (
        "wrong-nebula/tinyNeDO",
        "4add69b0a58375a8cace0a77036ca5d99e071dfa",
        "zhojyu/nedo",
        "newton-physics/newton",
        "Apache License, Version 2.0",
    ):
        assert token in notice

    weights_path = adir / "tiny_nedo_v2_w32.f32.bin"
    manifest = json.loads((adir / "tiny_nedo_v2_w32.manifest.json").read_text(encoding="utf-8"))
    raw = weights_path.read_bytes()
    assert len(raw) == 45088 == int(manifest["f32_bytes"])
    assert int(manifest["total_elements"]) * 4 == len(raw)
    digest = hashlib.sha256(raw).hexdigest()
    assert digest in notice

    for shader in (
        "tet_grad.wgsl",
        "physics_grad.wgsl",
        "planar_dat.wgsl",
        "tiny_nedo_v2.wgsl",
        "relative_damping.wgsl",
    ):
        text = (adir / shader).read_text(encoding="utf-8")
        assert len(text) > 200


# ---------------------------------------------------------------------------
# 2. SHM layout, PreparedLiveModel multi-cage NPZ, coords, and adapter policy
# ---------------------------------------------------------------------------


def test_shm_layout_double_buffer_and_validation() -> None:
    layout = LiveShmLayout.compute(n_cage=256, n_pins=48, max_capsules=16, generation=987654321)
    assert layout.in_base_offset % 64 == 0
    assert layout.out_base_offset % 64 == 0
    assert layout.in_slot_stride % 64 == 0
    assert layout.out_slot_stride % 64 == 0
    assert layout.total_bytes % 64 == 0

    shm = open_shared_memory(create=True, size=layout.total_bytes, track=True)
    shm_name = shm.name
    try:
        layout.write_global_header(shm.buf)
        parsed = LiveShmLayout.read_and_validate_global_header(shm.buf)
        assert parsed == layout

        rng = np.random.default_rng(123)
        for slot in (0, 1):
            pins = rng.uniform(-0.2, 0.2, size=(48, 3)).astype(np.float32)
            caps_arr, n_caps = pack_capsules_array(
                [{"a": (0.0, 1.1, -0.1), "b": (0.0, 1.4, -0.1), "radius": 0.08, "vel": (0.0, 0.1, 0.0)}],
                max_capsules=16,
            )
            assert n_caps == 1
            layout.write_input_slot(
                shm.buf,
                slot,
                seq=10 + slot,
                frame=5 + slot,
                param_rev=2,
                dt_mode=DT_MODE_TIMELINE_STEP if slot == 0 else DT_MODE_INTERACTIVE_CLOCK,
                sim_time=0.1 * (slot + 1),
                dt_frame=1.0 / 60.0,
                pin_targets=pins,
                capsules=caps_arr,
                num_capsules=n_caps,
                grab_vertex=7,
                grab_target=(0.01, 1.25, 0.09),
                grab_stiffness=25.0,
                grab_radius=0.075,
            )
            got_in = layout.read_input_slot(shm.buf, slot)
            assert got_in.seq == 10 + slot
            assert got_in.frame == 5 + slot
            assert got_in.num_capsules == 1
            assert got_in.grab_vertex == 7
            assert np.allclose(got_in.pin_targets, pins)
            assert np.allclose(got_in.capsules[0], caps_arr[0])

            cage_pos = rng.uniform(-0.5, 1.5, size=(256, 3)).astype(np.float32)
            kin_pos = cage_pos + 0.01
            layout.write_output_slot(
                shm.buf,
                slot,
                seq=10 + slot,
                frame=5 + slot,
                param_rev=2,
                flags=OUT_FLAG_GRAB_ACTIVE,
                inverted_tets=0,
                substeps_run=2,
                min_j=0.812,
                worker_ms=3.14,
                max_disp_m=0.012,
                grad_rms=0.004,
                recoveries_total=0,
                sim_time=0.1 * (slot + 1),
                cage_positions=cage_pos,
                kin_cage_positions=kin_pos,
            )
            got_out = layout.read_output_slot(shm.buf, slot, expected_seq=10 + slot)
            assert got_out.seq == 10 + slot
            assert got_out.min_j == pytest.approx(0.812, rel=1e-5)
            assert np.allclose(got_out.cage_positions, cage_pos)
            assert np.allclose(got_out.cage_positions_bl(), nedo_to_bl(cage_pos))

            # Seq mismatch rejected
            with pytest.raises(LiveProtocolValidationError, match="seq mismatch"):
                layout.read_output_slot(shm.buf, slot, expected_seq=999)

        # Corrupt one output float (including previously unsampled component [0, 1]) -> CRC32 catches torn read
        pos_off = layout.out_slot_offset(0) + 128
        corrupt = np.ndarray((256, 3), dtype="<f4", buffer=shm.buf, offset=pos_off)
        orig_val = float(corrupt[0, 1])
        corrupt[0, 1] = orig_val + 99.0
        with pytest.raises(LiveProtocolValidationError, match="checksum mismatch"):
            layout.read_output_slot(shm.buf, 0)
        corrupt[0, 1] = orig_val

        # Corrupt kin_cage_positions -> full-payload CRC32 catches it too
        kin_off = layout.out_slot_offset(0) + layout.out_kin_rel_offset
        corrupt_kin = np.ndarray((256, 3), dtype="<f4", buffer=shm.buf, offset=kin_off)
        corrupt_kin[1, 2] += 12.5
        with pytest.raises(LiveProtocolValidationError, match="checksum mismatch"):
            layout.read_output_slot(shm.buf, 0)

        # Corrupt input capsule payload -> full-payload input CRC32 catches it
        cap_off = layout.in_slot_offset(0) + layout.in_caps_rel_offset
        corrupt_cap = np.ndarray((1, 10), dtype="<f4", buffer=shm.buf, offset=cap_off)
        corrupt_cap[0, 6] += 0.25
        with pytest.raises(LiveProtocolValidationError, match="checksum mismatch"):
            layout.read_input_slot(shm.buf, 0)

        # Reject non-finite pin_targets & num_capsules>0 with capsules=None
        nan_pins = np.zeros((48, 3), dtype=np.float32)
        nan_pins[0, 0] = np.nan
        with pytest.raises(LiveProtocolValidationError, match="non-finite"):
            layout.write_input_slot(
                shm.buf,
                0,
                seq=20,
                frame=1,
                param_rev=0,
                dt_mode=DT_MODE_TIMELINE_STEP,
                sim_time=0.0,
                dt_frame=1.0 / 60.0,
                pin_targets=nan_pins,
            )
        with pytest.raises(ValueError, match="requires a capsules array"):
            layout.write_input_slot(
                shm.buf,
                0,
                seq=21,
                frame=1,
                param_rev=0,
                dt_mode=DT_MODE_TIMELINE_STEP,
                sim_time=0.0,
                dt_frame=1.0 / 60.0,
                pin_targets=np.zeros((48, 3), dtype=np.float32),
                capsules=None,
                num_capsules=1,
            )
    finally:
        shm.close()
        shm.unlink()
    _assert_shm_unlinked(shm_name)


def test_prepared_live_model_multi_cage_npz_roundtrip_and_coords(tmp_path: Path) -> None:
    # Build two cages in Blender Z-up space (by converting our NeDO Y-up dome via nedo_to_bl)
    c_l_nedo = _build_grid_dome_cage(name="Bust_L", center_nedo=(-0.09, 1.25, 0.0), tissue_preset="ANATOMICAL_LAYERED")
    c_r_nedo = _build_grid_dome_cage(name="Bust_R", center_nedo=(+0.09, 1.25, 0.0), young_modulus_pa=8000.0, tissue_preset="ATHLETIC_FIRM")

    c_l_bl = PreparedLiveCage(
        name="Bust_L",
        vertices=nedo_to_bl(c_l_nedo.vertices),
        tets=c_l_nedo.tets,
        pin_mask=c_l_nedo.pin_mask,
        young_modulus_pa=c_l_nedo.young_modulus_pa,
        poisson_ratio=c_l_nedo.poisson_ratio,
        density=c_l_nedo.density,
        soft_damping=8.0,
        gravity_scale=0.85,
        tissue_preset="ANATOMICAL_LAYERED",
        tissue_up_axis=(0.0, 0.0, 1.0),  # Blender +Z -> NeDO +Y
        skin_tet_ids=np.array([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=np.int64),
        skin_weights=np.array([[0.25, 0.25, 0.25, 0.25], [0.4, 0.3, 0.2, 0.1]], dtype=np.float32),
        skin_body_vert_indices=np.array([10, 11], dtype=np.int64),
        skin_blend_weights=np.array([1.0, 0.75], dtype=np.float32),
    )
    c_r_bl = PreparedLiveCage(
        name="Bust_R",
        vertices=nedo_to_bl(c_r_nedo.vertices),
        tets=c_r_nedo.tets,
        pin_mask=c_r_nedo.pin_mask,
        young_modulus_pa=8000.0,
        poisson_ratio=0.42,
        density=980.0,
        soft_damping=12.0,
        gravity_scale=1.0,
        tissue_preset="ATHLETIC_FIRM",
        tissue_up_axis=(0.0, 0.0, 1.0),
    )
    cap_bl = CapsuleRestDef(name="Torso", p0=(0.0, 0.095, 1.12), p1=(0.0, 0.095, 1.38), radius=0.09, bone_name="spine_03")

    model = build_prepared_live_model([c_l_bl, c_r_bl], capsules_rest=[cap_bl], from_blender_zup=True)
    assert model.num_cages == 2
    assert model.num_verts == len(c_l_nedo.vertices) + len(c_r_nedo.vertices)
    assert np.all(model.tet_volume > 0.0)
    # Verify exact right-handed Z-up -> Y-up roundtrip
    v0_l, v1_l = model.cage_vert_slices[0]
    assert np.allclose(model.rest_positions[v0_l:v1_l], c_l_nedo.vertices, atol=1e-6)
    assert np.allclose(model.cages[0].tissue_up_axis, (0.0, 1.0, 0.0), atol=1e-6)
    assert np.allclose(model.capsules_rest[0].p0, bl_to_nedo(np.array(cap_bl.p0)), atol=1e-6)

    # Verify tet_mat uses exact lame_shift=True & matches tissue_field.compute_tissue_field
    tf_ref = compute_tissue_field(
        model.cages[0].vertices,
        model.cages[0].tets,
        model.cages[0].pin_mask,
        base_young_pa=5000.0,
        base_density=1000.0,
        config=TissueConfig(preset="ANATOMICAL_LAYERED"),
    )
    t0_l, t1_l = model.cage_tet_slices[0]
    assert np.allclose(model.tet_stiffness_scale[t0_l:t1_l], tf_ref.tet_stiffness_scale, atol=1e-6)
    mu_ref, lam_ref = lame_parameters(5000.0, 0.42, lame_shift=True)
    tet_mat = model.build_tet_mat()
    assert np.allclose(tet_mat[t0_l:t1_l, 1], tf_ref.tet_stiffness_scale * mu_ref, rtol=1e-5)
    assert np.allclose(tet_mat[t0_l:t1_l, 2], tf_ref.tet_stiffness_scale * lam_ref, rtol=1e-5)

    # Strict zero-pickle NPZ roundtrip
    npz_path = save_live_model_npz(tmp_path / "two_cages.npz", model)
    loaded = load_live_model_npz(npz_path)
    assert loaded.topology_hash == model.topology_hash
    assert loaded.num_cages == 2
    assert loaded.cage_vert_slices == model.cage_vert_slices
    assert loaded.cage_tet_slices == model.cage_tet_slices
    assert loaded.cage_pin_slices == model.cage_pin_slices
    assert np.array_equal(loaded.tets, model.tets)
    assert np.allclose(loaded.rest_positions, model.rest_positions)
    assert np.allclose(loaded.vertex_mass, model.vertex_mass)
    assert np.array_equal(loaded.cages[0].skin_tet_ids, c_l_bl.skin_tet_ids)
    assert np.allclose(loaded.cages[0].skin_weights, c_l_bl.skin_weights)
    assert loaded.capsules_rest[0].bone_name == "spine_03"

    # Verify mass-stiffness decoupling under hot material update
    mass_before = loaded.vertex_mass.copy()
    tet_mat_new, mass_after, mass_changed, _ = recompute_live_model_materials(
        loaded, {"young_modulus_pa": 12000.0}, cage_index=0
    )
    assert not mass_changed
    assert np.array_equal(mass_before, mass_after)
    mu_12k, _ = lame_parameters(12000.0, 0.42, lame_shift=True)
    assert np.allclose(tet_mat_new[t0_l:t1_l, 1], tf_ref.tet_stiffness_scale * mu_12k, rtol=1e-5)


def test_windows_amd_adapter_selection_logic(monkeypatch: pytest.MonkeyPatch) -> None:
    import worker.live_preview_worker as lpw

    amd_vk = SimpleNamespace(
        info={"vendor_id": 0x1002, "device": "AMD Radeon RX 6650 XT", "adapter_type": "DiscreteGPU", "backend_type": "Vulkan"}
    )
    amd_dx12 = SimpleNamespace(
        info={"vendor_id": 0x1002, "device": "AMD Radeon RX 6650 XT", "adapter_type": "DiscreteGPU", "backend_type": "D3D12"}
    )
    cpu_dx12 = SimpleNamespace(
        info={"vendor_id": 0x1414, "device": "Microsoft Basic Render Driver", "adapter_type": "CPU", "backend_type": "D3D12"}
    )
    fake_wgpu = SimpleNamespace(gpu=SimpleNamespace(enumerate_adapters_sync=lambda: [amd_vk, amd_dx12, cpu_dx12]))
    monkeypatch.setitem(sys.modules, "wgpu", fake_wgpu)
    monkeypatch.setattr(lpw.platform, "system", lambda: "Windows")

    # On Windows AMD, "auto" MUST choose D3D12 even when Vulkan is Adapter 0!
    ad_auto, info_auto = lpw.select_wgpu_adapter("auto")
    assert ad_auto is amd_dx12
    assert info_auto["backend_type"] == "D3D12"

    # Explicit override respected
    ad_vk, info_vk = lpw.select_wgpu_adapter("vulkan")
    assert ad_vk is amd_vk
    assert info_vk["backend_type"] == "Vulkan"

    # Windows NVIDIA prefers DiscreteGPU Vulkan
    nv_dx12 = SimpleNamespace(
        info={"vendor_id": 0x10DE, "device": "NVIDIA RTX 4090", "adapter_type": "DiscreteGPU", "backend_type": "D3D12"}
    )
    nv_vk = SimpleNamespace(
        info={"vendor_id": 0x10DE, "device": "NVIDIA RTX 4090", "adapter_type": "DiscreteGPU", "backend_type": "Vulkan"}
    )
    fake_wgpu_nv = SimpleNamespace(gpu=SimpleNamespace(enumerate_adapters_sync=lambda: [nv_dx12, nv_vk, cpu_dx12]))
    monkeypatch.setitem(sys.modules, "wgpu", fake_wgpu_nv)
    ad_nv, info_nv = lpw.select_wgpu_adapter("auto")
    assert ad_nv is nv_vk
    assert info_nv["backend_type"] == "Vulkan"


# ---------------------------------------------------------------------------
# 3. IPC lifecycle, multi-cage packing, hot PARAMS, RESET, and crash recovery
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["mock", "auto"] if HAS_WGPU else ["mock"])
def test_ipc_lifecycle_roundtrip_params_reset_pause_and_shm_cleanup(backend: str) -> None:
    cage = _build_grid_dome_cage(name="Bust_L", tissue_preset="UNIFORM", soft_damping=8.0)
    model = build_prepared_live_model([cage], physics_dt=1.0 / 120.0, substeps_per_frame=2, iterations=8)
    rest_pins_bl = nedo_to_bl(model.rest_pin_positions())

    client = LivePreviewClient(model, backend=backend)
    shm_name = ""
    try:
        ack = client.start()
        shm_name = client.shm_name
        assert ack["ok"] is True
        assert ack["n_cage"] == model.num_verts
        assert ack["n_pins"] == model.num_pins
        assert ack["topology_hash"] == model.topology_hash
        if backend == "mock":
            assert ack["backend"] == "mock"
        else:
            assert ack["device_creations"] == 1

        pong = client.ping()
        assert pong["type"] == "PONG"
        assert pong["state"] == "RUNNING"

        # Stream 16 frames with gentle vertical chest bounce + 1 backing torso capsule (Blender Z-up!)
        caps_bl = [{"p0": (0.0, 0.095, 1.12), "p1": (0.0, 0.095, 1.38), "radius": 0.088}]
        last_frame = None
        for f in range(1, 17):
            t_sec = f / 60.0
            dz = 0.008 * (1.0 - math.cos(2.0 * math.pi * 1.5 * t_sec))
            pins_f = rest_pins_bl.copy()
            pins_f[:, 2] += dz  # Blender +Z up
            seq = client.send_pose(
                pins_f,
                frame_index=f,
                sim_time=t_sec,
                dt_frame=1.0 / 60.0,
                dt_mode=DT_MODE_TIMELINE_STEP,
                capsules=caps_bl,
                from_blender_zup=True,
            )
            assert seq is not None
            frame = client.wait_for_frame(min_seq=seq, as_blender_zup=True)
            assert frame.seq == seq
            assert frame.inverted_tets == 0
            assert frame.min_j > 0.0
            assert np.isfinite(frame.cage_positions).all()
            assert np.allclose(frame.cage_positions[model.pin_indices], pins_f, atol=1e-4)
            last_frame = frame
        assert last_frame is not None and last_frame.max_disp_m > 1e-4

        # Hot PARAMS update (stiffness, damping, tissue_preset, gravity_scale)
        rev = client.update_params(
            {
                "young_modulus_pa": 3200.0,
                "soft_damping": 11.0,
                "tissue_preset": "ANATOMICAL_LAYERED",
                "tissue_surface_softness": 0.75,
                "tissue_core_firmness": 0.60,
                "tissue_upper_support": 0.45,
                "gravity_scale": 0.9,
            },
            wait_ack=True,
        )
        seq_after = client.send_pose(
            rest_pins_bl,
            frame_index=17,
            sim_time=17.0 / 60.0,
            dt_frame=1.0 / 60.0,
            dt_mode=DT_MODE_INTERACTIVE_CLOCK,
            from_blender_zup=True,
        )
        assert seq_after is not None
        f_after = client.wait_for_frame(min_seq=seq_after, as_blender_zup=True)
        assert f_after.param_rev == rev
        assert f_after.min_j > 0.0 and f_after.inverted_tets == 0

        # PAUSE -> POSE does not produce output -> RESUME
        client.pause(wait_ack=True)
        seq_paused = client.send_pose(rest_pins_bl, frame_index=18, sim_time=18.0 / 60.0, from_blender_zup=True)
        assert seq_paused is not None
        time.sleep(0.03)
        assert client.poll_latest_frame() is None
        client.resume(wait_ack=True)

        # Teleport / RESET_JUMP guard (1.5 m jump produces instant rigid snap with min_j == 1.0)
        far_pins_bl = rest_pins_bl.copy()
        far_pins_bl[:, 0] += 1.5
        seq_jump = client.send_pose(
            far_pins_bl,
            frame_index=90,
            sim_time=1.5,
            dt_mode=DT_MODE_RESET_JUMP,
            from_blender_zup=True,
        )
        assert seq_jump is not None
        f_jump = client.wait_for_frame(min_seq=seq_jump, as_blender_zup=True)
        assert bool(f_jump.flags & OUT_FLAG_RESET_APPLIED)
        assert f_jump.min_j == pytest.approx(1.0, abs=1e-4)
        assert np.allclose(f_jump.cage_positions[model.pin_indices], far_pins_bl, atol=1e-4)

        # Explicit RESET back to rest
        assert client.reset(wait_ack=True) is True
        stats = client.get_stats()
        assert stats["resets_total"] >= 1
        assert stats["param_updates_total"] >= 1
        if backend != "mock":
            assert stats["device_creations"] == 1
    finally:
        client.stop()

    _assert_shm_unlinked(shm_name)


def test_worker_abrupt_crash_recovery_zero_shm_leak() -> None:
    cage = _build_grid_dome_cage(name="Bust_L")
    model = build_prepared_live_model([cage])
    rest_pins = model.rest_pin_positions()

    client = LivePreviewClient(model, backend="mock")
    shm_name = ""
    try:
        client.start()
        shm_name = client.shm_name
        seq = client.send_pose(rest_pins, frame_index=1, sim_time=1.0 / 60.0)
        assert seq is not None
        f1 = client.wait_for_frame(min_seq=seq)
        assert f1.seq == seq

        # Simulate abrupt external crash (SIGKILL / TerminateProcess)
        assert client._proc is not None
        client._proc.kill()
        client._proc.wait(timeout=5.0)

        with pytest.raises(LiveWorkerCrashedError):
            for _ in range(20):
                client.poll_latest_frame()
                client.send_pose(rest_pins, frame_index=2, sim_time=2.0 / 60.0)
                time.sleep(0.01)
        assert not client.is_alive()
    finally:
        client.stop()

    _assert_shm_unlinked(shm_name)


@pytest.mark.parametrize("backend", ["mock", "auto"] if HAS_WGPU else ["mock"])
def test_multi_cage_bust_l_r_packed_worker(backend: str) -> None:
    """Verify 2 independent cages (Bust_L + Bust_R) batched into 1 worker with isolated params & grab."""
    cage_l = _build_grid_dome_cage(
        name="Bust_L",
        center_nedo=(-0.095, 1.25, 0.0),
        young_modulus_pa=3000.0,
        soft_damping=6.0,
        tissue_preset="NATURAL_SOFT",
    )
    cage_r = _build_grid_dome_cage(
        name="Bust_R",
        center_nedo=(+0.095, 1.25, 0.0),
        young_modulus_pa=11000.0,
        soft_damping=6.0,
        tissue_preset="ATHLETIC_FIRM",
    )
    model = build_prepared_live_model([cage_l, cage_r], physics_dt=1.0 / 120.0, substeps_per_frame=2, iterations=10)
    rest_pins = model.rest_pin_positions()
    v0_l, v1_l = model.cage_vert_slices[0]
    v0_r, v1_r = model.cage_vert_slices[1]
    p0_l, p1_l = model.cage_pin_slices[0]
    p0_r, p1_r = model.cage_pin_slices[1]

    with LivePreviewClient(model, backend=backend) as client:
        assert client.init_info["num_cages"] == 2

        # Step 40 frames with Bust_L stationary and Bust_R translating gently along +Y
        last = None
        for f in range(1, 41):
            t = f / 60.0
            pins = rest_pins.copy()
            pins[p0_r:p1_r, 1] += 0.015 * (1.0 - math.cos(2.0 * math.pi * 0.8 * t))
            seq = client.send_pose(pins, frame_index=f, sim_time=t, dt_frame=1.0 / 60.0)
            assert seq is not None
            last = client.wait_for_frame(min_seq=seq)
            assert last.inverted_tets == 0 and last.min_j > 0.0

        assert last is not None
        # Elastic gravity sag: softer Bust_L (3 kPa) must sag noticeably more than stiffer Bust_R (11 kPa)
        free_l = ~model.pin_mask[v0_l:v1_l]
        free_r = ~model.pin_mask[v0_r:v1_r]
        sag_l = float(-np.mean((last.cage_positions[v0_l:v1_l] - last.kin_cage_positions[v0_l:v1_l])[free_l, 1]))
        sag_r = float(-np.mean((last.cage_positions[v0_r:v1_r] - last.kin_cage_positions[v0_r:v1_r])[free_r, 1]))
        assert sag_l > sag_r * 1.4, f"Expected softer Bust_L sag ({sag_l:.5f}m) > 1.4x Bust_R ({sag_r:.5f}m)"

        # Verify interactive grab on Bust_L apex pulls Bust_L without pulling Bust_R!
        apex_l = v0_l + int(np.argmax(model.rest_positions[v0_l:v1_l, 2]))
        pos_r_before = last.cage_positions[v0_r:v1_r].copy()
        pos_l_before = last.cage_positions[apex_l].copy()
        grab_tgt = (float(pos_l_before[0] - 0.04), float(pos_l_before[1] + 0.03), float(pos_l_before[2] + 0.03))
        pins_hold = rest_pins.copy()
        pins_hold[p0_r:p1_r, 1] += 0.015 * (1.0 - math.cos(2.0 * math.pi * 0.8 * (40 / 60.0)))

        grab_frame = None
        for step_i in range(1, 6):
            seq = client.send_pose(
                pins_hold,
                frame_index=40 + step_i,
                sim_time=(40 + step_i) / 60.0,
                dt_frame=1.0 / 60.0,
                dt_mode=DT_MODE_INTERACTIVE_CLOCK,
                grab_vertex=apex_l,
                grab_target=grab_tgt,
                grab_stiffness=80.0,
                grab_radius=0.07,
            )
            assert seq is not None
            grab_frame = client.wait_for_frame(min_seq=seq)
            assert bool(grab_frame.flags & OUT_FLAG_GRAB_ACTIVE)

        assert grab_frame is not None
        moved_l = float(np.linalg.norm(grab_frame.cage_positions[apex_l] - pos_l_before))
        moved_r = float(np.max(np.linalg.norm(grab_frame.cage_positions[v0_r:v1_r] - pos_r_before, axis=1)))
        assert moved_l > 0.002, f"Expected grab to pull Bust_L apex, moved only {moved_l:.6f}m"
        assert moved_l > moved_r * 3.0, f"Grab leaked to Bust_R: moved_l={moved_l:.5f}m, moved_r={moved_r:.5f}m"


# ---------------------------------------------------------------------------
# 4. REAL GPU Physics Parity Gate (RX 6650 XT D3D12 vs Exact FP64 SNH Reference)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_WGPU, reason="Requires wgpu GPU environment")
def test_gpu_check_env_selects_d3d12_on_windows_amd() -> None:
    rep = probe_worker_env(sys.executable, backend="auto")
    assert rep["ok"] is True, rep
    assert rep["assets_ok"] is True
    adapter_low = str(rep.get("adapter", "")).lower()
    if platform.system() == "Windows" and (int(rep.get("vendor_id", 0)) == 0x1002 or "amd" in adapter_low or "radeon" in adapter_low):
        assert rep["backend"] == "d3d12", f"Windows AMD must prefer D3D12, got {rep}"


@pytest.mark.skipif(not (HAS_WGPU and HAS_SCIPY), reason="Requires wgpu + scipy for real GPU parity gate")
@pytest.mark.parametrize("tissue_preset", ["UNIFORM", "ANATOMICAL_LAYERED"])
def test_gpu_physics_parity_vs_fp64_reference(tissue_preset: str) -> None:
    """Real GPU Physics Parity Gate for UNIFORM and ANATOMICAL_LAYERED bust cage.

    Compares ``tinyNeDO v2`` live GPU worker against exact FP64 implicit Euler
    Stable Neo-Hookean reference with identical ``(E, nu, lame_shift=True,
    tet_stiffness_scale, tet_density, RelativeDamping)``:
      - Static gravity sag diff <= 5%
      - Dominant oscillation frequency diff <= 5%
      - First rebound peak diff <= 10%
      - Collision-free dynamic RMS diff <= 2% of cage characteristic length
      - 0 inverted tets (min_J > 0), 0 NaNs
    """
    cage = _build_grid_dome_cage(
        name="Bust_Parity",
        center_nedo=(0.0, 1.25, 0.0),
        nx=5,
        ny=5,
        nz=4,
        young_modulus_pa=5000.0,
        poisson_ratio=0.42,
        density=1000.0,
        soft_damping=2.5,  # Light damping so multiple crisp oscillation cycles appear for FFT!
        gravity_scale=1.0,
        tissue_preset=tissue_preset,
    )
    dt = 1.0 / 120.0
    substeps_per_frame = 1  # Sample every substep for exact frequency & rebound peak comparison
    n_steps = 180  # 1.50 s of gravity drop + damped free vibration + steady equilibrium
    model = build_prepared_live_model(
        [cage],
        physics_dt=dt,
        substeps_per_frame=substeps_per_frame,
        iterations=10,
    )

    rest = model.rest_positions.astype(np.float64)
    free_mask = ~model.pin_mask
    char_len = float(np.max(rest[:, 2]) - np.min(rest[:, 2]))  # dome depth L (~0.10 m)
    apex_idx = int(np.argmax(rest[:, 2]))
    rest_pins = model.rest_pin_positions()

    # 1) Exact FP64 Reference trajectory
    ref_solver = ExactFp64SnhReferenceSolver(model)
    ref_traj = np.empty((n_steps, model.num_verts, 3), dtype=np.float64)
    for k in range(n_steps):
        ref_traj[k] = ref_solver.step_substep(rest_pins, dt)

    # 2) Real GPU tinyNeDO v2 Live Worker trajectory
    gpu_traj = np.empty((n_steps, model.num_verts, 3), dtype=np.float64)
    min_j_overall = float("inf")
    max_inv = 0
    with LivePreviewClient(model, backend="auto") as client:
        for k in range(n_steps):
            seq = client.send_pose(
                rest_pins,
                frame_index=k + 1,
                sim_time=(k + 1) * dt,
                dt_frame=dt,
                dt_mode=DT_MODE_TIMELINE_STEP,
            )
            assert seq is not None
            frame = client.wait_for_frame(min_seq=seq)
            assert frame.inverted_tets == 0, f"Inversion at step {k}: min_j={frame.min_j}"
            assert np.isfinite(frame.cage_positions).all()
            min_j_overall = min(min_j_overall, frame.min_j)
            max_inv = max(max_inv, frame.inverted_tets)
            gpu_traj[k] = frame.cage_positions.astype(np.float64)

    assert min_j_overall > 0.0 and max_inv == 0

    # Compute apex & mean free-vertex downward sag time-series (positive = downward along -Y)
    ref_sag_t = -(ref_traj[:, free_mask, 1] - rest[None, free_mask, 1]).mean(axis=1)
    gpu_sag_t = -(gpu_traj[:, free_mask, 1] - rest[None, free_mask, 1]).mean(axis=1)
    ref_apex_t = -(ref_traj[:, apex_idx, 1] - rest[apex_idx, 1])
    gpu_apex_t = -(gpu_traj[:, apex_idx, 1] - rest[apex_idx, 1])

    # Metric A: Static equilibrium gravity sag (average over settled tail window 1.1s..1.5s)
    tail = slice(int(0.75 * n_steps), n_steps)
    ref_static_sag = float(np.mean(ref_sag_t[tail]))
    gpu_static_sag = float(np.mean(gpu_sag_t[tail]))
    assert ref_static_sag > 1e-4, f"Reference sag too small: {ref_static_sag}"
    static_sag_rel_err = abs(gpu_static_sag - ref_static_sag) / ref_static_sag

    # Metric B: First rebound peak (maximum initial downward excursion under gravity release)
    first_window = slice(0, int(0.35 * n_steps))
    ref_peak = float(np.max(ref_apex_t[first_window]))
    gpu_peak = float(np.max(gpu_apex_t[first_window]))
    first_peak_rel_err = abs(gpu_peak - ref_peak) / max(ref_peak, 1e-9)

    # Metric C: Dominant oscillation frequency (detrended around equilibrium sag)
    ref_freq = _dominant_frequency_hz(ref_apex_t - ref_static_sag, dt)
    gpu_freq = _dominant_frequency_hz(gpu_apex_t - gpu_static_sag, dt)
    assert ref_freq > 1.0, f"Unexpectedly low ref frequency: {ref_freq}"
    freq_rel_err = abs(gpu_freq - ref_freq) / ref_freq

    # Metric D: Collision-free full-trajectory dynamic RMS displacement error / L
    diff = gpu_traj[:, free_mask, :] - ref_traj[:, free_mask, :]
    rms_m = float(np.sqrt(np.mean(np.sum(diff * diff, axis=2))))
    rms_pct_l = rms_m / char_len

    print(
        f"\n[GPU Parity {tissue_preset}] "
        f"static_sag={gpu_static_sag*1e3:.3f}mm vs {ref_static_sag*1e3:.3f}mm ({static_sag_rel_err*100:.2f}%), "
        f"peak={gpu_peak*1e3:.3f}mm vs {ref_peak*1e3:.3f}mm ({first_peak_rel_err*100:.2f}%), "
        f"freq={gpu_freq:.2f}Hz vs {ref_freq:.2f}Hz ({freq_rel_err*100:.2f}%), "
        f"rms={rms_m*1e3:.3f}mm ({rms_pct_l*100:.3f}% L), min_J={min_j_overall:.4f}"
    )

    assert static_sag_rel_err <= 0.05, f"{tissue_preset}: static sag diff {static_sag_rel_err*100:.2f}% > 5%"
    assert freq_rel_err <= 0.05, f"{tissue_preset}: dominant freq diff {freq_rel_err*100:.2f}% > 5%"
    assert first_peak_rel_err <= 0.10, f"{tissue_preset}: first rebound peak diff {first_peak_rel_err*100:.2f}% > 10%"
    assert rms_pct_l <= 0.02, f"{tissue_preset}: dynamic RMS {rms_pct_l*100:.3f}% L > 2% L"


@pytest.mark.skipif(not (HAS_WGPU and HAS_SCIPY), reason="Requires wgpu + scipy for real GPU stability gate")
def test_gpu_long_stability_600_substeps_and_hot_params() -> None:
    """Run 600 continuous substeps on RX 6650 XT with capsules + live PARAMS hot updates."""
    cage = _build_delaunay_bust_cage(
        target_verts=400,
        name="Bust_Stability",
        young_modulus_pa=5000.0,
        poisson_ratio=0.42,
        density=1000.0,
        soft_damping=6.0,
        tissue_preset="ANATOMICAL_LAYERED",
    )
    dt = 1.0 / 120.0
    substeps = 2
    n_frames = 300  # 600 continuous substeps = 5.0 seconds @ 120 Hz
    model = build_prepared_live_model([cage], physics_dt=dt, substeps_per_frame=substeps, iterations=10)
    rest_pins = model.rest_pin_positions()

    torso_caps = [
        {"a": (0.0, 1.12, -0.095), "b": (0.0, 1.38, -0.095), "radius": 0.090, "vel": (0.0, 0.0, 0.0)},
        {"a": (-0.12, 1.39, -0.065), "b": (0.12, 1.39, -0.065), "radius": 0.055, "vel": (0.0, 0.0, 0.0)},
        {"a": (0.0, 0.96, -0.085), "b": (0.0, 1.12, -0.085), "radius": 0.082, "vel": (0.0, 0.0, 0.0)},
    ]

    worker_ms_samples: list[float] = []
    min_j_overall = float("inf")
    with LivePreviewClient(model, backend="auto") as client:
        for f in range(1, n_frames + 1):
            t_sec = f * (substeps * dt)
            # Mid-stream hot parameter updates without recreating GPUDevice
            if f == 100:
                client.update_params(
                    {"young_modulus_pa": 3200.0, "soft_damping": 8.0, "tissue_preset": "NATURAL_SOFT"},
                    wait_ack=True,
                )
            elif f == 200:
                client.update_params(
                    {
                        "young_modulus_pa": 7500.0,
                        "soft_damping": 10.0,
                        "tissue_preset": "ATHLETIC_FIRM",
                        "tissue_core_firmness": 0.70,
                        "tissue_upper_support": 0.55,
                    },
                    wait_ack=True,
                )

            dy = 0.009 * (1.0 - math.cos(2.0 * math.pi * 1.8 * t_sec))
            pins_f = rest_pins.copy()
            pins_f[:, 1] += dy
            seq = client.send_pose(
                pins_f,
                frame_index=f,
                sim_time=t_sec,
                dt_frame=substeps * dt,
                dt_mode=DT_MODE_TIMELINE_STEP,
                capsules=torso_caps,
            )
            assert seq is not None
            frame = client.wait_for_frame(min_seq=seq)
            assert frame.inverted_tets == 0
            assert frame.min_j > 0.0
            assert np.isfinite(frame.cage_positions).all()
            min_j_overall = min(min_j_overall, frame.min_j)
            if f > 10:
                worker_ms_samples.append(frame.worker_ms)

        stats = client.get_stats()
        assert stats["device_creations"] == 1
        assert stats["substeps_total"] == n_frames * substeps
        assert stats["recoveries_total"] == 0
        assert stats["param_updates_total"] == 2
        p50 = float(np.percentile(worker_ms_samples, 50))
        p95 = float(np.percentile(worker_ms_samples, 95))
        print(
            f"\n[GPU 600-Substep Stability ({stats['backend']} / {stats['adapter']})] "
            f"V={model.num_verts}, T={model.num_tets}, min_J={min_j_overall:.4f}, "
            f"P50={p50:.2f}ms, P95={p95:.2f}ms, device_creations={stats['device_creations']}"
        )


@pytest.mark.skipif(not HAS_WGPU, reason="Requires wgpu GPU environment")
def test_gpu_inversion_nan_guard_recovers_safely() -> None:
    """Verify automatic inversion/NaN guard recovers to last safe state & reports warning."""
    from nedo_hybrid.live_protocol import LivePoseInput, OUT_FLAG_INVERSION_RECOVERED
    from worker.live_preview_worker import TinyNedoGpuSolver

    cage = _build_grid_dome_cage(name="Bust_Guard", tissue_preset="ANATOMICAL_LAYERED")
    model = build_prepared_live_model([cage], physics_dt=1.0 / 120.0, substeps_per_frame=1, iterations=8)
    pins = model.rest_pin_positions()
    caps = np.zeros((0, 10), dtype=np.float32)

    solver = TinyNedoGpuSolver(model, backend="auto")
    try:
        # 1) Normal safe step establishes last_safe_pos
        p1 = LivePoseInput(
            seq=1, frame=1, param_rev=0, dt_mode=DT_MODE_TIMELINE_STEP,
            num_capsules=0, flags=0, sim_time=1.0 / 120.0, dt_frame=1.0 / 120.0,
            grab_vertex=-1, grab_stiffness=0.0, grab_radius=0.085,
            in_checksum=0, grab_target=(0.0, 0.0, 0.0), pin_targets=pins, capsules=caps,
        )
        r1 = solver.step(p1)
        assert r1["inverted_tets"] == 0 and r1["min_j"] > 0.0
        assert solver.recoveries_total == 0

        # 2) Inject NaN into GPU pos_curr_buf to simulate numerical explosion
        bad = np.full((model.num_verts, 4), np.nan, dtype=np.float32)
        solver.queue.write_buffer(solver.pos_curr_buf, 0, bad.tobytes())

        p2 = LivePoseInput(
            seq=2, frame=2, param_rev=0, dt_mode=DT_MODE_TIMELINE_STEP,
            num_capsules=0, flags=0, sim_time=2.0 / 120.0, dt_frame=1.0 / 120.0,
            grab_vertex=-1, grab_stiffness=0.0, grab_radius=0.085,
            in_checksum=0, grab_target=(0.0, 0.0, 0.0), pin_targets=pins, capsules=caps,
        )
        r2 = solver.step(p2)
        assert bool(r2["flags"] & OUT_FLAG_INVERSION_RECOVERED)
        assert r2["warning"] is not None
        assert np.isfinite(r2["cage_positions"]).all()
        assert r2["inverted_tets"] == 0 and r2["min_j"] > 0.0
        assert solver.recoveries_total == 1
        assert len(solver.stats()["warnings"]) >= 1

        # 3) Subsequent normal step resumes cleanly without further recoveries
        p3 = LivePoseInput(
            seq=3, frame=3, param_rev=0, dt_mode=DT_MODE_TIMELINE_STEP,
            num_capsules=0, flags=0, sim_time=3.0 / 120.0, dt_frame=1.0 / 120.0,
            grab_vertex=-1, grab_stiffness=0.0, grab_radius=0.085,
            in_checksum=0, grab_target=(0.0, 0.0, 0.0), pin_targets=pins, capsules=caps,
        )
        r3 = solver.step(p3)
        assert not bool(r3["flags"] & OUT_FLAG_INVERSION_RECOVERED)
        assert np.isfinite(r3["cage_positions"]).all()
        assert r3["inverted_tets"] == 0 and r3["min_j"] > 0.0
        assert solver.recoveries_total == 1
        assert solver.device_creations == 1
    finally:
        solver.destroy()


# ---------------------------------------------------------------------------
# 5. M2 Audit Regression Suite (B3, M04, M08, M10, M11, M12, M13, M17-M21, m1-m5)
# ---------------------------------------------------------------------------


def _build_single_tet_cage(*, pin_all: bool = True, scale_m: float = 0.10, soft_damping: float = 8.0) -> PreparedLiveCage:
    verts = np.array(
        [
            [0.0, 1.0, 0.0],
            [scale_m, 1.0, 0.0],
            [0.0, 1.0 + scale_m, 0.0],
            [0.0, 1.0, scale_m],
        ],
        dtype=np.float32,
    )
    tets = np.array([[0, 1, 2, 3]], dtype=np.int64)
    pin_mask = np.ones(4, dtype=bool) if pin_all else np.zeros(4, dtype=bool)
    return PreparedLiveCage(
        name="SingleTet",
        vertices=verts,
        tets=tets,
        pin_mask=pin_mask,
        young_modulus_pa=5000.0,
        poisson_ratio=0.42,
        density=1000.0,
        soft_damping=soft_damping,
        gravity_scale=1.0,
        tissue_preset="UNIFORM",
    )


@pytest.mark.parametrize("backend", ["mock", "auto"] if HAS_WGPU else ["mock"])
def test_audit_b3_reset_and_reset_jump_reject_or_recover_inverted_pins(backend: str) -> None:
    """B3: Swapped pins (J = -1) must be rejected by RESET and safely recovered on RESET_JUMP."""
    cage = _build_single_tet_cage(pin_all=True)
    model = build_prepared_live_model([cage], physics_dt=1.0 / 120.0, substeps_per_frame=1, iterations=6)
    rest_pins = model.rest_pin_positions()
    swapped_pins = rest_pins.copy()
    swapped_pins[2], swapped_pins[3] = rest_pins[3].copy(), rest_pins[2].copy()

    with LivePreviewClient(model, backend=backend) as client:
        seq1 = client.send_pose(rest_pins, frame_index=1, sim_time=1.0 / 60.0)
        assert seq1 is not None
        f1 = client.wait_for_frame(min_seq=seq1)
        assert f1.min_j == pytest.approx(1.0, abs=1e-4) and f1.inverted_tets == 0

        # Explicit RESET with inverted pins MUST reject (ok=False) without corrupting state
        assert client.reset(pin_targets=swapped_pins, wait_ack=True) is False
        assert client.is_alive()

        # RESET_JUMP with inverted pins MUST NOT return inverted geometry or fake min_j=1.0 for inverted coords
        seq2 = client.send_pose(swapped_pins, frame_index=50, sim_time=1.0, dt_mode=DT_MODE_RESET_JUMP)
        assert seq2 is not None
        f2 = client.wait_for_frame(min_seq=seq2)
        assert bool(f2.flags & OUT_FLAG_RESET_APPLIED)
        assert bool(f2.flags & OUT_FLAG_INVERSION_RECOVERED)
        assert f2.inverted_tets == 0
        assert f2.min_j > 0.0
        real_min_j, real_inv = compute_tet_min_j(f2.cage_positions, model.tets, model.tet_volume)
        assert real_inv == 0 and real_min_j > 0.0
        stats = client.get_stats()
        assert stats["recoveries_total"] >= 1


def test_audit_b3_mock_nan_injection_recovers_cleanly() -> None:
    """B3: Mock solver NaN state must trigger verified recovery rather than propagating NaN."""
    from worker.live_preview_worker import MockTetLiveSolver

    cage = _build_grid_dome_cage(name="MockNan")
    model = build_prepared_live_model([cage], physics_dt=1.0 / 120.0, substeps_per_frame=1, iterations=6)
    pins = model.rest_pin_positions()
    caps = np.zeros((0, 10), dtype=np.float32)

    solver = MockTetLiveSolver(model)
    p1 = LivePoseInput(
        seq=1, frame=1, param_rev=0, dt_mode=DT_MODE_TIMELINE_STEP,
        num_capsules=0, flags=0, sim_time=1.0 / 60.0, dt_frame=1.0 / 60.0,
        grab_vertex=-1, grab_stiffness=0.0, grab_radius=0.085,
        in_checksum=0, grab_target=(0.0, 0.0, 0.0), pin_targets=pins, capsules=caps,
    )
    r1 = solver.step(p1)
    assert r1["inverted_tets"] == 0 and r1["min_j"] > 0.0

    # Inject NaN into mock free-vertex displacement & step
    first_free = int(np.flatnonzero(~model.pin_mask)[0])
    solver._disp[first_free, 0] = float("nan")
    p2 = LivePoseInput(
        seq=2, frame=2, param_rev=0, dt_mode=DT_MODE_TIMELINE_STEP,
        num_capsules=0, flags=0, sim_time=2.0 / 60.0, dt_frame=1.0 / 60.0,
        grab_vertex=-1, grab_stiffness=0.0, grab_radius=0.085,
        in_checksum=0, grab_target=(0.0, 0.0, 0.0), pin_targets=pins, capsules=caps,
    )
    r2 = solver.step(p2)
    assert bool(r2["flags"] & OUT_FLAG_INVERSION_RECOVERED)
    assert r2["warning"] is not None
    assert np.isfinite(r2["cage_positions"]).all()
    assert r2["inverted_tets"] == 0 and r2["min_j"] > 0.0
    assert solver.recoveries_total == 1


@pytest.mark.parametrize("backend", ["mock", "auto"] if HAS_WGPU else ["mock"])
def test_audit_m04_reset_barrier_discards_pre_reset_frames(backend: str) -> None:
    """M04: Frames produced before RESET must never surface from poll_latest_frame() after RESET."""
    cage = _build_grid_dome_cage(name="ResetBarrier")
    model = build_prepared_live_model([cage], physics_dt=1.0 / 120.0, substeps_per_frame=1, iterations=6)
    pins = model.rest_pin_positions()

    with LivePreviewClient(model, backend=backend) as client:
        seq1 = client.send_pose(pins, frame_index=1, sim_time=1.0 / 60.0)
        seq2 = client.send_pose(pins, frame_index=2, sim_time=2.0 / 60.0)
        assert seq1 == 1 and seq2 == 2
        # Let worker emit both FRAME_READY notifications before host polls
        time.sleep(0.05)

        assert client.reset(wait_ack=True) is True
        # Pre-reset frames must be completely discarded
        assert client.poll_latest_frame() is None

        # Post-reset pose produces strictly post-reset sequence
        seq3 = client.send_pose(pins, frame_index=1, sim_time=1.0 / 60.0)
        assert seq3 == 3
        f3 = client.wait_for_frame(min_seq=seq3)
        assert f3.seq == 3


def test_audit_m08_pending_pose_ordering_across_pause_resume() -> None:
    """M08: Deferred pending_pose must be cleared on PAUSE/RESUME so older seq never runs after newer seq."""
    cage = _build_grid_dome_cage(name="OrderCheck")
    model = build_prepared_live_model([cage], physics_dt=1.0 / 120.0, substeps_per_frame=1, iterations=6)
    pins = model.rest_pin_positions()

    with LivePreviewClient(model, backend="mock") as client:
        # Fill both output slots (seq 1 & seq 2) without polling
        assert client.send_pose(pins, frame_index=1, sim_time=1.0 / 60.0) == 1
        assert client.send_pose(pins, frame_index=2, sim_time=2.0 / 60.0) == 2
        # Wait until worker finishes both and releases in_slots
        deadline = time.perf_counter() + 2.0
        while time.perf_counter() < deadline:
            client._drain_nonblocking()
            if len(client._pending_ready) == 2:
                break
            time.sleep(0.005)
        assert len(client._pending_ready) == 2

        # Send seq 3 while BOTH output slots are held by host -> worker stashes it in pending_pose
        assert client.send_pose(pins, frame_index=3, sim_time=3.0 / 60.0) == 3
        time.sleep(0.03)

        # PAUSE clears pending_pose; then host polls & releases held outputs; then RESUME + seq 4
        client.pause(wait_ack=True)
        held = client.poll_latest_frame()
        assert held is not None and held.seq == 2
        client.resume(wait_ack=True)

        assert client.send_pose(pins, frame_index=4, sim_time=4.0 / 60.0) == 4
        f4 = client.wait_for_frame(min_seq=4)
        assert f4.seq == 4
        time.sleep(0.03)
        # Ensure stale seq 3 never arrives after seq 4!
        assert client.poll_latest_frame() is None


@pytest.mark.parametrize("backend", ["mock", "auto"] if HAS_WGPU else ["mock"])
def test_audit_m10_transactional_params_and_substeps_sync(backend: str) -> None:
    """M10: Invalid partial multi-cage PARAMS patch rolls back atomically; valid substeps_per_frame syncs."""
    c0 = _build_grid_dome_cage(name="Bust_L", center_nedo=(-0.09, 1.25, 0.0), young_modulus_pa=4000.0)
    c1 = _build_grid_dome_cage(name="Bust_R", center_nedo=(+0.09, 1.25, 0.0), young_modulus_pa=6000.0)
    model = build_prepared_live_model([c0, c1], physics_dt=1.0 / 120.0, substeps_per_frame=2, iterations=8)
    pins = model.rest_pin_positions()

    with LivePreviewClient(model, backend=backend) as client:
        rev1 = client.update_params({"young_modulus_pa": 4500.0}, cage_index=0, wait_ack=True)
        assert rev1 == 1

        # Partial invalid patch: cage 0 valid, cage 1 invalid gravity_scale=9.0 -> MUST reject cleanly
        with pytest.raises(ValueError, match="PARAMS update rejected"):
            client.update_params(
                {
                    "cages": [
                        {"cage_index": 0, "young_modulus_pa": 9999.0},
                        {"cage_index": 1, "gravity_scale": 9.0},
                    ]
                },
                wait_ack=True,
            )

        # Worker stays alive and revision stays at 1 (host rolled back optimistic rev too!)
        assert client.is_alive()
        assert client.ping()["state"] == "RUNNING"
        stats = client.get_stats()
        assert stats["param_rev"] == 1

        # Valid update to substeps_per_frame=4 must sync host & worker omitted-dt_frame stepping
        rev2 = client.update_params({"substeps_per_frame": 4}, wait_ack=True)
        assert rev2 == 2
        assert client.model.substeps_per_frame == 4
        seq = client.send_pose(pins, frame_index=1, sim_time=1.0 / 30.0, dt_frame=None)
        assert seq is not None
        frame = client.wait_for_frame(min_seq=seq)
        assert frame.param_rev == 2
        assert frame.substeps_run == 4


def test_audit_m11_auto_cleanup_shm_on_fatal_runtime_error() -> None:
    """M11: Fatal runtime protocol error automatically unlinks SHM BEFORE caller calls stop()."""
    cage = _build_grid_dome_cage(name="AutoCleanup")
    model = build_prepared_live_model([cage])
    pins = model.rest_pin_positions()

    client = LivePreviewClient(model, backend="mock")
    client.start()
    shm_name = client.shm_name
    try:
        seq = client.send_pose(pins, frame_index=1, sim_time=1.0 / 60.0)
        assert seq == 1
        # Wait until FRAME_READY arrives in client queue without polling
        deadline = time.perf_counter() + 2.0
        while time.perf_counter() < deadline:
            client._drain_nonblocking()
            if client._pending_ready:
                break
            time.sleep(0.005)
        assert client._pending_ready and client._shm is not None and client._layout is not None

        # Corrupt SHM output slot to trigger fatal LiveProtocolValidationError inside poll_latest_frame()
        out_slot = int(client._pending_ready[0]["out_slot"])
        pos_off = client._layout.out_slot_offset(out_slot) + 128
        arr = np.ndarray((model.num_verts, 3), dtype="<f4", buffer=client._shm.buf, offset=pos_off)
        arr[0, 0] += 42.0

        with pytest.raises(LiveProtocolValidationError, match="checksum mismatch"):
            client.poll_latest_frame()

        # SHM MUST already be unlinked BEFORE client.stop() is invoked!
        _assert_shm_unlinked(shm_name)
        assert not client.is_alive()
    finally:
        client.stop()


@pytest.mark.skipif(not HAS_WGPU, reason="Requires wgpu GPU environment")
def test_audit_m12_unpinned_cage_zero_world_damping() -> None:
    """M12: 0-pin free-flying cage on GPU must NOT receive world-frame damping."""
    from worker.live_preview_worker import TinyNedoGpuSolver

    cage = _build_single_tet_cage(pin_all=False, scale_m=0.08, soft_damping=25.0)
    dt = 1.0 / 120.0
    model = build_prepared_live_model([cage], physics_dt=dt, substeps_per_frame=1, iterations=10)
    empty_pins = np.empty((0, 3), dtype=np.float32)
    caps = np.zeros((0, 10), dtype=np.float32)

    solver = TinyNedoGpuSolver(model, backend="auto")
    try:
        com0 = float(np.mean(model.rest_positions[:, 1]))
        n_steps = 12
        last_pos = None
        for k in range(1, n_steps + 1):
            pose = LivePoseInput(
                seq=k, frame=k, param_rev=0, dt_mode=DT_MODE_TIMELINE_STEP,
                num_capsules=0, flags=0, sim_time=k * dt, dt_frame=dt,
                grab_vertex=-1, grab_stiffness=0.0, grab_radius=0.085,
                in_checksum=0, grab_target=(0.0, 0.0, 0.0), pin_targets=empty_pins, capsules=caps,
            )
            res = solver.step(pose)
            assert res["inverted_tets"] == 0 and res["min_j"] > 0.8
            last_pos = res["cage_positions"]
        assert last_pos is not None
        drop_actual = com0 - float(np.mean(last_pos[:, 1]))
        # Exact Backward Euler free-fall drop with zero damping: sum_{k=1..N} k * g * dt^2
        drop_exact = 0.5 * 9.81 * (dt * dt) * n_steps * (n_steps + 1)
        rel_err = abs(drop_actual - drop_exact) / drop_exact
        assert rel_err < 0.05, (
            f"0-pin cage free-fall drop {drop_actual*1e3:.3f}mm deviated {rel_err*100:.2f}% "
            f"from zero-damping {drop_exact*1e3:.3f}mm"
        )
    finally:
        solver.destroy()


@pytest.mark.skipif(not HAS_WGPU, reason="Requires wgpu GPU environment")
def test_audit_m13_gpu_nonfinite_gradient_triggers_recovery() -> None:
    """M13: Non-finite free-vertex gradient readback must trigger recovery, never silent grad_rms=0.0."""
    from worker.live_preview_worker import TinyNedoGpuSolver

    cage = _build_grid_dome_cage(name="GradNaN")
    model = build_prepared_live_model([cage], physics_dt=1.0 / 120.0, substeps_per_frame=1, iterations=6)
    pins = model.rest_pin_positions()

    solver = TinyNedoGpuSolver(model, backend="auto")
    try:
        pos_valid = model.rest_positions.copy()
        grad4_nan = np.zeros((model.num_verts, 4), dtype=np.float32)
        grad4_nan[:, 3] = model.pin_mask.astype(np.float32)
        first_free = int(np.flatnonzero(~model.pin_mask)[0])
        # Corrupt ALL 4 components including .w so grad4[:, 3] < 0.5 cannot hide the free vertex!
        grad4_nan[first_free, :] = np.nan

        _pos, _kin, _pins, min_j, inv, _disp, grad_rms, flags, warn = solver._postprocess_readback(
            pos_valid, grad4_nan, pins, pos_valid, 0
        )
        assert bool(flags & OUT_FLAG_INVERSION_RECOVERED)
        assert warn is not None and "grad_ok=False" in warn
        assert solver.recoveries_total == 1
        assert inv == 0 and min_j > 0.0 and math.isfinite(grad_rms)
    finally:
        solver.destroy()


@pytest.mark.skipif(not HAS_WGPU, reason="Requires wgpu GPU environment")
def test_audit_m21_gpu_micro_tet_mass_sync() -> None:
    """M21: Sub-milligram 1 mm tet vertex mass (~4.17e-8 kg) is preserved & synced to GPU on density update."""
    from worker.live_preview_worker import TinyNedoGpuSolver

    cage = _build_single_tet_cage(pin_all=False, scale_m=0.001)
    model = build_prepared_live_model([cage], physics_dt=1.0 / 120.0, substeps_per_frame=1, iterations=6)
    expected_m0 = (0.001**3 / 6.0) * 1000.0 / 4.0  # 4.1667e-8 kg
    assert model.vertex_mass[0] == pytest.approx(expected_m0, rel=1e-4)

    solver = TinyNedoGpuSolver(model, backend="auto")
    try:
        solver.update_params({"density": 1500.0}, param_rev=1)
        raw = solver.queue.read_buffer(solver.pos_curr_buf)
        pos4 = np.frombuffer(raw, dtype=np.float32).reshape(model.num_verts, 4)
        assert pos4[0, 3] == pytest.approx(expected_m0 * 1.5, rel=1e-4)
    finally:
        solver.destroy()


def test_audit_security_framing_validation_and_minors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M17, M19, M21, m1, m4, m5: Security, framing, NPZ invariants, Kabsch, capsule axis, mock env."""
    import worker.live_preview_worker as lpw

    # M17: Worker CLI rejects non-loopback host with exit code 2
    proc = subprocess.run(
        [sys.executable, "-B", str(WORKER_SCRIPT), "--host", "8.8.8.8", "--port", "12345", "--shm-name", "x"],
        env={**os.environ, "NEDO_LIVE_TOKEN": "tok"},
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 2
    assert "loopback" in proc.stderr.lower()

    # M17: JSONL size & NaN framing bounds
    with pytest.raises(LiveProtocolValidationError, match="exceeds"):
        encode_jsonl({"type": "PING", "pad": "x" * (MAX_JSONL_LINE_BYTES + 32)})
    with pytest.raises(LiveProtocolValidationError, match="exceeds"):
        decode_jsonl(b'{"type":"PING","a":"' + b"x" * MAX_JSONL_LINE_BYTES + b'"}')
    with pytest.raises(LiveProtocolValidationError, match="Invalid control JSON"):
        encode_jsonl({"type": "PING", "bad": float("nan")})

    # M17: Auth token passed via env (not argv), stripped from worker_hello, and rogue bad-token peer rejected
    cage = _build_grid_dome_cage(name="SecCheck")
    model = build_prepared_live_model([cage])
    captured_cmd: list[str] = []
    real_popen = subprocess.Popen
    rogue_sock_holder: list[socket.socket] = []

    def _spy_popen(cmd, *args, **kwargs):
        captured_cmd.extend(str(c) for c in cmd)
        assert "NEDO_LIVE_TOKEN" in kwargs.get("env", {})
        # Queue an unauthorized rogue TCP peer BEFORE the real worker connects
        port_idx = captured_cmd.index("--port") + 1
        srv_port = int(captured_cmd[port_idx])
        rogue = socket.create_connection(("127.0.0.1", srv_port), timeout=2.0)
        rogue.sendall(encode_jsonl({"type": "HELLO", "protocol_version": 1, "token": "WRONG_ROGUE_TOKEN"}))
        rogue_sock_holder.append(rogue)
        return real_popen(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", _spy_popen)
    try:
        with LivePreviewClient(model, backend="mock") as client:
            assert "--token" not in captured_cmd
            assert "token" not in client.worker_hello
            assert client.worker_hello.get("protocol_version") == 1
            assert client.ping()["state"] == "RUNNING"
    finally:
        for s in rogue_sock_holder:
            try:
                s.close()
            except Exception:
                pass
    monkeypatch.undo()

    # M19: load_live_model_npz rejects tampered NPZ (lame_shift=False, missing topology_hash, bad cage_ids)
    good_npz = save_live_model_npz(tmp_path / "good.npz", model)

    def _tamper_npz(name: str, mutate_fn) -> Path:
        out_p = tmp_path / name
        with np.load(good_npz, allow_pickle=False) as z:
            data = {k: z[k].copy() for k in z.files}
        meta = json.loads(data["meta_json"].tobytes().decode("utf-8"))
        mutate_fn(meta, data)
        data["meta_json"] = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
        np.savez(out_p, **data)
        return out_p

    bad_lame = _tamper_npz("bad_lame.npz", lambda m, d: m.__setitem__("lame_shift", False))
    with pytest.raises(LiveProtocolValidationError, match="lame_shift=True"):
        load_live_model_npz(bad_lame)

    bad_hash = _tamper_npz("bad_hash.npz", lambda m, d: m.__setitem__("topology_hash", ""))
    with pytest.raises(LiveProtocolValidationError, match="topology_hash"):
        load_live_model_npz(bad_hash)

    def _bad_vcids(_m, d):
        d["vertex_cage_ids"][0] = 99

    bad_vc = _tamper_npz("bad_vc.npz", _bad_vcids)
    with pytest.raises(LiveProtocolValidationError, match="vertex_cage_ids"):
        load_live_model_npz(bad_vc)

    # M21: 1 mm tet preserves exact mass (~4.17e-8 kg) instead of clamping to 1e-6 kg
    micro_model = build_prepared_live_model([_build_single_tet_cage(pin_all=False, scale_m=0.001)])
    assert micro_model.vertex_mass[0] == pytest.approx((0.001**3 / 6.0) * 1000.0 / 4.0, rel=1e-4)

    # m1: Target-degenerate (collinear) anchor cloud degrades to pure translation R = I
    rest_pts = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.1]], dtype=np.float64)
    collinear_tgt = np.array([[1.0, 0.0, 0.0], [1.1, 0.0, 0.0], [1.2, 0.0, 0.0], [1.3, 0.0, 0.0]], dtype=np.float64)
    rot, _cp, _cq = fit_rigid_transform_np(rest_pts, collinear_tgt)
    assert np.allclose(rot, np.eye(3), atol=1e-12)

    # m4: Mock capsule projection handles free vertex sitting directly on capsule axis (dist == 0)
    mock_cage = _build_single_tet_cage(pin_all=False, scale_m=0.05)
    mock_model = build_prepared_live_model([mock_cage], physics_dt=1.0 / 120.0, substeps_per_frame=1, iterations=6)
    mock_solver = lpw.MockTetLiveSolver(mock_model)
    # Place capsule centerline passing right through vertex 0 at (0, 1.0, 0)
    cap_on_v0 = np.array([[0.0, 0.9, 0.0, 0.0, 1.1, 0.0, 0.03, 0.0, 0.0, 0.0]], dtype=np.float32)
    pose_cap = LivePoseInput(
        seq=1, frame=1, param_rev=0, dt_mode=DT_MODE_TIMELINE_STEP,
        num_capsules=1, flags=0, sim_time=1.0 / 60.0, dt_frame=1.0 / 60.0,
        grab_vertex=-1, grab_stiffness=0.0, grab_radius=0.085,
        in_checksum=0, grab_target=(0.0, 0.0, 0.0),
        pin_targets=np.empty((0, 3), dtype=np.float32),
        capsules=cap_on_v0,
    )
    res_cap = mock_solver.step(pose_cap)
    assert np.isfinite(res_cap["cage_positions"]).all()
    assert res_cap["inverted_tets"] == 0 and res_cap["min_j"] > 0.0

    # m5: check_environment("mock") succeeds even when GPU shader assets are absent
    monkeypatch.setattr(lpw, "_check_assets", lambda: (False, "simulated missing shaders"))
    rep_mock = lpw.check_environment("mock")
    assert rep_mock["ok"] is True and rep_mock["assets_ok"] is False
    rep_auto = lpw.check_environment("auto")
    assert rep_auto["ok"] is False and "simulated missing shaders" in rep_auto["reason"]


def test_audit_ship_closure_edge_cases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Surgical regression coverage for all 8 residual items closed for Final Audit A SHIP."""
    import worker.live_preview_worker as lpw

    # 1. B3: Mock infinite velocity triggers full recovery (zeros _vel) & invalid rest fails reset()
    cage = _build_grid_dome_cage(name="B3Edge")
    model = build_prepared_live_model([cage], physics_dt=1.0 / 120.0, substeps_per_frame=1, iterations=6)
    pins = model.rest_pin_positions()
    caps = np.zeros((0, 10), dtype=np.float32)
    mock_solver = lpw.MockTetLiveSolver(model)
    first_free = int(np.flatnonzero(~model.pin_mask)[0])
    mock_solver._vel[first_free, 0] = float("inf")
    res_inf = mock_solver.step(
        LivePoseInput(
            seq=1, frame=1, param_rev=0, dt_mode=DT_MODE_TIMELINE_STEP,
            num_capsules=0, flags=0, sim_time=1.0 / 60.0, dt_frame=1.0 / 60.0,
            grab_vertex=-1, grab_stiffness=0.0, grab_radius=0.085,
            in_checksum=0, grab_target=(0.0, 0.0, 0.0), pin_targets=pins, capsules=caps,
        )
    )
    assert bool(res_inf["flags"] & OUT_FLAG_INVERSION_RECOVERED)
    assert np.isfinite(mock_solver._vel).all()
    assert np.allclose(mock_solver._vel, 0.0)
    assert res_inf["inverted_tets"] == 0 and res_inf["min_j"] > 0.0

    # Mutate rest_positions into a collapsed degenerate tet -> init & reset() & _select_safe_cage_state must fail explicitly
    orig_v0 = mock_solver.model.rest_positions[mock_solver.model.tets[0, 0]].copy()
    mock_solver.model.rest_positions[mock_solver.model.tets[0, 0]] = mock_solver.model.rest_positions[
        mock_solver.model.tets[0, 1]
    ]
    with pytest.raises(ValueError, match="Invalid rest"):
        lpw.MockTetLiveSolver(mock_solver.model)
    ok_rest, reason_rest = mock_solver.reset()
    assert ok_rest is False and "Invalid rest" in reason_rest
    with pytest.raises(RuntimeError, match="Fatal solver error"):
        collapsed_pins = mock_solver.model.rest_pin_positions()
        lpw._select_safe_cage_state(
            mock_solver.model,
            collapsed_pins,
            mock_solver.model.rest_positions.copy(),
            collapsed_pins,
            prefer_last_safe=False,
            compute_kinematic_cages=mock_solver._compute_kinematic_cages,
            validate_cage_state=mock_solver._validate_cage_state,
            np=np,
        )
    mock_solver.model.rest_positions[mock_solver.model.tets[0, 0]] = orig_v0

    # 2. M04 + M10: Local reset error does NOT desync epochs; 10**400 & fractional counts & async PARAMS reject cleanly;
    #    omitted dt_frame=0.0 at physics_dt=1/480, substeps=1 runs exact n_sub=1 (no 1/240 upward clamp!)
    fast_model = build_prepared_live_model([cage], physics_dt=1.0 / 480.0, substeps_per_frame=1, iterations=6)
    fast_pins = fast_model.rest_pin_positions()
    with LivePreviewClient(fast_model, backend="mock") as client:
        # Local NaN reset raises BEFORE epoch advances -> subsequent poses MUST still produce frames!
        bad_pins = fast_pins.copy()
        bad_pins[0, 0] = np.nan
        epoch_before = client._reset_epoch
        barrier_before = client._min_valid_seq
        with pytest.raises(LiveProtocolValidationError, match="non-finite"):
            client.reset(pin_targets=bad_pins, wait_ack=True)
        assert client._reset_epoch == epoch_before
        assert client._min_valid_seq == barrier_before
        seq_ok = client.send_pose(fast_pins, frame_index=1, sim_time=1.0 / 480.0, dt_frame=None)
        assert seq_ok is not None
        f_ok = client.wait_for_frame(min_seq=seq_ok)
        assert f_ok.substeps_run == 1  # exact 1 substep at 1/480s, NOT clamped to 2!

        # M10: Overflow int (10**400), float overflow, fractional count, & bad cage_index rejected cleanly
        with pytest.raises(ValueError, match="PARAMS update rejected"):
            client.update_params({"iterations": 10**400}, wait_ack=True)
        with pytest.raises(ValueError, match="PARAMS update rejected"):
            client.update_params({"young_modulus_pa": 10**400}, wait_ack=True)
        with pytest.raises(ValueError, match="PARAMS update rejected"):
            client.update_params({"iterations": 2.5}, wait_ack=True)
        with pytest.raises(ValueError, match="cage_index"):
            client.update_params({"young_modulus_pa": 4800.0}, cage_index=True, wait_ack=True)
        assert client.is_alive()

        # M10: Async wait_ack=False negative PARAMS_ACK rolls back host revision
        client.update_params({"gravity_scale": 9.0}, wait_ack=False)
        client.ping()  # drains async PARAMS_ACK{ok:False}
        assert client._committed_param_rev == 0
        assert client._param_rev == 0
        assert client._issued_param_rev == 0
        rev_good = client.update_params({"young_modulus_pa": 4800.0}, wait_ack=True)
        assert rev_good == 1

        # M18: Missing/None/bool seq must NEVER release owned input or output slots
        client._in_slot_owner[0] = 77
        client._release_in_slot(0, None)
        client._release_in_slot(0, True)
        client._release_in_slot(0, 76)
        assert client._in_slot_owner[0] == 77
        client._release_in_slot(0, 77)
        assert client._in_slot_owner[0] is None

    # M18 worker-side RELEASE_OUT check (rejected RELEASE_OUT must also NOT consume pending_pose)
    w_unit = lpw.LivePreviewWorker(host="127.0.0.1", port=1, token="abc", shm_name="x", backend="mock")
    w_unit.layout = SimpleNamespace(generation=12345)
    w_unit.state = "RUNNING"
    w_unit.out_slot_owner[0] = 9
    w_unit.pending_pose = SimpleNamespace(seq=10)
    w_unit._handle_message({"type": "RELEASE_OUT", "out_slot": 0, "generation": 12345})  # missing seq
    assert w_unit.out_slot_owner[0] == 9 and w_unit.pending_pose is not None
    w_unit._handle_message({"type": "RELEASE_OUT", "out_slot": 0, "seq": None, "generation": 12345})
    assert w_unit.out_slot_owner[0] == 9 and w_unit.pending_pose is not None
    w_unit._handle_message({"type": "RELEASE_OUT", "out_slot": 0, "seq": True, "generation": 12345})
    assert w_unit.out_slot_owner[0] == 9 and w_unit.pending_pose is not None
    w_unit._handle_message({"type": "RELEASE_OUT", "out_slot": 0, "seq": 9, "generation": 99999})  # wrong gen
    assert w_unit.out_slot_owner[0] == 9 and w_unit.pending_pose is not None
    w_unit.pending_pose = None
    w_unit._handle_message({"type": "RELEASE_OUT", "out_slot": 0, "seq": 9, "generation": 12345})
    assert w_unit.out_slot_owner[0] is None

    # M17 worker-side INIT validation: missing protocol_version, generation, topology_hash all rejected
    sent_errs: list[dict[str, Any]] = []
    w_init = lpw.LivePreviewWorker(host="127.0.0.1", port=1, token="abc", shm_name="x", backend="mock")
    w_init._send_json = lambda payload, **kw: sent_errs.append(payload)  # type: ignore[method-assign]
    assert w_init._handle_message({"type": "INIT", "generation": 1, "topology_hash": "a" * 64, "model_npz_path": "x"}) is False
    assert sent_errs[-1]["type"] == "ERROR" and "protocol_version" in sent_errs[-1]["reason"]
    assert w_init._handle_message({"type": "INIT", "protocol_version": 1, "topology_hash": "a" * 64, "model_npz_path": "x"}) is False
    assert sent_errs[-1]["type"] == "ERROR" and "generation" in sent_errs[-1]["reason"]
    assert w_init._handle_message({"type": "INIT", "protocol_version": 1, "generation": 1, "model_npz_path": "x"}) is False
    assert sent_errs[-1]["type"] == "ERROR" and "topology_hash" in sent_errs[-1]["reason"]

    # 3. M11: is_alive() AND uncorrelated worker ERROR both release Windows SHM immediately BEFORE stop()
    c_exit = LivePreviewClient(model, backend="mock")
    c_exit.start()
    shm_exit = c_exit.shm_name
    try:
        assert c_exit._proc is not None
        c_exit._proc.kill()
        c_exit._proc.wait(timeout=5.0)
        assert c_exit.is_alive() is False
        # SHM must ALREADY be unlinked before caller calls c_exit.stop()!
        _assert_shm_unlinked(shm_exit)
    finally:
        c_exit.stop()

    c_err = LivePreviewClient(model, backend="mock")
    c_err.start()
    shm_err = c_err.shm_name
    try:
        with pytest.raises(LivePreviewError, match="Fatal worker error: synthetic crash"):
            c_err._dispatch_incoming({"type": "ERROR", "reason": "synthetic crash"})
        _assert_shm_unlinked(shm_err)
        assert c_err.crashed is True
        assert not c_err.is_alive()
    finally:
        c_err.stop()

    # M10-B: Unsolicited, missing-req_id, duplicate, and non-boolean-ok PARAMS_ACK must be rejected without mutating state
    for bad_ack in (
        {"type": "PARAMS_ACK", "ok": True, "param_rev": 999, "iterations": 32},
        {"type": "PARAMS_ACK", "req_id": 999, "ok": True, "param_rev": 999, "iterations": 32},
        {"type": "PARAMS_ACK", "req_id": 1, "ok": "true", "param_rev": 1, "iterations": 32},
        {"type": "PARAMS_ACK", "req_id": 1, "ok": 1, "param_rev": 1, "iterations": 32},
    ):
        c_ack = LivePreviewClient(build_prepared_live_model([cage], iterations=6), backend="mock")
        c_ack.start()
        shm_ack = c_ack.shm_name
        try:
            if bad_ack.get("req_id") == 1:
                c_ack._pending_params[1] = 1
            with pytest.raises(LiveProtocolValidationError):
                c_ack._dispatch_incoming(bad_ack)
            assert c_ack._committed_param_rev == 0
            assert c_ack._param_rev == 0
            assert c_ack.model.iterations == 6
            _assert_shm_unlinked(shm_ack)
        finally:
            c_ack.stop()

    # Duplicate successful PARAMS_ACK must also be rejected without mutating committed revision or model
    c_dup = LivePreviewClient(build_prepared_live_model([cage], iterations=6), backend="mock")
    c_dup.start()
    shm_dup = c_dup.shm_name
    try:
        rev1 = c_dup.update_params({"iterations": 8}, wait_ack=True)
        dup_req = c_dup._req_id
        assert rev1 == 1 and c_dup.model.iterations == 8
        with pytest.raises(LiveProtocolValidationError, match="Unsolicited or duplicate"):
            c_dup._dispatch_incoming(
                {"type": "PARAMS_ACK", "req_id": dup_req, "ok": True, "param_rev": 1, "iterations": 32}
            )
        assert c_dup._committed_param_rev == 1
        assert c_dup.model.iterations == 8
        _assert_shm_unlinked(shm_dup)
    finally:
        c_dup.stop()

    # M17: INIT_ACK must enforce exact req_id == init_req AND strict boolean ok is True (reject "false", 1, wrong/missing req_id)
    import threading

    def _run_bad_init_ack(override_fn) -> None:
        c_bad = LivePreviewClient(model, backend="mock", startup_timeout_s=5.0)
        real_popen_local = subprocess.Popen
        threads: list[threading.Thread] = []

        class _DummyProc:
            stderr = None

            def poll(self):
                return None

            def terminate(self):
                return None

            def kill(self):
                return None

            def wait(self, timeout=None):
                return 0

        def _fake_worker_popen(cmd, *args, **kwargs):
            port = int(cmd[cmd.index("--port") + 1])
            tok = kwargs["env"]["NEDO_LIVE_TOKEN"]

            def _serve():
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=2.0) as s:
                        s.sendall(encode_jsonl({"type": "HELLO", "protocol_version": 1, "token": tok}))
                        buf = bytearray()
                        while b"\n" not in buf:
                            chunk = s.recv(4096)
                            if not chunk:
                                return
                            buf.extend(chunk)
                        init_msg = decode_jsonl(bytes(buf[: buf.find(b"\n")]))
                        ack = {
                            "type": "INIT_ACK",
                            "req_id": init_msg["req_id"],
                            "ok": True,
                            "generation": init_msg["generation"],
                            "topology_hash": init_msg["topology_hash"],
                            "n_cage": model.num_verts,
                            "n_pins": model.num_pins,
                            "num_cages": model.num_cages,
                        }
                        override_fn(ack, init_msg)
                        s.sendall(encode_jsonl(ack))
                        time.sleep(0.05)
                except Exception:
                    pass

            t = threading.Thread(target=_serve, daemon=True)
            t.start()
            threads.append(t)
            return _DummyProc()

        monkeypatch.setattr(subprocess, "Popen", _fake_worker_popen)
        try:
            with pytest.raises(LiveProtocolValidationError, match="Invalid worker INIT_ACK"):
                c_bad.start()
            assert c_bad.shm_name
            _assert_shm_unlinked(c_bad.shm_name)
        finally:
            monkeypatch.setattr(subprocess, "Popen", real_popen_local)
            c_bad.stop(graceful=False)
            for t in threads:
                t.join(timeout=1.0)

    _run_bad_init_ack(lambda ack, _im: ack.pop("req_id", None))
    _run_bad_init_ack(lambda ack, im: ack.__setitem__("req_id", int(im["req_id"]) + 99))
    _run_bad_init_ack(lambda ack, _im: ack.__setitem__("ok", "false"))
    _run_bad_init_ack(lambda ack, _im: ack.__setitem__("ok", 1))

    # 4. M17: 5 rogue peers (malformed JSONL, non-ASCII token "é", bad tokens) do NOT abort startup,
    #    and worker CLI rejects removed --token flag!
    proc_tok = subprocess.run(
        [sys.executable, "-B", str(WORKER_SCRIPT), "--port", "12345", "--shm-name", "x", "--token", "secret"],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc_tok.returncode == 2

    real_popen = subprocess.Popen
    rogue_socks: list[socket.socket] = []

    def _rogue_storm_popen(cmd, *args, **kwargs):
        srv_port = int(cmd[cmd.index("--port") + 1])
        rogue_payloads = [
            b"{MALFORMED JSONL\n",
            encode_jsonl({"type": "HELLO", "protocol_version": 1, "token": "\u00e9"}),
            encode_jsonl({"type": "HELLO", "protocol_version": 1, "token": "bad1"}),
            encode_jsonl({"type": "HELLO", "protocol_version": 1, "token": "bad2"}),
            encode_jsonl({"type": "HELLO", "protocol_version": 1, "token": "bad3"}),
        ]
        for payload in rogue_payloads:
            s = socket.create_connection(("127.0.0.1", srv_port), timeout=2.0)
            s.sendall(payload)
            rogue_socks.append(s)
        return real_popen(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", _rogue_storm_popen)
    try:
        with LivePreviewClient(model, backend="mock") as c_sec:
            assert c_sec.ping()["state"] == "RUNNING"
    finally:
        for s in rogue_socks:
            try:
                s.close()
            except Exception:
                pass
    monkeypatch.undo()

    # 5. M19: Empty vertex_cage_ids, string "false" lame_shift, wrong pin slices, cross-cage tets rejected
    c0 = _build_grid_dome_cage(name="L", center_nedo=(-0.09, 1.25, 0.0))
    c1 = _build_grid_dome_cage(name="R", center_nedo=(+0.09, 1.25, 0.0))
    two_model = build_prepared_live_model([c0, c1])
    two_npz = save_live_model_npz(tmp_path / "two.npz", two_model)

    def _tamper2(name: str, fn) -> Path:
        out_p = tmp_path / name
        with np.load(two_npz, allow_pickle=False) as z:
            data = {k: z[k].copy() for k in z.files}
        meta = json.loads(data["meta_json"].tobytes().decode("utf-8"))
        fn(meta, data)
        data["meta_json"] = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
        np.savez(out_p, **data)
        return out_p

    p_str_false = _tamper2("str_false.npz", lambda m, d: m.__setitem__("lame_shift", "false"))
    with pytest.raises(LiveProtocolValidationError, match="lame_shift=True"):
        load_live_model_npz(p_str_false)

    p_empty_vc = _tamper2("empty_vc.npz", lambda m, d: d.__setitem__("vertex_cage_ids", np.empty(0, dtype=np.int32)))
    with pytest.raises(LiveProtocolValidationError, match="vertex_cage_ids shape"):
        load_live_model_npz(p_empty_vc)

    p_empty_tc = _tamper2("empty_tc.npz", lambda m, d: d.__setitem__("tet_cage_ids", np.empty(0, dtype=np.int32)))
    with pytest.raises(LiveProtocolValidationError, match="tet_cage_ids shape"):
        load_live_model_npz(p_empty_tc)

    p_bad_pins = _tamper2(
        "bad_pins.npz",
        lambda m, d: m.__setitem__("cage_pin_slices", [[0, int(two_model.num_pins)], [int(two_model.num_pins), int(two_model.num_pins)]]),
    )
    with pytest.raises(LiveProtocolValidationError, match="pin slice"):
        load_live_model_npz(p_bad_pins)

    # Cross-cage tetrahedron vertex reference (with matching topology_hash) must be rejected explicitly
    from nedo_hybrid.live_protocol import _compute_topology_hash

    def _cross_cage_tet(m, d):
        t1_start = int(m["cage_tet_slices"][1][0])
        d["tets"][t1_start, 0] = 0  # vertex 0 belongs to cage 0!
        m["topology_hash"] = _compute_topology_hash(d["rest_positions"], d["tets"], d["pin_mask"])

    p_cross_tet = _tamper2("cross_tet.npz", _cross_cage_tet)
    with pytest.raises(LiveProtocolValidationError, match="Cross-cage tetrahedron"):
        load_live_model_npz(p_cross_tet)


@pytest.mark.skipif(not HAS_WGPU, reason="Requires wgpu GPU environment")
def test_audit_ship_closure_gpu_edge_cases() -> None:
    """GPU regression coverage for B3 init/reset validation, M10-C/D GPU staging & omitted dt_frame, and M13 single-free NaN."""
    from worker.live_preview_worker import TinyNedoGpuSolver

    # Single-tet cage with 3 pinned vertices and 1 free vertex (exact Astra M13 repro!)
    verts = np.array(
        [[0.0, 1.0, 0.0], [0.06, 1.0, 0.0], [0.0, 1.0, 0.06], [0.0, 1.06, 0.0]],
        dtype=np.float32,
    )
    tets = np.array([[0, 1, 2, 3]], dtype=np.int64)
    pin_mask = np.array([True, True, True, False], dtype=bool)
    cage = PreparedLiveCage(name="OneFree", vertices=verts, tets=tets, pin_mask=pin_mask)
    model = build_prepared_live_model([cage], physics_dt=1.0 / 480.0, substeps_per_frame=1, iterations=6)
    pins = model.rest_pin_positions()

    # B3: Invalid rest geometry rejected on GPU solver init BEFORE allocating device
    bad_model = build_prepared_live_model([cage], physics_dt=1.0 / 480.0, substeps_per_frame=1, iterations=6)
    bad_model.rest_positions[0] = bad_model.rest_positions[1]
    with pytest.raises(ValueError, match="Invalid rest"):
        TinyNedoGpuSolver(bad_model, backend="auto")

    solver = TinyNedoGpuSolver(model, backend="auto")
    try:
        # M13: Only free vertex has [NaN, NaN, NaN, NaN] -> MUST fail grad_ok and trigger recovery (not grad_rms=0.0!)
        grad4 = np.zeros((4, 4), dtype=np.float32)
        grad4[:3, 3] = 1.0
        grad4[3, :] = np.nan
        _pos, _kin, _pins, min_j, inv, _disp, grad_rms, flags, warn = solver._postprocess_readback(
            model.rest_positions.copy(), grad4, pins, model.rest_positions.copy(), 0
        )
        assert bool(flags & OUT_FLAG_INVERSION_RECOVERED)
        assert warn is not None and "grad_ok=False" in warn
        assert inv == 0 and min_j > 0.0 and math.isfinite(grad_rms)

        # M10-D: Omitted dt_frame=0.0 at physics_dt=1/480, substeps=1 runs exact 1 substep (NOT clamped to 1/240 -> 2!)
        res_sub = solver.step(
            LivePoseInput(
                seq=1, frame=1, param_rev=0, dt_mode=DT_MODE_TIMELINE_STEP,
                num_capsules=0, flags=0, sim_time=1.0 / 480.0, dt_frame=0.0,
                grab_vertex=-1, grab_stiffness=0.0, grab_radius=0.085,
                in_checksum=0, grab_target=(0.0, 0.0, 0.0), pin_targets=pins,
                capsules=np.zeros((0, 10), dtype=np.float32),
            )
        )
        assert res_sub["substeps_run"] == 1

        # B3: GPU solver reset() rejects collapsed rest geometry cleanly
        orig_r0 = solver.model.rest_positions[0].copy()
        solver.model.rest_positions[0] = solver.model.rest_positions[1]
        ok_r, msg_r = solver.reset()
        assert ok_r is False and "Invalid rest" in msg_r
        solver.model.rest_positions[0] = orig_r0

        # M10-C Case 1: tet_mat_buf upload failure WITHOUT mass update -> fail-closed (_gpu_state_corrupted=True)
        orig_young = solver.model.cages[0].young_modulus_pa
        real_write = solver.queue.write_buffer

        def _fail_tet_mat_only(buf, offset, data, *a, **kw):
            if buf is solver.tet_mat_buf:
                raise RuntimeError("simulated tet_mat-only GPU upload failure")
            return real_write(buf, offset, data, *a, **kw)

        solver.queue.write_buffer = _fail_tet_mat_only  # type: ignore[method-assign]
        try:
            with pytest.raises(RuntimeError, match="simulated tet_mat-only GPU upload failure"):
                solver.update_params({"young_modulus_pa": 6500.0}, param_rev=1)
        finally:
            solver.queue.write_buffer = real_write  # type: ignore[method-assign]
        assert solver._gpu_state_corrupted is True
        assert solver.model.cages[0].young_modulus_pa == orig_young
        assert solver.param_rev == 0
        with pytest.raises(RuntimeError, match="corrupted"):
            solver.update_params({"young_modulus_pa": 6500.0}, param_rev=1)
        with pytest.raises(RuntimeError, match="corrupted"):
            solver.step(
                LivePoseInput(
                    seq=2, frame=2, param_rev=0, dt_mode=DT_MODE_TIMELINE_STEP,
                    num_capsules=0, flags=0, sim_time=2.0 / 480.0, dt_frame=0.0,
                    grab_vertex=-1, grab_stiffness=0.0, grab_radius=0.085,
                    in_checksum=0, grab_target=(0.0, 0.0, 0.0), pin_targets=pins,
                    capsules=np.zeros((0, 10), dtype=np.float32),
                )
            )
    finally:
        solver.destroy()

    # M10-C Case 2: tet_mat_buf upload failure WITH mass update + successful pos_curr_buf restore -> STILL fail-closed!
    model2 = build_prepared_live_model([cage], physics_dt=1.0 / 480.0, substeps_per_frame=1, iterations=6)
    solver2 = TinyNedoGpuSolver(model2, backend="auto")
    try:
        orig_density = solver2.model.cages[0].density
        orig_pos_bytes = bytes(solver2.queue.read_buffer(solver2.pos_curr_buf))
        real_write2 = solver2.queue.write_buffer

        def _fail_tet_mat(buf, offset, data, *a, **kw):
            if buf is solver2.tet_mat_buf:
                raise RuntimeError("simulated GPU upload failure")
            return real_write2(buf, offset, data, *a, **kw)

        solver2.queue.write_buffer = _fail_tet_mat  # type: ignore[method-assign]
        try:
            with pytest.raises(RuntimeError, match="simulated GPU upload failure"):
                solver2.update_params({"density": 1500.0}, param_rev=1)
        finally:
            solver2.queue.write_buffer = real_write2  # type: ignore[method-assign]
        assert solver2._gpu_state_corrupted is True
        assert solver2.model.cages[0].density == orig_density
        assert solver2.param_rev == 0
        assert bytes(solver2.queue.read_buffer(solver2.pos_curr_buf)) == orig_pos_bytes
        with pytest.raises(RuntimeError, match="corrupted"):
            solver2.update_params({"density": 1500.0}, param_rev=1)
        with pytest.raises(RuntimeError, match="corrupted"):
            solver2.step(
                LivePoseInput(
                    seq=2, frame=2, param_rev=0, dt_mode=DT_MODE_TIMELINE_STEP,
                    num_capsules=0, flags=0, sim_time=2.0 / 480.0, dt_frame=0.0,
                    grab_vertex=-1, grab_stiffness=0.0, grab_radius=0.085,
                    in_checksum=0, grab_target=(0.0, 0.0, 0.0), pin_targets=pins,
                    capsules=np.zeros((0, 10), dtype=np.float32),
                )
            )
    finally:
        solver2.destroy()

    # M10-C Case 3: Failed GPU upload (even ValueError!) + failed rollback restore -> fatal RuntimeError
    # (never swallowed into a negative PARAMS_ACK) and fail-closed subsequent step()/update_params()!
    import worker.live_preview_worker as lpw

    model3 = build_prepared_live_model([cage], physics_dt=1.0 / 480.0, substeps_per_frame=1, iterations=6)
    solver3 = TinyNedoGpuSolver(model3, backend="auto")
    try:
        orig_density3 = solver3.model.cages[0].density
        real_write3 = solver3.queue.write_buffer
        w_fatal = lpw.LivePreviewWorker(host="127.0.0.1", port=1, token="abc", shm_name="x", backend="auto")
        w_fatal.solver = solver3
        sent_msgs: list[dict[str, Any]] = []
        w_fatal._send_json = lambda payload, **kw: sent_msgs.append(payload)  # type: ignore[method-assign]

        pos_write_calls = {"n": 0}

        def _fail_upload_and_restore(buf, offset, data, *a, **kw):
            if buf is solver3.pos_curr_buf:
                pos_write_calls["n"] += 1
                if pos_write_calls["n"] == 2:
                    raise OSError("simulated GPU rollback restore failure")
                return real_write3(buf, offset, data, *a, **kw)
            if buf is solver3.tet_mat_buf:
                raise ValueError("simulated recoverable-typed GPU upload failure")
            return real_write3(buf, offset, data, *a, **kw)

        solver3.queue.write_buffer = _fail_upload_and_restore  # type: ignore[method-assign]
        try:
            with pytest.raises(RuntimeError, match="Fatal GPU PARAMS rollback failure"):
                w_fatal._handle_message(
                    {"type": "PARAMS", "req_id": 7, "param_rev": 1, "params": {"density": 1500.0}}
                )
        finally:
            solver3.queue.write_buffer = real_write3  # type: ignore[method-assign]
        assert not sent_msgs  # MUST NOT emit negative PARAMS_ACK; escapes to worker fatal shutdown!
        assert solver3._gpu_state_corrupted is True
        assert solver3.model.cages[0].density == orig_density3
        assert solver3.param_rev == 0
        with pytest.raises(RuntimeError, match="corrupted"):
            solver3.step(
                LivePoseInput(
                    seq=2, frame=2, param_rev=0, dt_mode=DT_MODE_TIMELINE_STEP,
                    num_capsules=0, flags=0, sim_time=2.0 / 480.0, dt_frame=0.0,
                    grab_vertex=-1, grab_stiffness=0.0, grab_radius=0.085,
                    in_checksum=0, grab_target=(0.0, 0.0, 0.0), pin_targets=pins,
                    capsules=np.zeros((0, 10), dtype=np.float32),
                )
            )
    finally:
        solver3.destroy()


def test_stage_live_model_materials_skips_tissue_recompute_on_unchanged_up_axis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Full-patch non-tissue slider updates with unchanged (or unnormalized equivalent) tissue_up_axis must take fast path."""
    import nedo_hybrid.live_protocol as lp

    cage = _build_grid_dome_cage(
        name="Bust_L",
        young_modulus_pa=5000.0,
        poisson_ratio=0.42,
        density=960.0,
        soft_damping=10.0,
        tissue_preset="ANATOMICAL_LAYERED",
    )
    model = build_prepared_live_model([cage], from_blender_zup=False)

    calls = {"n": 0}
    real_compute = lp.compute_tissue_field

    def _spy_compute(*args: Any, **kwargs: Any):
        calls["n"] += 1
        return real_compute(*args, **kwargs)

    monkeypatch.setattr(lp, "compute_tissue_field", _spy_compute)

    fast_patch = {
        "cages": [
            {
                "cage_index": 0,
                "young_modulus_pa": 7500.0,
                "soft_damping": 6.0,
            }
        ]
    }
    tm_fast, mass_fast, mc_fast, sum_fast, _ = lp.stage_live_model_materials(model, fast_patch)
    assert calls["n"] == 0
    assert mc_fast is False
    assert sum_fast[0]["tissue_summary"] is None

    # Full 10-field patch with exact unit vector AND unnormalized equivalent [0.0, 2.0, 0.0]
    for up_vec in ([0.0, 1.0, 0.0], [0.0, 2.0, 0.0], [0.0, 1e308, 0.0]):
        full_patch = {
            "cages": [
                {
                    "cage_index": 0,
                    "young_modulus_pa": 7500.0,
                    "poisson_ratio": 0.42,
                    "density": 960.0,
                    "soft_damping": 6.0,
                    "gravity_scale": 1.0,
                    "tissue_preset": "ANATOMICAL_LAYERED",
                    "tissue_surface_softness": model.cages[0].tissue_surface_softness,
                    "tissue_core_firmness": model.cages[0].tissue_core_firmness,
                    "tissue_upper_support": model.cages[0].tissue_upper_support,
                    "tissue_up_axis": up_vec,
                }
            ]
        }
        tm_full, mass_full, mc_full, sum_full, _ = lp.stage_live_model_materials(model, full_patch)
        assert calls["n"] == 0, f"Unexpected compute_tissue_field call for unchanged up_axis={up_vec!r}"
        assert mc_full is False
        assert sum_full[0]["tissue_summary"] is None
        assert np.array_equal(tm_full, tm_fast)
        assert np.array_equal(mass_full, mass_fast)

    # UNIFORM staying UNIFORM with changed up_axis updates cage.tissue_up_axis without recomputing tissue field
    u_cage = _build_grid_dome_cage(name="Bust_U", tissue_preset="UNIFORM")
    u_model = build_prepared_live_model([u_cage], from_blender_zup=False)
    calls["n"] = 0
    _, _, mc_u, sum_u, commit_u = lp.stage_live_model_materials(
        u_model,
        {"cages": [{"cage_index": 0, "tissue_up_axis": [0.0, 0.0, 3.0]}]},
    )
    assert calls["n"] == 0
    assert mc_u is False
    assert sum_u[0]["tissue_summary"] is None
    commit_u()
    assert np.allclose(u_model.cages[0].tissue_up_axis, (0.0, 0.0, 1.0), atol=1e-9)


def test_stage_live_model_materials_recomputes_on_changed_up_axis_and_validates_invalid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Actual up_axis change recomputes tissue field; invalid up_axis raises ValueError without mutating model."""
    import nedo_hybrid.live_protocol as lp

    cage = _build_grid_dome_cage(
        name="Bust_L",
        young_modulus_pa=5000.0,
        poisson_ratio=0.42,
        density=960.0,
        soft_damping=10.0,
        tissue_preset="ANATOMICAL_LAYERED",
    )
    model = build_prepared_live_model([cage], from_blender_zup=False)

    orig_scale = model.tet_stiffness_scale.copy()
    orig_density = model.tet_density.copy()
    orig_mass = model.vertex_mass.copy()
    orig_young = model.cages[0].young_modulus_pa
    orig_up = model.cages[0].tissue_up_axis

    # Invalid tissue_up_axis must raise ValueError and leave model completely untouched
    for bad_axis in ([0.0, 0.0, 0.0], [float("nan"), 1.0, 0.0], [1.0, 0.0]):
        with pytest.raises(ValueError):
            lp.stage_live_model_materials(
                model,
                {"cages": [{"cage_index": 0, "young_modulus_pa": 9000.0, "tissue_up_axis": bad_axis}]},
            )
        assert np.array_equal(model.tet_stiffness_scale, orig_scale)
        assert np.array_equal(model.tet_density, orig_density)
        assert np.array_equal(model.vertex_mass, orig_mass)
        assert model.cages[0].young_modulus_pa == orig_young
        assert model.cages[0].tissue_up_axis == orig_up

    calls = {"n": 0}
    real_compute = lp.compute_tissue_field

    def _spy_compute(*args: Any, **kwargs: Any):
        calls["n"] += 1
        return real_compute(*args, **kwargs)

    monkeypatch.setattr(lp, "compute_tissue_field", _spy_compute)

    # Actual up_axis change from (0, 1, 0) -> (0, 0, 1) triggers compute_tissue_field and updates cage.tissue_up_axis
    _, _, _, summaries, commit_fn = lp.stage_live_model_materials(
        model,
        {"cages": [{"cage_index": 0, "tissue_up_axis": [0.0, 0.0, 1.0]}]},
    )
    assert calls["n"] == 1
    assert summaries[0]["tissue_summary"] is not None
    commit_fn()
    assert np.allclose(model.cages[0].tissue_up_axis, (0.0, 0.0, 1.0), atol=1e-9)

    # Decoupled mass_changed: if tissue recompute leaves tet_density unchanged, mass_changed stays False
    def _constant_density_compute(*args: Any, **kwargs: Any):
        res = real_compute(*args, **kwargs)
        return SimpleNamespace(
            tet_stiffness_scale=res.tet_stiffness_scale,
            tet_density=model.tet_density.copy(),
            summary_dict=res.summary_dict,
        )

    monkeypatch.setattr(lp, "compute_tissue_field", _constant_density_compute)
    _, cand_mass, mc_const, sum_const, _ = lp.stage_live_model_materials(
        model,
        {"cages": [{"cage_index": 0, "tissue_surface_softness": 0.90}]},
    )
    assert sum_const[0]["tissue_summary"] is not None
    assert mc_const is False
    assert cand_mass is model.vertex_mass

    # Explicit density or tissue_preset change still marks mass_changed = True
    monkeypatch.setattr(lp, "compute_tissue_field", real_compute)
    _, _, mc_rho, _, _ = lp.stage_live_model_materials(
        model,
        {"cages": [{"cage_index": 0, "density": 1050.0}]},
    )
    assert mc_rho is True
    _, _, mc_preset, _, _ = lp.stage_live_model_materials(
        model,
        {"cages": [{"cage_index": 0, "tissue_preset": "UNIFORM"}]},
    )
    assert mc_preset is True


def test_sync_hot_params_if_changed_sends_incremental_diff_without_tissue_up_axis() -> None:
    """LivePreviewSession._sync_hot_params_if_changed emits only changed keys + cage_index (no static tissue_up_axis)."""
    import importlib
    import types

    from tests.test_live_preview_auto_stop_guard import _make_bpy_stub

    stubs = _make_bpy_stub()
    saved: dict[str, Any] = {}
    to_clear = [k for k in sys.modules if k == "blender_nedo" or k.startswith("blender_nedo.")]
    for k in list(stubs.keys()) + to_clear:
        if k in sys.modules:
            saved[k] = sys.modules[k]
    for k in to_clear:
        sys.modules.pop(k, None)
    sys.modules.update(stubs)
    try:
        lp_mod = importlib.import_module("blender_nedo.live_preview")
        lp_mod._tag_view3d_redraw = lambda: None

        sent_payloads: list[dict[str, Any]] = []
        session = object.__new__(lp_mod.LivePreviewSession)
        session.client = SimpleNamespace(update_params=lambda payload, wait_ack=False: sent_payloads.append(payload))
        session.soft_item_indices = [0, 1]
        session._up_axis_nedo = (0.0, 1.0, 0.0)
        session.hot_param_updates_sent = 0
        session.pose_dirty = False
        session._sync_scene_ui_props = lambda **_kw: None

        item0 = SimpleNamespace(
            young_modulus=5000.0,
            density=960.0,
            gravity_scale=1.0,
            tissue_preset="ANATOMICAL_LAYERED",
            tissue_surface_softness=0.60,
            tissue_core_firmness=0.55,
            tissue_upper_support=0.35,
        )
        item1 = SimpleNamespace(
            young_modulus=5000.0,
            density=960.0,
            gravity_scale=1.0,
            tissue_preset="ANATOMICAL_LAYERED",
            tissue_surface_softness=0.60,
            tissue_core_firmness=0.55,
            tissue_upper_support=0.35,
        )
        settings = SimpleNamespace(
            global_soft_damping=10.0,
            global_poisson=0.42,
            soft_items=[item0, item1],
        )

        # Initialize baseline snapshots as start() does
        session._last_param_snapshots = session._capture_param_snapshots(settings)
        assert session._sync_hot_params_if_changed(settings) is False
        assert sent_payloads == []

        # Change only cage 0 young_modulus -> only cage 0 patch with cage_index + young_modulus_pa
        item0.young_modulus = 7200.0
        assert session._sync_hot_params_if_changed(settings) is True
        assert len(sent_payloads) == 1
        assert sent_payloads[0] == {"cages": [{"cage_index": 0, "young_modulus_pa": 7200.0}]}
        assert "tissue_up_axis" not in sent_payloads[0]["cages"][0]

        # Change only global_soft_damping -> both cages get only cage_index + soft_damping
        settings.global_soft_damping = 4.5
        assert session._sync_hot_params_if_changed(settings) is True
        assert len(sent_payloads) == 2
        assert sent_payloads[1] == {
            "cages": [
                {"cage_index": 0, "soft_damping": 4.5},
                {"cage_index": 1, "soft_damping": 4.5},
            ]
        }
        for patch in sent_payloads[1]["cages"]:
            assert "tissue_up_axis" not in patch
    finally:
        for k in list(sys.modules):
            if k == "blender_nedo" or k.startswith("blender_nedo.") or k in stubs:
                sys.modules.pop(k, None)
        sys.modules.update(saved)


# ---------------------------------------------------------------------------
# 6. Tiny-NeDO v2 WGSL shared-memory weight cache & nedo_scale pass regressions
# ---------------------------------------------------------------------------


def _extract_wgsl_fn_body(wgsl_src: str, fn_name: str) -> str:
    """Extract the full body (including outer braces) of a WGSL function by name."""
    import re

    m = re.search(rf"\bfn\s+{re.escape(fn_name)}\s*\(", wgsl_src)
    assert m is not None, f"WGSL entry point {fn_name!r} not found"
    brace_start = wgsl_src.index("{", m.end())
    depth = 0
    for pos in range(brace_start, len(wgsl_src)):
        ch = wgsl_src[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return wgsl_src[brace_start : pos + 1]
    raise AssertionError(f"Unclosed braces in WGSL function {fn_name!r}")


def test_tiny_nedo_wgsl_shared_cache_and_scale_pass_structure() -> None:
    """Verify nedo_update stages weights through <=16 KiB workgroup SRAM and nedo_scale runs as a 1-WG pass."""
    import ast
    import re

    adir = live_assets_dir()
    wgsl_src = (adir / "tiny_nedo_v2.wgsl").read_text(encoding="utf-8")
    manifest = json.loads((adir / "tiny_nedo_v2_w32.manifest.json").read_text(encoding="utf-8"))
    tensors = manifest["tensors"]

    # 1. Manifest contiguity matches the 4 staged weight loads in nedo_update
    assert tensors["proj_w"]["offset"] + tensors["proj_w"]["length"] == tensors["proj_b"]["offset"]
    assert tensors["proj_w"]["length"] + tensors["proj_b"]["length"] == 1056
    assert tensors["w3"]["offset"] + tensors["w3"]["length"] == tensors["b3"]["offset"]
    assert tensors["w3"]["length"] + tensors["b3"]["length"] == 2112
    assert tensors["w4"]["offset"] + tensors["w4"]["length"] == tensors["b4"]["offset"]
    assert tensors["w4"]["length"] + tensors["b4"]["length"] == 2080
    assert tensors["d1_w"]["offset"] + tensors["d1_w"]["length"] == tensors["d1_b"]["offset"]
    assert tensors["d1_b"]["offset"] + tensors["d1_b"]["length"] == tensors["d2_w"]["offset"]
    assert tensors["d2_w"]["offset"] + tensors["d2_w"]["length"] == tensors["d2_b"]["offset"]
    assert (
        tensors["d1_w"]["length"]
        + tensors["d1_b"]["length"]
        + tensors["d2_w"]["length"]
        + tensors["d2_b"]["length"]
        == 1188
    )

    # 2. nedo_update uses single <=16 KiB wg_shared array, no wg_pool_local, and no direct compute reads from weights[]
    assert "wg_pool_local" not in wgsl_src
    m_shared = re.search(r"var<workgroup>\s+wg_shared\s*:\s*array<f32,\s*(\d+)>\s*;", wgsl_src)
    assert m_shared is not None, "Expected var<workgroup> wg_shared: array<f32, 2112>;"
    wg_shared_elems = int(m_shared.group(1))
    assert wg_shared_elems == 2112
    assert wg_shared_elems * 4 <= 16384  # WebGPU maxComputeWorkgroupStorageSize floor

    update_body = _extract_wgsl_fn_body(wgsl_src, "nedo_update")
    # Every weights[...] access inside nedo_update must be a cooperative load into wg_shared[idx]
    weight_accesses = re.findall(r"weights\[([^\]]+)\]", update_body)
    assert weight_accesses == [
        "OFF_PROJ_W + idx",
        "OFF_W3 + idx",
        "OFF_W4 + idx",
        "OFF_D1_W + idx",
    ], f"Unexpected direct weights[] accesses in nedo_update: {weight_accesses}"
    for forbidden in ("OFF_PROJ_B", "OFF_B3", "OFF_B4", "OFF_D1_B", "OFF_D2_W", "OFF_D2_B"):
        assert f"weights[{forbidden}" not in update_body

    # All workgroupBarrier() calls in nedo_update must be at top-level uniform control flow (brace depth == 1)
    depth = 0
    barriers_found = 0
    for line in update_body.splitlines():
        code = line.split("//", 1)[0]
        if "workgroupBarrier()" in code:
            assert depth == 1, f"Non-uniform workgroupBarrier() at brace depth {depth}: {line}"
            barriers_found += 1
        depth += code.count("{") - code.count("}")
    assert barriers_found >= 9  # 4*(load+use) + pooling

    # 3. nedo_scale entry point exists with @workgroup_size(32) and 256 B workgroup SRAM
    assert re.search(r"@compute\s+@workgroup_size\(32\)\s*fn\s+nedo_scale\b", wgsl_src)
    assert re.search(r"var<workgroup>\s+wg_scale_pooled\s*:\s*array<f32,\s*32>\s*;", wgsl_src)
    assert re.search(r"var<workgroup>\s+wg_scale_sh\s*:\s*array<f32,\s*32>\s*;", wgsl_src)
    scale_body = _extract_wgsl_fn_body(wgsl_src, "nedo_scale")
    assert "pool_acc[tid]" in scale_body
    assert "OFF_S1_W" in scale_body and "OFF_S2_W" in scale_body
    assert "log_scale[1]" in scale_body

    # 4. nedo_finish is simplified: no weights, no pool_acc, no wg_next_scale, no workgroupBarrier
    assert "wg_next_scale" not in wgsl_src
    finish_body = _extract_wgsl_fn_body(wgsl_src, "nedo_finish")
    for removed in ("weights", "pool_acc", "workgroupBarrier", "OFF_S1_", "OFF_S2_"):
        assert removed not in finish_body, f"Unexpected {removed!r} remaining in nedo_finish"
    assert "exp(log_scale[1].xyz)" in finish_body
    assert "update_out[i]" in finish_body

    # 5. worker/live_preview_worker.py registers n_scale, binds it with 1 WG, trims n_finish bindings, and orders _iter_ops
    worker_src = WORKER_SCRIPT.read_text(encoding="utf-8")
    tree = ast.parse(worker_src)

    found_n_scale_pipe = False
    found_n_scale_stage = False
    found_n_finish_stage = False
    iter_ops_keys: list[str] | None = None

    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values):
                if isinstance(k, ast.Constant) and k.value == "n_scale":
                    if (
                        isinstance(v, ast.Call)
                        and isinstance(v.func, ast.Name)
                        and v.func.id == "mk_pipe"
                        and len(v.args) == 2
                        and isinstance(v.args[1], ast.Constant)
                        and v.args[1].value == "nedo_scale"
                    ):
                        found_n_scale_pipe = True
                    elif isinstance(v, ast.Tuple) and len(v.elts) == 3:
                        # (p["n_scale"], (bg0, bg1, bg2), 1)
                        assert isinstance(v.elts[2], ast.Constant) and v.elts[2].value == 1
                        found_n_scale_stage = True
                elif isinstance(k, ast.Constant) and k.value == "n_finish":
                    if isinstance(v, ast.Tuple) and len(v.elts) == 3:
                        bgs_tuple = v.elts[1]
                        stage_text = ast.unparse(bgs_tuple)
                        assert "weights_buf" not in stage_text, "n_finish must not bind unused weights_buf"
                        assert "pool_acc_buf" not in stage_text, "n_finish must not bind unused pool_acc_buf"
                        assert "nedo_u" in stage_text and "log_scale_buf" in stage_text and "dir_buf" in stage_text
                        found_n_finish_stage = True
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Attribute) and tgt.attr == "_iter_ops":
                    # Extract string keys from the list comprehension inside self._iter_ops
                    for sub in ast.walk(node.value):
                        if isinstance(sub, ast.comprehension) and isinstance(sub.iter, ast.Tuple):
                            iter_ops_keys = [
                                elt.value for elt in sub.iter.elts if isinstance(elt, ast.Constant)
                            ]

    assert found_n_scale_pipe, "n_scale pipeline not registered in live_preview_worker.py"
    assert found_n_scale_stage, "n_scale stage (with 1 workgroup) not defined in live_preview_worker.py"
    assert found_n_finish_stage, "n_finish stage not found in live_preview_worker.py"
    assert iter_ops_keys is not None, "_iter_ops stage list not found"
    idx_u = iter_ops_keys.index("n_update")
    assert iter_ops_keys[idx_u : idx_u + 3] == ["n_update", "n_scale", "n_finish"]


def test_tiny_nedo_staged_cache_and_scale_pass_numerical_parity() -> None:
    """FP32 simulation confirms staged wg_shared nedo_update + nedo_scale + nedo_finish matches original exactly."""
    adir = live_assets_dir()
    weights = np.frombuffer((adir / "tiny_nedo_v2_w32.f32.bin").read_bytes(), dtype=np.float32)

    W = 32
    HIDDEN = 64
    WG_SIZE = 64
    NORM_EPS = np.float32(1.0e-5)
    MIN_LS = np.float32(-11.5)
    MAX_LS = np.float32(0.5)
    POOL_SCALE = np.float32(4096.0)

    OFF_PROJ_W, OFF_PROJ_B = 1536, 2560
    OFF_W3, OFF_B3 = 2592, 4640
    OFF_W4, OFF_B4 = 4704, 6752
    OFF_D1_W, OFF_D1_B = 6784, 7808
    OFF_D2_W, OFF_D2_B = 7840, 7968
    OFF_S1_W, OFF_S1_B = 7972, 8996
    OFF_S2_W, OFF_S2_B = 9028, 9156

    def safe_tanh(x: np.float32) -> np.float32:
        return np.float32(math.tanh(float(np.clip(x, np.float32(-15.0), np.float32(15.0)))))

    def silu(x: np.float32) -> np.float32:
        xc = float(np.clip(x, np.float32(-20.0), np.float32(20.0)))
        return np.float32(float(x) / (1.0 + math.exp(-xc)))

    def gelu(x: np.float32) -> np.float32:
        xf = float(x)
        ax = abs(xf * 0.7071067811865476)
        s = 1.0 if xf >= 0.0 else -1.0
        t = 1.0 / (1.0 + 0.3275911 * ax)
        poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t
        erf_v = s * (1.0 - poly * math.exp(-ax * ax))
        return np.float32(0.5 * xf * (1.0 + erf_v))

    for num_verts in (64, 73):  # full workgroup + partial tail workgroup
        rng = np.random.default_rng(1000 + num_verts)
        h0_buf = rng.standard_normal((num_verts, W)).astype(np.float32)
        v_buf = rng.standard_normal((num_verts, W)).astype(np.float32)
        raw_grad_w = (rng.random(num_verts) < 0.2).astype(np.float32)
        log_scale_0 = np.array([-4.0, -3.5, -4.2], dtype=np.float32)

        # Build simple 2-neighbor CSR
        csr_row_ptr = np.arange(0, 2 * num_verts + 1, 2, dtype=np.uint32)
        csr_neighbors = np.empty(2 * num_verts, dtype=np.uint32)
        for i in range(num_verts):
            csr_neighbors[2 * i] = (i + 1) % num_verts
            csr_neighbors[2 * i + 1] = (i + num_verts - 1) % num_verts

        # Reference (original direct weights[] + monolithic nedo_finish)
        dir_ref = np.zeros((num_verts, 3), dtype=np.float32)
        pool_ref = np.zeros(W, dtype=np.int64)
        n_wg = (num_verts + WG_SIZE - 1) // WG_SIZE
        for wg in range(n_wg):
            wg_hln = np.zeros((WG_SIZE, W), dtype=np.float32)
            for tid in range(WG_SIZE):
                i = wg * WG_SIZE + tid
                if i >= num_verts:
                    continue
                m = np.float32(0.5) * (v_buf[csr_neighbors[2 * i]] + v_buf[csr_neighbors[2 * i + 1]])
                r = h0_buf[i] + weights[OFF_PROJ_B : OFF_PROJ_B + W] + m @ weights[OFF_PROJ_W : OFF_PROJ_W + W * W].reshape(W, W)
                r = r.astype(np.float32)
                r_mean = np.float32(np.mean(r, dtype=np.float32))
                r_inv = np.float32(1.0 / math.sqrt(float(np.mean((r - r_mean) ** 2, dtype=np.float32)) + float(NORM_EPS)))
                r_ln = ((r - r_mean) * r_inv).astype(np.float32)
                mid_pre = weights[OFF_B3 : OFF_B3 + HIDDEN] + r_ln @ weights[OFF_W3 : OFF_W3 + W * HIDDEN].reshape(W, HIDDEN)
                mid = np.array([gelu(np.float32(v)) for v in mid_pre], dtype=np.float32)
                h_out = (r + weights[OFF_B4 : OFF_B4 + W] + mid @ weights[OFF_W4 : OFF_W4 + HIDDEN * W].reshape(HIDDEN, W)).astype(np.float32)
                h_mean = np.float32(np.mean(h_out, dtype=np.float32))
                h_inv = np.float32(1.0 / math.sqrt(float(np.mean((h_out - h_mean) ** 2, dtype=np.float32)) + float(NORM_EPS)))
                h_ln = ((h_out - h_mean) * h_inv).astype(np.float32)
                wg_hln[tid] = h_ln
                dh_pre = weights[OFF_D1_B : OFF_D1_B + W] + h_ln @ weights[OFF_D1_W : OFF_D1_W + W * W].reshape(W, W)
                dh = np.array([silu(np.float32(v)) for v in dh_pre], dtype=np.float32)
                d2_w = weights[OFF_D2_W : OFF_D2_W + W * 4].reshape(W, 4)[:, :3]
                d3 = (weights[OFF_D2_B : OFF_D2_B + 3] + dh @ d2_w).astype(np.float32)
                dir_ref[i] = [safe_tanh(d3[0]), safe_tanh(d3[1]), safe_tanh(d3[2])]
            for c in range(W):
                s = np.float32(np.sum(wg_hln[:, c], dtype=np.float32))
                pool_ref[c] += int(round(float(s * POOL_SCALE)))

        inv_n = np.float32(1.0 / (float(POOL_SCALE) * float(num_verts)))
        pooled_ref = (pool_ref.astype(np.float32) * inv_n).astype(np.float32)
        sh_ref = np.empty(W, dtype=np.float32)
        for o in range(W):
            acc = np.float32(weights[OFF_S1_B + o])
            for k in range(W):
                acc = np.float32(acc + np.float32(pooled_ref[k] * weights[OFF_S1_W + k * W + o]))
            sh_ref[o] = silu(acc)
        s2_w = weights[OFF_S2_W : OFF_S2_W + W * 4].reshape(W, 4)[:, :3]
        z_ref = (weights[OFF_S2_B : OFF_S2_B + 3] + sh_ref @ s2_w).astype(np.float32)
        ctrl_ref = np.array([np.float32(2.0 * float(safe_tanh(np.float32(z_ref[c] * 0.5))) - 1.0) for c in range(3)], dtype=np.float32)
        ls1_ref = np.clip(log_scale_0 + ctrl_ref, MIN_LS, MAX_LS).astype(np.float32)
        scale_ref = np.exp(ls1_ref).astype(np.float32)
        free_mask = np.where(raw_grad_w < 0.5, 1.0, 0.0).astype(np.float32)
        upd_ref = (dir_ref * scale_ref[None, :] * free_mask[:, None]).astype(np.float32)

        # New staged wg_shared nedo_update + single-WG nedo_scale + simplified nedo_finish
        dir_new = np.zeros((num_verts, 3), dtype=np.float32)
        pool_new = np.zeros(W, dtype=np.int64)
        for wg in range(n_wg):
            wg_shared = np.zeros(2112, dtype=np.float32)
            r_arr = np.zeros((WG_SIZE, W), dtype=np.float32)
            r_ln_arr = np.zeros((WG_SIZE, W), dtype=np.float32)
            mid_arr = np.zeros((WG_SIZE, HIDDEN), dtype=np.float32)
            h_ln_arr = np.zeros((WG_SIZE, W), dtype=np.float32)

            # Stage A: load 1056 from OFF_PROJ_W
            for tid in range(WG_SIZE):
                for idx in range(tid, 1056, WG_SIZE):
                    wg_shared[idx] = weights[OFF_PROJ_W + idx]
            for tid in range(WG_SIZE):
                i = wg * WG_SIZE + tid
                if i < num_verts:
                    m = np.float32(0.5) * (v_buf[csr_neighbors[2 * i]] + v_buf[csr_neighbors[2 * i + 1]])
                    pb = OFF_PROJ_B - OFF_PROJ_W
                    r = (h0_buf[i] + wg_shared[pb : pb + W] + m @ wg_shared[: W * W].reshape(W, W)).astype(np.float32)
                    r_arr[tid] = r
                    r_mean = np.float32(np.mean(r, dtype=np.float32))
                    r_inv = np.float32(1.0 / math.sqrt(float(np.mean((r - r_mean) ** 2, dtype=np.float32)) + float(NORM_EPS)))
                    r_ln_arr[tid] = ((r - r_mean) * r_inv).astype(np.float32)

            # Stage B: load 2112 from OFF_W3
            for tid in range(WG_SIZE):
                for idx in range(tid, 2112, WG_SIZE):
                    wg_shared[idx] = weights[OFF_W3 + idx]
            for tid in range(WG_SIZE):
                i = wg * WG_SIZE + tid
                if i < num_verts:
                    b3_off = OFF_B3 - OFF_W3
                    mid_pre = wg_shared[b3_off : b3_off + HIDDEN] + r_ln_arr[tid] @ wg_shared[: W * HIDDEN].reshape(W, HIDDEN)
                    mid_arr[tid] = np.array([gelu(np.float32(v)) for v in mid_pre], dtype=np.float32)

            # Stage C: load 2080 from OFF_W4
            for tid in range(WG_SIZE):
                for idx in range(tid, 2080, WG_SIZE):
                    wg_shared[idx] = weights[OFF_W4 + idx]
            for tid in range(WG_SIZE):
                i = wg * WG_SIZE + tid
                if i < num_verts:
                    b4_off = OFF_B4 - OFF_W4
                    h_out = (r_arr[tid] + wg_shared[b4_off : b4_off + W] + mid_arr[tid] @ wg_shared[: HIDDEN * W].reshape(HIDDEN, W)).astype(np.float32)
                    h_mean = np.float32(np.mean(h_out, dtype=np.float32))
                    h_inv = np.float32(1.0 / math.sqrt(float(np.mean((h_out - h_mean) ** 2, dtype=np.float32)) + float(NORM_EPS)))
                    h_ln_arr[tid] = ((h_out - h_mean) * h_inv).astype(np.float32)

            # Stage D: load 1188 from OFF_D1_W
            for tid in range(WG_SIZE):
                for idx in range(tid, 1188, WG_SIZE):
                    wg_shared[idx] = weights[OFF_D1_W + idx]
            for tid in range(WG_SIZE):
                i = wg * WG_SIZE + tid
                if i < num_verts:
                    d1b = OFF_D1_B - OFF_D1_W
                    d2w = OFF_D2_W - OFF_D1_W
                    d2b = OFF_D2_B - OFF_D1_W
                    dh_pre = wg_shared[d1b : d1b + W] + h_ln_arr[tid] @ wg_shared[: W * W].reshape(W, W)
                    dh = np.array([silu(np.float32(v)) for v in dh_pre], dtype=np.float32)
                    d3 = (wg_shared[d2b : d2b + 3] + dh @ wg_shared[d2w : d2w + W * 4].reshape(W, 4)[:, :3]).astype(np.float32)
                    dir_new[i] = [safe_tanh(d3[0]), safe_tanh(d3[1]), safe_tanh(d3[2])]

            # Reuse wg_shared[0..2047] for local pooling
            for tid in range(WG_SIZE):
                wg_shared[tid * W : (tid + 1) * W] = h_ln_arr[tid]
            for tid in range(W):
                s = np.float32(np.sum(wg_shared[tid : WG_SIZE * W : W], dtype=np.float32))
                pool_new[tid] += int(round(float(s * POOL_SCALE)))

        # nedo_scale (1 WG of 32 threads)
        wg_scale_pooled = (pool_new.astype(np.float32) * inv_n).astype(np.float32)
        wg_scale_sh = np.empty(W, dtype=np.float32)
        for tid in range(W):
            acc = np.float32(weights[OFF_S1_B + tid])
            for k in range(W):
                acc = np.float32(acc + np.float32(wg_scale_pooled[k] * weights[OFF_S1_W + k * W + tid]))
            wg_scale_sh[tid] = silu(acc)
        z_new = (weights[OFF_S2_B : OFF_S2_B + 3] + wg_scale_sh @ s2_w).astype(np.float32)
        ctrl_new = np.array([np.float32(2.0 * float(safe_tanh(np.float32(z_new[c] * 0.5))) - 1.0) for c in range(3)], dtype=np.float32)
        ls1_new = np.clip(log_scale_0 + ctrl_new, MIN_LS, MAX_LS).astype(np.float32)

        # nedo_finish (wg_v WGs)
        scale_new = np.exp(ls1_new).astype(np.float32)
        upd_new = (dir_new * scale_new[None, :] * free_mask[:, None]).astype(np.float32)

        assert np.array_equal(dir_new, dir_ref), f"dir_buf mismatch for N={num_verts}"
        assert np.array_equal(pool_new, pool_ref), f"pool_acc mismatch for N={num_verts}"
        assert np.array_equal(ls1_new, ls1_ref), f"log_scale[1] mismatch for N={num_verts}"
        assert np.array_equal(upd_new, upd_ref), f"update_out mismatch for N={num_verts}"

