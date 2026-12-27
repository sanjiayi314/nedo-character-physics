# SPDX-License-Identifier: Apache-2.0
"""M0 Spike A & M1 Core Anatomical Tissue parity and integration test suite.

Covers:
1. Exact FP64/FP32 mathematical equivalence between effective-volume scaling
   ``V_eff = s_i * V_i`` (NeDO ``TetEnergy`` & AMD OpenCL ``tet_grad_221.cl``)
   and independent per-tet Lamé scaling ``(s_i * mu, s_i * lam_SNH)``
   (``tinyNeDO`` WGSL) across 1-tet asymmetric, 2-shared-face, tet cube, and
   multi-layer procedural bust cages.
2. Shared ``lame_parameters(..., lame_shift=True)`` verification and explicit
   ~17% error check when Lamé shift is omitted.
3. Strict decoupling of ``vertex_mass`` vs ``tet_stiffness_scale`` and elastic
   gradient vs ``tet_density``.
4. Rigid-rotation zero-gradient invariance and rest-pose ``J == 1.0`` across
   all stiffness scales.
5. Real AMD OpenCL ``tet_grad_221.cl`` vs FP64 reference parity (``< 1e-4``)
   when an OpenCL GPU device is present locally, plus locked-kernel SHA-256
   verification.
6. Optional upstream ``TetEnergy._volume_wp / tet_volume == stiffness_scale``
   verification when ``NEDO_CPU_ROOT`` and ``warp`` are available.
7. M1 ``tissue_field.py`` unit tests: ``UNIFORM`` exact backward compatibility,
   all 4 presets, volume-weighted stiffness & mass normalization, adjacent jump
   ratio cap, coarse-mesh attenuation, slider monotonicity, spatial anatomy
   ordering, rotation invariance, and ``runner.py`` E2E integration.
"""

from __future__ import annotations

from contextlib import contextmanager
import ctypes as C
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pytest
import torch

from nedo_hybrid.hybrid_model import (
    HybridModelBuilder,
    HybridModelBundle,
    Material,
    PhysicsConfig,
    TetMaterial,
    reorder_hybrid,
)
from nedo_hybrid.manifest import save_job_npz, verify_manifest, write_manifest
from nedo_hybrid.pc2 import read_pc2
from nedo_hybrid.runner import (
    _build_hybrid_bundle_torch,
    _build_tissue_ckpt_meta,
    _prepare_job_meshes,
    run_job_dir,
)
from nedo_hybrid.tet_builder import (
    ensure_positive_tet_volumes,
    extract_tet_boundary_faces,
    tetrahedralize_cage,
)
from nedo_hybrid.tissue_field import (
    ADVANCED_MAX_SCALE,
    ADVANCED_MIN_SCALE,
    DENSITY_MAX_KG_M3,
    DENSITY_MIN_KG_M3,
    MAX_ADJACENT_STIFFNESS_RATIO,
    TISSUE_PRESET_NAMES,
    TISSUE_PRESETS,
    TissueConfig,
    compute_snh_tet_energy_fp64,
    compute_snh_tet_gradient_fp64,
    compute_tissue_field,
    lame_parameters,
    parse_tissue_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Geometry & deformation fixtures
# ---------------------------------------------------------------------------


def _rodrigues_rotation(axis: tuple[float, float, float], angle_rad: float) -> np.ndarray:
    k = np.asarray(axis, dtype=np.float64)
    k = k / np.linalg.norm(k)
    kx, ky, kz = k
    k_mat = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64)
    return np.eye(3) + math.sin(angle_rad) * k_mat + (1.0 - math.cos(angle_rad)) * (k_mat @ k_mat)


def _deform_positions(rest: np.ndarray, kind: str) -> np.ndarray:
    """Apply well-conditioned 3D deformations (rotation / compression / shear / stretch)."""
    r = np.asarray(rest, dtype=np.float64)
    center = r.mean(axis=0, keepdims=True)
    rel = r - center
    rot = _rodrigues_rotation((0.37, -0.81, 0.45), 1.13)
    if kind == "rotation":
        return rel @ rot.T + center + np.array([[0.04, -0.03, 0.07]])
    if kind == "compression":
        mat = rot @ np.diag([0.84, 0.92, 0.89])
        return rel @ mat.T + center
    if kind == "shear":
        shear = np.array([[1.0, 0.22, -0.14], [0.09, 1.0, 0.18], [-0.07, 0.11, 1.0]], dtype=np.float64)
        return rel @ (rot @ shear).T + center
    if kind == "stretch":
        mat = rot @ np.diag([1.28, 0.91, 1.14])
        return rel @ mat.T + center
    raise ValueError(f"Unknown deformation kind: {kind!r}")


def _make_single_asymmetric_tet() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    verts = np.array(
        [
            [0.01, -0.02, 0.00],
            [0.11, 0.00, 0.02],
            [0.03, 0.09, -0.01],
            [-0.01, 0.02, 0.08],
        ],
        dtype=np.float64,
    )
    tets = ensure_positive_tet_volumes(verts, np.array([[0, 1, 2, 3]], dtype=np.int64))
    pins = np.array([True, True, True, False], dtype=bool)
    return verts, tets, pins


def _make_two_shared_face_tets() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    verts = np.array(
        [
            [0.00, 0.00, 0.00],
            [0.09, 0.01, 0.00],
            [0.02, 0.08, 0.01],
            [0.03, 0.03, 0.07],
            [0.04, 0.02, -0.06],
        ],
        dtype=np.float64,
    )
    tets = ensure_positive_tet_volumes(
        verts,
        np.array([[0, 1, 2, 3], [0, 2, 1, 4]], dtype=np.int64),
    )
    pins = np.array([True, True, True, False, False], dtype=bool)
    return verts, tets, pins


def _make_cuboid_tets(
    nx: int = 3,
    ny: int = 3,
    nz: int = 3,
    cell: float = 0.03,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Kuhn-split tetrahedral cuboid with ``z == 0`` face pinned."""
    ids = np.arange((nx + 1) * (ny + 1) * (nz + 1), dtype=np.int64).reshape(nx + 1, ny + 1, nz + 1)
    gx, gy, gz = np.meshgrid(np.arange(nx + 1), np.arange(ny + 1), np.arange(nz + 1), indexing="ij")
    verts = np.stack((gx, gy, gz), axis=-1).reshape(-1, 3).astype(np.float64) * cell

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
    tets = ensure_positive_tet_volumes(verts, np.concatenate(tets_list, axis=0))
    pins = verts[:, 2] <= 1e-9
    return verts, tets, pins


def _make_hemisphere_bust_surface(
    radius: float = 0.08,
    n_rings: int = 6,
    n_seg: int = 12,
    center: tuple[float, float, float] = (0.09, 1.25, 0.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closed hemispherical bust surface cage in NeDO Y-up space (flat chest wall at local z=0)."""
    cx, cy, cz = center
    verts_list: list[list[float]] = []
    pin_list: list[bool] = []

    # Vertex 0: flat chest-wall base center (pinned).
    verts_list.append([cx, cy, cz])
    pin_list.append(True)

    # Ring 0: base perimeter on z = 0 (pinned).
    for s in range(n_seg):
        theta = 2.0 * math.pi * s / n_seg
        verts_list.append([cx + radius * math.cos(theta), cy + radius * math.sin(theta), cz])
        pin_list.append(True)

    # Intermediate dome rings (free).
    for r_idx in range(1, n_rings):
        phi = 0.5 * math.pi * (r_idx / n_rings)
        ring_r = radius * math.cos(phi)
        z_off = radius * math.sin(phi)
        for s in range(n_seg):
            theta = 2.0 * math.pi * s / n_seg
            verts_list.append([cx + ring_r * math.cos(theta), cy + ring_r * math.sin(theta), cz + z_off])
            pin_list.append(False)

    # Apex vertex (free).
    apex_id = len(verts_list)
    verts_list.append([cx, cy, cz + radius])
    pin_list.append(False)

    faces_list: list[list[int]] = []
    # Base disk triangles (outward normal -Z).
    for s in range(n_seg):
        s_next = (s + 1) % n_seg
        faces_list.append([0, 1 + s_next, 1 + s])

    # Dome side bands (outward normal +radial/+Z).
    for r_idx in range(n_rings - 1):
        row0 = 1 + r_idx * n_seg
        row1 = 1 + (r_idx + 1) * n_seg
        for s in range(n_seg):
            s_next = (s + 1) % n_seg
            faces_list.append([row0 + s, row0 + s_next, row1 + s_next])
            faces_list.append([row0 + s, row1 + s_next, row1 + s])

    # Apex cap triangles.
    top_row = 1 + (n_rings - 1) * n_seg
    for s in range(n_seg):
        s_next = (s + 1) % n_seg
        faces_list.append([top_row + s, top_row + s_next, apex_id])

    verts = np.asarray(verts_list, dtype=np.float32)
    faces = np.asarray(faces_list, dtype=np.int64)
    pins = np.asarray(pin_list, dtype=bool)
    return verts, faces, pins


@pytest.fixture(scope="module")
def procedural_bust_tets() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Multi-layer tetrahedral bust cage (cached per module for fast tests)."""
    s_verts, s_faces, s_pins = _make_hemisphere_bust_surface(radius=0.08, n_rings=6, n_seg=12)
    t_verts, t_tets = tetrahedralize_cage(s_verts, s_faces, edge_length_r=0.14)
    # Surface vertices at z == 0 (chest wall cap) are pinned.
    z_min = float(t_verts[:, 2].min())
    t_pins = (t_verts[:, 2] <= z_min + 1e-4)
    assert int(t_pins.sum()) >= 6
    assert len(t_tets) >= 120
    return t_verts.astype(np.float64), t_tets.astype(np.int64), t_pins


def _compute_rest_dm_and_vol(rest: np.ndarray, tets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r = np.asarray(rest, dtype=np.float64)
    v0 = r[tets[:, 0]]
    dm = np.stack((r[tets[:, 1]] - v0, r[tets[:, 2]] - v0, r[tets[:, 3]] - v0), axis=-1)
    vol = np.linalg.det(dm) / 6.0
    dm_inv = np.linalg.inv(dm)
    return dm_inv, vol


def _relative_l2_err(actual: np.ndarray, expected: np.ndarray, eps: float = 1e-12) -> float:
    a = np.asarray(actual, dtype=np.float64)
    b = np.asarray(expected, dtype=np.float64)
    return float(np.linalg.norm(a - b) / max(float(np.linalg.norm(b)), eps))


# ---------------------------------------------------------------------------
# OpenCL tet_grad_221.cl direct GPU harness (read-only on locked kernel)
# ---------------------------------------------------------------------------


@contextmanager
def _locked_opencl_import_context(*extra_dirs: Path):
    """Import from locked ``amd_opencl/runtime`` without mutating ``sys.path`` or writing ``__pycache__``."""
    prev_path = list(sys.path)
    prev_no_pyc = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        for d in reversed(extra_dirs):
            ds = str(d)
            if ds not in sys.path:
                sys.path.insert(0, ds)
        yield
    finally:
        sys.path[:] = prev_path
        sys.dont_write_bytecode = prev_no_pyc


def _find_opencl_gpu():
    """Return ``(cl_module, device_handle, device_info)`` or ``None`` if unavailable."""
    if os.name != "nt":
        return None
    rt_dir = REPO_ROOT / "amd_opencl" / "runtime"
    if not (rt_dir / "opencl_resident_fp32.py").is_file():
        return None
    try:
        with _locked_opencl_import_context(rt_dir):
            import opencl_resident_fp32 as cl

            devs = cl.devices()
    except (ImportError, OSError, RuntimeError):
        return None
    if not devs:
        return None
    return cl, devs[0][0], devs[0][1]


def _run_opencl_tet_grad_221(
    cl_mod: Any,
    device: Any,
    positions_f32: np.ndarray,
    tets_i32: np.ndarray,
    dm_inv_f32: np.ndarray,
    vol_eff_f32: np.ndarray,
    mu: float,
    lam: float,
) -> np.ndarray:
    """Execute the locked ``amd_opencl/runtime/resident_host/tet_grad_221.cl`` directly on GPU."""
    host_dir = REPO_ROOT / "amd_opencl" / "runtime" / "resident_host"
    with _locked_opencl_import_context(host_dir):
        import native_force

        # Strictly enforce SHA-256 lock on tet_grad_221.cl.
        src_bytes = native_force.read_source("tet_grad_221.cl", locked=True)
        n_verts = len(positions_f32)
        n_tets = len(tets_i32)
        off_i32, ix_i32 = native_force.graph_slots(tets_i32, n_verts)

    pos_b = np.ascontiguousarray(positions_f32, dtype="<f4").tobytes()
    tets_b = np.ascontiguousarray(tets_i32, dtype="<i4").tobytes()
    dm_b = np.ascontiguousarray(dm_inv_f32, dtype="<f4").tobytes()
    vol_b = np.ascontiguousarray(vol_eff_f32, dtype="<f4").tobytes()
    off_b = np.ascontiguousarray(off_i32, dtype="<i4").tobytes()
    ix_b = np.ascontiguousarray(ix_i32, dtype="<i4").tobytes()
    base_b = np.zeros((n_verts, 3), dtype="<f4").tobytes()

    resources: list[tuple[str, Any]] = []

    def made(label: str, fn: Any, *args: Any) -> Any:
        rc = cl_mod.i()
        val = fn(*args, C.byref(rc))
        cl_mod.ok(rc.value, label)
        if not val:
            raise RuntimeError(f"Null OpenCL {label}")
        resources.append((label, val))
        return val

    dev_ref = cl_mod.p(device)
    try:
        ctx = made("Context", cl_mod.mk_context, None, 1, C.byref(dev_ref), None, None)
        queue = made("CommandQueue", cl_mod.mk_queue, ctx, device, 0)

        def buf_from_bytes(raw: bytes) -> Any:
            arr = C.create_string_buffer(raw, len(raw))
            # CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR = 4 | 32 = 36
            return made("MemObject", cl_mod.mk_buffer, ctx, 4 | 32, len(raw), arr)

        b_pos = buf_from_bytes(pos_b)
        b_tets = buf_from_bytes(tets_b)
        b_dm = buf_from_bytes(dm_b)
        b_vol = buf_from_bytes(vol_b)
        b_off = buf_from_bytes(off_b)
        b_ix = buf_from_bytes(ix_b)
        b_base = buf_from_bytes(base_b)
        b_slots = made("MemObject", cl_mod.mk_buffer, ctx, 1, 12 * 4 * n_tets, None)
        b_out = made("MemObject", cl_mod.mk_buffer, ctx, 1, 12 * n_verts, None)

        src_p = C.c_char_p(src_bytes)
        src_len = cl_mod.n(len(src_bytes))
        prog = made("Program", cl_mod.mk_program, ctx, 1, C.byref(src_p), C.byref(src_len))
        opts = b"-cl-std=CL1.2 -cl-fp32-correctly-rounded-divide-sqrt"
        rc = cl_mod.build(prog, 1, C.byref(dev_ref), opts, None, None)
        if rc != 0:
            log_len = cl_mod.n()
            cl_mod.ok(cl_mod.program_log(prog, device, 0x1183, 0, None, C.byref(log_len)), "build log len")
            log_buf = C.create_string_buffer(max(1, log_len.value))
            cl_mod.ok(cl_mod.program_log(prog, device, 0x1183, log_len, log_buf, None), "build log")
            raise RuntimeError(f"OpenCL build failed ({rc}): {log_buf.value.decode(errors='replace')}")

        k_terms = made("Kernel", cl_mod.mk_kernel, prog, b"tet_terms")
        k_gather = made("Kernel", cl_mod.mk_kernel, prog, b"tet_gather")

        def set_args(kernel: Any, items: list[tuple[type, Any]]) -> None:
            for idx, (ctype, val) in enumerate(items):
                box = ctype(val)
                cl_mod.ok(cl_mod.set_arg(kernel, idx, C.sizeof(box), C.byref(box)), f"arg {idx}")

        set_args(
            k_terms,
            [
                (cl_mod.p, b_pos),
                (cl_mod.p, b_tets),
                (cl_mod.p, b_dm),
                (cl_mod.p, b_vol),
                (C.c_float, float(mu)),
                (C.c_float, float(lam)),
                (cl_mod.p, b_slots),
            ],
        )
        n_t_size = cl_mod.n(n_tets)
        cl_mod.ok(cl_mod.ndrange(queue, k_terms, 1, None, C.byref(n_t_size), None, 0, None, None), "tet_terms")

        set_args(
            k_gather,
            [
                (cl_mod.p, b_off),
                (cl_mod.p, b_ix),
                (cl_mod.p, b_slots),
                (cl_mod.p, b_base),
                (cl_mod.p, b_out),
            ],
        )
        n_v_size = cl_mod.n(n_verts)
        cl_mod.ok(cl_mod.ndrange(queue, k_gather, 1, None, C.byref(n_v_size), None, 0, None, None), "tet_gather")

        out_buf = (C.c_float * (3 * n_verts))()
        cl_mod.ok(
            cl_mod.read(queue, b_out, 1, 0, C.sizeof(out_buf), out_buf, 0, None, None),
            "read tet_gather output",
        )
        return np.ctypeslib.as_array(out_buf).reshape(n_verts, 3).copy()
    finally:
        for label, handle in reversed(resources):
            cl_mod.releases[label](handle)


# ---------------------------------------------------------------------------
# Part 1: Spike A — Mathematical & Cross-Backend Physics Parity
# ---------------------------------------------------------------------------


def test_lame_parameters_parity_and_missing_shift_17pct_error() -> None:
    """Verify shared ``lame_parameters`` matches ``TetMaterial.lame`` and catches missing shift."""
    e_pa, nu = 2800.0, 0.4
    mu, lam_snh = lame_parameters(e_pa, nu, lame_shift=True)
    mu_unshifted, lam_unshifted = lame_parameters(e_pa, nu, lame_shift=False)

    assert math.isclose(mu, 1000.0, rel_tol=1e-12)
    assert math.isclose(lam_unshifted, 4000.0, rel_tol=1e-12)
    assert math.isclose(lam_snh, 5000.0, rel_tol=1e-12)
    assert (mu, lam_snh) == TetMaterial(young_modulus=e_pa, poisson_ratio=nu, lame_shift=True).lame
    assert (mu_unshifted, lam_unshifted) == TetMaterial(
        young_modulus=e_pa, poisson_ratio=nu, lame_shift=False
    ).lame

    # Right-angled tet with 0.1 m edges, 10% uniaxial compression along X.
    rest = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.1]], dtype=np.float64)
    pos = rest.copy()
    pos[1, 0] = 0.09
    tets = np.array([[0, 1, 2, 3]], dtype=np.int64)
    dm_inv, vol = _compute_rest_dm_and_vol(rest, tets)

    for scale, expected_fx in ((0.5, -0.5), (1.0, -1.0), (2.0, -2.0)):
        s_arr = np.array([scale], dtype=np.float64)
        g_veff = compute_snh_tet_gradient_fp64(pos, rest, tets, dm_inv, vol, mu, lam_snh, stiffness_scale=s_arr)
        g_lame = compute_snh_tet_gradient_fp64(pos, rest, tets, dm_inv, vol, s_arr * mu, s_arr * lam_snh)
        g_noshift = compute_snh_tet_gradient_fp64(
            pos, rest, tets, dm_inv, vol, mu_unshifted, lam_unshifted, stiffness_scale=s_arr
        )
        assert math.isclose(g_veff[1, 0], expected_fx, rel_tol=1e-12)
        assert math.isclose(g_lame[1, 0], expected_fx, rel_tol=1e-12)
        # Missing Lamé shift produces exact 1/6 (~16.67%) under-prediction on compression.
        rel_shift_err = abs(g_noshift[1, 0] - g_veff[1, 0]) / abs(g_veff[1, 0])
        assert math.isclose(rel_shift_err, 1.0 / 6.0, rel_tol=1e-12)

    with pytest.raises(ValueError, match="young_modulus_pa"):
        lame_parameters(0.0, 0.4)
    with pytest.raises(ValueError, match="poisson_ratio"):
        lame_parameters(5000.0, 0.5)


@pytest.mark.parametrize("scale", [0.5, 1.0, 2.0, 3.5])
@pytest.mark.parametrize("deform", ["compression", "shear", "stretch"])
def test_snh_fp64_gradient_matches_central_finite_difference(scale: float, deform: str) -> None:
    """Self-verify FP64 analytical gradient against central finite differences of energy."""
    rest, tets, _ = _make_single_asymmetric_tet()
    pos = _deform_positions(rest, deform)
    dm_inv, vol = _compute_rest_dm_and_vol(rest, tets)
    mu, lam = lame_parameters(6000.0, 0.42, lame_shift=True)
    s_arr = np.array([scale], dtype=np.float64)

    grad_analytic = compute_snh_tet_gradient_fp64(pos, rest, tets, dm_inv, vol, mu, lam, stiffness_scale=s_arr)
    eps = 1e-7
    grad_fd = np.zeros_like(pos)
    for vi in range(len(pos)):
        for ax in range(3):
            p_plus = pos.copy()
            p_minus = pos.copy()
            p_plus[vi, ax] += eps
            p_minus[vi, ax] -= eps
            e_plus = compute_snh_tet_energy_fp64(p_plus, rest, tets, dm_inv, vol, mu, lam, stiffness_scale=s_arr)
            e_minus = compute_snh_tet_energy_fp64(p_minus, rest, tets, dm_inv, vol, mu, lam, stiffness_scale=s_arr)
            grad_fd[vi, ax] = (e_plus - e_minus) / (2.0 * eps)

    assert _relative_l2_err(grad_analytic, grad_fd) < 1e-9


@pytest.mark.parametrize("model_kind", ["single_tet", "two_tets", "cube", "bust"])
@pytest.mark.parametrize("deform", ["rotation", "compression", "shear", "stretch"])
def test_effective_volume_equals_independent_lame_fp64_and_fp32(
    model_kind: str,
    deform: str,
    procedural_bust_tets: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    """Spike A core theorem: ``V_eff = s_i * V_i`` == ``(s_i * mu, s_i * lam_SNH)`` across models."""
    if model_kind == "single_tet":
        rest, tets, _ = _make_single_asymmetric_tet()
        scales_list = [np.array([s], dtype=np.float64) for s in (0.5, 1.0, 2.0, 3.5)]
    elif model_kind == "two_tets":
        rest, tets, _ = _make_two_shared_face_tets()
        scales_list = [
            np.array([0.5, 3.5], dtype=np.float64),
            np.array([2.0, 0.5], dtype=np.float64),
        ]
    elif model_kind == "cube":
        rest, tets, _ = _make_cuboid_tets(nx=3, ny=3, nz=3, cell=0.03)
        palette = np.array([0.5, 1.0, 2.0, 3.5], dtype=np.float64)
        scales_list = [palette[np.arange(len(tets)) % len(palette)]]
    else:
        rest, tets, pins = procedural_bust_tets
        tf = compute_tissue_field(
            rest,
            tets,
            pins,
            base_young_pa=6000.0,
            base_density=950.0,
            config=TissueConfig(preset="ANATOMICAL_LAYERED"),
        )
        scales_list = [tf.tet_stiffness_scale.astype(np.float64)]

    pos = _deform_positions(rest, deform)
    dm_inv64, vol64 = _compute_rest_dm_and_vol(rest, tets)
    mu, lam = lame_parameters(6000.0, 0.42, lame_shift=True)

    # FP32 inputs mirroring real GPU solver precision.
    pos32 = pos.astype(np.float32)
    rest32 = rest.astype(np.float32)
    dm_inv32 = dm_inv64.astype(np.float32)
    vol32 = vol64.astype(np.float32)

    for s64 in scales_list:
        g_veff_64 = compute_snh_tet_gradient_fp64(pos, rest, tets, dm_inv64, vol64, mu, lam, stiffness_scale=s64)
        g_lame_64 = compute_snh_tet_gradient_fp64(pos, rest, tets, dm_inv64, vol64, s64 * mu, s64 * lam)

        s32 = s64.astype(np.float32)
        g_veff_32 = compute_snh_tet_gradient_fp64(
            pos32, rest32, tets, dm_inv32, vol32, np.float32(mu), np.float32(lam), stiffness_scale=s32
        )
        g_lame_32 = compute_snh_tet_gradient_fp64(
            pos32,
            rest32,
            tets,
            dm_inv32,
            vol32,
            (s32 * np.float32(mu)).astype(np.float32),
            (s32 * np.float32(lam)).astype(np.float32),
        )

        if deform == "rotation":
            # Rigid rotation has zero elastic energy/gradient for every stiffness scale.
            # On FP32 positions at world y=1.25 m with ~1.5 cm edges, position quantization
            # induces ~1e-5 strain (~2e-4 N); normalize by characteristic force E * V^(2/3).
            char_force = 6000.0 * (float(vol64.sum()) ** (2.0 / 3.0))
            assert float(np.max(np.abs(g_veff_64))) < 1e-11
            assert float(np.max(np.abs(g_lame_64))) < 1e-11
            assert float(np.max(np.abs(g_veff_32))) < max(1e-4, 1e-4 * char_force)
            assert float(np.max(np.abs(g_lame_32))) < max(1e-4, 1e-4 * char_force)
            assert float(np.max(np.abs(g_veff_32 - g_lame_32))) < 1e-5
        else:
            assert _relative_l2_err(g_veff_64, g_lame_64) < 1e-12
            assert _relative_l2_err(g_veff_32, g_lame_32) < 1e-5
            assert _relative_l2_err(g_veff_32, g_veff_64) < 1e-4


@pytest.mark.parametrize("scale", [0.5, 1.0, 2.0, 3.5])
def test_rest_jacobian_is_exactly_one_and_mass_density_stiffness_decoupled(scale: float) -> None:
    """Verify ``J == 1`` at rest, ``vertex_mass`` ignores stiffness, elastic grad ignores density."""
    rest, tets, pins = _make_cuboid_tets(nx=2, ny=2, nz=2, cell=0.04)
    n_tets = len(tets)

    def _build_model(stiff_s: float, dens_val: float):
        bundle = HybridModelBundle(
            cloth_rest=torch.empty((0, 3), dtype=torch.float32),
            cloth_faces=torch.empty((0, 3), dtype=torch.long),
            tet_rest=torch.from_numpy(rest.astype(np.float32)),
            tets=torch.from_numpy(tets.astype(np.int64)),
            tet_density=torch.full((n_tets,), dens_val, dtype=torch.float32),
            tet_stiffness_scale=torch.full((n_tets,), stiff_s, dtype=torch.float32),
            pin_mask=torch.from_numpy(pins),
        )
        return HybridModelBuilder(bundle).build(
            tet_material=TetMaterial(young_modulus=6000.0, poisson_ratio=0.42, lame_shift=True),
            config=PhysicsConfig(dt=1.0 / 150.0),
        )

    m_base = _build_model(1.0, 1000.0)
    m_scaled = _build_model(scale, 1000.0)
    m_dens_low = _build_model(scale, 920.0)
    m_dens_high = _build_model(scale, 1040.0)

    # 1. vertex_mass is strictly invariant to tet_stiffness_scale.
    assert torch.equal(m_base.vertex_mass, m_scaled.vertex_mass)
    # 2. vertex_mass scales linearly with tet_density and conserves total mass.
    expected_total_low = float(m_dens_low.tet_volume.double().sum()) * 920.0
    expected_total_high = float(m_dens_high.tet_volume.double().sum()) * 1040.0
    assert math.isclose(float(m_dens_low.vertex_mass.double().sum()), expected_total_low, rel_tol=1e-5)
    assert math.isclose(float(m_dens_high.vertex_mass.double().sum()), expected_total_high, rel_tol=1e-5)
    torch.testing.assert_close(m_dens_high.vertex_mass, m_dens_low.vertex_mass * (1040.0 / 920.0), rtol=1e-6, atol=1e-7)

    # 3. Rest J == det(Ds) / (6 * V_true) == 1.0 for every stiffness scale (true tet_volume is unscaled!).
    assert torch.equal(m_base.tet_volume, m_scaled.tet_volume)
    corners = m_scaled.rest[m_scaled.tets].double()
    j_rest = torch.linalg.det(corners[:, 1:] - corners[:, :1]) / (6.0 * m_scaled.tet_volume.double())
    torch.testing.assert_close(j_rest, torch.ones_like(j_rest), rtol=1e-6, atol=1e-6)

    # 4. Elastic gradient is strictly invariant to tet_density.
    pos = _deform_positions(rest, "shear")
    mu, lam = m_dens_low.tet_material.lame
    g_low = compute_snh_tet_gradient_fp64(
        pos,
        m_dens_low.rest.numpy(),
        m_dens_low.tets.numpy(),
        m_dens_low.tet_dm_inverse.numpy(),
        m_dens_low.tet_volume.numpy(),
        mu,
        lam,
        stiffness_scale=m_dens_low.tet_stiffness_scale.numpy(),
    )
    g_high = compute_snh_tet_gradient_fp64(
        pos,
        m_dens_high.rest.numpy(),
        m_dens_high.tets.numpy(),
        m_dens_high.tet_dm_inverse.numpy(),
        m_dens_high.tet_volume.numpy(),
        mu,
        lam,
        stiffness_scale=m_dens_high.tet_stiffness_scale.numpy(),
    )
    np.testing.assert_array_equal(g_low, g_high)


def test_opencl_tet_grad_221_kernel_locked_and_matches_fp64_reference(
    procedural_bust_tets: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    """Real AMD OpenCL ``tet_grad_221.cl`` vs FP64 reference (< 1e-4) across all 4 Spike A models."""
    # Always verify the locked kernel SHA-256 even on machines without an OpenCL GPU.
    host_dir = REPO_ROOT / "amd_opencl" / "runtime" / "resident_host"
    cl_path = host_dir / "tet_grad_221.cl"
    with _locked_opencl_import_context(host_dir):
        import native_force

        expected_lock_sha = native_force.LOCK["tet_grad_221.cl"]

    actual_sha = hashlib.sha256(cl_path.read_bytes()).hexdigest()
    assert actual_sha == expected_lock_sha

    gpu = _find_opencl_gpu()
    if gpu is None:
        pytest.skip("No local OpenCL GPU device detected for live tet_grad_221.cl parity check")

    cl_mod, dev_handle, _dev_info = gpu
    mu, lam = lame_parameters(6000.0, 0.42, lame_shift=True)

    rest_1, tets_1, _ = _make_single_asymmetric_tet()
    rest_2, tets_2, _ = _make_two_shared_face_tets()
    rest_c, tets_c, _ = _make_cuboid_tets(nx=3, ny=3, nz=3, cell=0.03)
    rest_b, tets_b, pins_b = procedural_bust_tets
    bust_field = compute_tissue_field(
        rest_b,
        tets_b,
        pins_b,
        base_young_pa=6000.0,
        base_density=950.0,
        config=TissueConfig(preset="ANATOMICAL_LAYERED"),
    )

    palette = np.array([0.5, 1.0, 2.0, 3.5], dtype=np.float64)
    cases = [
        ("single_tet", rest_1, tets_1, np.array([3.5], dtype=np.float64)),
        ("two_tets", rest_2, tets_2, np.array([0.5, 3.5], dtype=np.float64)),
        ("cube", rest_c, tets_c, palette[np.arange(len(tets_c)) % len(palette)]),
        ("bust", rest_b, tets_b, bust_field.tet_stiffness_scale.astype(np.float64)),
    ]

    for name, rest, tets, scales in cases:
        dm_inv64, vol64 = _compute_rest_dm_and_vol(rest, tets)
        dm_inv32 = dm_inv64.astype(np.float32)
        vol_eff32 = (vol64.astype(np.float32) * scales.astype(np.float32)).astype(np.float32)

        for deform in ("rotation", "compression", "shear", "stretch"):
            pos = _deform_positions(rest, deform)
            g_opencl = _run_opencl_tet_grad_221(
                cl_mod,
                dev_handle,
                pos.astype(np.float32),
                tets.astype(np.int32),
                dm_inv32,
                vol_eff32,
                mu,
                lam,
            )
            g_ref = compute_snh_tet_gradient_fp64(
                pos,
                rest,
                tets,
                dm_inv64,
                vol64,
                mu,
                lam,
                stiffness_scale=scales,
            )
            assert np.isfinite(g_opencl).all(), f"Non-finite OpenCL grad on {name}/{deform}"
            if deform == "rotation":
                char_force = 6000.0 * (float(vol64.sum()) ** (2.0 / 3.0))
                assert float(np.max(np.abs(g_opencl))) < max(1e-4, 1e-4 * char_force), (
                    f"Rotation drift on {name}: {float(np.max(np.abs(g_opencl))):.3e}"
                )
                g_ref_f32in = compute_snh_tet_gradient_fp64(
                    pos.astype(np.float32),
                    rest.astype(np.float32),
                    tets,
                    dm_inv32,
                    vol64.astype(np.float32),
                    np.float32(mu),
                    np.float32(lam),
                    stiffness_scale=scales.astype(np.float32),
                )
                assert float(np.max(np.abs(g_opencl - g_ref_f32in))) < max(2e-5, 1e-5 * char_force), (
                    f"OpenCL vs FP32-input ref drift on {name}/rotation"
                )
            else:
                rel_err = _relative_l2_err(g_opencl, g_ref)
                assert rel_err < 1e-4, f"OpenCL vs FP64 err={rel_err:.3e} on {name}/{deform}"


def test_upstream_tet_energy_volume_wp_and_gradient_parity() -> None:
    """Verify upstream ``TetEnergy._volume_wp / tet_volume == stiffness_scale`` when available."""
    checkout = os.getenv("NEDO_CPU_ROOT")
    if not checkout or not (Path(checkout) / "nedo" / "energy" / "tet.py").is_file():
        pytest.skip("Set NEDO_CPU_ROOT to a local upstream nedo checkout to verify TetEnergy._volume_wp")
    wp = pytest.importorskip("warp")
    import warnings

    from nedo_hybrid.cpu_reference import CpuRuntime, _CpuLauncher

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"(?s).*CUDA driver.*", category=UserWarning)
        wp.init()

    load = CpuRuntime._source(Path(checkout))
    tet_mod = load("energy.tet")

    rest, tets, pins = _make_two_shared_face_tets()
    scales = np.array([0.5, 3.5], dtype=np.float32)
    bundle = HybridModelBundle(
        cloth_rest=torch.empty((0, 3), dtype=torch.float32),
        cloth_faces=torch.empty((0, 3), dtype=torch.long),
        tet_rest=torch.from_numpy(rest.astype(np.float32)),
        tets=torch.from_numpy(tets.astype(np.int64)),
        tet_density=torch.tensor([920.0, 1040.0], dtype=torch.float32),
        tet_stiffness_scale=torch.from_numpy(scales),
        pin_mask=torch.from_numpy(pins),
    )
    model = HybridModelBuilder(bundle).build(
        tet_material=TetMaterial(young_modulus=6000.0, poisson_ratio=0.42, lame_shift=True),
        config=PhysicsConfig(dt=1.0 / 150.0),
    )

    class _ZeroBase:
        def __init__(self, m):
            self.model = m

        def gradient(self, x, *args, **kwargs):
            return torch.zeros_like(x)

    tet_energy = tet_mod.TetEnergy(_ZeroBase(model))
    tet_energy.launcher = _CpuLauncher()

    vol_wp = tet_energy._volume_wp.numpy()
    vol_true = model.tet_volume.numpy()
    np.testing.assert_allclose(vol_wp / vol_true, scales, rtol=1e-6, atol=1e-6)

    pos = _deform_positions(rest, "shear")
    g_upstream = tet_energy.gradient(torch.from_numpy(pos.astype(np.float32))).numpy()
    mu, lam = lame_parameters(6000.0, 0.42, lame_shift=True)
    dm_inv64, vol64 = _compute_rest_dm_and_vol(rest, tets)
    g_ref = compute_snh_tet_gradient_fp64(
        pos, rest, tets, dm_inv64, vol64, mu, lam, stiffness_scale=scales.astype(np.float64)
    )
    assert _relative_l2_err(g_upstream, g_ref) < 1e-4


# ---------------------------------------------------------------------------
# Part 2: M1 Anatomical Tissue Field Unit Tests
# ---------------------------------------------------------------------------


def test_uniform_preset_exact_backward_compatibility(
    procedural_bust_tets: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    """UNIFORM preset returns exact ones and exact base_density with zero drift."""
    verts, tets, pins = procedural_bust_tets
    res = compute_tissue_field(
        verts,
        tets,
        pins,
        base_young_pa=5000.0,
        base_density=950.0,
        config=TissueConfig(preset="UNIFORM"),
    )
    assert res.preset == "UNIFORM"
    assert res.tet_stiffness_scale.dtype == np.float32
    assert res.tet_density.dtype == np.float32
    np.testing.assert_array_equal(res.tet_stiffness_scale, np.ones(len(tets), dtype=np.float32))
    np.testing.assert_array_equal(res.tet_density, np.full(len(tets), 950.0, dtype=np.float32))
    assert res.min_scale == 1.0 and res.max_scale == 1.0 and res.vol_mean_scale == 1.0
    assert res.max_adj_ratio == 1.0


@pytest.mark.parametrize("preset_name", TISSUE_PRESET_NAMES)
def test_all_presets_bounds_volume_normalization_and_mass_conservation(
    preset_name: str,
    procedural_bust_tets: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    """All 4 presets respect contrast caps, neighbor jump caps, vol-mean=1, and mass conservation."""
    verts, tets, pins = procedural_bust_tets
    base_density = 980.0
    cfg = TissueConfig(preset=preset_name)
    res1 = compute_tissue_field(verts, tets, pins, base_young_pa=5500.0, base_density=base_density, config=cfg)
    res2 = compute_tissue_field(verts, tets, pins, base_young_pa=5500.0, base_density=base_density, config=cfg)

    # Strictly deterministic bit-for-bit.
    np.testing.assert_array_equal(res1.tet_stiffness_scale, res2.tet_stiffness_scale)
    np.testing.assert_array_equal(res1.tet_density, res2.tet_density)

    spec = TISSUE_PRESETS[preset_name]
    assert np.isfinite(res1.tet_stiffness_scale).all()
    assert np.isfinite(res1.tet_density).all()
    assert res1.min_scale >= spec.s_min - 1e-6
    assert res1.max_scale <= spec.s_max + 1e-6
    assert res1.max_scale / res1.min_scale <= 8.0 + 1e-5
    assert abs(res1.vol_mean_scale - 1.0) < 1e-4
    assert res1.max_adj_ratio <= MAX_ADJACENT_STIFFNESS_RATIO + 1e-4

    # Density strictly inside [920, 1060] and total cage mass strictly preserved.
    assert res1.min_density >= DENSITY_MIN_KG_M3 - 1e-3
    assert res1.max_density <= DENSITY_MAX_KG_M3 + 1e-3
    _, vols = _compute_rest_dm_and_vol(verts, tets)
    total_mass = float(np.dot(vols, res1.tet_density.astype(np.float64)))
    expected_mass = float(vols.sum()) * base_density
    assert math.isclose(total_mass, expected_mass, rel_tol=1e-5)


def test_anatomical_layered_spatial_structure_and_slider_monotonicity(
    procedural_bust_tets: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    """Verify anatomical ordering (base/core firmer than fat; upper > lower) & slider response."""
    verts, tets, pins = procedural_bust_tets
    res = compute_tissue_field(
        verts,
        tets,
        pins,
        base_young_pa=5000.0,
        base_density=960.0,
        config=TissueConfig(preset="ANATOMICAL_LAYERED"),
    )
    assert res.coarse_attenuation > 0.90, f"Expected fine bust mesh, got att={res.coarse_attenuation}"
    assert res.max_scale / res.min_scale > 1.8

    s = res.tet_stiffness_scale
    rho = res.tet_density
    base_mask = res.field_B > 0.5
    fat_mask = (res.field_A > 0.5) & (res.field_B < 0.2)
    core_mask = (res.field_C > 0.4) & (res.field_B < 0.2)

    assert int(base_mask.sum()) > 5
    assert int(fat_mask.sum()) > 5
    assert int(core_mask.sum()) > 5

    assert float(s[base_mask].mean()) > float(s[fat_mask].mean()) * 1.4
    assert float(s[core_mask].mean()) > float(s[fat_mask].mean()) * 1.15
    assert float(rho[base_mask].mean()) > float(rho[fat_mask].mean())
    assert float(rho[core_mask].mean()) > float(rho[fat_mask].mean())

    # Slider monotonicity: raising surface_softness lowers fat/core ratio.
    r_surf_lo = compute_tissue_field(
        verts, tets, pins, base_young_pa=5000.0, base_density=960.0,
        config=TissueConfig(preset="ANATOMICAL_LAYERED", surface_softness=0.0),
    )
    r_surf_hi = compute_tissue_field(
        verts, tets, pins, base_young_pa=5000.0, base_density=960.0,
        config=TissueConfig(preset="ANATOMICAL_LAYERED", surface_softness=1.0),
    )
    ratio_lo = float(r_surf_lo.tet_stiffness_scale[fat_mask].mean() / r_surf_lo.tet_stiffness_scale[core_mask].mean())
    ratio_hi = float(r_surf_hi.tet_stiffness_scale[fat_mask].mean() / r_surf_hi.tet_stiffness_scale[core_mask].mean())
    assert ratio_hi < ratio_lo

    # Raising core_firmness raises core/fat ratio.
    r_core_lo = compute_tissue_field(
        verts, tets, pins, base_young_pa=5000.0, base_density=960.0,
        config=TissueConfig(preset="ANATOMICAL_LAYERED", core_firmness=0.0),
    )
    r_core_hi = compute_tissue_field(
        verts, tets, pins, base_young_pa=5000.0, base_density=960.0,
        config=TissueConfig(preset="ANATOMICAL_LAYERED", core_firmness=1.0),
    )
    c_ratio_lo = float(r_core_lo.tet_stiffness_scale[core_mask].mean() / r_core_lo.tet_stiffness_scale[fat_mask].mean())
    c_ratio_hi = float(r_core_hi.tet_stiffness_scale[core_mask].mean() / r_core_hi.tet_stiffness_scale[fat_mask].mean())
    assert c_ratio_hi > c_ratio_lo

    # Raising upper_support stiffens upper zone relative to lower zone.
    upper_mask = res.field_U > 0.35
    lower_mask = (res.field_U < 0.05) & (res.field_B < 0.2)
    assert int(upper_mask.sum()) > 5 and int(lower_mask.sum()) > 5
    r_up_lo = compute_tissue_field(
        verts, tets, pins, base_young_pa=5000.0, base_density=960.0,
        config=TissueConfig(preset="ANATOMICAL_LAYERED", upper_support=0.0),
    )
    r_up_hi = compute_tissue_field(
        verts, tets, pins, base_young_pa=5000.0, base_density=960.0,
        config=TissueConfig(preset="ANATOMICAL_LAYERED", upper_support=1.0),
    )
    u_ratio_lo = float(r_up_lo.tet_stiffness_scale[upper_mask].mean() / r_up_lo.tet_stiffness_scale[lower_mask].mean())
    u_ratio_hi = float(r_up_hi.tet_stiffness_scale[upper_mask].mean() / r_up_hi.tet_stiffness_scale[lower_mask].mean())
    assert u_ratio_hi > u_ratio_lo

    # Extreme advanced sliders remain strictly inside [0.35, 3.5] (<= 10:1) & vol-normalized.
    r_ext = compute_tissue_field(
        verts, tets, pins, base_young_pa=5000.0, base_density=960.0,
        config=TissueConfig(preset="ATHLETIC_FIRM", surface_softness=1.0, core_firmness=1.0, upper_support=1.0),
    )
    assert r_ext.min_scale >= ADVANCED_MIN_SCALE - 1e-6
    assert r_ext.max_scale <= ADVANCED_MAX_SCALE + 1e-6
    assert r_ext.max_scale / r_ext.min_scale <= 10.0 + 1e-5
    assert abs(r_ext.vol_mean_scale - 1.0) < 1e-4
    assert r_ext.max_adj_ratio <= MAX_ADJACENT_STIFFNESS_RATIO + 1e-4


@pytest.mark.parametrize("preset", ["NATURAL_SOFT", "ANATOMICAL_LAYERED", "ATHLETIC_FIRM"])
def test_long_cage_has_radial_core_and_local_pin_transition(preset: str) -> None:
    """A long cage must still have a core well away from its pinned end."""
    verts, tets, pins = _make_cuboid_tets(nx=5, ny=5, nz=15, cell=0.006)
    result = compute_tissue_field(
        verts, tets, pins, base_young_pa=8000.0, base_density=950.0,
        config=TissueConfig(preset=preset),
    )
    centers = verts[tets].mean(axis=1) / verts.max(axis=0)
    axial = centers[:, 2]
    radial = np.abs(centers[:, :2] - 0.5).max(axis=1)
    middle = (axial > 0.3) & (axial < 0.8)
    inside = middle & (radial < 0.15)
    outside = middle & (radial > 0.4)
    assert result.field_B[axial > 0.2].max() == 0.0
    assert np.median(result.field_C[inside]) > 0.9
    assert np.median(result.field_A[outside]) > 0.6
    scale = result.tet_stiffness_scale
    assert np.median(scale[inside]) > 1.20 * np.median(scale[outside])
    bands = [np.median(scale[(axial >= lo) & (axial < lo + 0.2)]) for lo in np.arange(0, 1, 0.2)]
    assert max(bands) / min(bands) < 1.5
    assert abs(result.vol_mean_scale - 1.0) < 1e-5


def test_coarse_mesh_attenuation_and_rotation_invariance(
    procedural_bust_tets: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    """Coarse cages smoothly attenuate contrast; rotating rest pose + up_axis preserves fields."""
    # Coarse 1x1x1 cube (6 tets, < 1 interior layer) vs fine procedural bust.
    v_coarse, t_coarse, p_coarse = _make_cuboid_tets(nx=1, ny=1, nz=1, cell=0.06)
    r_coarse = compute_tissue_field(
        v_coarse, t_coarse, p_coarse, base_young_pa=5000.0, base_density=950.0,
        config=TissueConfig(preset="ANATOMICAL_LAYERED"),
    )
    v_fine, t_fine, p_fine = procedural_bust_tets
    r_fine = compute_tissue_field(
        v_fine, t_fine, p_fine, base_young_pa=5000.0, base_density=950.0,
        config=TissueConfig(preset="ANATOMICAL_LAYERED"),
    )
    assert r_coarse.coarse_attenuation < 0.25
    assert r_fine.coarse_attenuation > 0.90
    assert (r_coarse.max_scale / r_coarse.min_scale) < (r_fine.max_scale / r_fine.min_scale)
    assert abs(r_coarse.vol_mean_scale - 1.0) < 1e-4

    # Rigid rotation invariance of rest material coordinates.
    rot = _rodrigues_rotation((0.5, 0.3, -0.8), 1.47)
    v_rot = v_fine @ rot.T + np.array([1.2, -0.7, 0.4])
    up_rot = tuple((rot @ np.array([0.0, 1.0, 0.0])).tolist())
    r_rot = compute_tissue_field(
        v_rot,
        t_fine,
        p_fine,
        base_young_pa=5000.0,
        base_density=950.0,
        config=TissueConfig(preset="ANATOMICAL_LAYERED", up_axis=up_rot),
    )
    np.testing.assert_allclose(r_rot.tet_stiffness_scale, r_fine.tet_stiffness_scale, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(r_rot.tet_density, r_fine.tet_density, rtol=1e-5, atol=1e-4)


def test_tissue_field_edge_cases_and_config_parsing() -> None:
    """Edge cases: no pins, isolated pin, exotic base_density, null JSON fields, validation errors."""
    v_cube, t_cube, _ = _make_cuboid_tets(nx=2, ny=2, nz=2, cell=0.04)

    # Zero pins -> B_i == 0, still finite and normalized.
    r_nopin = compute_tissue_field(
        v_cube, t_cube, np.zeros(len(v_cube), dtype=bool),
        base_young_pa=5000.0, base_density=950.0,
        config=TissueConfig(preset="ANATOMICAL_LAYERED"),
    )
    assert float(r_nopin.field_B.max()) == 0.0
    assert abs(r_nopin.vol_mean_scale - 1.0) < 1e-4

    # Single isolated pin -> fallback base selection keeps S_free non-empty and finite.
    one_pin = np.zeros(len(v_cube), dtype=bool)
    one_pin[0] = True
    r_onepin = compute_tissue_field(
        v_cube, t_cube, one_pin,
        base_young_pa=5000.0, base_density=950.0,
        config=TissueConfig(preset="NATURAL_SOFT"),
    )
    assert np.isfinite(r_onepin.tet_stiffness_scale).all()
    assert abs(r_onepin.vol_mean_scale - 1.0) < 1e-4

    # Exotic base_density outside [920, 1060] still strictly conserves total cage mass.
    _, vols = _compute_rest_dm_and_vol(v_cube, t_cube)
    for exotic_rho in (650.0, 1300.0):
        r_ex = compute_tissue_field(
            v_cube, t_cube, v_cube[:, 2] <= 1e-9,
            base_young_pa=5000.0, base_density=exotic_rho,
            config=TissueConfig(preset="ANATOMICAL_LAYERED"),
        )
        assert math.isclose(
            float(np.dot(vols, r_ex.tet_density.astype(np.float64))),
            float(vols.sum()) * exotic_rho,
            rel_tol=1e-5,
        )

    # parse_tissue_config handles None values & case-insensitive preset names.
    assert parse_tissue_config(None) == TissueConfig()
    assert parse_tissue_config(
        {
            "tissue_preset": None,
            "tissue_surface_softness": None,
            "tissue_core_firmness": None,
            "tissue_upper_support": None,
            "tissue_up_axis": None,
        }
    ) == TissueConfig()
    parsed = parse_tissue_config(
        {
            "tissue_preset": "anatomical_layered",
            "tissue_surface_softness": 0.8,
            "tissue_core_firmness": 0.4,
            "tissue_upper_support": 0.5,
            "tissue_up_axis": [0.0, 2.0, 0.0],
        }
    )
    assert parsed.preset == "ANATOMICAL_LAYERED"
    assert parsed.up_axis == (0.0, 1.0, 0.0)

    with pytest.raises(ValueError, match="Unknown tissue preset"):
        TissueConfig(preset="BOGUS_PRESET")
    with pytest.raises(ValueError, match="surface_softness"):
        TissueConfig(preset="NATURAL_SOFT", surface_softness=1.5)
    with pytest.raises(ValueError, match="up_axis"):
        TissueConfig(preset="NATURAL_SOFT", up_axis=(0.0, 0.0, 0.0))


# ---------------------------------------------------------------------------
# Part 3: runner.py Integration & E2E Tests
# ---------------------------------------------------------------------------


def _build_soft_only_job(
    inbox_dir: Path,
    job_id: str,
    *,
    num_frames: int = 4,
    soft_items_override: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Create a valid self-contained soft-body job directory for ``runner.py`` E2E testing."""
    inbox_dir.mkdir(parents=True, exist_ok=True)

    # Flat chest-wall collider plane behind z = -0.01 (clearance > 3.5 mm from cage at z >= 0).
    body_verts = np.array(
        [
            [-0.4, 0.9, -0.012],
            [0.4, 0.9, -0.012],
            [0.4, 1.6, -0.012],
            [-0.4, 1.6, -0.012],
        ],
        dtype=np.float32,
    )
    body_faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    body_frames = np.repeat(body_verts[None, :, :], num_frames, axis=0)
    # Gentle vertical body bob across frames.
    for f in range(num_frames):
        body_frames[f, :, 1] += 0.004 * math.sin(2.0 * math.pi * f / max(num_frames, 1))

    cage0_v, cage0_f, cage0_p = _make_hemisphere_bust_surface(radius=0.075, n_rings=5, n_seg=10, center=(0.09, 1.25, 0.0))
    cage1_v, cage1_f, cage1_p = _make_hemisphere_bust_surface(radius=0.075, n_rings=5, n_seg=10, center=(-0.09, 1.25, 0.0))

    cages = [
        (0, "Bust_L", cage0_v, cage0_f, cage0_p, 6000.0, 950.0),
        (1, "Bust_R", cage1_v, cage1_f, cage1_p, 9000.0, 980.0),
    ]
    n_cages = len(soft_items_override) if soft_items_override is not None else 1

    arrays: dict[str, np.ndarray] = {
        "body_frames": body_frames,
        "body_faces": body_faces,
    }
    soft_cfgs: list[dict[str, Any]] = []
    for j in range(n_cages):
        idx, name, cv, cf, cp, ym, rho = cages[j]
        # Target body mesh vertices: copy cage surface vertices for clean skinning.
        tgt_frames = np.repeat(cv[None, :, :], num_frames, axis=0)
        tgt_weights = np.ones(len(cv), dtype=np.float32)
        tgt_inv_world = np.repeat(np.eye(4, dtype=np.float32)[None, :, :], num_frames, axis=0)
        arrays[f"soft_{idx}_cage_rest"] = cv
        arrays[f"soft_{idx}_cage_faces"] = cf
        arrays[f"soft_{idx}_pin_mask"] = cp
        arrays[f"soft_{idx}_target_frames"] = tgt_frames
        arrays[f"soft_{idx}_target_weights"] = tgt_weights
        arrays[f"soft_{idx}_target_inv_world"] = tgt_inv_world
        item: dict[str, Any] = {
            "index": idx,
            "cage_name": name,
            "target_body_name": f"Body_{idx}",
            "output_pc2": f"soft_{idx}_body.pc2",
            "young_modulus": ym,
            "density": rho,
            "min_normal_offset": 0.0035,
        }
        if soft_items_override is not None:
            item.update(soft_items_override[j])
        soft_cfgs.append(item)

    config: dict[str, Any] = {
        "schema_version": 1,
        "job_id": job_id,
        "num_frames": num_frames,
        "fps": 30.0,
        "cloths": [],
        "softs": soft_cfgs,
        "solver": {
            "substeps": 4,
            "iterations": 30,
            "global_poisson": 0.42,
            "global_friction": 0.6,
            "pre_roll_seconds": 0.0,
        },
    }
    save_job_npz(inbox_dir / "job.npz", arrays, config)
    write_manifest(inbox_dir, ["job.npz"], job_id=job_id, version=1)
    return config, arrays


def test_runner_build_bundle_and_mock_e2e_anatomical_vs_uniform(tmp_path: Path) -> None:
    """E2E check of ``runner.py`` bundle assembly, multi-cage scaling, and metrics contract."""
    # 1. UNIFORM multi-cage baseline (v0.6.2 parity).
    inbox_u = tmp_path / "job_uniform"
    cfg_u, arr_u = _build_soft_only_job(
        inbox_u,
        "job_uniform",
        soft_items_override=[{}, {"tissue_preset": "UNIFORM"}],
    )
    cloths_u, softs_u, nc_u, nt_u = _prepare_job_meshes(cfg_u, arr_u, tmp_path / "prep_u", None)
    # UNIFORM short-circuits tissue_field computation to None (zero wasted work on v0.6.2 path).
    assert softs_u[0].tissue_field is None
    assert softs_u[1].tissue_field is None
    bundle_u, base_young_u = _build_hybrid_bundle_torch(cloths_u, softs_u, nc_u, nt_u, torch.device("cpu"))
    assert base_young_u == 6000.0
    n0 = len(softs_u[0].tet_result.tets)
    n1 = len(softs_u[1].tet_result.tets)
    np.testing.assert_array_equal(bundle_u.tet_stiffness_scale[:n0].numpy(), np.ones(n0, dtype=np.float32))
    np.testing.assert_allclose(bundle_u.tet_stiffness_scale[n0:].numpy(), np.full(n1, 1.5, dtype=np.float32), rtol=1e-6)
    np.testing.assert_array_equal(bundle_u.tet_density[:n0].numpy(), np.full(n0, 950.0, dtype=np.float32))
    np.testing.assert_array_equal(bundle_u.tet_density[n0:].numpy(), np.full(n1, 980.0, dtype=np.float32))

    out_u = tmp_path / "out_uniform"
    res_u = run_job_dir(inbox_u, out_u, mock_solve=True)
    assert res_u["state"] == "done"
    metrics_u = json.loads((out_u / "metrics.json").read_text(encoding="utf-8"))
    # UNIFORM preserves v0.6.2 metrics contract with no extra tissue_fields key.
    assert "tissue_fields" not in metrics_u

    # 2. ANATOMICAL_LAYERED multi-cage with distinct Young's moduli (6000 Pa & 9000 Pa).
    inbox_l = tmp_path / "job_layered"
    cfg_l, arr_l = _build_soft_only_job(
        inbox_l,
        "job_layered",
        soft_items_override=[
            {"tissue_preset": "ANATOMICAL_LAYERED", "tissue_surface_softness": 0.65},
            {"tissue_preset": "ATHLETIC_FIRM", "tissue_upper_support": 0.55},
        ],
    )
    cloths_l, softs_l, nc_l, nt_l = _prepare_job_meshes(cfg_l, arr_l, tmp_path / "prep_l", None)
    bundle_l, base_young_l = _build_hybrid_bundle_torch(cloths_l, softs_l, nc_l, nt_l, torch.device("cpu"))
    assert base_young_l == 6000.0

    # Verify per-cage volume-weighted mean stiffness preserves user kPa (1.0x for 6kPa, 1.5x for 9kPa)
    # and per-cage total mass matches UNIFORM identically.
    model_u = HybridModelBuilder(bundle_u).build(tet_material=TetMaterial(young_modulus=base_young_u, poisson_ratio=0.42))
    model_l = HybridModelBuilder(bundle_l).build(tet_material=TetMaterial(young_modulus=base_young_l, poisson_ratio=0.42))

    assert float(bundle_l.tet_stiffness_scale[:n0].std()) > 0.05
    assert float(bundle_l.tet_stiffness_scale[n0:].std()) > 0.05

    vols_0 = model_l.tet_volume[:n0].double().numpy()
    vols_1 = model_l.tet_volume[n0:].double().numpy()
    s0 = model_l.tet_stiffness_scale[:n0].double().numpy()
    s1 = model_l.tet_stiffness_scale[n0:].double().numpy()
    assert math.isclose(float(np.dot(vols_0, s0) / vols_0.sum()), 1.0, rel_tol=1e-4)
    assert math.isclose(float(np.dot(vols_1, s1) / vols_1.sum()), 1.5, rel_tol=1e-4)

    # Total mass across both cages strictly preserved!
    assert math.isclose(
        float(model_l.vertex_mass.double().sum()),
        float(model_u.vertex_mass.double().sum()),
        rel_tol=1e-5,
    )

    # Full mock_solve E2E run publishes valid PC2 + manifest + tissue_fields diagnostics.
    out_l = tmp_path / "out_layered"
    res_l = run_job_dir(inbox_l, out_l, mock_solve=True)
    assert res_l["state"] == "done"
    verify_manifest(out_l)
    metrics_l = json.loads((out_l / "metrics.json").read_text(encoding="utf-8"))
    assert "tissue_fields" in metrics_l
    assert metrics_l["tissue_fields"]["0"]["preset"] == "ANATOMICAL_LAYERED"
    assert metrics_l["tissue_fields"]["1"]["preset"] == "ATHLETIC_FIRM"
    assert abs(metrics_l["tissue_fields"]["0"]["vol_mean_scale"] - 1.0) < 1e-4
    _, frames_0 = read_pc2(out_l / "soft_0_body.pc2")
    assert frames_0.shape[0] == 4 and np.isfinite(frames_0).all()

    # Checkpoint metadata stays identical to v0.6.2 for UNIFORM and records fingerprint for non-UNIFORM.
    assert _build_tissue_ckpt_meta(softs_u) == {}
    ckpt_l = _build_tissue_ckpt_meta(softs_l)
    assert ckpt_l["lame_shift"] is True
    assert len(ckpt_l["tissue_fields"]) == 2
    assert ckpt_l["tissue_fields"][0]["config"]["preset"] == "ANATOMICAL_LAYERED"
    assert len(ckpt_l["tissue_fields"][0]["scale_sha256"]) == 64
    assert len(ckpt_l["tissue_fields"][0]["density_sha256"]) == 64

    # Reorder permutation works cleanly with heterogeneous scale and density arrays.
    perm, inv_perm = reorder_hybrid(bundle_l)
    assert len(perm) == len(inv_perm) == nt_l


def test_morton_reorder_preserves_per_tet_tissue_alignment(
    procedural_bust_tets: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    """``reorder_hybrid`` preserves exact per-tet ``tet_stiffness_scale`` / ``tet_density`` & ``vertex_mass``."""
    verts, tets, pins = procedural_bust_tets
    tf = compute_tissue_field(
        verts,
        tets,
        pins,
        base_young_pa=6000.0,
        base_density=960.0,
        config=TissueConfig(preset="ANATOMICAL_LAYERED"),
    )

    def _make_bundle():
        return HybridModelBundle(
            cloth_rest=torch.empty((0, 3), dtype=torch.float32),
            cloth_faces=torch.empty((0, 3), dtype=torch.long),
            tet_rest=torch.from_numpy(verts.astype(np.float32)),
            tets=torch.from_numpy(tets.astype(np.int64)),
            tet_density=torch.from_numpy(tf.tet_density.copy()),
            tet_stiffness_scale=torch.from_numpy(tf.tet_stiffness_scale.copy()),
            pin_mask=torch.from_numpy(pins.copy()),
        )

    b_orig = _make_bundle()
    m_orig = HybridModelBuilder(b_orig).build(
        tet_material=TetMaterial(young_modulus=6000.0, poisson_ratio=0.42, lame_shift=True),
    )

    b_reord = _make_bundle()
    perm, inv_perm = reorder_hybrid(b_reord)
    m_reord = HybridModelBuilder(b_reord).build(
        tet_material=TetMaterial(young_modulus=6000.0, poisson_ratio=0.42, lame_shift=True),
    )

    # 1. Vertex mass matches perm exactly.
    torch.testing.assert_close(m_reord.vertex_mass, m_orig.vertex_mass[perm], rtol=1e-6, atol=1e-7)

    # 2. Every reordered tet maps back to its exact original vertex tuple, scale, density, and volume.
    orig_tets = m_orig.tets.numpy()
    reord_tets_mapped_to_orig = perm.numpy()[m_reord.tets.numpy()]
    orig_map = {tuple(sorted(row.tolist())): i for i, row in enumerate(orig_tets)}
    assert len(orig_map) == len(orig_tets)

    reord_scale = m_reord.tet_stiffness_scale.numpy()
    reord_vol = m_reord.tet_volume.numpy()
    reord_dens = b_reord.tet_density.numpy()
    orig_scale = m_orig.tet_stiffness_scale.numpy()
    orig_vol = m_orig.tet_volume.numpy()
    orig_dens = b_orig.tet_density.numpy()

    for j, row in enumerate(reord_tets_mapped_to_orig):
        orig_idx = orig_map[tuple(sorted(row.tolist()))]
        assert reord_scale[j] == orig_scale[orig_idx]
        assert reord_dens[j] == orig_dens[orig_idx]
        assert math.isclose(float(reord_vol[j]), float(orig_vol[orig_idx]), rel_tol=1e-5)

    # 3. Deformed SNH gradient on reordered model equals original gradient permuted by perm!
    pos_orig = _deform_positions(verts, "shear")
    pos_reord = pos_orig[perm.numpy()]
    mu, lam = m_orig.tet_material.lame
    g_orig = compute_snh_tet_gradient_fp64(
        pos_orig,
        m_orig.rest.numpy(),
        m_orig.tets.numpy(),
        m_orig.tet_dm_inverse.numpy(),
        m_orig.tet_volume.numpy(),
        mu,
        lam,
        stiffness_scale=m_orig.tet_stiffness_scale.numpy(),
    )
    g_reord = compute_snh_tet_gradient_fp64(
        pos_reord,
        m_reord.rest.numpy(),
        m_reord.tets.numpy(),
        m_reord.tet_dm_inverse.numpy(),
        m_reord.tet_volume.numpy(),
        mu,
        lam,
        stiffness_scale=m_reord.tet_stiffness_scale.numpy(),
    )
    assert _relative_l2_err(g_reord, g_orig[perm.numpy()]) < 1e-6


def test_flat_and_unpinned_cage_so3_rotation_invariance() -> None:
    """``char_len``, ``tet_stiffness_scale``, and ``tet_density`` stay SO(3)-invariant on flat & unpinned cages."""
    # Flat slab (8x wider in X/Y than Z) where world AABB diagonal changes strongly under 3D rotation!
    verts, tets, pins = _make_cuboid_tets(nx=4, ny=4, nz=1, cell=0.04)
    verts[:, 2] *= 0.25  # Flatten Z so 0.25 * extent dominates p95_db.

    rot = _rodrigues_rotation((0.58, -0.49, 0.65), 0.93)
    v_rot = verts @ rot.T + np.array([-0.3, 1.1, 0.5])
    up0 = (0.0, 1.0, 0.0)
    up_rot = tuple((rot @ np.array(up0)).tolist())

    for pin_mask in (pins, np.zeros(len(verts), dtype=bool)):
        r0 = compute_tissue_field(
            verts, tets, pin_mask, base_young_pa=5000.0, base_density=950.0,
            config=TissueConfig(preset="ANATOMICAL_LAYERED", up_axis=up0),
        )
        r1 = compute_tissue_field(
            v_rot, tets, pin_mask, base_young_pa=5000.0, base_density=950.0,
            config=TissueConfig(preset="ANATOMICAL_LAYERED", up_axis=up_rot),
        )
        assert math.isclose(r0.characteristic_length, r1.characteristic_length, rel_tol=1e-10)
        np.testing.assert_allclose(r1.tet_stiffness_scale, r0.tet_stiffness_scale, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(r1.tet_density, r0.tet_density, rtol=1e-5, atol=1e-4)


def test_bvh_nearest_triangle_distance_matches_bruteforce(
    procedural_bust_tets: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    """Exact triangle BVH matches brute-force point-to-triangle distance to ``< 1e-13``."""
    from nedo_hybrid.tissue_field import _nearest_triangle_distances, _point_to_triangles_dist2_single

    verts, tets, _ = procedural_bust_tets
    bfaces = extract_tet_boundary_faces(tets)
    assert len(bfaces) > 32
    queries = verts[tets].mean(axis=1)

    d_bvh = _nearest_triangle_distances(queries, verts, bfaces)
    a = verts[bfaces[:, 0]]
    b = verts[bfaces[:, 1]]
    c = verts[bfaces[:, 2]]
    d_brute = np.array(
        [math.sqrt(max(float(np.min(_point_to_triangles_dist2_single(p, a, b, c))), 0.0)) for p in queries],
        dtype=np.float64,
    )
    np.testing.assert_allclose(d_bvh, d_brute, rtol=1e-13, atol=1e-13)


def test_snh_fp64_rejects_mismatched_stiffness_scale_shape() -> None:
    """Validate ``stiffness_scale`` shape BEFORE multiplying so ``(T, 1)`` never broadcasts to ``(T, T)``."""
    rest, tets, _ = _make_two_shared_face_tets()
    pos = _deform_positions(rest, "shear")
    dm_inv, vol = _compute_rest_dm_and_vol(rest, tets)
    mu, lam = lame_parameters(6000.0, 0.42, lame_shift=True)
    bad_scale = np.array([[0.5], [2.0]], dtype=np.float64)  # shape (2, 1), NOT (2,)

    with pytest.raises(ValueError, match="stiffness_scale must have shape"):
        compute_snh_tet_energy_fp64(pos, rest, tets, dm_inv, vol, mu, lam, stiffness_scale=bad_scale)
    with pytest.raises(ValueError, match="stiffness_scale must have shape"):
        compute_snh_tet_gradient_fp64(pos, rest, tets, dm_inv, vol, mu, lam, stiffness_scale=bad_scale)
    with pytest.raises(ValueError, match="mu must be a scalar"):
        compute_snh_tet_gradient_fp64(pos, rest, tets, dm_inv, vol, bad_scale, lam)
    with pytest.raises(ValueError, match="lam must be a scalar"):
        compute_snh_tet_energy_fp64(pos, rest, tets, dm_inv, vol, mu, bad_scale)


def test_bvh_nearest_triangle_distance_without_scipy_matches_bruteforce(
    monkeypatch: pytest.MonkeyPatch,
    procedural_bust_tets: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    """No-SciPy BVH leaf-descent path matches exact brute-force distance (< 1e-13) with zero O(T*F) broadcast."""
    import nedo_hybrid.tissue_field as tf_mod

    monkeypatch.setattr(tf_mod, "_cKDTree", None)
    verts, tets, _ = procedural_bust_tets
    bfaces = extract_tet_boundary_faces(tets)
    assert len(bfaces) > 32
    queries = verts[tets].mean(axis=1)

    d_bvh = tf_mod._nearest_triangle_distances(queries, verts, bfaces)
    a = verts[bfaces[:, 0]]
    b = verts[bfaces[:, 1]]
    c = verts[bfaces[:, 2]]
    d_brute = np.array(
        [math.sqrt(max(float(np.min(tf_mod._point_to_triangles_dist2_single(p, a, b, c))), 0.0)) for p in queries],
        dtype=np.float64,
    )
    np.testing.assert_allclose(d_bvh, d_brute, rtol=1e-13, atol=1e-13)

    # Also verify full compute_tissue_field runs cleanly in pure-NumPy no-SciPy mode.
    v_fine, t_fine, p_fine = _make_cuboid_tets(nx=5, ny=5, nz=5, cell=0.02)
    r_noscipy = compute_tissue_field(
        v_fine, t_fine, p_fine, base_young_pa=6000.0, base_density=950.0,
        config=TissueConfig(preset="ANATOMICAL_LAYERED"),
    )
    assert abs(r_noscipy.vol_mean_scale - 1.0) < 1e-4
    assert r_noscipy.max_adj_ratio <= MAX_ADJACENT_STIFFNESS_RATIO + 1e-4


@pytest.mark.parametrize("lam_val", [0.0, 1e-15])
def test_snh_fp64_handles_zero_and_tiny_lam_without_division_singularity(lam_val: float) -> None:
    """Energy and gradient remain finite and exact against central FD even when ``lam == 0``."""
    rest, tets, _ = _make_single_asymmetric_tet()
    pos = _deform_positions(rest, "shear")
    dm_inv, vol = _compute_rest_dm_and_vol(rest, tets)
    mu = 1500.0

    e0 = compute_snh_tet_energy_fp64(pos, rest, tets, dm_inv, vol, mu, lam_val)
    g_an = compute_snh_tet_gradient_fp64(pos, rest, tets, dm_inv, vol, mu, lam_val)
    assert math.isfinite(e0) and np.isfinite(g_an).all()

    eps = 1e-7
    g_fd = np.zeros_like(pos)
    for vi in range(len(pos)):
        for ax in range(3):
            p_p = pos.copy()
            p_m = pos.copy()
            p_p[vi, ax] += eps
            p_m[vi, ax] -= eps
            e_p = compute_snh_tet_energy_fp64(p_p, rest, tets, dm_inv, vol, mu, lam_val)
            e_m = compute_snh_tet_energy_fp64(p_m, rest, tets, dm_inv, vol, mu, lam_val)
            g_fd[vi, ax] = (e_p - e_m) / (2.0 * eps)
    assert _relative_l2_err(g_an, g_fd) < 1e-9
