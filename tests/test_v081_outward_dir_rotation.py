# SPDX-License-Identifier: Apache-2.0
"""Verify SkinPatch outward axis sync from bind pose to frame_start pose, inv_m3 reuse, and safe SkinPatch import."""
from __future__ import annotations

import importlib
import math
from pathlib import Path
import shutil
import sys
import types
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from nedo_hybrid.skin_transfer import SkinPatch

REPO_ROOT = Path(__file__).resolve().parents[1]
ADDON_DIR = REPO_ROOT / "blender_nedo"
PKG = "_nedo_outward_axis_mocked_blender"


def _rot_x(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _make_4x4(m3: np.ndarray, t: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> np.ndarray:
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = m3
    out[:3, 3] = t
    return out


def _sample_patch_3d() -> np.ndarray:
    return np.array(
        [
            [0.0, 0.2, 0.0],
            [1.0, 0.24, 0.1],
            [0.1, 0.6, 0.1],
            [1.0, 0.55, 0.25],
            [0.3, 0.35, -0.15],
            [0.8, 0.4, 0.05],
        ],
        dtype=np.float64,
    )


@pytest.fixture
def addon_mods(monkeypatch):
    pkg = types.ModuleType(PKG)
    pkg.__path__ = [str(ADDON_DIR)]
    monkeypatch.setitem(sys.modules, PKG, pkg)
    bpy = mock.MagicMock(name="bpy")
    bpy.types = SimpleNamespace(
        **{
            name: type(name, (), {})
            for name in ("Operator", "PropertyGroup", "AddonPreferences", "UIList", "Panel")
        }
    )
    monkeypatch.setitem(sys.modules, "bpy", bpy)
    for name in ("bpy.props", "bmesh", "mathutils", "mathutils.bvhtree"):
        monkeypatch.setitem(sys.modules, name, mock.MagicMock(name=name))
    exporter = importlib.import_module(f"{PKG}.exporter")
    live_preview = importlib.import_module(f"{PKG}.live_preview")
    yield SimpleNamespace(exporter=exporter, live_preview=live_preview)
    for name in tuple(sys.modules):
        if name.startswith(PKG + "."):
            sys.modules.pop(name, None)


def test_identity_bind_pose_preserves_exact_outward_axis(addon_mods):
    exp = addon_mods.exporter
    bind_local = _sample_patch_3d().astype(np.float32)
    bind_axis = np.array([0.15, -0.92, 0.36], dtype=np.float64)
    eval_nedo = exp.bl_to_nedo(bind_local)
    inv_eye = np.eye(4, dtype=np.float32)

    rot = exp._kabsch_rotation(bind_local, bind_local)
    np.testing.assert_array_equal(rot, np.eye(3, dtype=np.float64))

    axis_bl = exp._skin_patch_outward_axis_bl(bind_axis, bind_local, eval_nedo, inv_eye)
    np.testing.assert_allclose(axis_bl, bind_axis, rtol=0.0, atol=1e-12)
    np.testing.assert_array_equal(axis_bl, np.linalg.solve(inv_eye[:3, :3], bind_axis))


@pytest.mark.parametrize(
    "arm_rot",
    [
        _rot_z(90.0),
        _rot_x(45.0),
        _rot_y(-60.0) @ _rot_z(35.0) @ _rot_x(25.0),
    ],
)
def test_armature_rotation_rotates_outward_axis_for_exporter_and_live_preview(addon_mods, arm_rot):
    exp = addon_mods.exporter
    lp = addon_mods.live_preview
    assert lp._skin_patch_outward_axis_bl is exp._skin_patch_outward_axis_bl

    bind_local = _sample_patch_3d()
    bind_axis = np.array([0.0, -1.0, 0.25], dtype=np.float64)
    bind_axis /= np.linalg.norm(bind_axis)
    arm_trans = np.array([0.2, -0.4, 1.1], dtype=np.float64)
    posed_local = bind_local @ arm_rot.T + arm_trans

    eval_world_nedo = exp.bl_to_nedo(posed_local.astype(np.float32))
    inv_eye = np.eye(4, dtype=np.float32)

    expected_bl = arm_rot @ bind_axis
    expected_nedo = exp.bl_to_nedo(expected_bl.astype(np.float32))

    live_axis_bl = lp._skin_patch_outward_axis_bl(bind_axis, bind_local, eval_world_nedo, inv_eye)
    offline_axis_nedo = exp.bl_to_nedo(
        exp._skin_patch_outward_axis_bl(bind_axis, bind_local, eval_world_nedo, inv_eye)
    )

    np.testing.assert_allclose(live_axis_bl, expected_bl, atol=1e-6)
    np.testing.assert_allclose(offline_axis_nedo, expected_nedo, atol=1e-6)
    np.testing.assert_allclose(exp.nedo_to_bl(offline_axis_nedo), live_axis_bl, atol=1e-6)


def test_coplanar_patch_recovers_proper_rotation_for_yaw_and_pitch(addon_mods):
    exp = addon_mods.exporter
    flat = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]])
    bind_axis = np.array([0.0, 0.0, 1.0])
    for arm_rot in (_rot_z(90.0), _rot_x(45.0), _rot_x(180.0)):
        posed = flat @ arm_rot.T + np.array([1.0, -2.0, 0.5])
        rot = exp._kabsch_rotation(flat, posed)
        assert math.isclose(float(np.linalg.det(rot)), 1.0, abs_tol=1e-12)
        np.testing.assert_allclose(rot @ bind_axis, arm_rot @ bind_axis, atol=1e-12)


def test_non_uniform_body_scale_with_armature_rotation(addon_mods):
    exp = addon_mods.exporter
    bind_local = _sample_patch_3d()
    bind_axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    arm_rot = _rot_z(90.0) @ _rot_x(45.0)
    body_m3 = _rot_y(20.0) @ np.diag([1.0, 1.25, 2.0])
    body_t = np.array([3.5, -1.2, 0.8], dtype=np.float64)
    inv_world = np.linalg.inv(_make_4x4(body_m3, tuple(body_t))).astype(np.float32)

    posed_local = bind_local @ arm_rot.T + np.array([0.1, -0.3, 0.4])
    eval_world_bl = posed_local @ body_m3.T + body_t
    eval_world_nedo = exp.bl_to_nedo(eval_world_bl.astype(np.float32))

    axis_bl = exp._skin_patch_outward_axis_bl(bind_axis, bind_local, eval_world_nedo, inv_world)
    expected_bl = body_m3 @ (arm_rot @ bind_axis)
    np.testing.assert_allclose(axis_bl, expected_bl, atol=1e-5)


def test_offline_and_live_preview_axis_and_skinpatch_parity_under_rigid_body_and_armature(addon_mods):
    exp = addon_mods.exporter
    lp = addon_mods.live_preview

    x = np.array(
        [
            [0.0, 0.2, 0.0],
            [1.0, 0.24, 0.1],
            [0.1, 0.6, 0.1],
            [1.0, 0.55, 0.15],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    faces = np.array([[0, 1, 2], [1, 3, 2], [4, 5, 0], [0, 5, 1]], dtype=np.int32)
    weights = np.array([0.4, 0.6, 1.0, 1.0], dtype=np.float64)
    bind_axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    delta_bind = np.array([[0.2, 0.1, -0.1], [-0.3, -0.4, -0.1], [0.2, 0.4, -0.2], [-0.1, -0.5, -0.2]])

    arm_rot = _rot_z(72.0) @ _rot_x(-38.0)
    body_rot = _rot_y(41.0) @ _rot_z(-19.0)
    body_t = np.array([12.0, -7.5, 4.25], dtype=np.float64)
    total_rot = body_rot @ arm_rot
    inv_world = np.linalg.inv(_make_4x4(body_rot, tuple(body_t))).astype(np.float32)

    posed_local = x @ arm_rot.T + np.array([0.3, -0.2, 0.9])
    world_bl = (posed_local @ body_rot.T + body_t).astype(np.float32)
    world_nedo = exp.bl_to_nedo(world_bl)

    live_axis_bl = lp._skin_patch_outward_axis_bl(bind_axis, x[:4], world_nedo[:4], inv_world)
    offline_axis_nedo = exp.bl_to_nedo(
        exp._skin_patch_outward_axis_bl(bind_axis, x[:4], world_nedo[:4], inv_world)
    )
    np.testing.assert_allclose(exp.nedo_to_bl(offline_axis_nedo), live_axis_bl, atol=1e-6)
    np.testing.assert_allclose(live_axis_bl, total_rot @ bind_axis, atol=1e-5)

    # Verify SkinPatch produces identical transfers in Blender space vs NeDO space.
    delta_bl = delta_bind @ total_rot.T
    delta_nedo = exp.bl_to_nedo(delta_bl.astype(np.float32))
    out_bl = SkinPatch(faces, weights, exp.nedo_to_bl(world_nedo), live_axis_bl).transfer(
        exp.nedo_to_bl(world_nedo), delta_bl
    )
    out_nedo = SkinPatch(faces, weights, world_nedo, offline_axis_nedo).transfer(world_nedo, delta_nedo)
    np.testing.assert_allclose(exp.nedo_to_bl(out_nedo.astype(np.float32)), out_bl, atol=1e-5)


@pytest.mark.parametrize(
    "src,dst",
    [
        (np.empty((0, 3)), np.empty((0, 3))),
        (np.array([[0.0, 0.0, 0.0]]), np.array([[1.0, 2.0, 3.0]])),
        (np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]), np.array([[0.0, 1.0, 0.0], [0.0, 2.0, 0.0]])),
        (np.ones((4, 3)), np.full((4, 3), 2.0)),
        (
            np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]]),
            np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 2.0, 0.0], [0.0, 3.0, 0.0]]),
        ),
        (
            np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            np.array([[0.0, 0.0, 0.0], [np.nan, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        ),
        (
            np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        ),
    ],
)
def test_kabsch_degenerate_inputs_fall_back_to_identity(addon_mods, src, dst):
    exp = addon_mods.exporter
    rot = exp._kabsch_rotation(src, dst)
    assert np.isfinite(rot).all()
    np.testing.assert_array_equal(rot, np.eye(3, dtype=np.float64))


def test_kabsch_reflection_never_produces_negative_determinant(addon_mods):
    exp = addon_mods.exporter
    src = _sample_patch_3d()
    dst = src.copy()
    dst[:, 2] *= -1.0
    rot = exp._kabsch_rotation(src, dst)
    assert np.isfinite(rot).all()
    assert math.isclose(float(np.linalg.det(rot)), 1.0, abs_tol=1e-12)
    np.testing.assert_allclose(rot.T @ rot, np.eye(3), atol=1e-12)


def test_outward_axis_helper_degenerate_falls_back_to_unrotated_bind_axis(addon_mods):
    exp = addon_mods.exporter
    collinear = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float32)
    bind_axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    body_rot = _rot_z(30.0)
    inv_world = np.linalg.inv(_make_4x4(body_rot)).astype(np.float32)
    eval_nedo = exp.bl_to_nedo(collinear @ _rot_x(45.0).T)

    axis_bl = exp._skin_patch_outward_axis_bl(bind_axis, collinear, eval_nedo, inv_world)
    np.testing.assert_allclose(axis_bl, np.linalg.solve(inv_world[:3, :3], bind_axis), atol=1e-12)

    empty_nedo = np.empty((0, 3), dtype=np.float32)
    axis_empty = exp._skin_patch_outward_axis_bl(bind_axis, np.empty((0, 3)), empty_nedo, inv_world)
    np.testing.assert_allclose(axis_empty, np.linalg.solve(inv_world[:3, :3], bind_axis), atol=1e-12)


def test_import_skin_patch_standalone_runtime_without_mutating_sys_path(addon_mods, tmp_path, monkeypatch):
    lp = addon_mods.live_preview
    runtime = tmp_path / "bundled_runtime"
    pkg_dir = runtime / "nedo_hybrid"
    pkg_dir.mkdir(parents=True)
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    shutil.copy2(REPO_ROOT / "nedo_hybrid" / "skin_transfer.py", pkg_dir / "skin_transfer.py")

    saved_mods = {
        k: v
        for k, v in sys.modules.items()
        if k == "nedo_hybrid" or k.startswith("nedo_hybrid.")
    }
    for key in list(saved_mods):
        monkeypatch.delitem(sys.modules, key, raising=False)

    orig_path = list(sys.path)
    try:
        with pytest.raises(FileNotFoundError):
            lp._import_skin_patch(tmp_path / "missing_runtime")

        cls = lp._import_skin_patch(runtime)
        assert sys.path == orig_path
        assert Path(sys.modules["nedo_hybrid.skin_transfer"].__file__).resolve() == (
            pkg_dir / "skin_transfer.py"
        ).resolve()
        assert cls.__name__ == "SkinPatch"

        other = tmp_path / "other_runtime"
        with pytest.raises(RuntimeError, match="does not match the active NeDO runtime root"):
            lp._import_skin_patch(other)
    finally:
        for key in [k for k in sys.modules if k == "nedo_hybrid" or k.startswith("nedo_hybrid.")]:
            sys.modules.pop(key, None)
        sys.modules.update(saved_mods)


def test_apply_preview_display_reuses_inv_m3_per_frame(addon_mods, monkeypatch):
    lp = addon_mods.live_preview

    class _FakeMW:
        def __init__(self, m3: np.ndarray):
            self._m3 = m3

        def to_3x3(self):
            return self._m3

        def copy(self):
            return _FakeMW(self._m3.copy())

        def __eq__(self, other):
            return isinstance(other, _FakeMW) and np.array_equal(self._m3, other._m3)

    x = np.array(
        [
            [0.0, 0.2, 0.0],
            [1.0, 0.24, 0.1],
            [0.1, 0.6, 0.1],
            [1.0, 0.55, 0.15],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    faces = np.array([[0, 1, 2], [1, 3, 2], [4, 5, 0], [0, 5, 1]], dtype=np.int32)
    w = np.array([0.4, 0.6, 1.0, 1.0], dtype=np.float32)
    ids = np.arange(6, dtype=np.int32)
    patch1 = SkinPatch(faces, w, x, np.array([0.0, 1.0, 0.0]))
    patch2 = SkinPatch(faces, w, x, np.array([0.0, 1.0, 0.0]))

    sess = lp.LivePreviewSession.__new__(lp.LivePreviewSession)
    sess._assert_safe_preview_write = lambda *_a, **_kw: None
    sess._get_collider = lambda: None
    sess._out_coords = np.zeros_like(x)
    sess._last_cage_delta_bl = np.array(
        [[0.05, -0.04, -0.02], [-0.03, 0.02, -0.01], [0.02, 0.05, -0.03], [-0.01, -0.06, -0.02]],
        dtype=np.float32,
    )
    sess._packed_skin_body_ids = np.arange(4, dtype=np.int32)
    sess._packed_skin_tet_ids = np.tile(np.arange(4, dtype=np.int64), (4, 1))
    sess._packed_skin_weights = np.eye(4, dtype=np.float32)
    sess._packed_skin_blend = np.ones(4, dtype=np.float32)
    sess._skin_patches = [(slice(0, 4), ids, patch1), (slice(0, 4), ids, patch2)]
    sess._skin_has_overlap = False
    sess._applying_preview = False

    written = []
    monkeypatch.setattr(lp, "_write_mesh_positions_flat", lambda _mesh, arr: written.append(arr.copy()))
    monkeypatch.setattr(lp, "_tag_view3d_redraw", lambda: None)

    inv_calls = 0
    real_inv = np.linalg.inv

    def _counting_inv(a):
        nonlocal inv_calls
        inv_calls += 1
        return real_inv(a)

    monkeypatch.setattr(np.linalg, "inv", _counting_inv)

    preview_obj = SimpleNamespace(matrix_world=_FakeMW(np.eye(3)), data=SimpleNamespace())
    body_obj = SimpleNamespace()

    # Non-identity transform: exactly 1 np.linalg.inv call even with 2 undercut patches.
    rot_m3 = _rot_z(45.0) @ _rot_x(20.0)
    sess._apply_preview_display(body_obj, preview_obj, None, x, body_mw=_FakeMW(rot_m3))
    assert inv_calls == 1
    out_rot = written[-1].reshape(x.shape)
    assert np.isfinite(out_rot).all()

    # Compare against explicit reference transform with fresh inv(m3).
    expected_delta = (sess._last_cage_delta_bl @ real_inv(rot_m3).T).astype(np.float32)
    world = x[ids] @ rot_m3.T
    expected_delta = patch1.transfer(world, expected_delta @ rot_m3.T) @ real_inv(rot_m3).T
    expected_delta = patch2.transfer(world, expected_delta.astype(np.float32) @ rot_m3.T) @ real_inv(rot_m3).T
    np.testing.assert_allclose(out_rot[:4], x[:4] + expected_delta.astype(np.float32), atol=1e-6)

    # Identity transform: 0 np.linalg.inv calls.
    inv_calls = 0
    sess._apply_preview_display(body_obj, preview_obj, None, x, body_mw=_FakeMW(np.eye(3)))
    assert inv_calls == 0
    assert np.isfinite(written[-1]).all()
