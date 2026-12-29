# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the unified Blender <-> SI metric boundary conversion layer."""

from __future__ import annotations

import importlib
import math
from pathlib import Path
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from nedo_hybrid.coords import bl_to_nedo, nedo_to_bl, nedo_world_to_bl_local_frames
from nedo_hybrid.skin_transfer import SkinPatch

REPO_ROOT = Path(__file__).resolve().parent.parent
PKG_DIR = REPO_ROOT / "blender_nedo"


# ---------------------------------------------------------------------------
# Minimal pure-NumPy mathutils & Blender object fakes for isolated testing
# ---------------------------------------------------------------------------


class _FakeVector:
    def __init__(self, coords):
        arr = np.asarray(coords, dtype=np.float64).reshape(3)
        self._arr = arr

    @property
    def x(self) -> float:
        return float(self._arr[0])

    @property
    def y(self) -> float:
        return float(self._arr[1])

    @property
    def z(self) -> float:
        return float(self._arr[2])

    def __iter__(self):
        return iter(self._arr.tolist())

    def __array__(self, dtype=None, copy=None):
        arr = np.asarray(self._arr, dtype=dtype)
        return arr.copy() if copy else arr

    @property
    def length(self) -> float:
        return float(np.linalg.norm(self._arr))

    def __add__(self, other):
        if isinstance(other, _FakeVector):
            return _FakeVector(self._arr + other._arr)
        return NotImplemented

    def __sub__(self, other):
        if isinstance(other, _FakeVector):
            return _FakeVector(self._arr - other._arr)
        return NotImplemented

    def __mul__(self, scalar):
        if isinstance(scalar, (int, float)):
            return _FakeVector(self._arr * float(scalar))
        return NotImplemented

    def normalized(self) -> "_FakeVector":
        n = float(np.linalg.norm(self._arr))
        return _FakeVector(self._arr / n if n > 0.0 else self._arr)

    def dot(self, other: "_FakeVector") -> float:
        return float(np.dot(self._arr, other._arr))

    def __getitem__(self, idx: int) -> float:
        return float(self._arr[idx])


class _FakeMatrix:
    def __init__(self, mat):
        self._mat = np.asarray(mat, dtype=np.float64).copy()

    def __array__(self, dtype=None, copy=None):
        arr = np.asarray(self._mat, dtype=dtype)
        return arr.copy() if copy else arr

    def copy(self) -> "_FakeMatrix":
        return _FakeMatrix(self._mat)

    def inverted(self) -> "_FakeMatrix":
        return _FakeMatrix(np.linalg.inv(self._mat))

    def to_3x3(self) -> "_FakeMatrix":
        return _FakeMatrix(self._mat[:3, :3])

    def __eq__(self, other) -> bool:
        if not isinstance(other, _FakeMatrix):
            return False
        return bool(np.allclose(self._mat, other._mat, atol=1e-9))

    def __matmul__(self, other):
        if isinstance(other, _FakeMatrix):
            return _FakeMatrix(self._mat @ other._mat)
        if isinstance(other, _FakeVector):
            v = np.array([other.x, other.y, other.z, 1.0], dtype=np.float64)
            out = self._mat @ v
            return _FakeVector(out[:3])
        return NotImplemented

    @classmethod
    def Scale(cls, factor: float, size: int) -> "_FakeMatrix":
        m = np.eye(size, dtype=np.float64)
        m[:3, :3] *= float(factor)
        return cls(m)


class _FakeVerts:
    def __init__(self, coords: np.ndarray):
        self._coords = np.asarray(coords, dtype=np.float32).reshape(-1, 3).copy()

    def __len__(self) -> int:
        return len(self._coords)

    def __iter__(self):
        return (SimpleNamespace(co=_FakeVector(c), groups=[]) for c in self._coords)

    def foreach_get(self, attr: str, buf: np.ndarray) -> None:
        assert attr == "co"
        buf[:] = self._coords.ravel()

    def foreach_set(self, attr: str, buf: np.ndarray) -> None:
        assert attr == "co"
        self._coords = np.asarray(buf, dtype=np.float32).reshape(-1, 3).copy()


class _FakeLoopTris:
    def __init__(self, tris: np.ndarray):
        self._tris = np.asarray(tris, dtype=np.int32).reshape(-1, 3).copy()

    def __len__(self) -> int:
        return len(self._tris)

    def __iter__(self):
        return (SimpleNamespace(vertices=row) for row in self._tris)

    def foreach_get(self, attr: str, buf: np.ndarray) -> None:
        assert attr == "vertices"
        buf[:] = self._tris.ravel()


class _FakeMesh:
    def __init__(self, name: str, verts: np.ndarray, tris: np.ndarray | None = None):
        self.name = name
        self.vertices = _FakeVerts(verts)
        self.loop_triangles = _FakeLoopTris(
            np.zeros((0, 3), dtype=np.int32) if tris is None else tris
        )
        self.attributes = {}
        self.animation_data = None
        self.edges = []
        self.loops = []
        self.polygons = [SimpleNamespace() for _ in range(len(self.loop_triangles))]
        self._props: dict[str, object] = {}

    def calc_loop_triangles(self) -> None:
        pass

    def update(self) -> None:
        pass

    def as_pointer(self) -> int:
        return id(self)

    def get(self, key: str, default=None):
        return self._props.get(key, default)

    def __getitem__(self, key: str):
        return self._props[key]

    def __setitem__(self, key: str, value) -> None:
        self._props[key] = value


class _FakeObject:
    def __init__(
        self,
        name: str,
        verts: np.ndarray,
        tris: np.ndarray | None = None,
        matrix_world: np.ndarray | None = None,
        *,
        parent=None,
    ):
        self.name = name
        self.type = "MESH"
        self.data = _FakeMesh(f"{name}_Mesh", verts, tris)
        self.matrix_world = _FakeMatrix(np.eye(4) if matrix_world is None else matrix_world)
        self.modifiers = []
        self.vertex_groups = {}
        self.animation_data = None
        self.parent = parent
        self.children: list[_FakeObject] = []
        self.hide_viewport = False
        self._props: dict[str, object] = {}
        if parent is not None:
            parent.children.append(self)

    def as_pointer(self) -> int:
        return id(self)

    def evaluated_get(self, _depsgraph):
        return self

    def to_mesh(self):
        return self.data

    def to_mesh_clear(self) -> None:
        pass

    def keys(self):
        return self._props.keys()

    def get(self, key: str, default=None):
        return self._props.get(key, default)

    def __getitem__(self, key: str):
        return self._props[key]

    def __setitem__(self, key: str, value) -> None:
        self._props[key] = value


def _make_scene(scale_length: float = 1.0, *, settings=None, frame_current: int = 1):
    scene = SimpleNamespace(
        name="Scene",
        frame_current=frame_current,
        frame_subframe=0.0,
        unit_settings=SimpleNamespace(scale_length=scale_length),
        render=SimpleNamespace(fps=24, fps_base=1.0),
        nedo_settings=settings,
    )

    def _frame_set(frame: int, subframe: float = 0.0) -> None:
        scene.frame_current = int(frame)
        scene.frame_subframe = float(subframe)

    scene.frame_set = _frame_set
    return scene


def _make_context(scene):
    return SimpleNamespace(
        scene=scene,
        view_layer=SimpleNamespace(update=lambda: None, name="ViewLayer", objects={}),
        evaluated_depsgraph_get=lambda: object(),
        preferences=SimpleNamespace(filepaths=SimpleNamespace(use_scripts_auto_execute=True)),
        mode="OBJECT",
    )


def _make_box_mesh(lo: tuple[float, float, float], hi: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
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
    tris = np.array(
        [
            [0, 2, 1], [0, 3, 2],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [1, 2, 6], [1, 6, 5],
            [3, 0, 4], [3, 4, 7],
        ],
        dtype=np.int32,
    )
    return verts, tris


@pytest.fixture
def addon(monkeypatch):
    """Load blender_nedo modules with a clean isolated stubbed bpy + real-math mathutils."""
    pkg = types.ModuleType("_nedo_metric_boundary_tests")
    pkg.__path__ = [str(PKG_DIR)]
    monkeypatch.setitem(sys.modules, pkg.__name__, pkg)

    bpy_mod = MagicMock(name="bpy")
    bpy_mod.types = SimpleNamespace(
        **{
            name: type(name, (), {})
            for name in (
                "Operator",
                "PropertyGroup",
                "AddonPreferences",
                "UIList",
                "Panel",
                "Scene",
                "Object",
                "Mesh",
                "Context",
                "Depsgraph",
            )
        }
    )
    bpy_mod.app.background = True
    bpy_mod.path.abspath = lambda p: str(p)
    monkeypatch.setitem(sys.modules, "bpy", bpy_mod)

    mathutils_mod = types.ModuleType("mathutils")
    mathutils_mod.Matrix = _FakeMatrix
    mathutils_mod.Vector = _FakeVector
    mathutils_mod.Euler = MagicMock(name="Euler")
    mathutils_mod.Quaternion = MagicMock(name="Quaternion")
    mathutils_mod.kdtree = MagicMock(name="kdtree")
    mathutils_mod.bvhtree = MagicMock(name="bvhtree")
    monkeypatch.setitem(sys.modules, "mathutils", mathutils_mod)

    for mod_name in ("bpy.props", "bmesh", "mathutils.bvhtree", "mathutils.kdtree", "gpu"):
        monkeypatch.setitem(sys.modules, mod_name, MagicMock(name=mod_name))

    try:
        for sub in (
            "exporter",
            "express_tools",
            "deep_preflight",
            "amd_broadphase_preflight",
            "live_preview",
            "sparse_transport",
            "capsule_anatomy",
            "proxy_preprocess",
            "preroll",
            "bake_exporter",
        ):
            importlib.import_module(f"{pkg.__name__}.{sub}")
        yield pkg
    finally:
        for name in list(sys.modules):
            if name.startswith(pkg.__name__ + "."):
                sys.modules.pop(name, None)


# ---------------------------------------------------------------------------
# 1. Unified scene_scale_length helper validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scale", [0.01, 0.1, 0.5, 1.0, 2.0])
def test_scene_scale_length_valid(addon, scale):
    scene = _make_scene(scale_length=scale)
    assert addon.exporter.scene_scale_length(scene) == pytest.approx(scale)


def test_scene_scale_length_defaults_when_missing_unit_settings(addon):
    assert addon.exporter.scene_scale_length(SimpleNamespace()) == 1.0
    assert addon.exporter.scene_scale_length(None) == 1.0


@pytest.mark.parametrize("bad", [0.0, -0.01, -1.0, float("nan"), float("inf"), float("-inf"), "bad"])
def test_scene_scale_length_rejects_invalid(addon, bad):
    scene = _make_scene(scale_length=bad)
    with pytest.raises(ValueError, match="Invalid scene unit scale"):
        addon.exporter.scene_scale_length(scene)


# ---------------------------------------------------------------------------
# 2. Preflight height validation across scene scales
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scale", [0.01, 0.1, 0.5, 1.0, 2.0])
def test_preflight_accepts_standard_165cm_character_at_any_scale(addon, scale):
    raw_h = 1.65 / scale
    verts, tris = _make_box_mesh((-0.2 / scale, -0.1 / scale, 0.0), (0.2 / scale, 0.1 / scale, raw_h))
    body = _FakeObject("HeroBody", verts, tris)
    settings = SimpleNamespace(
        body_object=body,
        proxy_collider=body,
        cloth_items=[],
        soft_items=[],
        cross_stitch_items=[],
        frame_start=1,
        frame_end=10,
        substeps=5,
        iterations=30,
        execution_mode="LOCAL_SOLVE",
        normalization_mode="DUAL_DOMAIN",
        pin_mode="OFF",
        ground_enabled=False,
        body_contact_radius=0.002,
        cloth_contact_radius=0.0015,
        pre_roll_seconds=0.6,
        deep_preflight=False,
    )
    scene = _make_scene(scale_length=scale, settings=settings)
    ctx = _make_context(scene)

    issues = addon.exporter.run_preflight_structured(ctx, settings, deep=False)
    codes = {it.code for it in issues}
    assert "BODY_SCALE_INVALID" not in codes
    assert "BODY_SCALE_NONSTANDARD" not in codes


def test_preflight_reports_physical_metric_height_on_cm_scale_error(addon):
    # Raw height 1650 in a cm scene => physical height 16.500 m
    verts, tris = _make_box_mesh((-20.0, -10.0, 0.0), (20.0, 10.0, 1650.0))
    body = _FakeObject("GiantCMBody", verts, tris)
    settings = SimpleNamespace(
        body_object=body,
        proxy_collider=body,
        cloth_items=[],
        soft_items=[],
        cross_stitch_items=[],
        frame_start=1,
        frame_end=10,
        substeps=5,
        iterations=30,
        execution_mode="LOCAL_SOLVE",
        normalization_mode="DUAL_DOMAIN",
        pin_mode="OFF",
        ground_enabled=False,
        body_contact_radius=0.002,
        cloth_contact_radius=0.0015,
        pre_roll_seconds=0.6,
        deep_preflight=False,
    )
    scene = _make_scene(scale_length=0.01, settings=settings)
    ctx = _make_context(scene)

    issues = addon.exporter.run_preflight_structured(ctx, settings, deep=False)
    scale_issues = [it for it in issues if it.code == "BODY_SCALE_INVALID"]
    assert len(scale_issues) == 1
    assert "16.500 m" in scale_issues[0].message


# ---------------------------------------------------------------------------
# 3. One-click normalize_character_scale in non-metric scenes
# ---------------------------------------------------------------------------


def test_normalize_character_scale_cm_valid_and_invalid(addon, monkeypatch):
    monkeypatch.setattr(addon.express_tools, "ensure_object_mode", lambda *_a, **_kw: None)

    def _fake_world_points(context, obj):
        local = obj.data.vertices._coords.astype(np.float64)
        mw = np.asarray(obj.matrix_world, dtype=np.float64)
        return local @ mw[:3, :3].T + mw[:3, 3]

    monkeypatch.setattr(addon.express_tools, "_world_points", _fake_world_points)

    # Case A: valid 1.65 m character in cm scene (raw height 165.0)
    verts_ok, tris_ok = _make_box_mesh((-20.0, -10.0, 0.0), (20.0, 10.0, 165.0))
    body_ok = _FakeObject("HeroCM", verts_ok, tris_ok)
    orig_mw = body_ok.matrix_world.copy()
    scene = _make_scene(scale_length=0.01)
    ctx = _make_context(scene)

    res_ok = addon.express_tools.normalize_character_scale(ctx, body_ok)
    assert res_ok["scale_factor"] == pytest.approx(1.0)
    assert res_ok["old_height"] == pytest.approx(1.65)
    assert res_ok["new_height"] == pytest.approx(1.65)
    assert body_ok.matrix_world == orig_mw

    # Case B: oversized 16.5 m character in cm scene (raw height 1650.0)
    verts_big, tris_big = _make_box_mesh((-200.0, -100.0, 0.0), (200.0, 100.0, 1650.0))
    body_big = _FakeObject("GiantCM", verts_big, tris_big)
    res_big = addon.express_tools.normalize_character_scale(ctx, body_big)
    assert res_big["old_height"] == pytest.approx(16.5)
    assert res_big["scale_factor"] == pytest.approx(0.1)
    assert res_big["new_height"] == pytest.approx(1.65)


# ---------------------------------------------------------------------------
# 4. _eval_object_world_nedo parity & round-trip inv_world reconstruction
# ---------------------------------------------------------------------------


def test_eval_object_world_nedo_parity_and_roundtrip(addon):
    rng = np.random.default_rng(1234)
    local_m = rng.normal(scale=0.3, size=(40, 3)).astype(np.float32)

    # Arbitrary proper rotation + non-uniform scale + translation
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    mat_m = np.eye(4, dtype=np.float64)
    mat_m[:3, :3] = q @ np.diag([1.15, 0.9, 1.05])
    mat_m[:3, 3] = np.array([0.42, -0.31, 1.08])

    scale = 0.01
    # Equivalent geometry in a centimeter scene: raw local & translation are 100x larger
    local_cm = (local_m / scale).astype(np.float32)
    mat_cm = mat_m.copy()
    mat_cm[:3, 3] = mat_m[:3, 3] / scale

    obj_m = _FakeObject("MeshM", local_m, matrix_world=mat_m)
    obj_cm = _FakeObject("MeshCM", local_cm, matrix_world=mat_cm)
    dg = object()

    world_m, inv_m, _ = addon.exporter._eval_object_world_nedo(obj_m, dg, scale_length=1.0)
    world_cm, inv_cm, _ = addon.exporter._eval_object_world_nedo(obj_cm, dg, scale_length=scale)

    # Metric world_nedo outputs match!
    np.testing.assert_allclose(world_cm, world_m, atol=1e-5, rtol=1e-5)

    # Round-trip back to original object-local coordinates via solver's nedo_world_to_bl_local_frames
    rec_m = nedo_world_to_bl_local_frames(world_m[None], inv_m[None])[0]
    rec_cm = nedo_world_to_bl_local_frames(world_cm[None], inv_cm[None])[0]
    assert float(np.max(np.abs(rec_m - local_m))) < 1e-4
    assert float(np.max(np.abs(rec_cm - local_cm))) < 1e-4

    # _skin_patch_outward_axis_bl produces the same unit outward direction
    bind_axis = np.array([0.0, -1.0, 0.2], dtype=np.float64)
    axis_m = addon.exporter._skin_patch_outward_axis_bl(bind_axis, local_m.astype(np.float64), world_m, inv_m)
    axis_cm = addon.exporter._skin_patch_outward_axis_bl(bind_axis, local_cm.astype(np.float64), world_cm, inv_cm)
    axis_m /= np.linalg.norm(axis_m)
    axis_cm /= np.linalg.norm(axis_cm)
    np.testing.assert_allclose(axis_cm, axis_m, atol=1e-5)


def test_export_job_bundle_blocks_invalid_scale_length(addon, tmp_path, monkeypatch):
    monkeypatch.setattr(addon.exporter, "assert_owned_solver_receipts", lambda *_a, **_kw: None, raising=False)
    # Patch cloth_proxy.assert_owned_solver_receipts too
    cp_mod = types.ModuleType(f"{addon.__name__}.cloth_proxy")
    cp_mod.assert_owned_solver_receipts = lambda *_a, **_kw: None
    monkeypatch.setitem(sys.modules, cp_mod.__name__, cp_mod)

    verts, tris = _make_box_mesh((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    proxy = _FakeObject("Proxy", verts, tris)
    settings = SimpleNamespace(
        frame_start=1,
        frame_end=2,
        proxy_collider=proxy,
        body_object=proxy,
        cloth_items=[SimpleNamespace(obj=proxy)],
        soft_items=[],
    )
    ctx = _make_context(_make_scene(scale_length=0.0, settings=settings))
    with pytest.raises(ValueError, match="Invalid scene unit scale"):
        addon.exporter.export_job_bundle(ctx, settings, tmp_path)
    assert not (tmp_path / "inbox").exists()


# ---------------------------------------------------------------------------
# 5. Downstream preflight parity: _check_gravity_sag, deep_preflight, amd_broadphase
# ---------------------------------------------------------------------------


def test_gravity_sag_and_broadphase_snapshot_parity_m_vs_cm(addon):
    # Soft cage with depth 0.12 m (12 cm) and low Young's modulus to trigger sag warning
    cage_m_v, cage_tris = _make_box_mesh((0.0, 0.0, 0.0), (0.12, 0.16, 0.14))
    cage_cm_v = cage_m_v * 100.0
    cloth_m_v, cloth_tris = _make_box_mesh((0.2, 0.0, 0.0), (0.5, 0.3, 0.4))
    cloth_cm_v = cloth_m_v * 100.0

    cage_m = _FakeObject("SoftCage", cage_m_v, cage_tris)
    cage_cm = _FakeObject("SoftCage", cage_cm_v, cage_tris)
    for c in (cage_m, cage_cm):
        c.vertex_groups = {"pin": SimpleNamespace(index=0), "target": SimpleNamespace(index=1)}
    cloth_m = _FakeObject("Dress", cloth_m_v, cloth_tris)
    cloth_cm = _FakeObject("Dress", cloth_cm_v, cloth_tris)

    soft_m = SimpleNamespace(
        cage_obj=cage_m,
        target_body_obj=cage_m,
        pin_vgroup="pin",
        target_vgroup="target",
        young_modulus=800.0,
        density=1000.0,
        gravity_scale=1.0,
    )
    soft_cm = SimpleNamespace(
        cage_obj=cage_cm,
        target_body_obj=cage_cm,
        pin_vgroup="pin",
        target_vgroup="target",
        young_modulus=800.0,
        density=1000.0,
        gravity_scale=1.0,
    )

    warn_m: list[str] = []
    warn_cm: list[str] = []
    addon.exporter._check_gravity_sag(_make_context(_make_scene(1.0)), [soft_m], 1, warn_m)
    addon.exporter._check_gravity_sag(_make_context(_make_scene(0.01)), [soft_cm], 1, warn_cm)
    assert warn_m and warn_m == warn_cm

    # AMD broadphase snapshot produces identical metric geometry & cache fingerprints
    settings_m = SimpleNamespace(
        frame_start=1,
        frame_end=1,
        proxy_collider=cage_m,
        body_object=cage_m,
        cloth_items=[SimpleNamespace(obj=cloth_m, seam_group_a="", seam_group_b="", seam_open_frame=-1)],
        soft_items=[soft_m],
        body_contact_radius=0.002,
        short_tet_contact_filter=False,
        fixed_baseline=False,
    )
    settings_cm = SimpleNamespace(
        frame_start=1,
        frame_end=1,
        proxy_collider=cage_cm,
        body_object=cage_cm,
        cloth_items=[SimpleNamespace(obj=cloth_cm, seam_group_a="", seam_group_b="", seam_open_frame=-1)],
        soft_items=[soft_cm],
        body_contact_radius=0.002,
        short_tet_contact_filter=False,
        fixed_baseline=False,
    )
    parts_m, keys_m = addon.amd_broadphase_preflight._scene_snapshot(
        _make_context(_make_scene(1.0, settings=settings_m)), settings_m
    )
    parts_cm, keys_cm = addon.amd_broadphase_preflight._scene_snapshot(
        _make_context(_make_scene(0.01, settings=settings_cm)), settings_cm
    )
    np.testing.assert_allclose(parts_cm[0][1], parts_m[0][1], atol=1e-5)
    np.testing.assert_allclose(keys_cm[0][2], keys_m[0][2], atol=1e-5)
    assert keys_cm[0][1] == keys_m[0][1]


def test_deep_preflight_gravity_sag_mm_parity_m_vs_cm(addon):
    cage_m_v, cage_tris = _make_box_mesh((0.0, 0.0, 0.0), (0.12, 0.16, 0.14))
    cage_cm_v = cage_m_v * 100.0
    body_m_v, body_tris = _make_box_mesh((-0.2, -0.1, 0.0), (0.2, 0.1, 1.65))
    body_cm_v = body_m_v * 100.0

    cage_m = _FakeObject("SoftCage", cage_m_v, cage_tris)
    cage_cm = _FakeObject("SoftCage", cage_cm_v, cage_tris)
    body_m = _FakeObject("Body", body_m_v, body_tris)
    body_cm = _FakeObject("Body", body_cm_v, body_tris)

    def _run(body, cage, scale):
        soft = SimpleNamespace(
            cage_obj=cage,
            target_body_obj=body,
            pin_vgroup="",
            target_vgroup="",
            young_modulus=1200.0,
            density=1000.0,
            gravity_scale=1.0,
            pin_attachment_mode="AUTO",
        )
        settings = SimpleNamespace(
            frame_start=1,
            frame_end=1,
            proxy_collider=body,
            body_object=body,
            cloth_items=[],
            soft_items=[soft],
            cross_stitch_items=[],
            body_contact_radius=0.002,
            cloth_contact_radius=0.0015,
            pin_mode="OFF",
        )
        ctx = _make_context(_make_scene(scale, settings=settings))
        return addon.deep_preflight.run_deep_preflight_scene(ctx, settings, max_samples=1)

    err_m, warn_m, metrics_m = _run(body_m, cage_m, 1.0)
    err_cm, warn_cm, metrics_cm = _run(body_cm, cage_cm, 0.01)
    assert err_cm == err_m
    assert warn_cm == warn_m
    assert len(metrics_m["gravity_sag"]) == len(metrics_cm["gravity_sag"]) == 1
    assert metrics_cm["gravity_sag"][0]["sag_mm"] == pytest.approx(
        metrics_m["gravity_sag"][0]["sag_mm"], rel=1e-5, abs=1e-5
    )


# ---------------------------------------------------------------------------
# 6. Live Preview forward metric eval, capsules, and inverse display writeback
# ---------------------------------------------------------------------------


def test_live_preview_eval_mesh_and_capsules_parity_m_vs_cm(addon):
    lp = addon.live_preview

    # Body mesh & boneless capsule fallback in 1.0 vs 0.01 scene
    body_m_v, body_tris = _make_box_mesh((-0.2, -0.15, 0.0), (0.2, 0.15, 1.65))
    body_cm_v = body_m_v * 100.0
    cage_m_v, _ = _make_box_mesh((-0.1, -0.25, 1.15), (0.1, -0.18, 1.35))

    body_m = _FakeObject("BodyM", body_m_v, body_tris)
    body_cm = _FakeObject("BodyCM", body_cm_v, body_tris)
    dg = object()

    buf_m = np.empty(len(body_m_v) * 3, dtype=np.float32)
    buf_cm = np.empty(len(body_cm_v) * 3, dtype=np.float32)
    loc_m, world_m = lp._eval_mesh_world_bl(body_m, dg, buf_m, scale_length=1.0)
    loc_cm, world_cm = lp._eval_mesh_world_bl(body_cm, dg, buf_cm, scale_length=0.01)

    # Local stays in Blender scene units, world is in SI meters
    np.testing.assert_allclose(loc_cm, body_cm_v, atol=1e-5)
    np.testing.assert_allclose(world_cm, world_m, atol=1e-5)

    # Capsules fitted and evaluated in meters match 1:1 across 1.0 and 0.01
    caps_m = lp._auto_fit_body_capsules(
        body_m, None, world_m.astype(np.float64), cage_m_v.astype(np.float64), depsgraph=dg, scale_length=1.0
    )
    caps_cm = lp._auto_fit_body_capsules(
        body_cm, None, world_cm.astype(np.float64), cage_m_v.astype(np.float64), depsgraph=dg, scale_length=0.01
    )
    assert len(caps_m) == len(caps_cm) == 1
    assert caps_cm[0].radius == pytest.approx(caps_m[0].radius, abs=1e-5)

    eval_m, mids_m = lp._evaluate_capsules_bl(caps_m, body_m, None, dg, None, 1.0 / 24.0, scale_length=1.0)
    eval_cm, mids_cm = lp._evaluate_capsules_bl(caps_cm, body_cm, None, dg, None, 1.0 / 24.0, scale_length=0.01)
    np.testing.assert_allclose(eval_cm, eval_m, atol=1e-5)
    np.testing.assert_allclose(mids_cm, mids_m, atol=1e-5)

    # Move body by +0.05 m (+5.0 cm) and verify capsule velocity matches in m/s
    body_m.matrix_world = _FakeMatrix(np.array([[1, 0, 0, 0.05], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]]))
    body_cm.matrix_world = _FakeMatrix(np.array([[1, 0, 0, 5.0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]]))
    eval_m2, _ = lp._evaluate_capsules_bl(caps_m, body_m, None, dg, mids_m, 1.0 / 24.0, scale_length=1.0)
    eval_cm2, _ = lp._evaluate_capsules_bl(caps_cm, body_cm, None, dg, mids_cm, 1.0 / 24.0, scale_length=0.01)
    np.testing.assert_allclose(eval_cm2, eval_m2, atol=1e-5)
    assert eval_cm2[0, 7] == pytest.approx(0.05 * 24.0, abs=1e-4)

    # Joint-tracked capsule (end_bone_name) must also evaluate identically in meters across 1.0 vs 0.01
    joint_cap_m = lp._TrackedCapsule(
        name="thigh_l",
        bone_name="thigh_l",
        p0_local=(0.0, 0.0, 0.0),
        p1_local=(0.0, 0.0, -0.4),
        p0_rest_bl=(0.1, 0.0, 0.9),
        p1_rest_bl=(0.1, 0.0, 0.5),
        radius=0.06,
        end_bone_name="calf_l",
        joint_start_fraction=0.1,
        joint_end_fraction=0.9,
    )
    joint_cap_cm = lp._TrackedCapsule(
        name="thigh_l",
        bone_name="thigh_l",
        p0_local=(0.0, 0.0, 0.0),
        p1_local=(0.0, 0.0, -40.0),
        p0_rest_bl=(0.1, 0.0, 0.9),
        p1_rest_bl=(0.1, 0.0, 0.5),
        radius=0.06,
        end_bone_name="calf_l",
        joint_start_fraction=0.1,
        joint_end_fraction=0.9,
    )

    def _make_arm(scale_inv: float):
        arm = SimpleNamespace(
            matrix_world=_FakeMatrix(np.eye(4)),
            pose=SimpleNamespace(
                bones={
                    "thigh_l": SimpleNamespace(head=_FakeVector((0.1 * scale_inv, 0.0, 0.9 * scale_inv)), matrix=_FakeMatrix(np.eye(4))),
                    "calf_l": SimpleNamespace(head=_FakeVector((0.1 * scale_inv, 0.0, 0.5 * scale_inv)), matrix=_FakeMatrix(np.eye(4))),
                }
            ),
            data=SimpleNamespace(bones={}),
        )
        arm.evaluated_get = lambda _dg: arm
        return arm

    ev_jm, mids_jm = lp._evaluate_capsules_bl([joint_cap_m], body_m, _make_arm(1.0), dg, None, 1.0 / 24.0, scale_length=1.0)
    ev_jcm, mids_jcm = lp._evaluate_capsules_bl([joint_cap_cm], body_cm, _make_arm(100.0), dg, None, 1.0 / 24.0, scale_length=0.01)
    np.testing.assert_allclose(ev_jcm, ev_jm, atol=1e-5)
    np.testing.assert_allclose(mids_jcm, mids_jm, atol=1e-5)


def test_live_preview_apply_display_inverse_scale_and_skin_patch(addon, monkeypatch):
    lp = addon.live_preview
    monkeypatch.setattr(lp, "_tag_view3d_redraw", lambda: None)

    # Simple 4-vertex patch (3 active + 1 fixed rim)
    rest_m = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.1, 0.0, 0.0],
            [0.0, 0.1, 0.0],
            [0.1, 0.1, 0.0],
        ],
        dtype=np.float32,
    )
    tris = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int32)
    weights = np.array([1.0, 0.8, 0.6], dtype=np.float64)
    outward = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    delta_world_m = np.array([[0.0, 0.0, 0.015], [0.0, 0.0, 0.010], [0.0, 0.0, 0.005], [0.0, 0.0, 0.0]], dtype=np.float32)

    def _run_apply(scale: float):
        local_coords = (rest_m / scale).astype(np.float32)
        body = _FakeObject("Body", local_coords, tris)
        preview = _FakeObject("Preview", local_coords.copy(), tris)

        sess = lp.LivePreviewSession()
        sess._assert_safe_preview_write = lambda *_a, **_kw: None
        sess._get_collider = lambda: body
        sess._scene_scale_length = scale
        sess._out_coords = np.empty_like(local_coords)
        sess._last_cage_delta_bl = delta_world_m.copy()
        sess._packed_skin_body_ids = np.array([0, 1, 2], dtype=np.int64)
        sess._packed_skin_tet_ids = np.array([[0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 2, 3]], dtype=np.int64)
        sess._packed_skin_weights = np.array(
            [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], dtype=np.float32
        )
        sess._packed_skin_blend = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        sess._skin_has_overlap = False
        patch = SkinPatch(tris, weights, rest_m.astype(np.float64), outward)
        sess._skin_patches = [(slice(0, 3), np.array([0, 1, 2, 3], dtype=np.int64), patch)]

        sess._apply_preview_display(body, preview, None, local_coords, body_mw=body.matrix_world)
        # Return physical metric displacement written to preview mesh
        return (preview.data.vertices._coords - local_coords) * scale

    disp_m = _run_apply(1.0)
    disp_cm = _run_apply(0.01)
    assert float(np.max(np.abs(disp_m))) > 1e-4
    np.testing.assert_allclose(disp_cm, disp_m, atol=1e-5)


# ---------------------------------------------------------------------------
# 8. v0.9.0 modules: capsule_anatomy, proxy_preprocess, preroll, bake_exporter
# ---------------------------------------------------------------------------


def test_capsule_anatomy_thigh_fitting_parity_m_vs_cm(addon, monkeypatch):
    """CapsuleAnatomy + fit_interior_segment + _auto_fit_body_capsules match 1:1 in m vs cm."""
    lp = addon.live_preview

    # Cylinder-like thigh box around x=0.10 m, y=0.0 m, z in [0.45, 0.90] m with 0.08 m half-width
    body_m_v, body_tris = _make_box_mesh((0.02, -0.08, 0.40), (0.18, 0.08, 0.95))
    body_cm_v = body_m_v * 100.0
    body_m = _FakeObject("BodyM", body_m_v, body_tris)
    body_cm = _FakeObject("BodyCM", body_cm_v, body_tris)

    class _BoxBVH:
        def __init__(self, verts):
            arr = np.asarray([[float(v[0]), float(v[1]), float(v[2])] for v in verts], dtype=np.float64)
            self.lo = arr.min(axis=0)
            self.hi = arr.max(axis=0)

        def find_nearest(self, q):
            p = np.array([float(q.x), float(q.y), float(q.z)], dtype=np.float64)
            if np.all(p >= self.lo) and np.all(p <= self.hi):
                d_lo = p - self.lo
                d_hi = self.hi - p
                dists = np.concatenate([d_lo, d_hi])
                idx = int(np.argmin(dists))
                axis = idx % 3
                nearest = p.copy()
                normal = np.zeros(3, dtype=np.float64)
                if idx < 3:
                    nearest[axis] = self.lo[axis]
                    normal[axis] = -1.0
                else:
                    nearest[axis] = self.hi[axis]
                    normal[axis] = 1.0
                return _FakeVector(nearest), _FakeVector(normal), 0, float(dists[idx])
            clamped = np.clip(p, self.lo, self.hi)
            diff = p - clamped
            dist = float(np.linalg.norm(diff))
            normal = diff / max(dist, 1e-12)
            return _FakeVector(clamped), _FakeVector(normal), 0, dist

    monkeypatch.setattr(sys.modules["mathutils.bvhtree"].BVHTree, "FromPolygons", lambda w, _f, **_kw: _BoxBVH(w))

    def _make_rig(scale_inv: float):
        hips = SimpleNamespace(
            name="pelvis",
            head_local=_FakeVector((0.0, 0.0, 0.90 * scale_inv)),
            tail_local=_FakeVector((0.0, 0.0, 1.00 * scale_inv)),
            matrix_local=_FakeMatrix(np.eye(4)),
            parent=None,
            use_deform=True,
        )
        head = SimpleNamespace(
            name="head",
            head_local=_FakeVector((0.0, 0.0, 1.60 * scale_inv)),
            tail_local=_FakeVector((0.0, 0.0, 1.70 * scale_inv)),
            matrix_local=_FakeMatrix(np.eye(4)),
            parent=hips,
            use_deform=True,
        )
        thigh = SimpleNamespace(
            name="thigh_l",
            head_local=_FakeVector((0.10 * scale_inv, 0.0, 0.90 * scale_inv)),
            tail_local=_FakeVector((0.10 * scale_inv, 0.0, 0.98 * scale_inv)),  # reversed display tail
            matrix_local=_FakeMatrix(np.eye(4)),
            parent=hips,
            use_deform=True,
        )
        calf = SimpleNamespace(
            name="calf_l",
            head_local=_FakeVector((0.10 * scale_inv, 0.0, 0.45 * scale_inv)),
            tail_local=_FakeVector((0.10 * scale_inv, 0.0, 0.05 * scale_inv)),
            matrix_local=_FakeMatrix(np.eye(4)),
            parent=thigh,
            use_deform=True,
        )
        pose_bones = {
            "thigh_l": SimpleNamespace(name="thigh_l", head=thigh.head_local, matrix=_FakeMatrix(np.eye(4))),
            "calf_l": SimpleNamespace(name="calf_l", head=calf.head_local, matrix=_FakeMatrix(np.eye(4))),
        }
        arm = SimpleNamespace(
            matrix_world=_FakeMatrix(np.eye(4)),
            pose=SimpleNamespace(bones=pose_bones),
            data=SimpleNamespace(bones=[hips, head, thigh, calf]),
        )
        arm.evaluated_get = lambda _dg: arm
        return arm

    dg = object()
    caps_m = lp._auto_fit_body_capsules(
        body_m, _make_rig(1.0), body_m_v.astype(np.float64), np.zeros((0, 3), dtype=np.float64), depsgraph=dg, scale_length=1.0
    )
    caps_cm = lp._auto_fit_body_capsules(
        body_cm, _make_rig(100.0), body_m_v.astype(np.float64), np.zeros((0, 3), dtype=np.float64), depsgraph=dg, scale_length=0.01
    )
    thigh_m = [c for c in caps_m if c.name == "thigh_l"]
    thigh_cm = [c for c in caps_cm if c.name == "thigh_l"]
    assert len(thigh_m) == 1 and len(thigh_cm) == 1
    assert thigh_cm[0].end_bone_name == thigh_m[0].end_bone_name == "calf_l"
    assert thigh_cm[0].radius == pytest.approx(thigh_m[0].radius, abs=1e-5)
    np.testing.assert_allclose(thigh_cm[0].p0_rest_bl, thigh_m[0].p0_rest_bl, atol=1e-5)
    np.testing.assert_allclose(thigh_cm[0].p1_rest_bl, thigh_m[0].p1_rest_bl, atol=1e-5)
    assert thigh_cm[0].joint_start_fraction == pytest.approx(thigh_m[0].joint_start_fraction, abs=1e-5)
    assert thigh_cm[0].joint_end_fraction == pytest.approx(thigh_m[0].joint_end_fraction, abs=1e-5)


def test_proxy_preprocess_check_authored_pairs_metric_parity(addon):
    """Metric-scaled coordinates give identical authored-overlap acceptance in 1.0 vs 0.01 scenes."""
    pp = addon.proxy_preprocess
    # Two intersecting triangles in meters
    raw_m = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.04, 0.0, 0.0],
            [0.02, 0.04, 0.0],
            [0.02, 0.02, -0.02],
            [0.02, 0.02, 0.02],
            [0.06, 0.02, 0.0],
        ],
        dtype=np.float64,
    )
    tris = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)
    src = np.arange(6, dtype=np.int32)
    fids = np.arange(2, dtype=np.int32)

    # Identical physical geometry in a cm scene (raw_cm = raw_m * 100.0) scaled by unit=0.01
    raw_cm = raw_m * 100.0
    unit = 0.01
    # Tiny float32-scale perturbation of 5e-9 m (5e-7 cm): passes in meters, would fail if unscaled cm!
    proposed_m = raw_m.copy()
    proposed_m[0, 0] += 5e-9
    proposed_cm = raw_cm.copy()
    proposed_cm[0, 0] += 5e-9 / unit

    assert pp.check_authored_pairs(raw_m, tris, proposed_m, tris, src, fids, True) == 1
    assert pp.check_authored_pairs(raw_cm * unit, tris, proposed_cm * unit, tris, src, fids, True) == 1
    # Confirm unscaled cm coordinates would have falsely failed the 1e-8 m provenance tolerance
    with pytest.raises(ValueError, match="provenance"):
        pp.check_authored_pairs(raw_cm, tris, proposed_cm, tris, src, fids, True)


def test_preroll_pose_ramp_bind_tolerance_scales_with_scene_units(addon, monkeypatch):
    """PoseRamp.open scales translation bind-pose tolerance by scene_scale_length."""
    pr = addon.preroll
    bpy_mod = sys.modules["bpy"]
    bpy_mod.data.objects.new = lambda name, _data: SimpleNamespace(name=name)
    bpy_mod.data.objects.remove = lambda _obj, do_unlink=True: None

    def _run_open(scale: float, pos_err_bl: float):
        rest_mat = np.eye(4, dtype=np.float64)
        rest_mat[2, 3] = 1.65 / scale if scale > 0.0 else 1.65
        eval_mat = rest_mat.copy()
        eval_mat[2, 3] += pos_err_bl

        class _Constraints(list):
            def new(self, ctype):
                c = SimpleNamespace(type=ctype)
                self.append(c)
                return c

        pose_bone = SimpleNamespace(
            name="head",
            constraints=_Constraints(),
            matrix=eval_mat,
            bone=SimpleNamespace(matrix_local=rest_mat),
        )
        rig = SimpleNamespace(
            name="Armature",
            type="ARMATURE",
            parent=None,
            modifiers=[],
            data=SimpleNamespace(pose_position="POSE"),
            pose=SimpleNamespace(bones=[pose_bone]),
        )
        rig.as_pointer = lambda: id(rig)
        rig.evaluated_get = lambda _dg: rig

        scene = _make_scene(scale_length=scale)
        scene.collection = SimpleNamespace(objects=SimpleNamespace(link=lambda _o: None))
        ctx = SimpleNamespace(
            scene=scene,
            view_layer=SimpleNamespace(update=lambda: None),
            evaluated_depsgraph_get=lambda: object(),
        )
        ramp = pr.PoseRamp(ctx)
        ramp.open([rig])
        ramp.close()

    # 1e-6 m physical float32 rounding (1e-4 cm in cm scene) must succeed
    _run_open(1.0, 1e-6)
    _run_open(0.01, 1e-4)

    # 5e-5 m physical drift (5e-3 cm in cm scene) must fail in both metric and cm scenes
    with pytest.raises(ValueError, match="Cannot establish true pre-roll bind pose"):
        _run_open(1.0, 5e-5)
    with pytest.raises(ValueError, match="Cannot establish true pre-roll bind pose"):
        _run_open(0.01, 5e-3)

    # Invalid scale_length must fail fast
    with pytest.raises(ValueError, match="Invalid scene unit scale"):
        _run_open(0.0, 0.0)


def test_bake_exporter_validates_and_records_scene_scale_length(addon, tmp_path, monkeypatch):
    """export_baked_cache rejects invalid scale_length before touching scene state and records scale_length."""
    bx = addon.bake_exporter
    lp = addon.live_preview
    monkeypatch.setattr(lp, "ensure_live_preview_stopped", lambda *_a, **_kw: {"ok": True, "was_active": False})
    monkeypatch.setattr(bx, "ensure_object_mode", lambda *_a, **_kw: None)

    out_abc = tmp_path / "character.abc"
    settings = SimpleNamespace(
        body_object=None,
        proxy_collider=None,
        soft_items=[],
        cloth_items=[],
        frame_start=1,
        frame_end=5,
    )

    # Invalid scale_length fails fast before collecting objects or touching scene state
    for bad in (0.0, -0.01, float("nan"), float("inf")):
        bad_ctx = _make_context(_make_scene(scale_length=bad))
        with pytest.raises(ValueError, match="Invalid scene unit scale"):
            bx.export_baked_cache(bad_ctx, settings, out_abc, export_format="ALEMBIC")

    # Valid non-metric scale_length (0.01) exports cleanly and records scale_length in receipt
    body = _FakeObject("Body", np.zeros((3, 3), dtype=np.float32), np.array([[0, 1, 2]], dtype=np.int32))
    body.modifiers = [SimpleNamespace(type="MESH_CACHE", name="NeDO_Body_Cache", show_viewport=True, show_render=True, filepath="")]
    body.hide_viewport = False
    body.hide_select = False
    body.hide_get = lambda: False
    body.hide_set = lambda _v: None
    body.select_get = lambda: False
    body.select_set = lambda _v: None
    settings.body_object = body

    class _SceneObjects(list):
        def __contains__(self, item):
            if isinstance(item, str):
                return any(o.name == item for o in self)
            return super().__contains__(item)

    scene = _make_scene(scale_length=0.01)
    scene.objects = _SceneObjects([body])
    scene.frame_start = 1
    scene.frame_end = 5
    ctx = _make_context(scene)
    ctx.view_layer = SimpleNamespace(
        objects=SimpleNamespace(active=body),
        update=lambda: None,
    )

    def _fake_alembic_export(**kw):
        Path(kw["filepath"]).write_bytes(b"ALEMBIC_DATA")
        return {"FINISHED"}

    sys.modules["bpy"].ops.wm.alembic_export = _fake_alembic_export
    res = bx.export_baked_cache(ctx, settings, out_abc, export_format="ALEMBIC")
    assert res["ok"] is True
    assert res["scale_length"] == pytest.approx(0.01)

