# SPDX-License-Identifier: Apache-2.0
"""Pure-Python unit tests for pre-roll playback directory range alignment in ``bake_exporter``."""

from __future__ import annotations

import importlib
from pathlib import Path
import struct
import sys
import types
from typing import Any
from unittest import mock

import pytest


def _write_pc2(path: Path, num_points: int, num_samples: int) -> Path:
    """Write a minimal valid PC2 file with ``num_points`` vertices and ``num_samples`` frames."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack("<12siiffi", b"POINTCACHE2\0", 1, num_points, 0.0, 1.0, num_samples)
    payload = b"\x00" * (12 * num_points * num_samples)
    path.write_bytes(header + payload)
    return path


class _FakeSceneObjects(dict):
    """Dict-like scene.objects that iterates over objects (like Blender's bpy_prop_collection)."""

    def __iter__(self):
        return iter(self.values())


class _FakeObject:
    def __init__(
        self,
        name: str,
        *,
        modifiers: list[Any] | None = None,
        props: dict[str, Any] | None = None,
    ) -> None:
        self.name = name
        self.type = "MESH"
        self.data = types.SimpleNamespace(vertices=[0, 1, 2])
        self.modifiers = list(modifiers or [])
        self.hide_viewport = False
        self.hide_select = False
        self._hidden = False
        self._selected = False
        self._props = dict(props or {})

    def get(self, key: str, default: Any = None) -> Any:
        return self._props.get(key, default)

    def as_pointer(self) -> int:
        return id(self)

    def select_get(self) -> bool:
        return self._selected

    def select_set(self, state: bool) -> None:
        self._selected = bool(state)

    def hide_get(self) -> bool:
        return self._hidden

    def hide_set(self, state: bool) -> None:
        self._hidden = bool(state)


def _mesh_cache_mod(
    filepath: Path,
    *,
    frame_start: int,
    name: str = "NeDO_Cloth_Cache",
    show_viewport: bool = True,
    show_render: bool = True,
) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        type="MESH_CACHE",
        name=name,
        filepath=str(filepath),
        frame_start=frame_start,
        show_viewport=show_viewport,
        show_render=show_render,
    )


def _surface_deform_mod(
    target: _FakeObject,
    *,
    name: str = "NeDO_ClothFollow_Dress",
    is_bound: bool = True,
    show_viewport: bool = True,
    show_render: bool = True,
) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        type="SURFACE_DEFORM",
        name=name,
        target=target,
        is_bound=is_bound,
        show_viewport=show_viewport,
        show_render=show_render,
    )


def _make_bpy_stub():
    """Create a minimal ``bpy`` + ``mathutils`` stub package for pure-Python unit tests."""
    bpy_mod = types.ModuleType("bpy")

    class _BaseBlenderType:
        pass

    bpy_types = types.ModuleType("bpy.types")
    for attr in (
        "Context",
        "Object",
        "Scene",
        "Mesh",
        "ViewLayer",
        "UILayout",
        "Event",
        "Operator",
        "Panel",
        "UIList",
        "PropertyGroup",
        "AddonPreferences",
    ):
        setattr(bpy_types, attr, _BaseBlenderType)

    bpy_props = types.ModuleType("bpy.props")
    for p_name in (
        "BoolProperty",
        "IntProperty",
        "FloatProperty",
        "FloatVectorProperty",
        "StringProperty",
        "EnumProperty",
        "PointerProperty",
        "CollectionProperty",
    ):
        setattr(bpy_props, p_name, lambda *_a, **_kw: None)

    bpy_app = types.SimpleNamespace(
        translations=types.SimpleNamespace(locale="en_US"),
        timers=types.SimpleNamespace(
            register=lambda *_a, **_kw: None,
            unregister=lambda *_a, **_kw: None,
            is_registered=lambda *_a, **_kw: False,
        ),
        handlers=types.SimpleNamespace(
            frame_change_post=[],
            depsgraph_update_post=[],
            load_pre=[],
            load_post=[],
            save_pre=[],
            save_post=[],
            render_pre=[],
            undo_pre=[],
            undo_post=[],
            redo_post=[],
            persistent=lambda fn: fn,
        ),
        version=(4, 2, 0),
    )

    bpy_mod.types = bpy_types
    bpy_mod.props = bpy_props
    bpy_mod.app = bpy_app
    bpy_mod.context = types.SimpleNamespace(scene=None, view_layer=None, mode="OBJECT", active_object=None)
    bpy_mod.data = types.SimpleNamespace(objects={}, meshes={}, scenes=[], filepath="")
    bpy_mod.ops = types.SimpleNamespace(wm=types.SimpleNamespace())
    bpy_mod.path = types.SimpleNamespace(abspath=lambda p: str(p))
    bpy_mod.utils = types.SimpleNamespace(register_class=lambda c: None, unregister_class=lambda c: None)

    class _StubVector(tuple):
        def __new__(cls, coords=(0.0, 0.0, 0.0)):
            return super().__new__(cls, coords)

        def normalized(self):
            return self

    mathutils_mod = types.ModuleType("mathutils")
    mathutils_mod.Vector = _StubVector
    mathutils_mod.Matrix = type("Matrix", (), {})
    mathutils_mod.Euler = type("Euler", (), {})
    mathutils_mod.Quaternion = type("Quaternion", (), {})
    mathutils_mod.kdtree = types.SimpleNamespace(KDTree=type("KDTree", (), {}))
    bvhtree_mod = types.ModuleType("mathutils.bvhtree")
    bvhtree_mod.BVHTree = type("BVHTree", (), {})
    mathutils_mod.bvhtree = bvhtree_mod

    bmesh_mod = types.ModuleType("bmesh")
    gpu_mod = types.ModuleType("gpu")
    gpu_mod.shader = types.SimpleNamespace(from_builtin=lambda *_a, **_kw: None)
    gpu_mod.state = types.SimpleNamespace(blend_set=lambda *_a, **_kw: None, line_width_set=lambda *_a, **_kw: None)
    gpu_extras_mod = types.ModuleType("gpu_extras")
    gpu_extras_batch = types.ModuleType("gpu_extras.batch")
    gpu_extras_batch.batch_for_shader = lambda *_a, **_kw: None
    gpu_extras_mod.batch = gpu_extras_batch

    return {
        "bpy": bpy_mod,
        "bpy.types": bpy_types,
        "bpy.props": bpy_props,
        "bmesh": bmesh_mod,
        "gpu": gpu_mod,
        "gpu_extras": gpu_extras_mod,
        "gpu_extras.batch": gpu_extras_batch,
        "mathutils": mathutils_mod,
        "mathutils.bvhtree": bvhtree_mod,
    }


@pytest.fixture()
def stubbed_blender_nedo():
    """Import ``blender_nedo`` submodules with a clean stubbed ``bpy`` environment."""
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
        lp = importlib.import_module("blender_nedo.live_preview")
        bake = importlib.import_module("blender_nedo.bake_exporter")
        yield types.SimpleNamespace(
            bpy=stubs["bpy"],
            live_preview=lp,
            bake_exporter=bake,
        )
    finally:
        for k in list(sys.modules):
            if k == "blender_nedo" or k.startswith("blender_nedo.") or k in stubs:
                sys.modules.pop(k, None)
        sys.modules.update(saved)


def _make_export_env(stubbed_blender_nedo, objects: list[_FakeObject], *, frame_start: int = 1, frame_end: int = 50):
    """Build fake context, settings, and export operator recorders."""
    scene_objs = _FakeSceneObjects({obj.name: obj for obj in objects})
    settings = types.SimpleNamespace(
        body_object=objects[0] if objects else None,
        cloth_items=[],
        soft_items=[],
        proxy_collider=None,
        frame_start=frame_start,
        frame_end=frame_end,
    )

    class _FakeScene:
        def __init__(self) -> None:
            self.objects = scene_objs
            self.nedo_settings = settings
            self.frame_start = frame_start
            self.frame_end = frame_end
            self.frame_current = frame_start

        def frame_set(self, frame: int) -> None:
            self.frame_current = int(frame)

    scene = _FakeScene()
    view_layer = types.SimpleNamespace(
        objects=types.SimpleNamespace(active=None),
        update=lambda: None,
    )
    ctx = types.SimpleNamespace(scene=scene, view_layer=view_layer, mode="OBJECT")

    calls: list[dict[str, Any]] = []

    def _make_op(fmt_name: str):
        def _op(**kwargs):
            Path(kwargs["filepath"]).write_bytes(b"MOCK_BAKED_EXPORT")
            calls.append(
                {
                    "op": fmt_name,
                    "kwargs": dict(kwargs),
                    "scene_range": (scene.frame_start, scene.frame_end),
                }
            )
            return {"FINISHED"}

        return _op

    stubbed_blender_nedo.bpy.ops.wm.alembic_export = _make_op("ALEMBIC")
    stubbed_blender_nedo.bpy.ops.wm.usd_export = _make_op("USD")
    return ctx, settings, calls


def _run_export(stubbed_blender_nedo, ctx, settings, out_path: Path, **kwargs):
    ok_guard = {"ok": True, "was_active": False, "cleanup_errors": [], "reason": "export_baked_cache"}
    with (
        mock.patch.object(stubbed_blender_nedo.live_preview, "ensure_live_preview_stopped", return_value=ok_guard),
        mock.patch.object(stubbed_blender_nedo.bake_exporter, "ensure_object_mode", lambda *_a, **_kw: None),
    ):
        return stubbed_blender_nedo.bake_exporter.export_baked_cache(ctx, settings, out_path, **kwargs)


def test_preroll_dir_regex_matching(stubbed_blender_nedo) -> None:
    pattern = stubbed_blender_nedo.bake_exporter._PREROLL_PLAYBACK_DIR_RE
    assert pattern.fullmatch("preroll_playback") is not None
    assert pattern.fullmatch("preroll_playback_" + "0123456789abcdef" * 2) is not None

    for non_match in (
        "preroll_playback_custom",
        "preroll_playback_backup",
        "preroll_playback_deadbeef",
        "preroll_playback_" + "0123456789ABCDEF" * 2,
        "preroll_playback_" + "a" * 31,
        "preroll_playback_" + "a" * 33,
        "job_20270101",
    ):
        assert pattern.fullmatch(non_match) is None, non_match


@pytest.mark.parametrize(
    "dir_name",
    [
        "preroll_playback",
        "preroll_playback_" + "0123456789abcdef" * 2,
    ],
)
@pytest.mark.parametrize("export_format,ext", [("ALEMBIC", ".abc"), ("USD", ".usdc")])
def test_preroll_playback_auto_align_subrange_and_bounds(
    stubbed_blender_nedo,
    tmp_path: Path,
    dir_name: str,
    export_format: str,
    ext: str,
) -> None:
    pc2 = _write_pc2(tmp_path / dir_name / "cloth_0.pc2", num_points=3, num_samples=5)
    body = _FakeObject("Body", modifiers=[_mesh_cache_mod(pc2, frame_start=10)])
    ctx, settings, calls = _make_export_env(stubbed_blender_nedo, [body], frame_start=1, frame_end=50)

    # 1. Stale settings auto-align to [10, 14]
    out_auto = tmp_path / f"auto_{dir_name}{ext}"
    receipt = _run_export(stubbed_blender_nedo, ctx, settings, out_auto, export_format=export_format)
    assert receipt["frame_range"] == [10, 14]
    assert calls[-1]["scene_range"] == (10, 14)

    # 2. Explicit valid sub-range exports [11, 13]
    out_sub = tmp_path / f"sub_{dir_name}{ext}"
    receipt_sub = _run_export(
        stubbed_blender_nedo,
        ctx,
        settings,
        out_sub,
        export_format=export_format,
        frame_start=11,
        frame_end=13,
    )
    assert receipt_sub["frame_range"] == [11, 13]
    assert calls[-1]["scene_range"] == (11, 13)

    # 3. Explicit out-of-range start or end raises ValueError
    with pytest.raises(ValueError, match="original pre-roll playback range 10..14"):
        _run_export(
            stubbed_blender_nedo,
            ctx,
            settings,
            tmp_path / f"bad_start{ext}",
            export_format=export_format,
            frame_start=9,
        )
    with pytest.raises(ValueError, match="original pre-roll playback range 10..14"):
        _run_export(
            stubbed_blender_nedo,
            ctx,
            settings,
            tmp_path / f"bad_end{ext}",
            export_format=export_format,
            frame_end=15,
        )


@pytest.mark.parametrize(
    "dir_name",
    [
        "job_ordinary_001",
        "preroll_playback_custom",
        "preroll_playback_backup",
        "preroll_playback_01234567",
    ],
)
def test_non_preroll_and_custom_suffix_dirs_keep_settings_range(
    stubbed_blender_nedo,
    tmp_path: Path,
    dir_name: str,
) -> None:
    pc2 = _write_pc2(tmp_path / dir_name / "cloth_0.pc2", num_points=3, num_samples=5)
    body = _FakeObject("Body", modifiers=[_mesh_cache_mod(pc2, frame_start=10)])
    ctx, settings, calls = _make_export_env(stubbed_blender_nedo, [body], frame_start=1, frame_end=50)

    receipt = _run_export(stubbed_blender_nedo, ctx, settings, tmp_path / f"{dir_name}.abc", export_format="ALEMBIC")
    assert receipt["frame_range"] == [1, 50]
    assert calls[-1]["scene_range"] == (1, 50)


def test_amd_preroll_surface_deform_follower_range_enforced(stubbed_blender_nedo, tmp_path: Path) -> None:
    pc2 = _write_pc2(tmp_path / "preroll_playback" / "cloth_0.pc2", num_points=3, num_samples=4)
    proxy = _FakeObject(
        "Dress_SimProxy",
        modifiers=[_mesh_cache_mod(pc2, frame_start=20)],
        props={"nedo_cloth_proxy_owner": "a" * 32},
    )
    dress = _FakeObject("Dress", modifiers=[_surface_deform_mod(proxy)])
    ctx, settings, calls = _make_export_env(stubbed_blender_nedo, [dress, proxy], frame_start=1, frame_end=100)
    settings.body_object = None
    settings.cloth_items = [types.SimpleNamespace(obj=dress)]

    receipt = _run_export(stubbed_blender_nedo, ctx, settings, tmp_path / "follower.usdc", export_format="USD")
    assert receipt["objects"] == ["Dress"]
    assert receipt["frame_range"] == [20, 23]
    assert calls[-1]["scene_range"] == (20, 23)

    with pytest.raises(ValueError, match="original pre-roll playback range 20..23"):
        _run_export(
            stubbed_blender_nedo,
            ctx,
            settings,
            tmp_path / "follower_bad.usdc",
            export_format="USD",
            frame_start=19,
        )


def test_multiple_preroll_caches_intersection_and_disjoint_rejection(stubbed_blender_nedo, tmp_path: Path) -> None:
    pc2_amd = _write_pc2(tmp_path / "preroll_playback" / "cloth_0.pc2", num_points=3, num_samples=11)  # 10..20
    pc2_hex = _write_pc2(
        tmp_path / ("preroll_playback_" + "f" * 32) / "cloth_1.pc2", num_points=3, num_samples=7
    )  # 12..18
    body = _FakeObject("Body", modifiers=[_mesh_cache_mod(pc2_amd, frame_start=10)])
    skirt = _FakeObject("Skirt", modifiers=[_mesh_cache_mod(pc2_hex, frame_start=12)])
    ctx, settings, _ = _make_export_env(stubbed_blender_nedo, [body, skirt], frame_start=1, frame_end=50)
    settings.cloth_items = [types.SimpleNamespace(obj=skirt)]

    receipt = _run_export(stubbed_blender_nedo, ctx, settings, tmp_path / "intersect.abc", export_format="ALEMBIC")
    assert receipt["frame_range"] == [12, 18]

    with pytest.raises(ValueError, match="original pre-roll playback range 12..18"):
        _run_export(
            stubbed_blender_nedo,
            ctx,
            settings,
            tmp_path / "intersect_bad.abc",
            export_format="ALEMBIC",
            frame_start=11,
        )

    # Disjoint ranges: 10..12 and 15..18 -> empty intersection raises ValueError
    pc2_disjoint_a = _write_pc2(tmp_path / "a" / "preroll_playback" / "cloth_0.pc2", num_points=3, num_samples=3)
    pc2_disjoint_b = _write_pc2(tmp_path / "b" / "preroll_playback" / "cloth_1.pc2", num_points=3, num_samples=4)
    obj_a = _FakeObject("ObjA", modifiers=[_mesh_cache_mod(pc2_disjoint_a, frame_start=10)])
    obj_b = _FakeObject("ObjB", modifiers=[_mesh_cache_mod(pc2_disjoint_b, frame_start=15)])
    ctx_d, settings_d, _ = _make_export_env(stubbed_blender_nedo, [obj_a, obj_b], frame_start=1, frame_end=50)
    settings_d.cloth_items = [types.SimpleNamespace(obj=obj_b)]

    with pytest.raises(ValueError, match="Invalid export frame range"):
        _run_export(stubbed_blender_nedo, ctx_d, settings_d, tmp_path / "disjoint.abc", export_format="ALEMBIC")
