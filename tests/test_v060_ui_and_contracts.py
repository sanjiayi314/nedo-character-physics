# SPDX-License-Identifier: Apache-2.0
"""v0.6.0 add-on layer: properties, i18n, operators, API helpers, GPUDock client and exporter alignment.

Static / pure-Python tests run under plain ``python -m pytest -q`` (``bpy`` is stubbed only while
the Blender-facing modules are imported). The ``test_blender_*`` tests need a real ``bpy``; they
skip under pytest and run when this file is executed by Blender:

    blender --background --factory-startup --python-exit-code 1 --python tests/test_v060_ui_and_contracts.py
"""

from __future__ import annotations

import ast
import contextlib
import importlib
import inspect
import json
import re
import sys
import tempfile
import types
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
PKG_DIR = REPO_ROOT / "blender_nedo"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    import bpy  # type: ignore[import-not-found]

    HAS_BPY = True
except ImportError:
    bpy = None
    HAS_BPY = False

try:
    import pytest
except ImportError:  # Blender's Python
    pytest = None


class SkipTest(Exception):
    pass


def skip(msg: str):
    if pytest is not None:
        pytest.skip(msg)
    raise SkipTest(msg)


def _need_bpy() -> None:
    if not HAS_BPY:
        skip("requires Blender (bpy)")


@contextlib.contextmanager
def expect_error(exc_type, match: str = ""):
    try:
        yield
    except exc_type as exc:
        assert re.search(match, str(exc)), f"error {exc!r} does not match {match!r}"
    else:
        raise AssertionError(f"{exc_type.__name__} was not raised")


_BL_MODULES: dict[str, object] = {}


def _blender_module(name: str):
    """Import ``blender_nedo.<name>``; with a stubbed bpy/bmesh/mathutils when Blender is absent."""
    if name in _BL_MODULES:
        return _BL_MODULES[name]
    if HAS_BPY:
        mod = importlib.import_module(f"blender_nedo.{name}")
        _BL_MODULES[name] = mod
        return mod
    stub_names = ["bpy", "bpy.props", "bmesh", "mathutils", "mathutils.bvhtree"]
    touched = stub_names + ["blender_nedo"]
    saved = {n: sys.modules.get(n) for n in touched}
    saved.update({n: m for n, m in sys.modules.items() if n.startswith("blender_nedo.")})
    try:
        for n in stub_names:
            sys.modules[n] = mock.MagicMock(name=n)
        pkg = types.ModuleType("blender_nedo")
        pkg.__path__ = [str(PKG_DIR)]
        sys.modules["blender_nedo"] = pkg
        mod = importlib.import_module(f"blender_nedo.{name}")
    finally:
        for n in list(sys.modules):
            if n.startswith("blender_nedo."):
                del sys.modules[n]
        for n, m in saved.items():
            if m is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = m
    _BL_MODULES[name] = mod
    return mod


def _src(name: str) -> str:
    return (PKG_DIR / name).read_text(encoding="utf-8")


def _class_fields(tree: ast.Module) -> dict[str, dict[str, ast.AnnAssign]]:
    out: dict[str, dict[str, ast.AnnAssign]] = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            out[node.name] = {
                stmt.target.id: stmt
                for stmt in node.body
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name)
            }
    return out


def _kwarg(call: ast.Call, name: str):
    for kw in call.keywords:
        if kw.arg == name:
            return ast.literal_eval(kw.value) if not isinstance(kw.value, ast.Name) else kw.value.id
    raise KeyError(name)


# ---------------------------------------------------------------------------
# Static contracts: properties.py / i18n.py
# ---------------------------------------------------------------------------


def test_v060_property_definitions_match_contract():
    tree = ast.parse(_src("properties.py"))
    fields = _class_fields(tree)

    stitch = fields["NedoCrossStitchItem"]
    assert set(stitch) == {"cloth_a_index", "cloth_b_index", "vgroup_a", "vgroup_b", "break_frame", "stiffness"}
    assert _kwarg(stitch["cloth_a_index"].annotation, "default") == 0 and _kwarg(stitch["cloth_a_index"].annotation, "min") == 0
    assert _kwarg(stitch["cloth_b_index"].annotation, "default") == 1
    assert _kwarg(stitch["break_frame"].annotation, "default") == -1 and _kwarg(stitch["break_frame"].annotation, "min") == -1
    assert _kwarg(stitch["stiffness"].annotation, "default") == 2000.0
    assert _kwarg(stitch["stiffness"].annotation, "min") == 1.0 and _kwarg(stitch["stiffness"].annotation, "max") == 1e6

    soft = fields["NedoSoftItem"]
    gs = soft["gravity_scale"].annotation
    assert (_kwarg(gs, "default"), _kwarg(gs, "min"), _kwarg(gs, "max")) == (1.0, 0.0, 1.0)
    assert _kwarg(gs, "subtype") == "FACTOR" and _kwarg(gs, "update") == "_on_soft_gravity_scale_update"
    assert _kwarg(soft["pin_attachment_mode"].annotation, "items") == "_items_pin_attachment_mode"

    cloth = fields["NedoClothItem"]
    assert _kwarg(cloth["pin_stiffness"].annotation, "default") == 0.0 and _kwarg(cloth["pin_stiffness"].annotation, "max") == 1e6
    assert _kwarg(cloth["pin_axes"].annotation, "items") == "_items_pin_axes"

    scene = fields["NedoSceneSettings"]
    expected_defaults = {
        "cross_stitch_active_index": 0,
        "draft_mode": False,
        "deep_preflight": False,
        "use_post_release_friction": False,
        "post_release_friction": 0.18,
        "post_release_frame": -1,
        "keep_remote_runtime": False,
        "reuse_remote_runtime": "",
        "max_reconnects": 5,
    }
    for name, default in expected_defaults.items():
        assert name in scene, name
        assert _kwarg(scene[name].annotation, "default") == default, name
    assert "cross_stitch_items" in scene
    assert (_kwarg(scene["max_reconnects"].annotation, "min"), _kwarg(scene["max_reconnects"].annotation, "max")) == (0, 20)
    assert (_kwarg(scene["post_release_friction"].annotation, "max")) == 2.0

    # CrossStitchItem must be registered before NedoSceneSettings, which points at it.
    classes: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "_CLASSES" for t in node.targets):
            classes = [e.id for e in node.value.elts]
    assert classes.index("NedoCrossStitchItem") < classes.index("NedoSceneSettings")


def _i18n_tables():
    tree = ast.parse(_src("i18n.py"))
    tables = {}
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id in {"_ENUMS_ZH", "_ENUMS_EN", "_STRINGS"}:
                tables[node.target.id] = ast.literal_eval(node.value)
    return tables["_ENUMS_ZH"], tables["_ENUMS_EN"], tables["_STRINGS"]


def test_v060_enum_items_are_bilingual_and_ordered():
    zh, en, _strings = _i18n_tables()
    ids = lambda table, key: [item[0] for item in table[key]]  # noqa: E731
    # backward compatible default indices stay put
    assert ids(en, "recess_mode") == ["MONOTONIC_REMESH", "RADIAL_NORMAL", "FOOTPRINT_REMESH"]
    assert ids(en, "pin_mode") == ["OFF", "AUDIT", "CORRECT", "RIGID_KABSCH"]
    assert ids(en, "pin_attachment_mode") == ["AUTO", "TRIANGLE", "RIGID_KABSCH"]
    assert en["pin_attachment_mode"][0][2] == "Follow Global Pin Mode"
    assert zh["pin_attachment_mode"][0][2] == "跟随全局固定模式"
    assert ids(en, "pin_axes") == ["XYZ", "Z", "XY", "X", "Y"]
    for key in ("recess_mode", "pin_mode", "pin_attachment_mode", "pin_axes"):
        assert ids(zh, key) == ids(en, key), key
        for z_item, e_item in zip(zh[key], en[key]):
            assert re.search(r"[\u4e00-\u9fff]", z_item[1]) and re.search(r"[\u4e00-\u9fff]", z_item[2]), z_item
            assert not re.search(r"[\u4e00-\u9fff]", e_item[1] + e_item[2]), e_item
    # every enum id the exporter accepts is selectable in the UI
    exporter_src = _src("exporter.py")
    modes = ast.literal_eval(re.search(r"VALID_PIN_MODES = (\(.*?\))", exporter_src).group(1))
    assert sorted(m.upper() for m in modes) == sorted(ids(en, "pin_mode"))


NEW_UI_KEYS = (
    "soft_gravity_scale", "soft_pin_attachment", "cloth_pin_stiffness", "cloth_pin_axes", "btn_sync_rigid_cores",
    "draft_mode", "deep_preflight", "cross_stitch_label", "cross_stitch_hint", "cross_stitch_cloth_a",
    "cross_stitch_cloth_b", "cross_stitch_vg_a", "cross_stitch_vg_b", "cross_stitch_break",
    "cross_stitch_stiffness", "use_post_release_friction", "post_release_friction", "post_release_frame",
    "colab_resilience_label", "max_reconnects", "keep_remote_runtime", "reuse_remote_runtime",
)


def test_v060_ui_strings_exist_in_both_languages():
    _zh, _en, strings = _i18n_tables()
    for key in NEW_UI_KEYS:
        assert key in strings, key
        zh_text, en_text = strings[key]
        assert re.search(r"[\u4e00-\u9fff]", zh_text), key
        assert en_text and not re.search(r"[\u4e00-\u9fff]", en_text), key
    ui_src = _src("ui.py")  # some keys are looked up through loops, so match quoted keys
    missing = [k for k in NEW_UI_KEYS if f'"{k}"' not in ui_src]
    assert not missing, missing


def test_v060_ui_and_operator_registration_contract():
    ops_tree = ast.parse(_src("operators.py"))
    idnames: dict[str, str] = {}
    registered: set[str] = set()
    for node in ops_tree.body:
        if isinstance(node, ast.ClassDef):
            for stmt in node.body:
                if isinstance(stmt, ast.Assign) and stmt.targets[0].id == "bl_idname":
                    idnames[node.name] = stmt.value.value
        elif isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "_CLASSES" for t in node.targets):
            registered = {e.id for e in node.value.elts}
    for cls, idname in (
        ("NEDO_OT_cross_stitch_add", "nedo.cross_stitch_add"),
        ("NEDO_OT_cross_stitch_remove", "nedo.cross_stitch_remove"),
        ("NEDO_OT_sync_rigid_cores", "nedo.sync_rigid_cores"),
    ):
        assert idnames[cls] == idname and cls in registered, cls
    ui_src = _src("ui.py")
    for idname in ("nedo.cross_stitch_add", "nedo.cross_stitch_remove", "nedo.sync_rigid_cores"):
        assert f'"{idname}"' in ui_src, idname
    ui_tree = ast.parse(ui_src)
    ui_registered: set[str] = set()
    for node in ui_tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "_CLASSES" for t in node.targets):
            ui_registered = {e.id for e in node.value.elts}
    assert "NEDO_UL_cross_stitch_list" in ui_registered
    for prop in (
        "gravity_scale", "pin_attachment_mode", "pin_stiffness", "pin_axes", "draft_mode", "deep_preflight",
        "use_post_release_friction", "post_release_friction", "post_release_frame", "max_reconnects",
        "keep_remote_runtime", "reuse_remote_runtime", "recess_mode", "pin_mode",
    ):
        assert re.search(rf"[\"']{prop}[\"']", ui_src), prop
    ops_src = _src("operators.py")
    assert "deep=bool(settings.deep_preflight)" in ops_src
    for kw in ("draft_mode=", "keep_runtime=", "reuse_runtime=", "max_reconnects="):
        assert kw in ops_src, kw


def test_v060_exporter_has_no_optional_property_shim():
    src = _src("exporter.py")
    assert "_opt(" not in src


# ---------------------------------------------------------------------------
# API signatures
# ---------------------------------------------------------------------------


def test_v060_api_signatures():
    api = _blender_module("api")
    sig = inspect.signature
    for fn, names in (
        (api.build_soft_region, ("gravity_scale", "pin_attachment_mode")),
        (api.add_cloth, ("pin_stiffness", "pin_axes")),
        (api.configure_cloth, ("pin_stiffness", "pin_axes")),
    ):
        for name in names:
            p = sig(fn).parameters[name]
            assert p.default is None and p.kind is inspect.Parameter.KEYWORD_ONLY, (fn.__name__, name)
    p = sig(api.add_cross_stitch).parameters
    assert list(p)[:4] == ["cloth_a", "cloth_b", "vgroup_a", "vgroup_b"]
    assert p["break_frame"].default == -1 and p["stiffness"].default == 2000.0 and p["context"].default is None
    p = sig(api.sync_rigid_cores).parameters
    assert (p["margin_m"].default, p["smooth_iters"].default) == (0.018, 5)
    p = sig(api.sync_thin_garment).parameters
    assert list(p)[:2] == ["garment_obj", "out_pc2_path"]
    assert (p["z_min"].default, p["z_fade"].default, p["k"].default, p["side_split"].default) == (None, 0.07, 8, True)


def test_v060_api_value_validators():
    api = _blender_module("api")
    assert api._validated_gravity_scale(0) == 0.0 and api._validated_gravity_scale(1.0) == 1.0
    for bad in (-0.01, 1.01, float("nan")):
        with expect_error(ValueError, "gravity_scale"):
            api._validated_gravity_scale(bad)
    assert api._validated_pin_attachment_mode("rigid_kabsch") == "RIGID_KABSCH"
    with expect_error(ValueError, "pin_attachment_mode"):
        api._validated_pin_attachment_mode("magnet")
    assert api._validated_pin_axes("z") == "Z"
    with expect_error(ValueError, "pin_axes"):
        api._validated_pin_axes("ZZ")
    with expect_error(ValueError, "pin_stiffness"):
        api._validated_pin_stiffness(-1)
    assert api._json_safe({"a": np.float32(1.5), "b": np.arange(2), "c": Path("x"), "d": float("inf")}) == {
        "a": 1.5, "b": [0, 1], "c": "x", "d": None}


# ---------------------------------------------------------------------------
# GPUDock client forwarding
# ---------------------------------------------------------------------------


def _spawn(gc, tmp: Path, **kwargs):
    (tmp / "repo" / "worker").mkdir(parents=True, exist_ok=True)
    inbox, outbox = tmp / "inbox" / "job", tmp / "outbox" / "job"
    inbox.mkdir(parents=True, exist_ok=True)
    captured: dict[str, list[str]] = {}

    def fake_popen(cmd, **_kw):
        captured["cmd"] = list(cmd)
        return mock.MagicMock(name="proc")

    with mock.patch.object(gc, "resolve_nedo_repo_dir", return_value=str(tmp / "repo")), \
            mock.patch.object(gc, "get_addon_preferences", return_value=None), \
            mock.patch.object(gc.subprocess, "Popen", side_effect=fake_popen):
        gc.spawn_gpudock_bridge(mock.MagicMock(), SimpleNamespace(), inbox, outbox, mock_bridge=True, **kwargs)
    return captured["cmd"]


def test_spawn_gpudock_bridge_forwards_v060_flags():
    gc = _blender_module("gpudock_client")
    params = inspect.signature(gc.spawn_gpudock_bridge).parameters
    assert params["draft_mode"].default is False and params["keep_runtime"].default is False
    assert params["reuse_runtime"].default == "" and params["max_reconnects"].default == 5
    with tempfile.TemporaryDirectory() as td:
        base = _spawn(gc, Path(td))
        assert "--draft" not in base and "--keep-runtime" not in base and "--reuse-runtime" not in base
        assert base[base.index("--max-reconnects") + 1] == "5"
        assert "--mock-bridge" in base
        cmd = _spawn(gc, Path(td), draft_mode=True, keep_runtime=True, reuse_runtime="warm-a100", max_reconnects=9)
        assert "--draft" in cmd and "--keep-runtime" in cmd
        assert cmd[cmd.index("--reuse-runtime") + 1] == "warm-a100"
        assert cmd[cmd.index("--max-reconnects") + 1] == "9"
        assert _spawn(gc, Path(td), max_reconnects=0)[-1] == "0"
        with expect_error(ValueError, "max_reconnects"):
            _spawn(gc, Path(td), max_reconnects=-1)


def test_bridge_cli_accepts_forwarded_flags():
    """The flags sent by the add-on must be real worker/gpudock_bridge.py CLI options."""
    src = (REPO_ROOT / "worker" / "gpudock_bridge.py").read_text(encoding="utf-8")
    for flag in ("--draft", "--keep-runtime", "--reuse-runtime", "--max-reconnects"):
        assert f'"{flag}"' in src, flag


# ---------------------------------------------------------------------------
# Exporter alignment
# ---------------------------------------------------------------------------


def test_exporter_post_release_friction_toggle():
    ex = _blender_module("exporter")
    on = SimpleNamespace(use_post_release_friction=True, post_release_friction=0.2, post_release_frame=8, pin_mode="OFF")
    assert ex.export_v060_solver_fields(on, 5) == {
        "pin_mode": "off", "draft_mode": False, "post_release_friction": 0.2, "post_release_frame": 3}
    off = SimpleNamespace(use_post_release_friction=False, post_release_friction=0.2, post_release_frame=8, pin_mode="OFF")
    assert ex.export_v060_solver_fields(off, 5) == {
        "pin_mode": "off", "draft_mode": False, "post_release_friction": None, "post_release_frame": None}
    # lightweight settings without the toggle keep honouring the bare value (script / unit-test compat)
    bare = SimpleNamespace(post_release_friction=0.7, post_release_frame=-1)
    assert ex.export_v060_solver_fields(bare, 1)["post_release_friction"] == 0.7
    # a disabled toggle also skips validation of the unused value
    bad_off = SimpleNamespace(use_post_release_friction=False, post_release_friction=-3.0)
    assert ex.export_v060_solver_fields(bad_off, 1)["post_release_friction"] is None
    bad_on = SimpleNamespace(use_post_release_friction=True, post_release_friction=-3.0)
    with expect_error(ValueError, "post_release_friction"):
        ex.export_v060_solver_fields(bad_on, 1)


def test_exporter_gravity_scale_range():
    ex = _blender_module("exporter")
    assert ex.export_v060_soft_fields(SimpleNamespace(gravity_scale=0.0))["gravity_scale"] == 0.0
    assert ex.export_v060_soft_fields(SimpleNamespace(gravity_scale=1.0))["gravity_scale"] == 1.0
    for bad in (1.0001, 2.0, -0.1, float("inf")):
        with expect_error(ValueError, "gravity_scale"):
            ex.export_v060_soft_fields(SimpleNamespace(gravity_scale=bad))


# ---------------------------------------------------------------------------
# Blender 5.x headless: registration, operators, API, UI draw, full round trip
# ---------------------------------------------------------------------------


def _bl_ellipsoid(name: str, rx: float, ry: float, rz: float, center=(0.0, 0.0, 0.0), u=16, v=10):
    import bmesh

    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=u, v_segments=v, radius=1.0)
    for vert in bm.verts:
        vert.co.x, vert.co.y, vert.co.z = (
            vert.co.x * rx + center[0], vert.co.y * ry + center[1], vert.co.z * rz + center[2])
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _bl_vgroup(obj, name: str, predicate) -> None:
    group = obj.vertex_groups.new(name=name)
    ids = [v.index for v in obj.data.vertices if predicate(v.co)]
    assert ids, f"empty vertex group {name}"
    group.add(ids, 1.0, "REPLACE")


def _bl_reset() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    import blender_nedo

    with contextlib.suppress(Exception):
        blender_nedo.unregister()
    blender_nedo.register()


def _bl_run_op(op, **kwargs) -> set[str]:
    """Run a bpy.ops call; operators that report an ERROR raise RuntimeError in background mode."""
    try:
        return op(**kwargs)
    except RuntimeError as exc:
        assert "Error" in str(exc) or "error" in str(exc), exc
        return {"CANCELLED"}


def test_blender_registration_properties_and_enums():
    _need_bpy()
    _bl_reset()
    from blender_nedo import properties

    settings = bpy.context.scene.nedo_settings
    for name, default in (
        ("draft_mode", False), ("deep_preflight", False), ("use_post_release_friction", False),
        ("post_release_friction", 0.18), ("post_release_frame", -1), ("keep_remote_runtime", False),
        ("reuse_remote_runtime", ""), ("max_reconnects", 5), ("cross_stitch_active_index", 0),
    ):
        assert getattr(settings, name) == default or abs(getattr(settings, name) - default) < 1e-6, name
    assert len(settings.cross_stitch_items) == 0
    assert settings.recess_mode == "MONOTONIC_REMESH" and settings.pin_mode == "OFF"
    recess_ids = ["MONOTONIC_REMESH", "RADIAL_NORMAL", "FOOTPRINT_REMESH"]
    for lang in ("EN", "ZH"):
        settings.ui_language = lang
        for context in (bpy.context, None):
            assert [item[0] for item in properties._items_recess_mode(settings, context)] == recess_ids
    for value in ("FOOTPRINT_REMESH", "RADIAL_NORMAL", "MONOTONIC_REMESH"):
        settings.recess_mode = value
        assert settings.recess_mode == value
    for value in ("AUDIT", "CORRECT", "RIGID_KABSCH", "OFF"):
        settings.pin_mode = value
        assert settings.pin_mode == value
    settings.draft_mode = settings.deep_preflight = settings.use_post_release_friction = True
    settings.post_release_friction, settings.post_release_frame = 0.25, 12
    settings.keep_remote_runtime, settings.reuse_remote_runtime, settings.max_reconnects = True, "colab-warm", 7
    assert settings.max_reconnects == 7 and settings.reuse_remote_runtime == "colab-warm"
    settings.max_reconnects = 99  # clamped to the 0..20 range
    assert settings.max_reconnects == 20
    settings.ui_language = "ZH"
    settings.recess_mode = "FOOTPRINT_REMESH"  # localized dynamic enum still resolves ids
    assert settings.recess_mode == "FOOTPRINT_REMESH"
    settings.recess_mode = "MONOTONIC_REMESH"
    assert settings.pin_mode == "OFF"

    item = settings.cross_stitch_items.add()
    assert (item.cloth_a_index, item.cloth_b_index, item.break_frame, item.stiffness) == (0, 1, -1, 2000.0)
    item.stiffness = 1e9
    assert item.stiffness == 1e6
    cloth = settings.cloth_items.add()
    assert cloth.pin_stiffness == 0.0 and cloth.pin_axes == "XYZ"
    for axes in ("Z", "XY", "X", "Y", "XYZ"):
        cloth.pin_axes = axes
        assert cloth.pin_axes == axes
    cloth.pin_stiffness = 1500.0
    assert cloth.pin_stiffness == 1500.0
    soft = settings.soft_items.add()
    assert soft.gravity_scale == 1.0 and soft.pin_attachment_mode == "AUTO"
    soft.gravity_scale = 5.0
    assert soft.gravity_scale == 1.0
    for mode in ("TRIANGLE", "RIGID_KABSCH", "AUTO"):
        soft.pin_attachment_mode = mode
        assert soft.pin_attachment_mode == mode
    for name in ("NEDO_UL_cross_stitch_list", "NEDO_PT_main"):
        assert hasattr(bpy.types, name), name
    for idname in ("cross_stitch_add", "cross_stitch_remove", "sync_rigid_cores"):
        assert hasattr(bpy.ops.nedo, idname), idname
    settings.ui_language = "EN"


def test_blender_post_exit_release_respects_committed_warm_runtime():
    _need_bpy()
    from blender_nedo import gpudock_client, operators

    proc = mock.Mock()
    proc.poll.return_value = 0
    with tempfile.TemporaryDirectory() as tmp:
        outbox = Path(tmp)
        done = outbox / "done.flag"
        for kept, committed, release in ((True, True, False), (True, False, True), (False, True, True)):
            (outbox / "runtime.json").write_text(json.dumps({
                "runtime_name": "colab-test", "released": False, "kept_for_reuse": kept,
            }), encoding="utf-8")
            if committed:
                done.touch()
            else:
                done.unlink(missing_ok=True)
            with mock.patch.object(operators, "spawn_release_runtime_detached") as spawn:
                operators._spawn_post_exit_release_check(proc, outbox, "python", "bridge.py")
                if release:
                    spawn.assert_called_once_with("python", "bridge.py", "colab-test")
                else:
                    spawn.assert_not_called()
                    assert gpudock_client.read_unreleased_runtime(outbox, include_kept=True) == "colab-test"


def test_blender_gravity_scale_mirrors_left_right():
    _need_bpy()
    _bl_reset()
    settings = bpy.context.scene.nedo_settings
    cage_l = _bl_ellipsoid("Cage_L", 0.05, 0.05, 0.05, center=(0.1, 0, 0))
    cage_r = _bl_ellipsoid("Cage_R", 0.05, 0.05, 0.05, center=(-0.1, 0, 0))
    item_l, item_r = settings.soft_items.add(), settings.soft_items.add()
    item_l.cage_obj, item_r.cage_obj = cage_l, cage_r
    settings.soft_mirror_sync = True
    item_l.gravity_scale = 0.3
    assert abs(item_r.gravity_scale - 0.3) < 1e-6
    settings.soft_mirror_sync = False
    item_r.gravity_scale = 0.8
    assert abs(item_l.gravity_scale - 0.3) < 1e-6


def test_blender_cross_stitch_and_rigid_core_operators():
    _need_bpy()
    _bl_reset()
    settings = bpy.context.scene.nedo_settings
    assert "FINISHED" in bpy.ops.nedo.cross_stitch_add()
    assert len(settings.cross_stitch_items) == 1
    report = json.loads(settings.last_report_json)
    assert report["op"] == "nedo.cross_stitch_add" and report["ok"] is True and report["cloth_count"] == 0
    for n in ("A", "B", "C"):
        settings.cloth_items.add().obj = _bl_ellipsoid(f"Cloth{n}", 0.1, 0.1, 0.1, u=8, v=6)
    settings.cloth_active_index = 2
    assert "FINISHED" in bpy.ops.nedo.cross_stitch_add()
    new = settings.cross_stitch_items[1]
    assert (new.cloth_a_index, new.cloth_b_index) == (2, 0) and settings.cross_stitch_active_index == 1
    assert "FINISHED" in bpy.ops.nedo.cross_stitch_remove()
    assert len(settings.cross_stitch_items) == 1 and settings.cross_stitch_active_index == 0
    assert "FINISHED" in bpy.ops.nedo.cross_stitch_remove()
    assert len(settings.cross_stitch_items) == 0
    assert "FINISHED" in bpy.ops.nedo.cross_stitch_remove()  # removing from an empty list is a no-op
    assert json.loads(settings.last_report_json)["removed"] is False

    # sync_rigid_cores: guarded when body/proxy/soft items are missing, structured report either way
    assert "CANCELLED" in _bl_run_op(bpy.ops.nedo.sync_rigid_cores)
    rep = json.loads(settings.last_report_json)
    assert rep["op"] == "nedo.sync_rigid_cores" and rep["ok"] is False and "Proxy" in rep["error"]
    body = _bl_ellipsoid("Body", 0.3, 0.2, 0.6, u=16, v=10)
    proxy = _bl_ellipsoid("Proxy", 0.3, 0.2, 0.6, u=16, v=10)
    settings.body_object, settings.proxy_collider = body, proxy
    assert "CANCELLED" in _bl_run_op(bpy.ops.nedo.sync_rigid_cores)
    assert "soft" in json.loads(settings.last_report_json)["error"].lower()
    # soft item whose body has no matching vertex group: delegated report with a skipped entry
    item = settings.soft_items.add()
    item.cage_obj = _bl_ellipsoid("Cage", 0.05, 0.05, 0.05, center=(0, -0.2, 0))
    res = _bl_run_op(bpy.ops.nedo.sync_rigid_cores)
    rep = json.loads(settings.last_report_json)
    assert rep["op"] == "nedo.sync_rigid_cores"
    if "FINISHED" in res:
        assert rep["ok"] is True and rep["skipped"] and rep["items"] == []


def test_blender_preflight_operator_runs_deep_flag():
    _need_bpy()
    _bl_reset()
    settings = bpy.context.scene.nedo_settings
    _bl_run_op(bpy.ops.nedo.preflight_check)
    assert json.loads(settings.last_report_json)["deep"] is False
    settings.deep_preflight = True
    seen: dict[str, object] = {}
    ops_mod = importlib.import_module("blender_nedo.operators")
    real = ops_mod.run_preflight_checks

    def spy(context, st, deep=False):
        seen["deep"] = deep
        return real(context, st, deep=deep)

    with mock.patch.object(ops_mod, "run_preflight_checks", side_effect=spy):
        _bl_run_op(bpy.ops.nedo.preflight_check)
    assert seen["deep"] is True and json.loads(settings.last_report_json)["deep"] is True


def test_blender_cloth_removal_prunes_and_remaps_cross_stitches():
    _need_bpy()
    _bl_reset()
    settings = bpy.context.scene.nedo_settings
    for _ in range(4):
        settings.cloth_items.add()
    for a, b in ((1, 3), (0, 2), (0, 1), (3, 2), (2, 1), (3, 0)):
        stitch = settings.cross_stitch_items.add()
        stitch.cloth_a_index, stitch.cloth_b_index = a, b
    settings.cloth_active_index = 1
    settings.cross_stitch_active_index = 5
    assert bpy.ops.nedo.cloth_remove() == {"FINISHED"}
    assert [(st.cloth_a_index, st.cloth_b_index) for st in settings.cross_stitch_items] == [(0, 1), (2, 1), (2, 0)]
    assert settings.cross_stitch_active_index == 2

    settings.cloth_active_index = 2
    assert bpy.ops.nedo.cloth_remove() == {"FINISHED"}
    assert [(st.cloth_a_index, st.cloth_b_index) for st in settings.cross_stitch_items] == [(0, 1)]
    assert settings.cross_stitch_active_index == 0
    assert bpy.ops.nedo.cloth_remove() == {"FINISHED"}
    assert len(settings.cross_stitch_items) == settings.cross_stitch_active_index == 0


def test_blender_api_v060_helpers():
    _need_bpy()
    _bl_reset()
    from blender_nedo import api

    settings = bpy.context.scene.nedo_settings
    a = _bl_ellipsoid("ApiA", 0.1, 0.1, 0.1, u=8, v=6)
    b = _bl_ellipsoid("ApiB", 0.1, 0.1, 0.1, u=8, v=6)
    for obj in (a, b):
        _bl_vgroup(obj, "edge", lambda co: abs(co.z) < 1e-6)
    rep = api.add_cloth("ApiA", pin_vgroup="edge", pin_release_frame=9, pin_stiffness=800.0, pin_axes="z")
    assert rep["pin_stiffness"] == 800.0 and rep["pin_axes"] == "Z"
    assert settings.cloth_items[0].pin_axes == "Z" and abs(settings.cloth_items[0].pin_stiffness - 800.0) < 1e-4
    rep = api.add_cloth("ApiB")
    assert rep["pin_stiffness"] == 0.0 and rep["pin_axes"] == "XYZ"
    rep = api.configure_cloth("ApiB", pin_stiffness=1200.0, pin_axes="XY")
    assert rep["pin_axes"] == "XY" and settings.cloth_items[1].pin_axes == "XY"
    rep = api.configure_cloth("ApiB", pin_vgroup="edge")  # untouched fields stay
    assert rep["pin_stiffness"] == 1200.0 and rep["pin_axes"] == "XY"
    n_cloth = len(settings.cloth_items)
    with expect_error(ValueError, "pin_axes"):
        api.add_cloth("ApiA", pin_axes="W")
    with expect_error(ValueError, "pin_stiffness"):
        api.configure_cloth("ApiA", pin_stiffness=-5.0)
    assert len(settings.cloth_items) == n_cloth  # validation happens before a slot is created
    assert api.get_last_report()["ok"] is False

    rep = api.add_cross_stitch("ApiA", "ApiB", "edge", "edge", break_frame=12, stiffness=3000.0)
    assert rep["ok"] and rep["cloth_a_index"] == 0 and rep["cloth_b_index"] == 1 and rep["break_frame"] == 12
    st = settings.cross_stitch_items[0]
    assert (st.vgroup_a, st.vgroup_b, st.break_frame, st.stiffness) == ("edge", "edge", 12, 3000.0)
    rep = api.add_cross_stitch(1, 0, "edge", "edge")
    assert rep["break_frame"] == -1 and rep["stiffness"] == 2000.0 and len(settings.cross_stitch_items) == 2
    for args, msg in (
        (("ApiA", "ApiA", "edge", "edge"), "different"),
        (("ApiA", "ApiB", "missing", "edge"), "missing"),
        (("ApiA", "Nope", "edge", "edge"), "not registered"),
        ((5, 0, "edge", "edge"), "out of range"),
    ):
        with expect_error(ValueError, msg):
            api.add_cross_stitch(*args)
    with expect_error(ValueError, "stiffness"):
        api.add_cross_stitch("ApiA", "ApiB", "edge", "edge", stiffness=0.0)
    assert len(settings.cross_stitch_items) == 2

    with expect_error(ValueError, "body_object"):
        api.sync_rigid_cores()
    assert api.get_last_report()["ok"] is False
    with expect_error(ValueError, "body_object"):
        api.sync_thin_garment("ApiA", Path(tempfile.gettempdir()) / "unused.pc2")
    settings.body_object = _bl_ellipsoid("ApiBody", 0.3, 0.2, 0.6, u=16, v=10)
    with expect_error(ValueError, "not found"):
        api.sync_thin_garment("NoSuchGarment", Path(tempfile.gettempdir()) / "unused.pc2")
    with expect_error(ValueError, "soft cache"):
        api.sync_thin_garment("ApiA", Path(tempfile.gettempdir()) / "unused.pc2")

    delegated: dict[str, object] = {}

    def fake_attach(scene, body, garment, out, **kw):
        delegated.update(body=body.name, garment=garment.name, out=str(out), **kw)
        return {"pc2_path": str(out), "frame_start": 1, "frame_end": 3, "max_follow_displacement_m": np.float32(0.01)}

    gt_mod = importlib.import_module("blender_nedo.garment_transfer")
    with mock.patch.object(gt_mod, "attach_thin_follower_pc2", side_effect=fake_attach):
        rep = api.sync_thin_garment(a, "out.pc2", z_min=0.1, z_fade=0.05, k=6, side_split=False)
    assert delegated["body"] == "ApiBody" and delegated["garment"] == "ApiA"
    assert (delegated["z_min"], delegated["z_fade"], delegated["k"], delegated["side_split"]) == (0.1, 0.05, 6, False)
    assert rep["ok"] and rep["garment"] == "ApiA" and abs(rep["max_follow_displacement_m"] - 0.01) < 1e-6
    json.dumps(rep)

    # build_soft_region applies the v0.6.0 per-cage fields to the cages it builds
    with expect_error(ValueError, "gravity_scale"):
        api.build_soft_region("AUTO_ALL", gravity_scale=1.5)
    with expect_error(ValueError, "pin_attachment_mode"):
        api.build_soft_region("AUTO_ALL", pin_attachment_mode="glue")


def test_blender_cross_stitch_groups_need_equal_positive_weights():
    _need_bpy()
    _bl_reset()
    from blender_nedo import api, exporter

    settings = bpy.context.scene.nedo_settings
    _build_roundtrip_scene(settings)
    a, b = [cloth.obj for cloth in settings.cloth_items]
    a.vertex_groups.new(name="one").add([0, 1], 0.5, "REPLACE")
    a.vertex_groups["one"].add([1], 0.0, "REPLACE")
    b.vertex_groups.new(name="two").add([0, 1], 0.5, "REPLACE")
    b.vertex_groups.new(name="zero").add([0, 1], 0.0, "REPLACE")

    for group, message in (("two", r"equal positive-weight vertex counts \(got 1 and 2\)"),
                           ("zero", "empty.*0 positive-weight vertices")):
        with expect_error(ValueError, message):
            api.add_cross_stitch(a, b, "one", group)
        assert len(settings.cross_stitch_items) == 1
        assert settings.cross_stitch_active_index == 0
        stitch = settings.cross_stitch_items[0]
        stitch.vgroup_a, stitch.vgroup_b = "one", group
        ok, errors, _warnings = exporter.run_preflight_checks(bpy.context, settings)
        assert not ok and any(re.search(message, e) for e in errors), errors


def test_blender_build_soft_region_with_empty_results_preserves_existing_cages():
    _need_bpy()
    _bl_reset()
    from blender_nedo import api

    settings = bpy.context.scene.nedo_settings
    _build_roundtrip_scene(settings)
    previous = settings.soft_items[0]
    with mock.patch.object(api, "auto_build_soft_cages", return_value={"cages": []}):
        report = api.build_soft_region(gravity_scale=0.5, pin_attachment_mode="RIGID_KABSCH")
    assert report["ok"] and report["cages"] == []
    assert (previous.gravity_scale, previous.pin_attachment_mode) == (0.25, "TRIANGLE")


def test_blender_ui_panel_draws_every_new_control():
    _need_bpy()
    _bl_reset()
    from blender_nedo import i18n, ui

    settings = bpy.context.scene.nedo_settings
    cloths = []
    for n in ("UiA", "UiB"):
        obj = _bl_ellipsoid(n, 0.1, 0.1, 0.1, u=8, v=6)
        _bl_vgroup(obj, "edge", lambda co: abs(co.z) < 1e-6)
        item = settings.cloth_items.add()
        item.obj, item.pin_stiffness = obj, 900.0
        cloths.append(obj)
    stitch = settings.cross_stitch_items.add()
    stitch.vgroup_a = stitch.vgroup_b = "edge"
    soft = settings.soft_items.add()
    soft.cage_obj = _bl_ellipsoid("UiCage", 0.05, 0.05, 0.05)
    settings.show_advanced_setup = settings.show_advanced_solver = True
    settings.use_post_release_friction = True

    for lang in ("EN", "ZH"):
        for mode in ("GPUDOCK_DIRECT", "LOCAL_SOLVE", "FOLDER_SYNC"):
            settings.ui_language, settings.execution_mode = lang, mode
            used: list[tuple[str, str]] = []
            rec_tr = lambda ctx, key: (used.append((lang, key)), i18n.tr(ctx, key))[1]  # noqa: E731
            panel = mock.MagicMock()
            with mock.patch.object(ui, "tr", side_effect=rec_tr):
                ui.NEDO_PT_main.draw(panel, bpy.context)
                for index, item in enumerate(settings.cross_stitch_items):
                    ui.NEDO_UL_cross_stitch_list.draw_item(
                        mock.MagicMock(layout_type="DEFAULT"), bpy.context, mock.MagicMock(), None, item, 0, None, "", index)
            missing = {key for _lang, key in used if key not in i18n._STRINGS}
            assert not missing, missing
            if mode == "GPUDOCK_DIRECT":
                keys = {key for _l, key in used}
                assert {"max_reconnects", "keep_remote_runtime", "reuse_remote_runtime"} <= keys
    settings.ui_language, settings.execution_mode = "EN", "GPUDOCK_DIRECT"


def _build_roundtrip_scene(settings, frame_start: int = 1, frame_end: int = 4):
    """Synthetic body proxy + one soft cage + two garments (with a cross-stitch) wired through the add-on API."""
    from blender_nedo import api

    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = frame_start, frame_end
    proxy = _bl_ellipsoid("Proxy", 0.3, 0.3, 0.3, u=32, v=24)
    target = _bl_ellipsoid("Target", 0.31, 0.31, 0.31, u=32, v=24)  # render skin sits just above the proxy
    _bl_vgroup(target, "soft", lambda co: co.y < -0.27 and abs(co.x) < 0.02 and abs(co.z) < 0.02)
    cage = _bl_ellipsoid("Cage", 0.05, 0.05, 0.05, center=(0.0, -0.33, 0.0), u=10, v=8)
    pinned = [v.index for v in cage.data.vertices if v.co.y > -0.31]
    for idx in pinned:  # rest the pinned cap ~5 mm outside the proxy so the tet builder only has to nudge it
        co = cage.data.vertices[idx].co
        co.xyz = co.normalized() * 0.305
    cage.vertex_groups.new(name="pin").add(pinned, 1.0, "REPLACE")

    def garment(name: str, dz: float):
        obj = _bl_ellipsoid(name, 0.12, 0.12, 0.12, center=(0.0, 0.0, 0.62 + dz), u=8, v=6)
        _bl_vgroup(obj, "pin", lambda co: co.z > 0.62 + dz + 0.06)
        _bl_vgroup(obj, "edge", lambda co: abs(co.z - (0.62 + dz)) < 1e-6)
        return obj

    cloth_a, cloth_b = garment("GarmentA", 0.0), garment("GarmentB", 0.003)
    settings.body_object, settings.proxy_collider = target, proxy
    item = settings.soft_items.add()
    item.cage_obj, item.target_body_obj = cage, target
    item.target_vgroup, item.pin_vgroup = "soft", "pin"
    item.preset = "SOFT_4KPA"
    item.gravity_scale = 0.25
    item.pin_attachment_mode = "TRIANGLE"
    api.add_cloth("GarmentA", pin_vgroup="pin", pin_release_frame=3, pin_stiffness=250.0, pin_axes="Z")
    api.add_cloth("GarmentB", pin_vgroup="pin")
    api.add_cross_stitch("GarmentA", "GarmentB", "edge", "edge", break_frame=3, stiffness=2400.0)
    settings.frame_start, settings.frame_end = frame_start, frame_end
    settings.substeps, settings.iterations = 2, 30
    settings.draft_mode = True
    settings.pin_mode = "RIGID_KABSCH"
    return scene


def test_blender_submit_solve_blocks_if_deep_preflight_fails():
    _need_bpy()
    _bl_reset()
    from blender_nedo import deep_preflight, exporter, operators

    settings = bpy.context.scene.nedo_settings
    _build_roundtrip_scene(settings)
    assert exporter.run_preflight_checks(bpy.context, settings)[0]
    settings.deep_preflight = True
    settings.execution_mode = "FOLDER_SYNC"
    with (
        tempfile.TemporaryDirectory() as tmp,
        mock.patch.object(operators, "resolve_sync_dir", return_value=tmp),
        mock.patch.object(operators, "export_job_bundle") as export,
        mock.patch.object(deep_preflight, "run_deep_preflight_scene", return_value=(["Gate failed"], [], {})) as audit,
    ):
        assert _bl_run_op(bpy.ops.nedo.submit_solve) == {"CANCELLED"}
        audit.assert_called_once_with(bpy.context, settings, include_gravity_warnings=False)
        export.assert_not_called()
        assert not (Path(tmp) / "inbox").exists()
    report = json.loads(settings.last_report_json)
    assert report["ok"] is False and report["errors"] == ["[deep] Gate failed"]
    assert settings.last_preflight_ok is False


def test_blender_setup_character_rebuilds_cloths_and_runs_deep_preflight():
    _need_bpy()
    _bl_reset()
    from blender_nedo import api, deep_preflight

    settings = bpy.context.scene.nedo_settings
    _build_roundtrip_scene(settings)
    assert len(settings.cross_stitch_items) == 1
    settings.cross_stitch_active_index = 3
    settings.deep_preflight = True
    with (
        mock.patch.object(api, "set_collider_range", return_value={"proxy": settings.proxy_collider.name}),
        mock.patch.object(deep_preflight, "run_deep_preflight_scene", return_value=(["Gate failed"], [], {})) as audit,
    ):
        report = api.setup_character(
            cloth_names=["GarmentB", "GarmentA"], soft_mode=None, repair_non_manifold=False, clear_penetration=False
        )
    audit.assert_called_once_with(bpy.context, settings, include_gravity_warnings=False)
    assert report["ok"] is False and report["preflight"]["errors"] == ["[deep] Gate failed"]
    assert [c.obj.name for c in settings.cloth_items] == ["GarmentB", "GarmentA"]
    assert len(settings.cross_stitch_items) == settings.cross_stitch_active_index == 0


def test_blender_deep_preflight_fails_closed_on_unexpected_exceptions():
    _need_bpy()
    _bl_reset()
    from blender_nedo import deep_preflight, exporter

    settings = bpy.context.scene.nedo_settings
    scene = _build_roundtrip_scene(settings)
    scene.frame_set(2, subframe=0.375)
    for exception in (RuntimeError("geometry audit failed"), TypeError("unexpected audit input")):
        def fail_audit(*args, **kwargs):
            scene.frame_set(settings.frame_end)
            raise exception

        with mock.patch.object(deep_preflight, "run_deep_preflight_scene", side_effect=fail_audit) as audit:
            assert exporter.run_preflight_checks(bpy.context, settings)[0]
            audit.assert_not_called()
            ok, errors, warnings = exporter.run_preflight_checks(bpy.context, settings, deep=True)
        audit.assert_called_once_with(bpy.context, settings, include_gravity_warnings=False)
        assert not ok and errors == [f"Deep pre-flight could not run: {type(exception).__name__}: {exception}"]
        assert all("could not run" not in warning for warning in warnings)
        assert (scene.frame_current, scene.frame_subframe) == (2, 0.375)


def test_blender_gravity_sag_uses_rest_bounds_and_warns_once():
    _need_bpy()
    _bl_reset()
    from blender_nedo import deep_preflight, exporter

    settings = bpy.context.scene.nedo_settings
    scene = _build_roundtrip_scene(settings)
    item = settings.soft_items[0]
    item.gravity_scale = 1.0
    cage = item.cage_obj
    cage.rotation_euler.z = 0.5
    cage.scale = (1.6, 2.5, 2.0)
    cage.keyframe_insert(data_path="scale", frame=settings.frame_start)
    cage.scale = (0.1, 0.1, 0.1)
    cage.keyframe_insert(data_path="scale", frame=settings.frame_end)
    scene.frame_set(settings.frame_end)

    shallow = exporter.run_preflight_checks(bpy.context, settings)[2]
    _, gate_warnings, _ = deep_preflight.run_deep_preflight_scene(bpy.context, settings)
    deep = exporter.run_preflight_checks(bpy.context, settings, deep=True)[2]
    sag_warnings = [w for w in gate_warnings if "estimated to sag" in w]
    assert len(sag_warnings) == 1, gate_warnings
    assert [w for w in shallow if "estimated to sag" in w] == sag_warnings
    assert [w for w in deep if "estimated to sag" in w] == sag_warnings

    def legacy_audit(context, settings):
        return [], [*sag_warnings, "Other gate warning"], {}

    with mock.patch.object(deep_preflight, "run_deep_preflight_scene", legacy_audit):
        ok, errors, warnings = exporter.run_preflight_checks(bpy.context, settings, deep=True)
    assert ok and not errors
    assert [w for w in warnings if "estimated to sag" in w] == sag_warnings
    assert "[deep] Other gate warning" in warnings


def test_blender_cross_stitch_stiffness_matches_defaults_and_warns_when_mixed():
    _need_bpy()
    _bl_reset()
    from blender_nedo import exporter

    settings = bpy.context.scene.nedo_settings
    _build_roundtrip_scene(settings)
    legacy = SimpleNamespace(cloth_a_index=0, cloth_b_index=1, vgroup_a="edge", vgroup_b="edge")
    cloths = settings.cloth_items
    arrays = {
        f"cloth_{i}_rest": np.array([v.co[:] for v in cloth.obj.data.vertices]) for i, cloth in enumerate(cloths)
    }
    plain = SimpleNamespace(cloth_items=cloths, soft_items=[], cross_stitch_items=[legacy])
    assert exporter.export_cross_stitches(plain, cloths, arrays, settings.frame_start)[0]["stiffness"] == 2000.0
    actual = settings.cross_stitch_items[0]
    plain.cross_stitch_items.append(actual)

    def mixed_stiffness_warnings():
        errors, warnings = [], []
        exporter._check_v060_settings(plain, errors, warnings)
        assert not errors
        return [w for w in warnings if "StitchEnergy" in w]

    (warning,) = mixed_stiffness_warnings()
    assert "maximum" in warning
    actual.stiffness = 2000.0
    assert not mixed_stiffness_warnings()
    cloths[0].seam_group_a, cloths[0].seam_group_b = "edge", "pin"
    (warning,) = mixed_stiffness_warnings()
    assert "seam" in warning and "maximum" in warning
    plain.stitch_stiffness = 2000.0
    assert not mixed_stiffness_warnings()


def test_blender_post_release_friction_warns_if_no_trigger_is_configured():
    _need_bpy()
    _bl_reset()
    from blender_nedo import exporter

    settings = bpy.context.scene.nedo_settings
    _build_roundtrip_scene(settings)
    cloth = settings.cloth_items[0]
    stitch = settings.cross_stitch_items[0]
    cloth.pin_release_frame = stitch.break_frame = -1
    cloth.seam_group_a, cloth.seam_group_b = "edge", "pin"

    def missing_trigger_warnings():
        ok, errors, warnings = exporter.run_preflight_checks(bpy.context, settings)
        assert ok, errors
        return [w for w in warnings if "Post-release friction will never trigger" in w]

    assert not missing_trigger_warnings()
    settings.use_post_release_friction = True
    assert len(missing_trigger_warnings()) == 1
    for item, field in ((settings, "post_release_frame"), (cloth, "pin_release_frame"),
                        (cloth, "seam_open_frame"), (stitch, "break_frame")):
        setattr(item, field, 3)
        assert not missing_trigger_warnings(), field
        setattr(item, field, -1)


def test_blender_full_roundtrip_exporter_to_solver():
    _need_bpy()
    _bl_reset()
    from blender_nedo import exporter
    from blender_nedo.exporter import export_job_bundle, run_preflight_checks
    from nedo_hybrid.manifest import load_job_npz, verify_manifest
    from nedo_hybrid.runner import run_job_dir

    settings = bpy.context.scene.nedo_settings
    scene = _build_roundtrip_scene(settings)
    proxy = settings.proxy_collider
    subdivision = proxy.modifiers.new("Proxy Subdivision", "SUBSURF")
    bpy.context.view_layer.update()
    assert len(proxy.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.vertices) > len(proxy.data.vertices)
    settings.use_post_release_friction = False
    settings.post_release_friction, settings.post_release_frame = 0.12, 3

    ok, errors, warnings = run_preflight_checks(bpy.context, settings, deep=True)
    assert ok, (errors, warnings)
    assert not any("Deep pre-flight skipped" in w for w in warnings)
    scene.frame_set(2, subframe=0.375)

    with tempfile.TemporaryDirectory(prefix="nedo_v060_roundtrip_") as tmp:
        tmp_path = Path(tmp)
        job_id, inbox = export_job_bundle(bpy.context, settings, tmp_path / "work")
        assert (scene.frame_current, scene.frame_subframe) == (2, 0.375)
        assert subdivision.show_viewport and subdivision.show_render
        assert verify_manifest(inbox)["job_id"] == job_id and (inbox / "ready.flag").exists()
        config, arrays = load_job_npz(inbox / "job.npz")
        assert arrays["body_frames"].shape[1] == len(proxy.data.vertices)
        sv = config["solver"]
        assert sv["pin_mode"] == "rigid_kabsch" and sv["draft_mode"] is True
        assert sv["post_release_friction"] is None and sv["post_release_frame"] is None  # toggle off
        assert abs(config["softs"][0]["gravity_scale"] - 0.25) < 1e-6
        assert config["softs"][0]["pin_attachment_mode"] == "triangle"
        assert [(c["pin_axes"], round(c["pin_stiffness"], 3)) for c in config["cloths"]] == [("Z", 250.0), ("XYZ", 0.0)]
        assert config["cloths"][0]["pin_release_frame"] == 2
        (cs,) = config["cross_stitches"]
        assert (cs["cloth_a"], cs["cloth_b"], cs["break_frame"], cs["stiffness"]) == (0, 1, 2, 2400.0)
        assert len(cs["pairs"]) >= 4

        # staged friction enabled -> value + 0-based frame reach the solver config
        settings.use_post_release_friction = True
        _job2, inbox2 = export_job_bundle(bpy.context, settings, tmp_path / "work2")
        config2, _arrays2 = load_job_npz(inbox2 / "job.npz")
        assert abs(config2["solver"]["post_release_friction"] - 0.12) < 1e-6
        assert config2["solver"]["post_release_frame"] == 2

        # the exported job feeds the solver directly (CPU mock solve, no GPU)
        outbox = tmp_path / "work2" / "outbox" / _job2
        metrics = run_job_dir(inbox2, outbox, mock_solve=True)
        assert (outbox / "done.flag").exists()
        assert list(outbox.glob("*.pc2")), "mock solve produced no caches"
        assert isinstance(metrics, dict)
        assert arrays  # job.npz arrays were loadable

        with mock.patch.object(exporter, "save_job_npz", side_effect=OSError("export write interrupted")):
            with expect_error(OSError, "export write interrupted"):
                export_job_bundle(bpy.context, settings, tmp_path / "failed")
        assert (scene.frame_current, scene.frame_subframe) == (2, 0.375)
        assert subdivision.show_viewport and subdivision.show_render

    # the RNA property clamps at 1.0, so out-of-range values are exercised with a plain settings object
    cage = settings.soft_items[0].cage_obj
    plain = SimpleNamespace(
        frame_start=1, frame_end=2, body_contact_radius=0.002, cloth_contact_radius=0.002, iterations=30,
        cloth_items=[], proxy_collider=None, body_object=None, pin_mode="OFF",
        use_post_release_friction=False, post_release_friction=-5.0,
        soft_items=[SimpleNamespace(cage_obj=cage, target_body_obj=None, pin_vgroup="", target_vgroup="",
                                    young_modulus=4000.0, density=950.0, gravity_scale=1.5)])
    _ok, errs, _warns = run_preflight_checks(bpy.context, plain)
    assert any("gravity_scale" in e and "[0, 1]" in e for e in errs), errs
    assert not any("post_release_friction" in e for e in errs), errs  # disabled toggle: value not validated
    plain.use_post_release_friction = True
    assert any("post_release_friction" in e for e in run_preflight_checks(bpy.context, plain)[1])


# ---------------------------------------------------------------------------
# Colab warm runtime full lifecycle & Express mode UI regression tests
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _mock_blender_pkg(pkg_name: str = "_nedo_warm_lifecycle_mock"):
    """Import blender_nedo modules with a lightweight mocked bpy for offline pytest runs."""
    saved_modules = {
        n: sys.modules.get(n)
        for n in ("bpy", "bpy.props", "bmesh", "mathutils", "mathutils.bvhtree", pkg_name)
    }
    saved_sub = {n: m for n, m in sys.modules.items() if n.startswith(pkg_name + ".")}
    bpy_mock = mock.MagicMock(name="bpy")
    bpy_mock.types = SimpleNamespace(**{
        n: type(n, (), {}) for n in ("Operator", "PropertyGroup", "AddonPreferences", "UIList", "Panel")
    })
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(PKG_DIR)]
    sys.modules[pkg_name] = pkg
    sys.modules["bpy"] = bpy_mock
    for n in ("bpy.props", "bmesh", "mathutils", "mathutils.bvhtree"):
        sys.modules[n] = mock.MagicMock(name=n)
    try:
        mods = SimpleNamespace(
            bpy=bpy_mock,
            i18n=importlib.import_module(f"{pkg_name}.i18n"),
            gpudock_client=importlib.import_module(f"{pkg_name}.gpudock_client"),
            operators=importlib.import_module(f"{pkg_name}.operators"),
            ui=importlib.import_module(f"{pkg_name}.ui"),
        )
        yield mods
    finally:
        for n in list(sys.modules):
            if n == pkg_name or n.startswith(pkg_name + "."):
                sys.modules.pop(n, None)
        for n, m in saved_modules.items():
            if m is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = m
        for n, m in saved_sub.items():
            sys.modules[n] = m


def _make_express_settings(**overrides):
    defaults = dict(
        ui_mode="EXPRESS",
        ui_language="EN",
        show_advanced_solver=False,
        show_advanced_setup=False,
        show_advanced_tissue=False,
        execution_mode="GPUDOCK_DIRECT",
        keep_remote_runtime=False,
        reuse_remote_runtime="",
        max_reconnects=5,
        gpudock_status_text="",
        local_status_text="",
        local_env_ready=False,
        status_text="Idle",
        progress=0.0,
        is_running=False,
        active_job_id="",
        last_preflight_ok=True,
        last_preflight_summary="",
        last_preflight_issues_json="",
        last_cloth_triage_json="",
        last_report_json="",
        body_object=None,
        proxy_collider=None,
        auto_cage_region="BUST_AUTO",
        auto_cage_preset="SOFT_4KPA",
        auto_cage_young_kpa=4.0,
        auto_cage_tissue_preset="ANATOMICAL_LAYERED",
        global_soft_damping=1.0,
        soft_items=[],
        soft_active_index=0,
        cloth_items=[],
        cloth_active_index=0,
        cross_stitch_items=[],
        cross_stitch_active_index=0,
        draft_mode=False,
        frame_start=1,
        frame_end=30,
        soft_cache_influence=1.0,
        sync_dir="",
        express_test_motion="BOUNCE",
        express_camera_framing="FULL",
        live_preview_active=False,
        live_preview_state="IDLE",
        live_preview_status="",
        live_preview_env_ready=False,
        live_preview_env_status="",
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def test_colab_warm_runtime_i18n_keys_and_status_patterns():
    _zh, _en, strings = _i18n_tables()
    for key in ("colab_warm_ready", "btn_clear_reuse_runtime"):
        assert key in strings, key
        zh_text, en_text = strings[key]
        assert re.search(r"[\u4e00-\u9fff]", zh_text), key
        assert en_text and not re.search(r"[\u4e00-\u9fff]", en_text), key
    with _mock_blender_pkg() as m:
        ctx_zh = SimpleNamespace(scene=SimpleNamespace(nedo_settings=SimpleNamespace(ui_language="ZH")))
        ctx_en = SimpleNamespace(scene=SimpleNamespace(nedo_settings=SimpleNamespace(ui_language="EN")))
        samples = [
            "Done: imported 2 cache(s) | Warm GPU kept: runtimes/nedo-warm-1",
            "Colab GPU released; saved warm runtime cleared",
            "Cleared saved warm runtime; next solve will allocate a fresh GPU",
            "Failed: expired | Cleared unavailable warm runtime (runtimes/nedo-old); submit again to allocate a fresh GPU",
            "Failed: crashed | Cleared released warm runtime; next submit will allocate a fresh GPU",
            "Cancelled: user stop | Cleared released warm runtime; next submit will allocate a fresh GPU",
        ]
        for msg in samples:
            zh_out = m.i18n.localize_runtime_text(ctx_zh, msg)
            en_out = m.i18n.localize_runtime_text(ctx_en, msg)
            assert en_out == msg
            assert zh_out != msg and re.search(r"[\u4e00-\u9fff]", zh_out), (msg, zh_out)


def test_express_mode_exposes_colab_warm_controls_without_advanced_solver():
    with _mock_blender_pkg() as m:
        for lang in ("EN", "ZH"):
            for show_adv in (False, True):
                settings = _make_express_settings(
                    ui_mode="EXPRESS",
                    ui_language=lang,
                    show_advanced_solver=show_adv,
                    execution_mode="GPUDOCK_DIRECT",
                    reuse_remote_runtime="runtimes/nedo-warm-42",
                )
                ctx = SimpleNamespace(
                    scene=SimpleNamespace(nedo_settings=settings, name="Scene", objects={}),
                    preferences=SimpleNamespace(addons={}),
                )
                used_keys: list[str] = []
                props_drawn: list[str] = []
                ops_drawn: list[str] = []

                class _FakeLayout:
                    enabled = True
                    scale_x = 1.0
                    scale_y = 1.0

                    def box(self):
                        return _FakeLayout()

                    def row(self, **_kw):
                        return _FakeLayout()

                    def column(self, **_kw):
                        return _FakeLayout()

                    def split(self, **_kw):
                        return _FakeLayout()

                    def label(self, **_kw):
                        return None

                    def separator(self, **_kw):
                        return None

                    def template_list(self, *_a, **_kw):
                        return None

                    def prop(self, _data, prop_name, **_kw):
                        props_drawn.append(prop_name)
                        return None

                    def operator(self, op_id, **_kw):
                        ops_drawn.append(op_id)
                        return SimpleNamespace(
                            assign_clothes=False,
                            expand_delta=0,
                            framing="",
                            module="",
                            verified_amd_rebind=False,
                        )

                def _rec_tr(c, key):
                    used_keys.append(key)
                    return m.i18n.tr(c, key)

                panel = SimpleNamespace(layout=_FakeLayout())
                with mock.patch.object(m.ui, "tr", side_effect=_rec_tr):
                    with mock.patch.object(m.ui, "get_addon_preferences", return_value=None):
                        with mock.patch.object(m.ui, "_draw_cloth_proxy_tools"):
                            with mock.patch.object(m.ui, "_draw_live_preview_controls"):
                                with mock.patch.object(m.ui, "_draw_helper_visibility_row"):
                                    with mock.patch.object(m.ui, "scene_claim", return_value=None):
                                        m.ui.NEDO_PT_main.draw(panel, ctx)

                missing = {k for k in used_keys if k not in m.i18n._STRINGS}
                assert not missing, missing
                # Always visible in Express mode even when show_advanced_solver is False
                assert "keep_remote_runtime" in props_drawn
                assert "reuse_remote_runtime" in props_drawn
                assert "nedo.clear_reuse_runtime" in ops_drawn
                assert "colab_warm_ready" in used_keys
                assert "btn_clear_reuse_runtime" in used_keys
                assert "colab_resilience_label" in used_keys
                # max_reconnects lives in the collapsible cloud connection sub-section
                assert ("max_reconnects" in props_drawn) is show_adv


def test_read_kept_runtime_vs_read_unreleased_runtime_contract():
    with _mock_blender_pkg() as m:
        gc = m.gpudock_client
        with tempfile.TemporaryDirectory() as tmp:
            outbox = Path(tmp)
            assert gc.read_kept_runtime(outbox) == ""
            assert gc.read_runtime_record(outbox) is None

            # Committed warm runtime: read_kept_runtime returns name; read_unreleased_runtime skips it
            (outbox / "runtime.json").write_text(json.dumps({
                "runtime_name": "runtimes/nedo-warm-1",
                "released": False,
                "pending_create": False,
                "kept_for_reuse": True,
            }), encoding="utf-8")
            (outbox / "done.flag").write_text("done", encoding="utf-8")
            assert gc.read_kept_runtime(outbox) == "runtimes/nedo-warm-1"
            assert gc.read_unreleased_runtime(outbox) == ""
            assert gc.read_unreleased_runtime(outbox, include_kept=True) == "runtimes/nedo-warm-1"

            # Released runtime: both helpers return ""
            (outbox / "runtime.json").write_text(json.dumps({
                "runtime_name": "runtimes/nedo-warm-1",
                "released": True,
                "kept_for_reuse": False,
            }), encoding="utf-8")
            assert gc.read_kept_runtime(outbox) == ""
            assert gc.read_unreleased_runtime(outbox) == ""

            # Pending create runtime: read_kept_runtime returns ""
            (outbox / "runtime.json").write_text(json.dumps({
                "runtime_name": "runtimes/nedo-pending",
                "released": False,
                "pending_create": True,
                "kept_for_reuse": True,
            }), encoding="utf-8")
            assert gc.read_kept_runtime(outbox) == ""


def test_watcher_done_backfills_kept_runtime_and_clears_released_runtime():
    import queue as _queue
    import threading as _threading

    with _mock_blender_pkg() as m:
        ops = m.operators
        with tempfile.TemporaryDirectory() as tmp:
            # Case 1: kept_for_reuse=True -> auto-fill reuse_remote_runtime, status hint & report
            outbox_kept = Path(tmp) / "job_kept"
            outbox_kept.mkdir()
            (outbox_kept / "runtime.json").write_text(json.dumps({
                "job_id": "job-1",
                "runtime_name": "runtimes/nedo-warm-99",
                "released": False,
                "kept_for_reuse": True,
            }), encoding="utf-8")
            (outbox_kept / "done.flag").write_text("ok", encoding="utf-8")

            settings = _make_express_settings(is_running=True, reuse_remote_runtime="")
            scene = SimpleNamespace(nedo_settings=settings, name="Scene")
            m.bpy.data.scenes.get.return_value = scene

            q = _queue.Queue()
            q.put({"kind": "done", "job_id": "job-1", "outbox_dir": str(outbox_kept)})
            ops._WATCHER.job_id = "job-1"
            ops._WATCHER.scene_name = "Scene"
            ops._WATCHER.event_queue = q
            ops._WATCHER.stop_event = _threading.Event()
            ops._WATCHER.opencl_job = None
            ops._WATCHER.amd_rebind_pending = None
            ops._WATCHER.bridge_proc = None
            ops._WATCHER.outbox_job_dir = outbox_kept
            ops._WATCHER.execution_mode = "GPUDOCK_DIRECT"

            with mock.patch.object(ops, "_require_ordinary_outbox"):
                with mock.patch.object(ops, "import_job_result", return_value=["Cloth_A"]):
                    with mock.patch.object(ops, "_tag_view3d_redraw"):
                        with mock.patch(f"{m.operators.__package__}.importer.refresh_visual_followers", return_value=None):
                            assert ops._poll_watcher_timer() is None

            assert settings.reuse_remote_runtime == "runtimes/nedo-warm-99"
            assert "Warm GPU kept: runtimes/nedo-warm-99" in settings.status_text
            rep = json.loads(settings.last_report_json)
            assert rep["kept_runtime_name"] == "runtimes/nedo-warm-99"
            assert settings.is_running is False

            # Case 2: non-kept released solve -> clears stale reuse_remote_runtime
            outbox_rel = Path(tmp) / "job_rel"
            outbox_rel.mkdir()
            (outbox_rel / "runtime.json").write_text(json.dumps({
                "job_id": "job-2",
                "runtime_name": "runtimes/nedo-warm-99",
                "released": True,
                "kept_for_reuse": False,
            }), encoding="utf-8")
            (outbox_rel / "done.flag").write_text("ok", encoding="utf-8")

            settings.is_running = True
            q2 = _queue.Queue()
            q2.put({"kind": "done", "job_id": "job-2", "outbox_dir": str(outbox_rel)})
            ops._WATCHER.job_id = "job-2"
            ops._WATCHER.submitted_reuse_runtime = "runtimes/nedo-warm-99"
            ops._WATCHER.event_queue = q2
            ops._WATCHER.stop_event = _threading.Event()
            ops._WATCHER.outbox_job_dir = outbox_rel

            with mock.patch.object(ops, "_require_ordinary_outbox"):
                with mock.patch.object(ops, "import_job_result", return_value=["Cloth_A"]):
                    with mock.patch.object(ops, "_tag_view3d_redraw"):
                        with mock.patch(f"{m.operators.__package__}.importer.refresh_visual_followers", return_value=None):
                            assert ops._poll_watcher_timer() is None

            assert settings.reuse_remote_runtime == ""
            assert settings.status_text == "Done: imported 1 cache(s)"
            rep2 = json.loads(settings.last_report_json)
            assert rep2["cleared_reuse_runtime"] == "runtimes/nedo-warm-99"


def test_release_and_clear_operators_reset_reuse_remote_runtime():
    with _mock_blender_pkg() as m:
        ops = m.operators
        settings = _make_express_settings(
            reuse_remote_runtime="runtimes/nedo-warm-7",
            status_text="Done: imported 1 cache(s) | Warm GPU kept: runtimes/nedo-warm-7",
        )
        ctx = SimpleNamespace(scene=SimpleNamespace(nedo_settings=settings))

        rel_op = ops.NEDO_OT_release_gpudock()
        rel_op.report = mock.Mock()
        with mock.patch.object(ops, "release_gpudock_runtimes", return_value={"ok": True, "message": "Released 1 runtime"}):
            res = rel_op.execute(ctx)
        assert res == {"FINISHED"}
        assert settings.reuse_remote_runtime == ""
        assert settings.status_text == "Colab GPU released; saved warm runtime cleared"
        rep = json.loads(settings.last_report_json)
        assert rep["ok"] is True and rep["cleared_reuse_runtime"] == "runtimes/nedo-warm-7"

        # Clear operator resets saved reuse name independently
        settings.reuse_remote_runtime = "runtimes/nedo-warm-8"
        clr_op = ops.NEDO_OT_clear_reuse_runtime()
        clr_op.report = mock.Mock()
        res2 = clr_op.execute(ctx)
        assert res2 == {"FINISHED"}
        assert settings.reuse_remote_runtime == ""
        rep2 = json.loads(settings.last_report_json)
        assert rep2["ok"] is True and rep2["cleared_reuse_runtime"] == "runtimes/nedo-warm-8"


def test_watcher_error_and_cancelled_clear_unavailable_or_released_reuse_runtime():
    import queue as _queue
    import threading as _threading

    with _mock_blender_pkg() as m:
        ops = m.operators
        with tempfile.TemporaryDirectory() as tmp:
            # Case 1: Bridge reports structured REUSE_RUNTIME_UNAVAILABLE
            outbox_err = Path(tmp) / "job_err"
            outbox_err.mkdir()
            settings = _make_express_settings(
                is_running=True,
                reuse_remote_runtime="runtimes/nedo-expired",
            )
            scene = SimpleNamespace(nedo_settings=settings, name="Scene")
            m.bpy.data.scenes.get.return_value = scene

            q = _queue.Queue()
            q.put({
                "kind": "error",
                "job_id": "job-err",
                "outbox_dir": str(outbox_err),
                "message": "Warm Colab runtime 'runtimes/nedo-expired' is unavailable or expired",
                "error_code": "REUSE_RUNTIME_UNAVAILABLE",
                "invalid_reuse_runtime": "runtimes/nedo-expired",
                "reuse_runtime_usable": False,
            })
            ops._WATCHER.job_id = "job-err"
            ops._WATCHER.submitted_reuse_runtime = "runtimes/nedo-expired"
            ops._WATCHER.scene_name = "Scene"
            ops._WATCHER.event_queue = q
            ops._WATCHER.stop_event = _threading.Event()
            ops._WATCHER.opencl_job = None
            ops._WATCHER.amd_rebind_pending = None
            ops._WATCHER.bridge_proc = None
            ops._WATCHER.outbox_job_dir = outbox_err
            ops._WATCHER.execution_mode = "GPUDOCK_DIRECT"

            with mock.patch.object(ops, "_tag_view3d_redraw"):
                assert ops._poll_watcher_timer() is None

            assert settings.reuse_remote_runtime == ""
            assert "Cleared unavailable warm runtime (runtimes/nedo-expired)" in settings.status_text
            rep = json.loads(settings.last_report_json)
            assert rep["error_code"] == "REUSE_RUNTIME_UNAVAILABLE"
            assert rep["cleared_reuse_runtime"] == "runtimes/nedo-expired"

            # Case 2: Cancelled job whose runtime.json was released -> clears reuse_remote_runtime
            outbox_can = Path(tmp) / "job_can"
            outbox_can.mkdir()
            (outbox_can / "runtime.json").write_text(json.dumps({
                "job_id": "job-can",
                "runtime_name": "runtimes/nedo-cancelled",
                "released": True,
                "kept_for_reuse": False,
            }), encoding="utf-8")
            settings.is_running = True
            settings.reuse_remote_runtime = "runtimes/nedo-cancelled"

            q2 = _queue.Queue()
            q2.put({
                "kind": "cancelled",
                "job_id": "job-can",
                "outbox_dir": str(outbox_can),
                "message": "cancel.flag detected",
            })
            ops._WATCHER.job_id = "job-can"
            ops._WATCHER.submitted_reuse_runtime = "runtimes/nedo-cancelled"
            ops._WATCHER.event_queue = q2
            ops._WATCHER.stop_event = _threading.Event()
            ops._WATCHER.outbox_job_dir = outbox_can

            with mock.patch.object(ops, "_tag_view3d_redraw"):
                assert ops._poll_watcher_timer() is None

            assert settings.reuse_remote_runtime == ""
            assert "Cleared released warm runtime" in settings.status_text
            rep2 = json.loads(settings.last_report_json)
            assert rep2["cleared_reuse_runtime"] == "runtimes/nedo-cancelled"


def test_watcher_reuse_needs_matching_structured_direct_job_receipt():
    with _mock_blender_pkg() as m, tempfile.TemporaryDirectory() as tmp:
        ops = m.operators
        root = Path(tmp)
        st = _make_express_settings(reuse_remote_runtime="warm-id")
        state = ops._WATCHER
        state.execution_mode, state.job_id, state.outbox_job_dir = "GPUDOCK_DIRECT", "job", root
        state.submitted_reuse_runtime = "warm-id"
        msg = {"job_id": "job", "outbox_dir": str(root), "error_code": "REUSE_RUNTIME_UNAVAILABLE",
               "invalid_reuse_runtime": "runtimes/warm-id", "reuse_runtime_usable": False}
        for override in ({"invalid_reuse_runtime": "runtimes/other"}, {"reuse_runtime_usable": "false"},
                         {"error_code": ""}, {"job_id": "stale"}, {"outbox_dir": str(root/"other")}):
            assert not ops._sync_warm_receipt(st, {**msg, **override}, "error")
        state.execution_mode = "FOLDER_SYNC"
        assert not ops._sync_warm_receipt(st, msg, "error")
        state.execution_mode = "GPUDOCK_DIRECT"
        st.reuse_remote_runtime = "artist-edited"
        assert not ops._sync_warm_receipt(st, msg, "error")
        assert st.reuse_remote_runtime == "artist-edited"
        st.reuse_remote_runtime = "warm-id"
        (root/"done.flag").touch()
        for override in ({"runtime_name": "runtimes/other"}, {"job_id": "other"},
                         {"pending_create": "false"}, {"released": "false"}):
            rec = {"runtime_name": "runtimes/warm-id", "job_id": "job", "released": True, **override}
            (root/"runtime.json").write_text(json.dumps(rec), encoding="utf8")
            assert not ops._sync_warm_receipt(st, msg, "done")
        assert st.reuse_remote_runtime == "warm-id"


# ---------------------------------------------------------------------------
# Script runner (Blender has no pytest)
# ---------------------------------------------------------------------------


def main() -> int:
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed, skipped = [], 0
    for name, fn in tests:
        try:
            fn()
            print(f"[PASS] {name}")
        except SkipTest as exc:
            skipped += 1
            print(f"[SKIP] {name}: {exc}")
        except Exception as exc:  # noqa: BLE001
            import traceback

            traceback.print_exc()
            failed.append(name)
            print(f"[FAIL] {name}: {exc!r}")
    print(f"{len(tests) - len(failed) - skipped} passed, {skipped} skipped, {len(failed)} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
