# SPDX-License-Identifier: Apache-2.0
"""AST static coverage, unit, behavioral, and bilingual UI tests for ``ensure_live_preview_stopped``."""

from __future__ import annotations

import ast
import importlib
import json
from pathlib import Path
import sys
import threading
import types
from typing import Any
from unittest import mock

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
BLENDER_NEDO = REPO_ROOT / "blender_nedo"


# ---------------------------------------------------------------------------
# 1. AST Static Coverage Regression Audit (100% Guard Coverage)
# ---------------------------------------------------------------------------

EXPECTED_GUARDED_OPERATORS: tuple[str, ...] = (
    # Selection & brush (8)
    "NEDO_OT_set_selection_brush",
    "NEDO_OT_mirror_body_selection",
    "NEDO_OT_load_soft_selection",
    "NEDO_OT_clear_body_selection",
    "NEDO_OT_toggle_body_edit_mode",
    "NEDO_OT_cancel_body_edit",
    "NEDO_OT_set_collider_from_selection",
    "NEDO_OT_build_soft_from_selection",
    # Prepare & rebuild (20)
    "NEDO_OT_cloth_add",
    "NEDO_OT_cloth_remove",
    "NEDO_OT_soft_add",
    "NEDO_OT_soft_remove",
    "NEDO_OT_cross_stitch_add",
    "NEDO_OT_cross_stitch_remove",
    "NEDO_OT_sync_rigid_cores",
    "NEDO_OT_build_cloth_sim_proxy",
    "NEDO_OT_bind_cloth_followers",
    "NEDO_OT_restore_cloth_sources",
    "NEDO_OT_smart_detect_scene",
    "NEDO_OT_generate_proxy",
    "NEDO_OT_auto_build_soft_cages",
    "NEDO_OT_clear_cloth_penetration",
    "NEDO_OT_repair_cloth_manifold",
    "NEDO_OT_fix_preflight_issue",
    "NEDO_OT_auto_pin_cloth",
    "NEDO_OT_express_prepare",
    "NEDO_OT_express_soft_only",
    "NEDO_OT_split_cloth_islands",
    # Solve, import & cache (3)
    "NEDO_OT_submit_solve",
    "NEDO_OT_import_result",
    "NEDO_OT_clear_caches",
    # Export & timeline (5)
    "NEDO_OT_export_alembic",
    "NEDO_OT_export_usd",
    "NEDO_OT_export_preview_mp4",
    "NEDO_OT_apply_test_motion",
    "NEDO_OT_clear_test_motion",
)

EXPECTED_GUARDED_APIS: tuple[str, ...] = (
    "smart_detect_scene",
    "build_cloth_sim_proxy",
    "bind_cloth_followers",
    "restore_cloth_sources",
    "set_collider_range",
    "build_soft_region",
    "refine_soft_region",
    "enter_manual_selection",
    "exit_manual_selection",
    "add_cloth",
    "configure_cloth",
    "soft_body_only",
    "add_cross_stitch",
    "sync_rigid_cores",
    "sync_thin_garment",
    "setup_character",
    "export_baked_cache",
    "auto_pin_cloth",
    "apply_test_motion",
    "clear_test_motion",
    "fix_preflight_issue",
    "fix_all_preflight_issues",
    "split_cloth_parts",
    "render_preview_mp4",
)

EXPECTED_GUARDED_CORE_FUNCS: tuple[tuple[str, str], ...] = (
    ("bake_exporter.py", "export_baked_cache"),
    ("express_tools.py", "suspend_helpers_for_body_edit"),
    ("express_tools.py", "apply_test_motion"),
    ("express_tools.py", "clear_test_motion"),
    ("express_tools.py", "render_preview_mp4"),
    ("cloth_proxy.py", "build_cloth_sim_proxy"),
)

HOT_PARAM_APIS_MUST_NOT_AUTO_STOP: tuple[str, ...] = (
    "configure_soft_item",
    "configure_solver",
    "start_live_preview",
    "stop_live_preview",
    "reset_live_preview",
    "get_live_preview_status",
    "check_live_preview_env",
)


def _node_calls_function(node: ast.AST, func_name: str) -> bool:
    for child in ast.walk(node):
        if isinstance(child, ast.Call):
            fn = child.func
            if isinstance(fn, ast.Name) and fn.id == func_name:
                return True
            if isinstance(fn, ast.Attribute) and fn.attr == func_name:
                return True
    return False


def test_ast_operators_100_percent_guarded() -> None:
    tree = ast.parse((BLENDER_NEDO / "operators.py").read_text(encoding="utf-8"))
    classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    missing: list[str] = []
    for op_name in EXPECTED_GUARDED_OPERATORS:
        cls = classes.get(op_name)
        assert cls is not None, f"Operator class {op_name!r} not found in operators.py"
        exec_fn = next((m for m in cls.body if isinstance(m, ast.FunctionDef) and m.name == "execute"), None)
        assert exec_fn is not None, f"Operator {op_name!r} missing execute() method"
        if not _node_calls_function(exec_fn, "ensure_live_preview_stopped"):
            missing.append(op_name)
    assert not missing, f"Unprotected workflow operators in operators.py: {missing}"


def test_ast_apis_100_percent_guarded() -> None:
    tree = ast.parse((BLENDER_NEDO / "api.py").read_text(encoding="utf-8"))
    funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    missing: list[str] = []
    for fn_name in EXPECTED_GUARDED_APIS:
        fn = funcs.get(fn_name)
        assert fn is not None, f"Public API {fn_name!r} not found in api.py"
        if not _node_calls_function(fn, "ensure_live_preview_stopped"):
            missing.append(fn_name)
    assert not missing, f"Unprotected public APIs in api.py: {missing}"


def test_ast_core_underlying_functions_100_percent_guarded() -> None:
    missing: list[str] = []
    for filename, fn_name in EXPECTED_GUARDED_CORE_FUNCS:
        tree = ast.parse((BLENDER_NEDO / filename).read_text(encoding="utf-8"))
        fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fn_name), None)
        assert fn is not None, f"Core function {filename}:{fn_name} not found"
        if not _node_calls_function(fn, "ensure_live_preview_stopped"):
            missing.append(f"{filename}:{fn_name}")
    assert not missing, f"Unprotected core functions: {missing}"


def test_ast_hot_param_paths_not_auto_stopped() -> None:
    api_tree = ast.parse((BLENDER_NEDO / "api.py").read_text(encoding="utf-8"))
    api_funcs = {n.name: n for n in api_tree.body if isinstance(n, ast.FunctionDef)}
    for fn_name in HOT_PARAM_APIS_MUST_NOT_AUTO_STOP:
        fn = api_funcs.get(fn_name)
        assert fn is not None, f"Expected API {fn_name!r} missing"
        assert not _node_calls_function(fn, "ensure_live_preview_stopped"), (
            f"Hot-update / live-preview API {fn_name!r} must NOT call ensure_live_preview_stopped!"
        )

    props_src = (BLENDER_NEDO / "properties.py").read_text(encoding="utf-8")
    assert "ensure_live_preview_stopped" not in props_src, (
        "properties.py hot-update callbacks must NOT call ensure_live_preview_stopped!"
    )


# ---------------------------------------------------------------------------
# Lightweight stub loader for testing blender_nedo modules without Blender
# ---------------------------------------------------------------------------


def _make_bpy_stub():
    """Create a minimal ``bpy`` + ``mathutils`` stub package for pure-Python unit tests."""
    bpy_mod = types.ModuleType("bpy")

    class _BaseBlenderType:
        pass

    class _PropertyGroup(_BaseBlenderType):
        pass

    class _Operator(_BaseBlenderType):
        pass

    class _Panel(_BaseBlenderType):
        pass

    class _UIList(_BaseBlenderType):
        pass

    class _AddonPreferences(_BaseBlenderType):
        pass

    bpy_types = types.ModuleType("bpy.types")
    bpy_types.Context = _BaseBlenderType
    bpy_types.Object = _BaseBlenderType
    bpy_types.Scene = _BaseBlenderType
    bpy_types.Mesh = _BaseBlenderType
    bpy_types.ViewLayer = _BaseBlenderType
    bpy_types.UILayout = _BaseBlenderType
    bpy_types.Event = _BaseBlenderType
    bpy_types.Operator = _Operator
    bpy_types.Panel = _Panel
    bpy_types.UIList = _UIList
    bpy_types.PropertyGroup = _PropertyGroup
    bpy_types.AddonPreferences = _AddonPreferences

    def _prop_factory(*_a, **_kw):
        return None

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
        setattr(bpy_props, p_name, _prop_factory)

    bpy_app = types.SimpleNamespace(
        translations=types.SimpleNamespace(locale="en_US"),
        timers=types.SimpleNamespace(register=lambda *_a, **_kw: None, unregister=lambda *_a, **_kw: None, is_registered=lambda *_a, **_kw: False),
        handlers=types.SimpleNamespace(
            frame_change_post=[],
            depsgraph_update_post=[],
            load_pre=[],
            load_post=[],
            save_pre=[],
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
    bpy_mod.ops = types.SimpleNamespace()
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
        i18n = importlib.import_module("blender_nedo.i18n")
        ui = importlib.import_module("blender_nedo.ui")
        ops = importlib.import_module("blender_nedo.operators")
        api = importlib.import_module("blender_nedo.api")
        bake = importlib.import_module("blender_nedo.bake_exporter")
        express = importlib.import_module("blender_nedo.express_tools")
        cloth_proxy = importlib.import_module("blender_nedo.cloth_proxy")
        yield types.SimpleNamespace(
            bpy=stubs["bpy"],
            live_preview=lp,
            i18n=i18n,
            ui=ui,
            operators=ops,
            api=api,
            bake_exporter=bake,
            express_tools=express,
            cloth_proxy=cloth_proxy,
        )
    finally:
        for k in list(sys.modules):
            if k == "blender_nedo" or k.startswith("blender_nedo.") or k in stubs:
                sys.modules.pop(k, None)
        sys.modules.update(saved)


# ---------------------------------------------------------------------------
# 2. Unit Tests for ensure_live_preview_stopped
# ---------------------------------------------------------------------------


def test_ensure_live_preview_stopped_idempotent_fast_path(stubbed_blender_nedo) -> None:
    lp = stubbed_blender_nedo.live_preview
    settings = types.SimpleNamespace(live_preview_active=False)
    ctx = types.SimpleNamespace(scene=types.SimpleNamespace(nedo_settings=settings))

    with (
        mock.patch.object(lp, "is_live_preview_active", return_value=False),
        mock.patch.object(lp, "get_live_preview_session", return_value=types.SimpleNamespace(_pending_cleanup=False, state="IDLE")),
        mock.patch.object(lp, "stop_live_preview_session") as mock_stop,
    ):
        res = lp.ensure_live_preview_stopped(ctx, reason="unit_fast_path")
        assert res == {
            "ok": True,
            "was_active": False,
            "cleanup_errors": [],
            "reason": "unit_fast_path",
        }
        mock_stop.assert_not_called()


def test_ensure_live_preview_stopped_active_session_stops_cleanly(stubbed_blender_nedo) -> None:
    lp = stubbed_blender_nedo.live_preview
    settings = types.SimpleNamespace(live_preview_active=True)
    ctx = types.SimpleNamespace(scene=types.SimpleNamespace(nedo_settings=settings))
    state = {"active": True, "pending": False}
    fake_session = types.SimpleNamespace(_pending_cleanup=False, state="RUNNING")

    def _fake_stop(*, reason: str = "STOP"):
        state["active"] = False
        fake_session.state = "IDLE"
        settings.live_preview_active = False
        return {"ok": True, "state": "IDLE", "reason": reason, "cleanup_errors": []}

    with (
        mock.patch.object(lp, "is_live_preview_active", side_effect=lambda: state["active"]),
        mock.patch.object(lp, "get_live_preview_session", return_value=fake_session),
        mock.patch.object(lp, "stop_live_preview_session", side_effect=_fake_stop) as mock_stop,
    ):
        res = lp.ensure_live_preview_stopped(ctx, reason="express_prepare")
        mock_stop.assert_called_once_with(reason="express_prepare")
        assert res["ok"] is True
        assert res["was_active"] is True
        assert res["cleanup_errors"] == []
        assert res["reason"] == "express_prepare"
        assert settings.live_preview_active is False


def test_ensure_live_preview_stopped_pending_cleanup_triggers_stop(stubbed_blender_nedo) -> None:
    lp = stubbed_blender_nedo.live_preview
    settings = types.SimpleNamespace(live_preview_active=False)
    ctx = types.SimpleNamespace(scene=types.SimpleNamespace(nedo_settings=settings))
    fake_session = types.SimpleNamespace(_pending_cleanup=True, state="IDLE")

    def _fake_stop(*, reason: str = "STOP"):
        fake_session._pending_cleanup = False
        return {"ok": True, "state": "IDLE", "reason": reason, "cleanup_errors": []}

    with (
        mock.patch.object(lp, "is_live_preview_active", return_value=False),
        mock.patch.object(lp, "get_live_preview_session", return_value=fake_session),
        mock.patch.object(lp, "stop_live_preview_session", side_effect=_fake_stop) as mock_stop,
    ):
        res = lp.ensure_live_preview_stopped(ctx, reason="import_result")
        mock_stop.assert_called_once_with(reason="import_result")
        assert res["ok"] is True
        assert res["was_active"] is True
        assert res["cleanup_errors"] == []


def test_ensure_live_preview_stopped_stale_ui_flag_cleared(stubbed_blender_nedo) -> None:
    lp = stubbed_blender_nedo.live_preview
    settings = types.SimpleNamespace(live_preview_active=True)
    ctx = types.SimpleNamespace(scene=types.SimpleNamespace(nedo_settings=settings))
    fake_session = types.SimpleNamespace(_pending_cleanup=False, state="IDLE")

    with (
        mock.patch.object(lp, "is_live_preview_active", return_value=False),
        mock.patch.object(lp, "get_live_preview_session", return_value=fake_session),
        mock.patch.object(
            lp,
            "stop_live_preview_session",
            return_value={"ok": True, "state": "IDLE", "reason": "stale_flag", "cleanup_errors": []},
        ) as mock_stop,
    ):
        res = lp.ensure_live_preview_stopped(ctx, reason="stale_flag")
        mock_stop.assert_called_once_with(reason="stale_flag")
        assert res["ok"] is True
        assert res["was_active"] is True
        assert settings.live_preview_active is False


def test_ensure_live_preview_stopped_propagates_cleanup_failure(stubbed_blender_nedo) -> None:
    lp = stubbed_blender_nedo.live_preview
    settings = types.SimpleNamespace(live_preview_active=True)
    ctx = types.SimpleNamespace(scene=types.SimpleNamespace(nedo_settings=settings))
    fake_session = types.SimpleNamespace(_pending_cleanup=True, state="IDLE")

    with (
        mock.patch.object(lp, "is_live_preview_active", return_value=True),
        mock.patch.object(lp, "get_live_preview_session", return_value=fake_session),
        mock.patch.object(
            lp,
            "stop_live_preview_session",
            return_value={
                "ok": False,
                "state": "IDLE",
                "reason": "export_alembic",
                "cleanup_errors": ["preview mesh still has external users"],
                "error": "preview mesh still has external users",
            },
        ),
    ):
        res = lp.ensure_live_preview_stopped(ctx, reason="export_alembic", require_clean=True)
        assert res["ok"] is False
        assert res["was_active"] is True
        assert res["cleanup_errors"] == ["preview mesh still has external users"]
        assert "preview mesh still has external users" in res["error"]


def test_ensure_live_preview_stopped_rejects_worker_thread(stubbed_blender_nedo) -> None:
    lp = stubbed_blender_nedo.live_preview
    caught: list[Exception] = []

    def _bg():
        try:
            lp.ensure_live_preview_stopped(None, reason="bg_thread")
        except Exception as exc:
            caught.append(exc)

    t = threading.Thread(target=_bg)
    t.start()
    t.join(timeout=5.0)
    assert len(caught) == 1 and isinstance(caught[0], RuntimeError)


# ---------------------------------------------------------------------------
# 3. Behavioral Interception Tests (Operators, APIs, Core Functions)
# ---------------------------------------------------------------------------


def test_operators_abort_cleanly_when_guard_fails(stubbed_blender_nedo) -> None:
    ops = stubbed_blender_nedo.operators
    fail_guard = {
        "ok": False,
        "was_active": True,
        "cleanup_errors": ["body visibility restore failed"],
        "reason": "mock_fail",
        "error": "body visibility restore failed",
    }

    target_op_classes = [
        ops.NEDO_OT_set_selection_brush,
        ops.NEDO_OT_load_soft_selection,
        ops.NEDO_OT_toggle_body_edit_mode,
        ops.NEDO_OT_express_prepare,
        ops.NEDO_OT_import_result,
        ops.NEDO_OT_clear_caches,
        ops.NEDO_OT_export_alembic,
        ops.NEDO_OT_export_usd,
        ops.NEDO_OT_export_preview_mp4,
        ops.NEDO_OT_apply_test_motion,
        ops.NEDO_OT_clear_test_motion,
        ops.NEDO_OT_auto_build_soft_cages,
        ops.NEDO_OT_generate_proxy,
        ops.NEDO_OT_smart_detect_scene,
    ]

    with mock.patch.object(ops, "ensure_live_preview_stopped", return_value=fail_guard):
        for op_cls in target_op_classes:
            reports: list[tuple[set[str], str]] = []
            settings = types.SimpleNamespace(
                last_report_json="",
                body_object=None,
                cloth_items=[],
                soft_items=[],
                cross_stitch_items=[],
            )
            ctx = types.SimpleNamespace(scene=types.SimpleNamespace(nedo_settings=settings))
            dummy_op = types.SimpleNamespace(
                bl_idname=op_cls.bl_idname,
                report=lambda level, msg, _r=reports: _r.append((set(level), str(msg))),
                filepath="",
                job_dir="",
                code="",
                target="",
                all_garments=False,
                assign_clothes=False,
                include_uncached=False,
                cloth_name="",
                target_tris=4500,
                followers="",
                soft_ties="",
                poke_group="",
                clearance_mm=1.5,
                allow_visual_self_intersection=False,
                clear_selection=False,
                purpose="",
            )
            ret = op_cls.execute(dummy_op, ctx)
            assert ret == {"CANCELLED"}, f"{op_cls.__name__} did not cancel on guard failure"
            assert any("ERROR" in lvl and "body visibility restore failed" in msg for lvl, msg in reports), (
                f"{op_cls.__name__} missing ERROR report: {reports}"
            )
            parsed = json.loads(settings.last_report_json)
            assert parsed["ok"] is False
            assert parsed["cleanup_errors"] == ["body visibility restore failed"]


def test_accept_live_preview_guard_emits_info_when_was_active(stubbed_blender_nedo) -> None:
    ops = stubbed_blender_nedo.operators
    reports: list[tuple[set[str], str]] = []
    dummy_op = types.SimpleNamespace(
        bl_idname="nedo.import_result",
        report=lambda level, msg: reports.append((set(level), str(msg))),
    )
    settings = types.SimpleNamespace(last_report_json="")
    ok = ops._accept_live_preview_guard(
        dummy_op,
        settings,
        {"ok": True, "was_active": True, "cleanup_errors": [], "reason": "import_result"},
        "Import Result",
    )
    assert ok is True
    assert reports == [({"INFO"}, "Stopped Live Preview before Import Result.")]


def test_apis_abort_on_guard_failure_and_record_live_preview_stopped(stubbed_blender_nedo) -> None:
    api = stubbed_blender_nedo.api
    fail_guard = {
        "ok": False,
        "was_active": True,
        "cleanup_errors": ["preview object locked"],
        "reason": "mock_fail",
        "error": "preview object locked",
    }
    settings = types.SimpleNamespace(
        last_report_json="",
        body_object=None,
        cloth_items=[],
        soft_items=[],
        frame_start=1,
        frame_end=60,
    )
    ctx = types.SimpleNamespace(scene=types.SimpleNamespace(nedo_settings=settings))

    with mock.patch.object(api, "ensure_live_preview_stopped", return_value=fail_guard):
        for call in (
            lambda: api.export_baked_cache("/tmp/out.abc", context=ctx),
            lambda: api.apply_test_motion("BOUNCE", context=ctx),
            lambda: api.clear_test_motion(context=ctx),
            lambda: api.render_preview_mp4("/tmp/out.mp4", context=ctx),
            lambda: api.enter_manual_selection("SOFT_REGION", context=ctx),
            lambda: api.setup_character(context=ctx),
            lambda: api.set_collider_range("FULL_BODY", context=ctx),
            lambda: api.build_soft_region("BUST_AUTO", context=ctx),
            lambda: api.fix_preflight_issue("BODY_MISSING", context=ctx),
            lambda: api.fix_all_preflight_issues(context=ctx),
        ):
            with pytest.raises(RuntimeError, match="preview object locked"):
                call()
            report = json.loads(settings.last_report_json)
            assert report["ok"] is False

    # Verify live_preview_stopped=True is recorded in API return dict on success
    ok_guard = {"ok": True, "was_active": True, "cleanup_errors": [], "reason": "api.export_baked_cache"}
    with (
        mock.patch.object(api, "ensure_live_preview_stopped", return_value=ok_guard),
        mock.patch.object(api, "_export_baked_cache_impl", return_value={"ok": True, "filepath": "/tmp/out.abc", "objects": ["Body"]}),
    ):
        res = api.export_baked_cache("/tmp/out.abc", context=ctx)
        assert res["ok"] is True
        assert res["live_preview_stopped"] is True


def test_core_underlying_functions_abort_when_guard_fails(stubbed_blender_nedo) -> None:
    lp = stubbed_blender_nedo.live_preview
    bake = stubbed_blender_nedo.bake_exporter
    express = stubbed_blender_nedo.express_tools
    cloth_proxy = stubbed_blender_nedo.cloth_proxy

    fail_guard = {
        "ok": False,
        "was_active": True,
        "cleanup_errors": ["handler still registered"],
        "reason": "mock_fail",
        "error": "handler still registered",
    }
    body_obj = types.SimpleNamespace(name="Body", type="MESH", data=types.SimpleNamespace(vertices=[]))
    settings = types.SimpleNamespace(body_object=body_obj, is_running=False, cloth_items=[], soft_items=[])
    ctx = types.SimpleNamespace(
        mode="OBJECT",
        scene=types.SimpleNamespace(nedo_settings=settings, render=types.SimpleNamespace()),
    )

    with mock.patch.object(lp, "ensure_live_preview_stopped", return_value=fail_guard):
        with pytest.raises(RuntimeError, match="handler still registered"):
            bake.export_baked_cache(ctx, settings, "/tmp/test.abc")
        with pytest.raises(RuntimeError, match="handler still registered"):
            express.suspend_helpers_for_body_edit(ctx, settings)
        with pytest.raises(RuntimeError, match="handler still registered"):
            express.apply_test_motion(ctx, body_obj, preset="BOUNCE", frame_start=1, frame_end=30)
        with pytest.raises(RuntimeError, match="handler still registered"):
            express.clear_test_motion(ctx, body_obj)
        with pytest.raises(RuntimeError, match="handler still registered"):
            express.render_preview_mp4(ctx, settings, "/tmp/test.mp4")
        with (
            mock.patch.object(cloth_proxy, "_local_obj", return_value=body_obj),
            pytest.raises(RuntimeError, match="handler still registered"),
        ):
            cloth_proxy.build_cloth_sim_proxy(ctx, settings, "Cloth")


# ---------------------------------------------------------------------------
# 4. Bilingual UI & i18n Hint Tests
# ---------------------------------------------------------------------------


def test_bilingual_ui_auto_stop_hint_zh_and_en(stubbed_blender_nedo) -> None:
    i18n = stubbed_blender_nedo.i18n
    ui = stubbed_blender_nedo.ui

    class _FakeLayout:
        def __init__(self, labels: list[str]) -> None:
            self.labels = labels
            self.enabled = True
            self.scale_y = 1.0

        def box(self) -> "_FakeLayout":
            return _FakeLayout(self.labels)

        def row(self, align: bool = False) -> "_FakeLayout":
            return _FakeLayout(self.labels)

        def label(self, text: str = "", icon: str = "NONE") -> None:
            self.labels.append(str(text))

        def operator(self, *_a, **_kw):
            return types.SimpleNamespace(module="")

    zh_ctx = types.SimpleNamespace(scene=types.SimpleNamespace(nedo_settings=types.SimpleNamespace(ui_language="ZH")))
    en_ctx = types.SimpleNamespace(scene=types.SimpleNamespace(nedo_settings=types.SimpleNamespace(ui_language="EN")))
    zh_hint = i18n.tr(zh_ctx, "live_preview_auto_stop_hint")
    en_hint = i18n.tr(en_ctx, "live_preview_auto_stop_hint")
    assert zh_hint != "live_preview_auto_stop_hint" and en_hint != "live_preview_auto_stop_hint"
    assert zh_hint != en_hint
    assert "自动退出实时预览" in zh_hint
    assert "auto-stop Live Preview" in en_hint

    for lang, expected_hint in (("ZH", zh_hint), ("EN", en_hint)):
        settings = types.SimpleNamespace(
            ui_language=lang,
            is_running=False,
            soft_items=[object()],
            live_preview_active=True,
            live_preview_status="D3D12 | 60 FPS | 3.2 ms | minJ 0.90",
            live_preview_fps=60.0,
            live_preview_worker_ms=3.2,
            live_preview_min_j=0.90,
            live_preview_param_rev=1,
            live_preview_env_status="",
            live_preview_env_ready=True,
        )
        ctx = types.SimpleNamespace(scene=types.SimpleNamespace(nedo_settings=settings))

        labels_active: list[str] = []
        ui._draw_live_preview_controls(_FakeLayout(labels_active), ctx, settings)
        assert expected_hint in labels_active, f"Missing auto-stop hint in {lang} active UI: {labels_active}"

        settings.live_preview_active = False
        labels_idle: list[str] = []
        ui._draw_live_preview_controls(_FakeLayout(labels_idle), ctx, settings)
        assert expected_hint not in labels_idle, f"Auto-stop hint must not appear when idle ({lang})"
