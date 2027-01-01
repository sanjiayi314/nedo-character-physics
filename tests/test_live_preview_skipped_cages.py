# SPDX-License-Identifier: Apache-2.0
"""Pure-Python unit tests for explicit reporting of skipped non-primary-body soft cages in Live Preview."""

from __future__ import annotations

import importlib
import sys
import types
from typing import Any

import numpy as np
import pytest

from tests.test_live_preview_auto_stop_guard import _make_bpy_stub


@pytest.fixture()
def stubbed_lp():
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
        ops = importlib.import_module("blender_nedo.operators")
        ui = importlib.import_module("blender_nedo.ui")
        props = importlib.import_module("blender_nedo.properties")
        api = importlib.import_module("blender_nedo.api")
        yield types.SimpleNamespace(
            bpy=stubs["bpy"],
            live_preview=lp,
            operators=ops,
            ui=ui,
            properties=props,
            api=api,
        )
    finally:
        for k in list(sys.modules):
            if k == "blender_nedo" or k.startswith("blender_nedo.") or k in stubs:
                sys.modules.pop(k, None)
        sys.modules.update(saved)


def _mesh_obj(name: str, n_verts: int = 8) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        name=name,
        type="MESH",
        data=types.SimpleNamespace(vertices=[0] * n_verts),
    )


def _soft_item(cage_obj: Any, target_body_obj: Any) -> types.SimpleNamespace:
    return types.SimpleNamespace(cage_obj=cage_obj, target_body_obj=target_body_obj)


def test_collect_valid_soft_items_configured_body_records_skipped(stubbed_lp) -> None:
    lp = stubbed_lp.live_preview
    body_a = _mesh_obj("Body_A")
    body_b = _mesh_obj("Body_B")
    cage_a = _mesh_obj("Cage_A")
    cage_b = _mesh_obj("Cage_B")
    cage_default = _mesh_obj("Cage_Default")
    cage_invalid = _mesh_obj("Cage_TooSmall", n_verts=2)

    settings = types.SimpleNamespace(
        body_object=body_a,
        soft_items=[
            _soft_item(cage_a, body_a),
            _soft_item(cage_invalid, body_b),  # invalid cage -> ignored, not in skipped_cages
            _soft_item(cage_b, body_b),
            _soft_item(cage_default, None),  # defaults to configured_body (body_a)
        ],
    )
    primary, filtered, skipped = lp._collect_valid_soft_items(settings)
    assert primary is body_a
    assert [idx for idx, _ in filtered] == [0, 3]
    assert skipped == [
        {
            "slot_index": 2,
            "cage_name": "Cage_B",
            "target_body_name": "Body_B",
        }
    ]


def test_collect_valid_soft_items_unconfigured_body_records_multiple_skipped(stubbed_lp) -> None:
    lp = stubbed_lp.live_preview
    body_a = _mesh_obj("Body_A")
    body_b = _mesh_obj("Body_B")
    body_c = _mesh_obj("Body_C")

    settings = types.SimpleNamespace(
        body_object=None,
        soft_items=[
            _soft_item(_mesh_obj("Cage_A1"), body_a),
            _soft_item(_mesh_obj("Cage_B1"), body_b),
            _soft_item(_mesh_obj("Cage_A2"), body_a),
            _soft_item(_mesh_obj("Cage_C1"), body_c),
        ],
    )
    primary, filtered, skipped = lp._collect_valid_soft_items(settings)
    assert primary is body_a
    assert [idx for idx, _ in filtered] == [0, 2]
    assert skipped == [
        {"slot_index": 1, "cage_name": "Cage_B1", "target_body_name": "Body_B"},
        {"slot_index": 3, "cage_name": "Cage_C1", "target_body_name": "Body_C"},
    ]


def test_collect_valid_soft_items_configured_body_zero_matches_still_raises(stubbed_lp) -> None:
    lp = stubbed_lp.live_preview
    body_a = _mesh_obj("Body_A")
    body_b = _mesh_obj("Body_B")
    settings = types.SimpleNamespace(
        body_object=body_a,
        soft_items=[_soft_item(_mesh_obj("Cage_B"), body_b)],
    )
    with pytest.raises(ValueError, match="Body_A"):
        lp._collect_valid_soft_items(settings)


def test_format_skipped_cages_warning_truncates_beyond_three(stubbed_lp) -> None:
    lp = stubbed_lp.live_preview
    assert lp._format_skipped_cages_warning("Body_A", []) == ""

    skipped = [
        {"slot_index": i, "cage_name": f"Cage_{i}", "target_body_name": f"Body_{i}"}
        for i in range(5)
    ]
    msg = lp._format_skipped_cages_warning("Body_A", skipped)
    assert "5 non-primary soft cage(s)" in msg
    assert "Cage_0 (Body_0)" in msg
    assert "Cage_1 (Body_1)" in msg
    assert "Cage_2 (Body_2)" in msg
    assert "Cage_3" not in msg
    assert "+2 more" in msg
    assert "Body_A" in msg
    assert "offline bake" in msg.lower()


def test_session_warning_persists_across_frames_and_clears_on_stop(stubbed_lp) -> None:
    lp = stubbed_lp.live_preview
    lp._tag_view3d_redraw = lambda: None

    settings = types.SimpleNamespace(
        live_preview_active=False,
        live_preview_state="IDLE",
        live_preview_status="",
        live_preview_warning="",
        live_preview_fps=0.0,
        live_preview_worker_ms=0.0,
        live_preview_min_j=1.0,
        live_preview_param_rev=0,
    )
    session = lp.LivePreviewSession()
    session._get_settings = lambda: settings
    session.state = lp.STATE_RUNNING
    session.backend_used = "mock"
    session.body_name = "Body_A"
    session.skipped_cages = [{"slot_index": 2, "cage_name": "Cage_B", "target_body_name": "Body_B"}]
    warn_msg = lp._format_skipped_cages_warning("Body_A", session.skipped_cages)
    session.warnings = [warn_msg]
    session._sync_scene_ui_props(status="Live (MOCK): ready", warning=warn_msg)

    assert settings.live_preview_warning == warn_msg
    st = session.status_dict()
    assert st["skipped_cages"] == session.skipped_cages
    assert st["warnings"] == [warn_msg]

    # Per-frame _consume_frame updates live_preview_status without clearing live_preview_warning
    frame_res = types.SimpleNamespace(
        cage_delta_bl=lambda: np.zeros((4, 3), dtype=np.float32),
        worker_ms=2.5,
        min_j=0.95,
        inverted_tets=0,
        param_rev=1,
        inversion_recovered=False,
    )
    session._consume_frame(frame_res, now=1.0)
    assert "MOCK |" in settings.live_preview_status
    assert settings.live_preview_warning == warn_msg

    # Stopping clears session lists and live_preview_warning
    session._unregister_handlers = lambda: None
    session.stop(reason="test_stop")
    assert settings.live_preview_warning == ""
    assert session.skipped_cages == []
    assert session.warnings == []
    st_after = session.status_dict()
    assert st_after["skipped_cages"] == []
    assert st_after["warnings"] == []


def test_operator_reports_warning_when_skipped_and_info_when_clean(stubbed_lp) -> None:
    ops = stubbed_lp.operators
    stubbed_lp.bpy.app.background = True
    ops._tag_view3d_redraw = lambda: None

    settings = types.SimpleNamespace(
        is_running=False,
        live_preview_env_ready=False,
        live_preview_env_status="",
        last_report_json="",
    )
    ctx = types.SimpleNamespace(
        scene=types.SimpleNamespace(nedo_settings=settings),
        window_manager=None,
        window=None,
    )

    def _run_op(fake_res: dict[str, Any]) -> list[tuple[set[str], str]]:
        reports: list[tuple[set[str], str]] = []
        orig_is_active = ops.is_live_preview_active
        orig_start = ops.start_live_preview_session
        ops.is_live_preview_active = lambda: False
        ops.start_live_preview_session = lambda _ctx, **_kw: fake_res
        try:
            op = object.__new__(ops.NEDO_OT_start_live_preview)
            op.bl_idname = "nedo.start_live_preview"
            op.worker_python = ""
            op.backend = "mock"
            op.start_modal = False
            op.report = lambda level, msg: reports.append((set(level), str(msg)))
            ret = ops.NEDO_OT_start_live_preview.execute(op, ctx)
            assert ret == {"FINISHED"}
        finally:
            ops.is_live_preview_active = orig_is_active
            ops.start_live_preview_session = orig_start
        return reports

    # With skipped cages -> WARNING
    skipped_res = {
        "ok": True,
        "backend": "mock",
        "adapter": "MockGPU",
        "num_tets": 120,
        "cages": ["Cage_A"],
        "skipped_cages": [{"slot_index": 1, "cage_name": "Cage_B", "target_body_name": "Body_B"}],
        "warnings": [
            "Live Preview skipped 1 non-primary soft cage(s) (Cage_B (Body_B)); "
            "only primary body 'Body_A' is previewed. Use offline bake for multi-body scenes."
        ],
    }
    rep_warn = _run_op(skipped_res)
    assert len(rep_warn) == 1
    assert rep_warn[0][0] == {"WARNING"}
    assert "Cage_B" in rep_warn[0][1]
    assert "Body_B" in rep_warn[0][1]
    assert "offline bake" in rep_warn[0][1].lower()

    # Without skipped cages -> INFO
    clean_res = {
        "ok": True,
        "backend": "mock",
        "adapter": "MockGPU",
        "num_tets": 120,
        "cages": ["Cage_A"],
        "skipped_cages": [],
        "warnings": [],
    }
    rep_info = _run_op(clean_res)
    assert len(rep_info) == 1
    assert rep_info[0][0] == {"INFO"}


def test_ui_active_panel_draws_warning_banner_with_error_icon(stubbed_lp) -> None:
    ui = stubbed_lp.ui

    labels: list[tuple[str, str]] = []

    class _FakeLayout:
        def __init__(self) -> None:
            self.scale_y = 1.0

        def box(self):
            return self

        def row(self, align: bool = False):
            return self

        def column(self, align: bool = False):
            return self

        def operator(self, *_a, **_kw):
            return types.SimpleNamespace()

        def prop(self, *_a, **_kw):
            return None

        def label(self, text: str = "", icon: str = "NONE"):
            labels.append((str(text), str(icon)))

    settings = types.SimpleNamespace(
        live_preview_active=True,
        live_preview_status="MOCK | 60 FPS | 1.2 ms | minJ 0.95",
        live_preview_fps=60.0,
        live_preview_worker_ms=1.2,
        live_preview_min_j=0.95,
        live_preview_param_rev=1,
        live_preview_normals_status="",
        live_preview_warning="Live Preview skipped 1 non-primary soft cage(s) (Cage_B (Body_B)).",
        show_status_details=True,
    )
    ctx = types.SimpleNamespace(scene=types.SimpleNamespace(nedo_settings=settings))
    ui._draw_live_preview_controls(_FakeLayout(), ctx, settings)

    error_labels = [txt for txt, icon in labels if icon == "ERROR"]
    assert any("Live Preview skipped" in txt for txt in error_labels), f"Expected ERROR warning label, got {labels}"
    assert any("Cage_B" in txt for txt, _icon in labels)


def test_api_passthrough_and_clean_session_sync_clears_warning(stubbed_lp) -> None:
    lp = stubbed_lp.live_preview
    api = stubbed_lp.api
    stubbed_lp.bpy.app.background = True

    settings = types.SimpleNamespace(
        last_report_json="",
        live_preview_warning="stale warning from previous session",
        live_preview_active=False,
        live_preview_state="IDLE",
        live_preview_status="",
        live_preview_fps=0.0,
        live_preview_worker_ms=0.0,
        live_preview_min_j=1.0,
        live_preview_param_rev=0,
    )
    ctx = types.SimpleNamespace(
        scene=types.SimpleNamespace(nedo_settings=settings),
        window_manager=None,
        window=None,
    )

    skipped = [{"slot_index": 2, "cage_name": "Cage_Head", "target_body_name": "Head_Mesh"}]
    warn = lp._format_skipped_cages_warning("Body_Main", skipped)
    orig_start = lp.start_live_preview_session
    orig_status = lp.get_live_preview_status
    lp.start_live_preview_session = lambda _ctx, **_kw: {
        "ok": True,
        "state": "RUNNING",
        "cages": ["Cage_Body"],
        "skipped_cages": skipped,
        "warnings": [warn],
    }
    lp.get_live_preview_status = lambda: {
        "active": True,
        "state": "RUNNING",
        "cages": ["Cage_Body"],
        "skipped_cages": skipped,
        "warnings": [warn],
    }
    try:
        start_res = api.start_live_preview(backend="mock", start_modal=False, context=ctx)
        assert start_res["skipped_cages"] == skipped
        assert start_res["warnings"] == [warn]
        status_res = api.get_live_preview_status(context=ctx)
        assert status_res["skipped_cages"] == skipped
        assert status_res["warnings"] == [warn]
    finally:
        lp.start_live_preview_session = orig_start
        lp.get_live_preview_status = orig_status

    # Starting a clean session with no skipped cages clears stale live_preview_warning
    session = lp.LivePreviewSession()
    session._get_settings = lambda: settings
    session._sync_scene_ui_props(status="Preparing live preview...", warning="")
    assert settings.live_preview_warning == ""

