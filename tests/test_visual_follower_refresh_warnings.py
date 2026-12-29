# SPDX-License-Identifier: Apache-2.0
"""Tests for structured visual follower refresh contract, import warnings, and sidebar UI feedback."""
from __future__ import annotations

import importlib
import json
import queue
import threading
from types import SimpleNamespace as NS
from unittest import mock

import pytest

from test_blender_amd_verified_rebind import completed, invoke, jwrite, modules
from test_llm_api_parity import addon
from test_v060_ui_and_contracts import _make_express_settings, _mock_blender_pkg


class _FakeProxyObj(dict):
    type = "MESH"

    def __init__(self, name: str, **props):
        super().__init__(**props)
        self.name = name

    def __bool__(self) -> bool:
        return True


def test_refresh_bound_followers_returns_structured_success_and_error(addon, monkeypatch):
    cp = importlib.import_module(addon.__name__ + ".cloth_proxy")
    good_proxy = _FakeProxyObj(
        "Skirt_Proxy",
        **{cp._OWNER: "a" * 32, cp._SPEC: json.dumps({"follower_names": ["Lace_A"]})},
    )
    bad_proxy = _FakeProxyObj(
        "Stocking_Proxy",
        **{cp._OWNER: "b" * 32, cp._SPEC: json.dumps({"skin_conform_names": ["Stocking_L"]})},
    )
    corrupt_proxy = _FakeProxyObj(
        "Ribbon_Proxy",
        **{cp._OWNER: "c" * 32, cp._SPEC: "{not-json"},
    )
    unowned = _FakeProxyObj("Plain_Cloth")

    def fake_bind(_ctx, _settings, proxy_name, **_kwargs):
        if proxy_name == "Skirt_Proxy":
            return {"status": "bound 1 follower"}
        raise ValueError("missing vertex group 'Pin_Top'")

    monkeypatch.setattr(cp, "bind_cloth_followers", fake_bind)
    settings = NS(
        cloth_items=[
            NS(obj=good_proxy),
            NS(obj=bad_proxy),
            NS(obj=corrupt_proxy),
            NS(obj=unowned),
        ]
    )

    res = cp.refresh_bound_followers(NS(), settings)
    assert res["ok"] is False
    assert len(res["items"]) == 3
    assert res["items"][0] == {"proxy": "Skirt_Proxy", "status": "bound 1 follower", "error": ""}
    assert res["items"][1]["proxy"] == "Stocking_Proxy"
    assert res["items"][1]["status"] == "error"
    assert "missing vertex group" in res["items"][1]["error"]
    assert res["items"][2]["proxy"] == "Ribbon_Proxy"
    assert res["items"][2]["status"] == "error"
    assert len(res["errors"]) == 2
    assert res["errors"][0] == {"proxy": "Stocking_Proxy", "error": "missing vertex group 'Pin_Top'"}
    assert res["errors"][1]["proxy"] == "Ribbon_Proxy"
    assert res["messages"][0] == "Skirt_Proxy: bound 1 follower"
    assert "Stocking_Proxy: visual refresh failed: missing vertex group 'Pin_Top'" in res["messages"]

    # When only healthy proxy is present, ok is True and errors is empty.
    ok_res = cp.refresh_bound_followers(NS(), NS(cloth_items=[NS(obj=good_proxy)]))
    assert ok_res == {
        "ok": True,
        "items": [{"proxy": "Skirt_Proxy", "status": "bound 1 follower", "error": ""}],
        "errors": [],
        "messages": ["Skirt_Proxy: bound 1 follower"],
    }


def test_refresh_visual_followers_outer_exception_and_normalization(addon, monkeypatch):
    imp = importlib.import_module(addon.__name__ + ".importer")
    cp = importlib.import_module(addon.__name__ + ".cloth_proxy")

    # No owned sim targets -> clean empty structured response.
    empty = imp.refresh_visual_followers(NS(), NS(cloth_items=[]))
    assert empty == {"ok": True, "items": [], "errors": [], "messages": []}

    # Outer exception from refresh_bound_followers -> structured ok=False, never raises.
    owned_proxy = _FakeProxyObj("Dress_Proxy", **{cp._OWNER: "d" * 32})
    monkeypatch.setattr(imp, "_owned_sim_target", lambda ob: ob is owned_proxy)
    monkeypatch.setattr(cp, "refresh_bound_followers", mock.Mock(side_effect=RuntimeError("depsgraph boom")))
    failed = imp.refresh_visual_followers(NS(), NS(cloth_items=[NS(obj=owned_proxy)]))
    assert failed["ok"] is False
    assert failed["errors"] == [{"proxy": "", "error": "depsgraph boom"}]
    assert failed["messages"] == ["Visual follower refresh incomplete: depsgraph boom"]

    # Backward-compatible normalization for stubs (None, {}, legacy list[str]).
    assert imp.normalize_visual_follower_refresh(None) == {"ok": True, "items": [], "errors": [], "messages": []}
    assert imp.normalize_visual_follower_refresh({}) == {"ok": True, "items": [], "errors": [], "messages": []}
    assert imp.normalize_visual_follower_refresh(["visual-only refresh"]) == {
        "ok": True,
        "items": [],
        "errors": [],
        "messages": ["visual-only refresh"],
    }
    legacy_err = imp.normalize_visual_follower_refresh([
        "Skirt_Proxy: bound",
        "Lace_Proxy: visual refresh failed: target deleted",
    ])
    assert legacy_err["ok"] is False
    assert legacy_err["errors"] == [{"proxy": "Lace_Proxy", "error": "target deleted"}]
    assert len(legacy_err["messages"]) == 2


def test_watcher_auto_import_ordinary_and_corrupt_report_json_records_visual_warning(tmp_path):
    with _mock_blender_pkg() as m:
        ops = m.operators
        outbox = tmp_path / "job_auto_warn"
        outbox.mkdir()
        (outbox / "done.flag").write_text("ok", encoding="utf-8")

        # Seed intentionally malformed last_report_json to confirm no silent pass drop.
        settings = _make_express_settings(is_running=True, last_report_json="{corrupt")
        scene = NS(nedo_settings=settings, name="Scene")
        m.bpy.data.scenes.get.return_value = scene

        q = queue.Queue()
        q.put({"kind": "done", "job_id": "job-auto-1", "outbox_dir": str(outbox)})
        ops._WATCHER.job_id = "job-auto-1"
        ops._WATCHER.scene_name = "Scene"
        ops._WATCHER.event_queue = q
        ops._WATCHER.stop_event = threading.Event()
        ops._WATCHER.opencl_job = None
        ops._WATCHER.amd_rebind_pending = None
        ops._WATCHER.bridge_proc = None
        ops._WATCHER.outbox_job_dir = outbox
        ops._WATCHER.execution_mode = "LOCAL_SOLVE"

        fail_payload = {
            "ok": False,
            "items": [{"proxy": "Lace_Proxy", "status": "error", "error": "follower mesh deleted"}],
            "errors": [{"proxy": "Lace_Proxy", "error": "follower mesh deleted"}],
            "messages": ["Lace_Proxy: visual refresh failed: follower mesh deleted"],
        }
        with mock.patch.object(ops, "_require_ordinary_outbox"), \
                mock.patch.object(ops, "import_job_result", return_value=["Cloth_A"]), \
                mock.patch.object(ops, "_tag_view3d_redraw"), \
                mock.patch(f"{m.operators.__package__}.importer.refresh_visual_followers", return_value=fail_payload):
            assert ops._poll_watcher_timer() is None

        assert settings.is_running is False
        assert settings.status_text == "Done: imported 1 cache(s) | Warning: 1 visual follower(s) failed to refresh"
        rep = json.loads(settings.last_report_json)
        assert rep["visual_followers_ok"] is False
        assert rep["visual_follower_errors"] == [{"proxy": "Lace_Proxy", "error": "follower mesh deleted"}]
        assert rep["visual_followers"] == ["Lace_Proxy: visual refresh failed: follower mesh deleted"]

        # Subsequent clean auto-import clears visual_follower_errors.
        settings.is_running = True
        q2 = queue.Queue()
        q2.put({"kind": "done", "job_id": "job-auto-2", "outbox_dir": str(outbox)})
        ops._WATCHER.job_id = "job-auto-2"
        ops._WATCHER.event_queue = q2
        ops._WATCHER.stop_event = threading.Event()
        with mock.patch.object(ops, "_require_ordinary_outbox"), \
                mock.patch.object(ops, "import_job_result", return_value=["Cloth_A"]), \
                mock.patch.object(ops, "_tag_view3d_redraw"), \
                mock.patch(f"{m.operators.__package__}.importer.refresh_visual_followers", return_value={"ok": True, "items": [], "errors": [], "messages": ["Lace_Proxy: ok"]}):
            assert ops._poll_watcher_timer() is None

        assert settings.status_text == "Done: imported 1 cache(s)"
        rep2 = json.loads(settings.last_report_json)
        assert rep2["visual_followers_ok"] is True
        assert rep2["visual_follower_errors"] == []
        assert rep2["visual_followers"] == ["Lace_Proxy: ok"]


def test_watcher_auto_import_amd_opencl_preserves_verified_ok_on_visual_failure(tmp_path):
    with _mock_blender_pkg() as m:
        ops = m.operators
        outbox = tmp_path / "job_amd_warn"
        outbox.mkdir()

        settings = _make_express_settings(is_running=True)
        scene = NS(nedo_settings=settings, name="Scene")
        m.bpy.data.scenes.get.return_value = scene

        opencl_job = NS(
            job_id="amd-job-1",
            config_sha256="c" * 64,
            code_manifest_sha256="d" * 64,
            normalization_mode="GLOBAL",
        )
        pending = NS(submission=NS())
        proc = mock.Mock()
        proc.poll.return_value = 0

        q = queue.Queue()
        q.put({
            "kind": "done",
            "job_id": "amd-job-1",
            "backend": ops.AMD_OPENCL_BACKEND,
            "outbox_dir": str(outbox),
            "opencl_manifest": {},
            "opencl_manifest_sha256": "e" * 64,
        })
        ops._WATCHER.job_id = "amd-job-1"
        ops._WATCHER.scene_name = "Scene"
        ops._WATCHER.event_queue = q
        ops._WATCHER.stop_event = threading.Event()
        ops._WATCHER.opencl_job = opencl_job
        ops._WATCHER.amd_rebind_pending = pending
        ops._WATCHER.bridge_proc = proc
        ops._WATCHER.outbox_job_dir = outbox
        ops._WATCHER.execution_mode = "LOCAL_SOLVE"

        with mock.patch.object(ops, "_authorize_amd_live_binding", return_value=tmp_path), \
                mock.patch.object(ops, "import_job_result", return_value=["Cloth_A", "Soft_B"]), \
                mock.patch.object(ops.amd_rebind, "record_completion"), \
                mock.patch.object(ops, "_tag_view3d_redraw"), \
                mock.patch(
                    f"{m.operators.__package__}.importer.refresh_visual_followers",
                    side_effect=RuntimeError("outer refresh error"),
                ):
            assert ops._poll_watcher_timer() is None

        rep = json.loads(settings.last_report_json)
        assert rep["ok"] is True
        assert rep["gpu_verified"] is True
        assert rep["cache_count"] == 2
        assert rep["visual_followers_ok"] is False
        assert rep["visual_follower_errors"] == [{"proxy": "", "error": "outer refresh error"}]
        assert rep["visual_followers"] == ["Visual follower refresh incomplete: outer refresh error"]
        assert "imported 2 cache(s)" in settings.status_text
        assert "Warning: 1 visual follower(s) failed to refresh" in settings.status_text


def test_verified_amd_rebind_reports_warning_while_preserving_bound_cache(completed, monkeypatch):
    d = completed
    removed = d.t.modifiers.get("NeDO_SoftBody_Cache")
    assert removed is not None
    d.t.modifiers.remove(removed)

    fail_payload = {
        "ok": False,
        "items": [{"proxy": "Bell_Proxy", "status": "error", "error": "anchor vertex group empty"}],
        "errors": [{"proxy": "Bell_Proxy", "error": "anchor vertex group empty"}],
        "messages": ["Bell_Proxy: visual refresh failed: anchor vertex group empty"],
    }
    monkeypatch.setattr(d.importer, "refresh_visual_followers", mock.Mock(return_value=fail_payload))

    op = d.ops.NEDO_OT_import_result()
    op.job_dir = ""
    op.report = mock.Mock()
    ret = op.execute(d.context)
    row = json.loads(d.s.last_report_json)

    assert ret == {"FINISHED"}
    assert row["ok"] is True
    assert row["newly_bound_caches"] == 1
    assert row["verified_cache_count"] >= 1
    assert d.t.modifiers.get("NeDO_SoftBody_Cache") is not None
    assert row["visual_followers_ok"] is False
    assert row["visual_follower_errors"] == [{"proxy": "Bell_Proxy", "error": "anchor vertex group empty"}]
    assert row["visual_followers"] == ["Bell_Proxy: visual refresh failed: anchor vertex group empty"]
    assert op.report.call_args.args[0] == {"WARNING"}
    assert "Warning: 1 visual follower(s) failed to refresh" in d.s.status_text

    # Re-running once visual follower issue is fixed reports INFO and clears errors.
    monkeypatch.setattr(
        d.importer,
        "refresh_visual_followers",
        mock.Mock(return_value={"ok": True, "items": [], "errors": [], "messages": ["Bell_Proxy: bound"]}),
    )
    op2 = d.ops.NEDO_OT_import_result()
    op2.job_dir = ""
    op2.report = mock.Mock()
    ret2 = op2.execute(d.context)
    row2 = json.loads(d.s.last_report_json)
    assert ret2 == {"FINISHED"}
    assert op2.report.call_args.args[0] == {"INFO"}
    assert row2["visual_followers_ok"] is True
    assert row2["visual_follower_errors"] == []


def test_ordinary_manual_import_reports_warning_and_keeps_cache_on_visual_failure(completed, monkeypatch, tmp_path):
    d = completed
    external = tmp_path / "external" / "outbox" / "ordinary_job_warn"
    external.mkdir(parents=True)
    jwrite(external / "run_identity.json", {"mode": "cuda_hybrid"})
    jwrite(external / "status.json", {"job_id": "ordinary_job_warn", "state": "done", "progress": 1.0})

    d.s.execution_mode = "LOCAL_SOLVE"
    d.prefs.local_device = "CUDA"
    monkeypatch.setattr(d.ops.bpy.path, "abspath", lambda raw: raw)
    monkeypatch.setattr(d.ops, "import_job_result", mock.Mock(return_value=["Skirt_Proxy"]))
    monkeypatch.setattr(
        d.importer,
        "refresh_visual_followers",
        mock.Mock(side_effect=ValueError("modifier stack invalid")),
    )

    op = d.ops.NEDO_OT_import_result()
    op.job_dir = str(external)
    op.report = mock.Mock()
    ret = op.execute(d.context)
    row = json.loads(d.s.last_report_json)

    assert ret == {"FINISHED"}
    assert row["ok"] is True
    assert row["attached"] == ["Skirt_Proxy"]
    assert row["visual_followers_ok"] is False
    assert row["visual_follower_errors"] == [{"proxy": "", "error": "modifier stack invalid"}]
    assert row["visual_followers"] == ["Visual follower refresh incomplete: modifier stack invalid"]
    assert op.report.call_args.args[0] == {"WARNING"}
    assert "Imported 1 cache(s)" in d.s.status_text
    assert "Warning: 1 visual follower(s) failed to refresh" in d.s.status_text


def test_i18n_localizes_visual_follower_warning_status_and_sidebar_keys(addon):
    i18n = importlib.import_module(addon.__name__ + ".i18n")
    zh_ctx = NS(scene=NS(nedo_settings=NS(ui_language="ZH")))
    en_ctx = NS(scene=NS(nedo_settings=NS(ui_language="EN")))

    cases = [
        (
            "Done: imported 2 cache(s) | Warning: 1 visual follower(s) failed to refresh",
            "完成：已导入 2 个缓存 | 警告：1 个视觉跟随刷新失败",
        ),
        (
            "Done: AMD OpenCL Preview | imported 1 cache(s) | Warning: 2 visual follower(s) failed to refresh",
            "完成：AMD OpenCL Preview | 已导入 1 个缓存 | 警告：2 个视觉跟随刷新失败",
        ),
        (
            "Rebound 3 verified AMD cache(s) | Warning: 1 visual follower(s) failed to refresh",
            "已重绑 3 个已验证 AMD 缓存 | 警告：1 个视觉跟随刷新失败",
        ),
        (
            "Imported 1 cache(s) | Warning: 4 visual follower(s) failed to refresh",
            "已导入 1 个缓存 | 警告：4 个视觉跟随刷新失败",
        ),
    ]
    for raw, expected_zh in cases:
        assert i18n.localize_runtime_text(zh_ctx, raw) == expected_zh
        assert i18n.localize_runtime_text(en_ctx, raw) == raw

    for key in (
        "status_visual_follower_warn",
        "visual_follower_warn_title",
        "visual_follower_warn_hint",
        "visual_follower_warn_more",
    ):
        zh_val = i18n.tr(zh_ctx, key)
        en_val = i18n.tr(en_ctx, key)
        assert zh_val != key and en_val != key and zh_val != en_val


@pytest.mark.parametrize("ui_mode", ["EXPRESS", "PRO"])
def test_sidebar_renders_visual_follower_warning_card_and_clears_on_success(completed, monkeypatch, ui_mode):
    d = completed
    ui = importlib.import_module(d.ops.__package__ + ".ui")
    i18n = importlib.import_module(d.ops.__package__ + ".i18n")
    monkeypatch.setattr(ui, "get_addon_preferences", lambda _ctx: d.prefs)
    monkeypatch.setattr(ui, "opencl_status", lambda _prefs: NS(state="ready", ready=True, message="ok"))
    monkeypatch.setattr(ui, "_draw_helper_visibility_row", lambda *_a, **_k: None)
    monkeypatch.setattr(ui, "_draw_live_preview_controls", lambda *_a, **_k: None)
    monkeypatch.setattr(ui, "_draw_cloth_proxy_tools", lambda *_a, **_k: None)
    monkeypatch.setattr(ui, "_draw_cloth_triage", lambda *_a, **_k: None)
    monkeypatch.setattr(ui, "_draw_preflight_issues", lambda *_a, **_k: None)

    class RecordingLayout:
        def __init__(self, ops_log=None, labels=None):
            self.ops_log = ops_log if ops_log is not None else []
            self.labels = labels if labels is not None else []
            self.enabled = True
            self.scale_x = 1.0
            self.scale_y = 1.0

        def box(self):
            return RecordingLayout(self.ops_log, self.labels)

        def row(self, **_kw):
            return RecordingLayout(self.ops_log, self.labels)

        def column(self, **_kw):
            return RecordingLayout(self.ops_log, self.labels)

        def label(self, text="", **_kw):
            self.labels.append(str(text))
            return None

        def prop(self, *_a, **_kw):
            return None

        def prop_search(self, *_a, **_kw):
            return None

        def separator(self, **_kw):
            return None

        def template_list(self, *_a, **_kw):
            return None

        def operator(self, name, **kw):
            self.ops_log.append((name, kw.get("text", ""), self.enabled))
            return NS()

    errors = [{"proxy": f"Proxy_{idx}", "error": f"err_{idx}"} for idx in range(1, 7)]
    ui_settings = NS(
        ui_mode=ui_mode,
        ui_language="EN",
        execution_mode="LOCAL_SOLVE",
        active_job_id=d.job.job_id,
        is_running=False,
        progress=1.0,
        status_text="Imported 1 cache(s) | Warning: 6 visual follower(s) failed to refresh",
        last_report_json=json.dumps({
            "op": "nedo.import_result",
            "ok": True,
            "visual_followers_ok": False,
            "visual_follower_errors": errors,
            "visual_followers": [f"Proxy_{idx}: visual refresh failed: err_{idx}" for idx in range(1, 7)],
        }),
        last_preflight_summary="",
        last_preflight_ok=True,
        last_preflight_issues_json="",
        gpudock_status_text="",
        local_status_text="",
        local_env_ready=False,
        body_object=None,
        proxy_collider=None,
        proxy_collider_scope="FULL",
        auto_cage_region="BUST",
        soft_items=[],
        soft_active_index=-1,
        cloth_items=[NS(obj=NS(name="Proxy_1", type="MESH"))],
        cloth_active_index=-1,
        cross_stitch_items=[],
        cross_stitch_active_index=-1,
        show_advanced_solver=False,
        show_advanced_setup=False,
        show_advanced_items=False,
        show_status_details=False,
        draft_mode=False,
        deep_preflight=False,
        soft_cache_influence=1.0,
    )
    scene_dict = dict(d.sc)
    scene = NS(
        nedo_settings=ui_settings,
        objects=[],
        keys=scene_dict.keys,
        get=scene_dict.get,
        __getitem__=scene_dict.__getitem__,
    )
    ctx = NS(scene=scene)

    def draw_panel():
        lay = RecordingLayout()
        panel = ui.NEDO_PT_main()
        panel.layout = lay
        panel.draw(ctx)
        return lay

    lay_fail = draw_panel()
    joined_labels = "\n".join(lay_fail.labels)
    assert "Proxy_1: err_1" in joined_labels
    assert "Proxy_4: err_4" in joined_labels
    assert "Proxy_5: err_5" not in joined_labels
    assert "+2 more failure(s)" in joined_labels
    op_names = [name for name, _text, _en in lay_fail.ops_log]
    assert "nedo.bind_cloth_followers" in op_names
    assert "nedo.restore_cloth_sources" in op_names

    # After rebind or clean re-import clears errors, warning card disappears.
    ui_settings.last_report_json = json.dumps({
        "op": "api.bind_cloth_followers",
        "ok": True,
    })
    ui_settings.status_text = "Imported 1 cache(s)"
    lay_ok = draw_panel()
    joined_ok = "\n".join(lay_ok.labels)
    assert "Proxy_1: err_1" not in joined_ok
    assert "failed to refresh" not in joined_ok
    ok_op_names = [name for name, _text, _en in lay_ok.ops_log]
    assert "nedo.bind_cloth_followers" not in ok_op_names
    assert "nedo.restore_cloth_sources" not in ok_op_names
