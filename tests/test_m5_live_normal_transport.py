# SPDX-License-Identifier: Apache-2.0
"""M5 lifecycle controls: real session methods, mocked Blender/RNA adapter.
The actual RNA encoding fixture is a separate native Blender gate.
"""
from types import SimpleNamespace as NS
from unittest.mock import Mock
import numpy as np
import pytest
from test_live_preview_auto_stop_guard import stubbed_blender_nedo


def _session(stubbed_blender_nedo,monkeypatch,enabled=True):
    lp=stubbed_blender_nedo.live_preview
    s=lp.LivePreviewSession()
    cfg=NS(live_preview_transport_normals=enabled,live_preview_normals_status="")
    monkeypatch.setattr(s,"_get_settings",lambda:cfg)
    s.session_generation=9
    s._out_coords=np.zeros((3,3),np.float32)
    s._last_frame=NS(seq=10)
    s._min_accepted_seq=1
    ad=Mock()
    ad.target_fan_count=4
    ad.apply_display.return_value={"applied":True,"failedFans":[],
        "positionsAndStructureExact":True,"nonTargetRawEncodingExact":True}
    return lp,s,cfg,ad


def test_default_false_does_not_setup_or_write_m5(stubbed_blender_nedo,monkeypatch):
    _,s,cfg,ad=_session(stubbed_blender_nedo,monkeypatch,False)
    s._init_m5_normals(None,None,cfg)
    s._present_m5_normals(None)
    assert s._m5_adapter is None and s._m5_normals_diag=={"state":"OFF"}
    ad.apply_display.assert_not_called()


def test_actual_solver_sequence_and_display_revision_are_distinct(stubbed_blender_nedo,monkeypatch):
    lp,s,_,ad=_session(stubbed_blender_nedo,monkeypatch)
    monkeypatch.setattr(lp,"M5_NORMAL_DISPLAY_BUDGET_MS",10000.)
    s._m5_adapter=ad
    mesh=object()
    s._present_m5_normals(mesh)
    ad.apply_display.assert_called_once_with(mesh,display_revision=1,accepted_solver_seq=10,scene_gen_id=9)
    s._present_m5_normals(mesh)
    assert ad.apply_display.call_count==1
    assert s._m5_normals_diag["state"]=="UNCHANGED_DISPLAY"
    s._out_coords[0,0]=.1
    s._present_m5_normals(mesh)
    assert ad.apply_display.call_count==2
    ad.apply_display.assert_called_with(mesh,display_revision=3,accepted_solver_seq=10,scene_gen_id=9)


def test_budget_fallback_restores_all_and_closes(stubbed_blender_nedo,monkeypatch):
    lp,s,_,ad=_session(stubbed_blender_nedo,monkeypatch)
    s._m5_adapter=ad
    monkeypatch.setattr(lp.time,"perf_counter",Mock(side_effect=[1.,1.009]))
    mesh=object()
    s._present_m5_normals(mesh)
    ad.restore_baseline.assert_called_once_with(mesh)
    ad.close.assert_called_once()
    assert s._m5_adapter is None
    assert s._m5_normals_diag["legacyEncodingRestored"] is True
    assert s._m5_normals_diag["state"]=="LEGACY_FALLBACK"
    assert s._m5_normals_diag["targetFans"]==4


def test_reset_no_accepted_frame_restores_baseline_without_write(stubbed_blender_nedo,monkeypatch):
    _,s,_,ad=_session(stubbed_blender_nedo,monkeypatch)
    s._m5_adapter=ad;s._m5_last_positions=s._out_coords.copy()
    s._last_frame=None
    mesh=object()
    s._present_m5_normals(mesh)
    ad.restore_baseline.assert_called_once_with(mesh)
    ad.apply_display.assert_not_called()
    assert s._m5_normals_diag["state"]=="WAITING_ACCEPTED_FRAME"
    assert s._m5_adapter is ad and s._m5_last_positions is None


def test_error_fallback_and_failed_restore_are_not_silenced(stubbed_blender_nedo,monkeypatch):
    _,s,_,ad=_session(stubbed_blender_nedo,monkeypatch)
    s._m5_adapter=ad
    ad.apply_display.side_effect=ValueError("actual decode refused")
    ad.restore_baseline.side_effect=RuntimeError("cannot restore full target")
    with pytest.raises(RuntimeError,match="cannot restore full target"):
        s._present_m5_normals(object())
    assert s._m5_adapter is ad
    ad.close.assert_not_called()


def test_old_solver_sequence_never_relabels_current_display(stubbed_blender_nedo,monkeypatch):
    _,s,_,ad=_session(stubbed_blender_nedo,monkeypatch)
    s._m5_adapter=ad;s._m5_last_accepted_seq=11
    mesh=object();s._present_m5_normals(mesh)
    ad.apply_display.assert_not_called()
    ad.restore_baseline.assert_called_once_with(mesh)
    assert s._m5_normals_diag["reason"]=="stale accepted solver sequence"


def test_disabled_during_session_restores_full_target(stubbed_blender_nedo,monkeypatch):
    _,s,cfg,ad=_session(stubbed_blender_nedo,monkeypatch)
    s._m5_adapter=ad;cfg.live_preview_transport_normals=False
    mesh=object();s._present_m5_normals(mesh)
    ad.apply_display.assert_not_called()
    ad.restore_baseline.assert_called_once_with(mesh)
    ad.close.assert_called_once()
    assert s._m5_adapter is None
