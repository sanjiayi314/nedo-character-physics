# SPDX-License-Identifier: Apache-2.0
"""P0-1: depth-preserving batch fixes and object-resolved triangle intersections."""

import importlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from test_llm_api_parity import addon, _make_ctx, _make_settings  # reuse the isolated Blender fixture


def _install_scene_checks(addon, monkeypatch, *, label_only=False):
    code = "OTHER_DESTRUCTIVE" if label_only else "CLOTH_SELF_INTERSECT"
    st = _make_settings(deep_preflight=False)
    st.cloth_items.extend([SimpleNamespace(obj="Main"), SimpleNamespace(obj="Decoration")])
    st.cross_stitch_items.append(object())
    st.iterations = 1
    seen = []

    def check(ctx, s, *, deep=False):
        seen.append(deep)
        rows = []
        cls = addon.exporter.PreflightIssue
        if deep and s.cloth_items:
            rows.append(cls(code, "error", "overlap", fix_op="nedo.fix_preflight_issue",
                            fix_label_key="fix_soft_only"))
        if s.iterations < 30:
            rows.append(cls("SOLVER_ITERATIONS_LOW", "error", "iterations", fix_op="nedo.fix_preflight_issue"))
        s.last_preflight_issues_json = json.dumps([r.to_dict() for r in rows])
        return rows

    monkeypatch.setattr(addon.api, "run_preflight_structured", check)
    monkeypatch.setattr(addon.exporter, "run_preflight_structured", check)
    return st, _make_ctx(st), seen


def test_batch_inherits_deep_and_skips_destructive_without_spending_budget(addon, monkeypatch):
    st, ctx, seen = _install_scene_checks(addon, monkeypatch)
    slots, stitches = list(st.cloth_items), list(st.cross_stitch_items)
    assert not addon.api.run_preflight(context=ctx, deep=True)["ok"]
    assert not st.deep_preflight
    r = addon.api.fix_all_preflight_issues(context=ctx, max_fixes=1)
    assert r["effective_deep"] and all(seen)
    assert not r["ok"] and not r["preflight_ok"] and not st.last_preflight_ok
    assert st.deep_preflight is False and st.iterations == 30
    assert list(st.cloth_items) == slots and list(st.cross_stitch_items) == stitches
    assert [x["code"] for x in r["fixed"]] == ["SOLVER_ITERATIONS_LOW"] and not r["failed"]
    assert [x["code"] for x in r["remaining_issues"]] == ["CLOTH_SELF_INTERSECT"]
    assert r["skipped"] == [{"code": "CLOTH_SELF_INTERSECT", "target": "",
                             "reason": "destructive_fix_requires_opt_in"}]
    assert json.loads(st.last_preflight_issues_json) == r["remaining_issues"]


def test_unknown_code_with_soft_only_label_is_also_protected(addon, monkeypatch):
    st, ctx, _ = _install_scene_checks(addon, monkeypatch, label_only=True)
    r = addon.api.fix_all_preflight_issues(context=ctx, deep=True)
    assert r["skipped"][0]["code"] == "OTHER_DESTRUCTIVE"
    assert not r["failed"] and not r["ok"] and len(st.cloth_items) == 2


@pytest.mark.parametrize("mode", ["direct", "batch"])
def test_explicit_destructive_opt_in_works(addon, monkeypatch, mode):
    st, ctx, _ = _install_scene_checks(addon, monkeypatch)
    st.iterations = 30
    addon.api.run_preflight(context=ctx, deep=True)
    if mode == "batch":
        r = addon.api.fix_all_preflight_issues(context=ctx, allow_destructive=True)
        assert not r["skipped"] and r["fixed"][0]["fix"]["removed_clothes"] == 2
    else:
        r = addon.api.fix_preflight_issue("CLOTH_SELF_INTERSECT", context=ctx, allow_destructive=True)
        assert r["fix"]["removed_clothes"] == 2
    assert r["ok"] and r["preflight_ok"] and not st.cloth_items and not st.cross_stitch_items


@pytest.mark.parametrize(("setting", "snapshot", "override", "want"), [
    (False, "", None, False), (False, '[{"code":"BODY_SCALE_INVALID"}]', None, False),
    (True, "[]", None, True), (False, '[{"code":"DEEP_PREFLIGHT_ANY"}]', None, True),
    (False, '[{"code":"DEEP_SKIPPED"}]', None, True), (False, "[", None, True),
    (True, '[{"code":"CLOTH_SELF_INTERSECT"}]', False, False),
])
def test_depth_policy(addon, setting, snapshot, override, want):
    st = _make_settings(deep_preflight=setting, last_preflight_issues_json=snapshot)
    assert addon.api._batch_preflight_depth(st, override) is want


def test_new_shared_deep_codes_need_no_batch_change(addon, monkeypatch):
    monkeypatch.setattr(addon.express_tools, "DEEP_PREFLIGHT_ISSUE_CODES", {"FUTURE_CODE"})
    s = _make_settings(deep_preflight=False, last_preflight_issues_json='[{"code":"FUTURE_CODE"}]')
    assert addon.api._batch_preflight_depth(s, None)


def test_batch_rejects_string_opt_in(addon, monkeypatch):
    st, ctx, seen = _install_scene_checks(addon, monkeypatch)
    with pytest.raises(ValueError, match="allow_destructive"):
        addon.api.fix_all_preflight_issues(context=ctx, deep=True, allow_destructive="false")
    assert not seen and len(st.cloth_items) == 2


def test_object_pairs_preserve_aggregate_and_face_witnesses(addon):
    gp = importlib.import_module(addon.__name__ + ".deep_preflight")
    a = np.array([[-1,-1,0],[1,-1,0],[0,1,0]], dtype=float)
    b = np.array([[0,0,-1],[0,0,1],[.8,0,.5]], dtype=float)
    tri = np.array([[0,1,2]])
    # Include a zero-face slot to exercise the face-to-object boundary mapping.
    r = gp.audit_rest_intersections([np.vstack((a,b)), a[:0], b], [np.vstack((tri,tri+3)), tri[:0], tri],
                                    cloth_names=["Qipao", "Empty", "Bead"], cloth_indices=[1,3,7], max_report=1)
    assert r["cloth_cloth"] == r["intra_cloth"] + r["inter_cloth"] == 3
    assert r["pairs"]["cloth_cloth"] == [[0,1]] and not r["ok"]
    intra, inter = (r["pair_summary"][k] for k in ("intra_cloth", "inter_cloth"))
    assert intra == [{"indices":[1,1], "names":["Qipao","Qipao"], "count":1,
                      "first_global":[0,1], "first_local":[0,1]}]
    assert inter == [{"indices":[1,7], "names":["Qipao","Bead"], "count":2,
                      "first_global":[0,2], "first_local":[0,0]}]
    assert all(word in r["errors"][0] for word in ("intra_cloth", "inter_cloth", "Qipao", "Bead"))
    json.dumps(r)
    sewn = gp.audit_rest_intersections([a,b], [tri,tri], sewn_pairs=[(0,1,[[0,0]])])
    assert not sewn["ok"] and sewn["cloth_cloth"] == 1  # noncoincident links must not hide a crossing
