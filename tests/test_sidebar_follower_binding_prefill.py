# SPDX-License-Identifier: Apache-2.0
"""Headless unit tests for sidebar structured follower binding, strict clearance, and smart-detect prefill."""

from __future__ import annotations

import ast
from importlib import import_module
import json
from pathlib import Path
import re
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from test_llm_api_parity import _SlotList, _make_ctx, _make_settings, addon

REPO_ROOT = Path(__file__).resolve().parent.parent
BLENDER_NEDO = REPO_ROOT / "blender_nedo"


class _Collection(_SlotList):
    """CollectionProperty stub supporting add()/remove()/len()."""

    def __init__(self, factory):
        super().__init__()
        self._factory = factory

    def add(self):
        item = self._factory()
        self.append(item)
        return item


def _make_follower_settings(**overrides):
    defaults = dict(
        show_cloth_follower_options=False,
        last_detected_followers_json="",
        use_strict_rest_clearance=False,
        minimum_rest_clearance_mm=2.5,
        follower_body_override=None,
        follower_ring_names="",
        follower_soft_tie_names="",
        follower_anti_poke_group="",
        follower_clearance_mm=1.5,
        follower_allow_visual_self_intersection=False,
        local_smooth_iterations=0,
        skin_conform_items=_Collection(lambda: NS(obj=None)),
        skin_conform_active_index=0,
        rigid_accessory_items=_Collection(lambda: NS(obj=None, parent="CLOTH", anchor_vertex_group="")),
        rigid_accessory_active_index=0,
        soft_tie_anchor_items=_Collection(lambda: NS(tie_obj=None, anchor_obj=None, vertex_group="")),
        soft_tie_anchor_active_index=0,
    )
    defaults.update(overrides)
    return _make_settings(**defaults)


class _SceneObjects(dict):
    def __iter__(self):
        return iter(self.values())


def _make_mesh(name: str, vgroups: tuple[str, ...] = ()):
    return NS(name=name, type="MESH", vertex_groups={vg: NS(name=vg) for vg in vgroups})


# ---------------------------------------------------------------------------
# 1. AST API <-> Operator Parameter Parity
# ---------------------------------------------------------------------------


def _ast_func_params(path: Path, func_name: str) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == func_name)
    names = {a.arg for a in fn.args.args} | {a.arg for a in fn.args.kwonlyargs}
    names.discard("context")
    return names


def _ast_class_props(path: Path, cls_name: str) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name)
    return {
        stmt.target.id
        for stmt in cls.body
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name)
    }


def test_ast_api_operator_parameter_parity():
    api_path = BLENDER_NEDO / "api.py"
    ops_path = BLENDER_NEDO / "operators.py"

    proxy_api = _ast_func_params(api_path, "build_cloth_sim_proxy")
    proxy_op = _ast_class_props(ops_path, "NEDO_OT_build_cloth_sim_proxy")
    assert proxy_api <= proxy_op
    assert "use_strict_rest_clearance" in proxy_op

    bind_api = _ast_func_params(api_path, "bind_cloth_followers")
    bind_op = _ast_class_props(ops_path, "NEDO_OT_bind_cloth_followers")
    api_to_op = {
        "proxy_or_cloth_name": "cloth_name",
        "follower_names": "followers",
        "body_name": "body_name",
        "anti_poke_through_mm": "clearance_mm",
        "anti_poke_group": "poke_group",
        "trim_method": "trim_method",
        "soft_tie_names": "soft_ties",
        "soft_tie_anchors": "soft_tie_anchors_json",
        "allow_visual_self_intersection": "allow_visual_self_intersection",
        "local_smooth_iterations": "local_smooth_iterations",
        "rigid_accessories": "rigid_accessories_json",
        "skin_conform_names": "skin_conform_names",
    }
    assert set(api_to_op.keys()) == bind_api
    assert set(api_to_op.values()) <= bind_op


# ---------------------------------------------------------------------------
# 2. Structured List Add / Remove & Running Guard
# ---------------------------------------------------------------------------


def test_structured_list_add_remove_and_running_guard(addon):
    ops = addon.operators
    sock = _make_mesh("Sock_L")
    bell = _make_mesh("Bell_01")
    st = _make_follower_settings()
    ctx = _make_ctx(st, active_object=sock)

    for add_cls, rem_cls, items_attr, idx_attr, active_obj in (
        (ops.NEDO_OT_skin_conform_add, ops.NEDO_OT_skin_conform_remove, "skin_conform_items", "skin_conform_active_index", sock),
        (ops.NEDO_OT_rigid_accessory_add, ops.NEDO_OT_rigid_accessory_remove, "rigid_accessory_items", "rigid_accessory_active_index", bell),
        (ops.NEDO_OT_soft_tie_anchor_add, ops.NEDO_OT_soft_tie_anchor_remove, "soft_tie_anchor_items", "soft_tie_anchor_active_index", None),
    ):
        ctx.active_object = active_obj
        add_op = add_cls()
        add_op.report = Mock()
        assert add_cls.poll(ctx) is True
        assert add_op.execute(ctx) == {"FINISHED"}
        items = getattr(st, items_attr)
        assert len(items) == 1
        assert getattr(st, idx_attr) == 0
        if active_obj is not None:
            assert items[0].obj is active_obj

        rem_op = rem_cls()
        rem_op.report = Mock()
        assert rem_op.execute(ctx) == {"FINISHED"}
        assert len(items) == 0

        # Blocked while solver is running
        st.is_running = True
        assert add_cls.poll(ctx) is False
        assert rem_cls.poll(ctx) is False
        assert add_op.execute(ctx) == {"CANCELLED"}
        assert rem_op.execute(ctx) == {"CANCELLED"}
        st.is_running = False


# ---------------------------------------------------------------------------
# 3. Candidate Prefill from last_report_json
# ---------------------------------------------------------------------------


def test_prefill_detected_followers_deduplicates_and_flags_dirty_and_unverified(addon):
    ops = addon.operators
    sock_l = _make_mesh("Xmas_Stocking_L")
    bell = _make_mesh("Xmas_Bust_Bell")
    piping = _make_mesh("Dress_Piping")
    dirty_sock = _make_mesh("Dirty_Sock")

    report = {
        "skin_conform_candidates": [
            {"name": "Xmas_Stocking_L", "garment_role": "SKIN_CONFORM", "binding_verified": False},
        ],
        "rigid_accessory_candidates": [
            {"name": "Xmas_Bust_Bell", "garment_role": "RIGID_ACCESSORY", "binding_verified": False},
        ],
        "follower_candidates": [
            {"name": "Dress_Piping", "garment_role": "FOLLOWER_TRIM", "binding_verified": False},
        ],
        "attachment_review_candidates": [
            {"name": "Xmas_Bust_Bell", "garment_role": "RIGID_ACCESSORY", "binding_verified": False},
            {"name": "Dirty_Sock", "garment_role": "EXCLUDED_DIRTY", "binding_verified": False},
        ],
    }
    st = _make_follower_settings(last_report_json=json.dumps(report))
    ctx = _make_ctx(st)
    ctx.scene.objects = _SceneObjects(
        Xmas_Stocking_L=sock_l,
        Xmas_Bust_Bell=bell,
        Dress_Piping=piping,
        Dirty_Sock=dirty_sock,
    )

    op = ops.NEDO_OT_prefill_detected_followers()
    op.open_panel = True
    op.report = Mock()
    assert op.execute(ctx) == {"FINISHED"}
    assert [it.obj.name for it in st.skin_conform_items] == ["Xmas_Stocking_L"]
    assert [(it.obj.name, it.parent) for it in st.rigid_accessory_items] == [("Xmas_Bust_Bell", "CLOTH")]
    assert st.follower_ring_names == "Dress_Piping"
    assert st.show_cloth_follower_options is True
    # Dirty candidate excluded and warned
    level, msg = op.report.call_args.args
    assert level == {"WARNING"}
    assert "Dirty_Sock" in msg and "EXCLUDED_DIRTY" in msg

    # Second call deduplicates cleanly
    op.report.reset_mock()
    assert op.execute(ctx) == {"FINISHED"}
    assert len(st.skin_conform_items) == 1
    assert len(st.rigid_accessory_items) == 1
    assert st.follower_ring_names == "Dress_Piping"

    # Running guard blocks prefill
    st.is_running = True
    assert ops.NEDO_OT_prefill_detected_followers.poll(ctx) is False
    assert op.execute(ctx) == {"CANCELLED"}


# ---------------------------------------------------------------------------
# 4. Proxy Build Operator: Legacy Defaults, Scene Sync, Pre-Validation
# ---------------------------------------------------------------------------


def test_build_cloth_sim_proxy_operator_defaults_sync_and_prevalidation(addon, monkeypatch):
    ops = addon.operators
    cloth = _make_mesh("Dress")
    st = _make_follower_settings(cloth_items=[NS(obj=cloth)], cloth_active_index=0)
    ctx = _make_ctx(st)

    stop = Mock(return_value={"ok": True, "was_active": False})
    monkeypatch.setattr(ops, "ensure_live_preview_stopped", stop)
    calls = []
    monkeypatch.setattr(addon.api, "build_cloth_sim_proxy", lambda name, **kw: calls.append((name, kw)) or {"ok": True})

    # Legacy default: use_strict_rest_clearance=False -> minimum_rest_clearance_mm omitted
    op = ops.NEDO_OT_build_cloth_sim_proxy()
    op.cloth_name = "Dress"
    op.target_tris = 4500
    op.use_strict_rest_clearance = False
    op.minimum_rest_clearance_mm = 2.5
    op.report = Mock()
    assert op.execute(ctx) == {"FINISHED"}
    assert calls[-1][0] == "Dress"
    assert "minimum_rest_clearance_mm" not in calls[-1][1]
    assert stop.call_count == 1

    # Invoke syncs from scene settings when strict clearance is enabled
    st.use_strict_rest_clearance = True
    st.minimum_rest_clearance_mm = 3.2
    op2 = ops.NEDO_OT_build_cloth_sim_proxy()
    op2.cloth_name = ""
    op2.target_tris = 4500
    op2.report = Mock()
    assert op2.invoke(ctx, None) == {"FINISHED"}
    assert calls[-1][1]["minimum_rest_clearance_mm"] == pytest.approx(3.2)

    # Invalid strict clearance fails BEFORE stopping Live Preview
    stop.reset_mock()
    for bad in (2.4, True, float("nan"), float("inf")):
        op_bad = ops.NEDO_OT_build_cloth_sim_proxy()
        op_bad.cloth_name = "Dress"
        op_bad.target_tris = 4500
        op_bad.use_strict_rest_clearance = True
        op_bad.minimum_rest_clearance_mm = bad
        op_bad.report = Mock()
        assert op_bad.execute(ctx) == {"CANCELLED"}
    assert stop.call_count == 0


# ---------------------------------------------------------------------------
# 5. Bind Followers Operator: Scene Sync, Serialization, Pre-Validation
# ---------------------------------------------------------------------------


def test_bind_cloth_followers_invoke_sync_and_execute_passthrough(addon, monkeypatch):
    ops = addon.operators
    cp = import_module(addon.__name__ + ".cloth_proxy")

    body = _make_mesh("BodyOverride")
    cloth = _make_mesh("Dress", vgroups=("ChestProtect",))
    sock = _make_mesh("Xmas_Stocking_L")
    bell = _make_mesh("Xmas_Bust_Bell", vgroups=("BellPin",))
    tie = _make_mesh("NeckTie")
    eyelet = _make_mesh("Eyelet_L", vgroups=("Hole",))

    st = _make_follower_settings(
        cloth_items=[NS(obj=cloth)],
        cloth_active_index=0,
        follower_body_override=body,
        follower_ring_names="Piping_A",
        follower_soft_tie_names="",
        follower_anti_poke_group="ChestProtect",
        follower_clearance_mm=2.0,
        local_smooth_iterations=12,
        follower_allow_visual_self_intersection=True,
    )
    st.skin_conform_items.add().obj = sock
    rg = st.rigid_accessory_items.add()
    rg.obj = bell
    rg.parent = "BODY"
    rg.anchor_vertex_group = "BellPin"
    ta = st.soft_tie_anchor_items.add()
    ta.tie_obj = tie
    ta.anchor_obj = eyelet
    ta.vertex_group = "Hole"

    ctx = _make_ctx(st)
    ctx.window_manager = NS(invoke_props_dialog=Mock(return_value={"RUNNING_MODAL"}))

    op = ops.NEDO_OT_bind_cloth_followers()
    op.cloth_name = ""
    op.trim_method = "RING_PC2"
    op.report = Mock()
    assert op.invoke(ctx, None) == {"RUNNING_MODAL"}
    assert op.body_name == "BodyOverride"
    assert op.skin_conform_names == "Xmas_Stocking_L"
    assert op.soft_ties == "NeckTie"
    assert json.loads(op.rigid_accessories_json) == {"Xmas_Bust_Bell": {"parent": "body", "anchor_vertex_group": "BellPin"}}
    assert json.loads(op.soft_tie_anchors_json) == {"NeckTie": [{"object": "Eyelet_L", "vertex_group": "Hole"}]}
    assert op.local_smooth_iterations == 12

    stop = Mock(return_value={"ok": True, "was_active": False})
    monkeypatch.setattr(ops, "ensure_live_preview_stopped", stop)
    monkeypatch.setattr(cp, "_prevalidate_frame_follower_objects", lambda *a: None)
    calls = []
    monkeypatch.setattr(addon.api, "bind_cloth_followers", lambda *a, **kw: calls.append((a, kw)) or {"ok": True})

    assert op.execute(ctx) == {"FINISHED"}
    assert stop.call_count == 1
    args, kw = calls[-1]
    assert args == ("Dress", ("Piping_A",))
    assert kw["body_name"] == "BodyOverride"
    assert kw["skin_conform_names"] == ("Xmas_Stocking_L",)
    assert kw["rigid_accessories"] == {"Xmas_Bust_Bell": {"parent": "body", "anchor_vertex_group": "BellPin"}}
    assert kw["soft_tie_names"] == ("NeckTie",)
    assert kw["soft_tie_anchors"] == {"NeckTie": [{"object": "Eyelet_L", "vertex_group": "Hole"}]}
    assert kw["anti_poke_group"] == "ChestProtect"
    assert kw["anti_poke_through_mm"] == 2.0
    assert kw["local_smooth_iterations"] == 12
    assert kw["allow_visual_self_intersection"] is True


def test_bind_cloth_followers_invalid_inputs_cancel_before_stopping_live_preview(addon, monkeypatch):
    ops = addon.operators
    cp = import_module(addon.__name__ + ".cloth_proxy")
    cloth = _make_mesh("Dress")
    st = _make_follower_settings(cloth_items=[NS(obj=cloth)], cloth_active_index=0)
    ctx = _make_ctx(st)

    stop = Mock(return_value={"ok": True, "was_active": False})
    monkeypatch.setattr(ops, "ensure_live_preview_stopped", stop)
    monkeypatch.setattr(cp, "_locate", lambda *a: (_ for _ in ()).throw(ValueError("No scene mesh")))

    bad_cases = [
        {"rigid_accessories_json": "{not-json"},
        {"rigid_accessories_json": "[]"},
        {"rigid_accessories_json": json.dumps({"Bell": {"parent": "guess"}})},
        {"soft_tie_anchors_json": "{bad"},
        {"soft_tie_anchors_json": json.dumps({"MissingTie": [{"object": "Eyelet"}]})},
        {"local_smooth_iterations": 10, "poke_group": "", "clearance_mm": 1.5},
        {"local_smooth_iterations": 10, "poke_group": "Chest", "clearance_mm": 0.0},
        {"trim_method": "UNSUPPORTED"},
        {"skin_conform_names": "Sock_L", "rigid_accessories_json": json.dumps({"Sock_L": {"parent": "body"}})},
        {"skin_conform_names": "MissingSock"},
    ]
    for overrides in bad_cases:
        op = ops.NEDO_OT_bind_cloth_followers()
        op.cloth_name = "Dress"
        op.body_name = ""
        op.followers = ""
        op.soft_ties = ""
        op.skin_conform_names = ""
        op.rigid_accessories_json = ""
        op.soft_tie_anchors_json = ""
        op.poke_group = ""
        op.clearance_mm = 1.5
        op.local_smooth_iterations = 0
        op.trim_method = "RING_PC2"
        op.allow_visual_self_intersection = False
        for k, v in overrides.items():
            setattr(op, k, v)
        op.report = Mock()
        assert op.execute(ctx) == {"CANCELLED"}, f"Expected CANCELLED for {overrides}"

    assert stop.call_count == 0


# ---------------------------------------------------------------------------
# 6. Express & Pro UI Layout Contracts
# ---------------------------------------------------------------------------


class _FakeLayout:
    def __init__(self, log=None, parent=None):
        self.log = log if log is not None else []
        self.parent = parent
        self.enabled = True

    def effective_enabled(self) -> bool:
        return self.enabled and (self.parent is None or self.parent.effective_enabled())

    def row(self, **kw): return _FakeLayout(self.log, self)
    def column(self, **kw): return _FakeLayout(self.log, self)
    def box(self): return _FakeLayout(self.log, self)
    def separator(self, **kw): pass
    def template_list(self, listtype, *args, **kw): self.log.append(("list", listtype, self.effective_enabled()))
    def label(self, text="", **kw): self.log.append(("label", text, self.effective_enabled()))
    def prop(self, data, prop, **kw): self.log.append(("prop", prop, self.effective_enabled()))
    def prop_search(self, data, prop, search_data, search_prop, **kw):
        self.log.append(("prop_search", prop, search_prop, self.effective_enabled()))
    def operator(self, name, **kw):
        self.log.append(("op", name, self.effective_enabled()))
        return NS(open_panel=True)


def test_express_banner_hidden_without_candidates_and_pro_drawer_controls(addon, monkeypatch):
    ui = import_module(addon.__name__ + ".ui")
    monkeypatch.setattr(ui, "tr", lambda c, key: key)

    # 1. Express banner produces zero UI elements when no candidates and nothing configured
    st_empty = _make_follower_settings(last_report_json="")
    l_empty = _FakeLayout()
    ui._draw_express_follower_banner(l_empty, _make_ctx(st_empty), st_empty)
    assert l_empty.log == []

    # 2. Express banner appears when candidates exist and respects is_running
    rep = {"skin_conform_candidates": [{"name": "Sock"}], "rigid_accessory_candidates": [{"name": "Bell"}]}
    for running in (False, True):
        st_cand = _make_follower_settings(last_report_json=json.dumps(rep), is_running=running)
        l_cand = _FakeLayout()
        ui._draw_express_follower_banner(l_cand, _make_ctx(st_cand), st_cand)
        assert ("op", "nedo.prefill_detected_followers", not running) in l_cand.log

    # 3. Pro drawer: prop_search for vertex groups & local_smooth_iterations dependency gating
    cloth = _make_mesh("Dress", vgroups=("Chest",))
    bell = _make_mesh("Bell", vgroups=("Pin",))
    eyelet = _make_mesh("Eyelet", vgroups=("Hole",))
    st_pro = _make_follower_settings(
        show_cloth_follower_options=True,
        use_strict_rest_clearance=True,
        cloth_items=[NS(obj=cloth)],
        cloth_active_index=0,
        follower_anti_poke_group="",
        follower_clearance_mm=1.5,
    )
    rg = st_pro.rigid_accessory_items.add()
    rg.obj = bell
    ta = st_pro.soft_tie_anchor_items.add()
    ta.tie_obj = _make_mesh("Tie")
    ta.anchor_obj = eyelet

    l_pro = _FakeLayout()
    ui._draw_cloth_follower_options(l_pro, _make_ctx(st_pro), st_pro)
    assert ("prop", "minimum_rest_clearance_mm", True) in l_pro.log
    assert ("prop_search", "anchor_vertex_group", "vertex_groups", True) in l_pro.log
    assert ("prop_search", "vertex_group", "vertex_groups", True) in l_pro.log
    assert ("prop_search", "follower_anti_poke_group", "vertex_groups", True) in l_pro.log
    # local_smooth_iterations grayed out when anti_poke_group is empty
    assert ("prop", "local_smooth_iterations", False) in l_pro.log
    assert ("label", "local_smooth_req_hint", True) in l_pro.log

    # Enabled once anti_poke_group is set and clearance > 0
    st_pro.follower_anti_poke_group = "Chest"
    l_pro2 = _FakeLayout()
    ui._draw_cloth_follower_options(l_pro2, _make_ctx(st_pro), st_pro)
    assert ("prop", "local_smooth_iterations", True) in l_pro2.log

    # Disabled when clearance_mm == 0
    st_pro.follower_clearance_mm = 0.0
    l_pro3 = _FakeLayout()
    ui._draw_cloth_follower_options(l_pro3, _make_ctx(st_pro), st_pro)
    assert ("prop", "local_smooth_iterations", False) in l_pro3.log

    # Entire drawer disabled while solver is running
    st_pro.follower_clearance_mm = 1.5
    st_pro.is_running = True
    l_run = _FakeLayout()
    ui._draw_cloth_follower_options(l_run, _make_ctx(st_pro), st_pro)
    assert all(entry[-1] is False for entry in l_run.log if entry[0] in ("op", "prop_search"))


# ---------------------------------------------------------------------------
# 7. Bilingual i18n Completeness
# ---------------------------------------------------------------------------


def test_new_i18n_keys_and_enum_are_nonempty_and_bilingual(addon):
    i18n = addon.i18n
    new_keys = (
        "cloth_follower_drawer",
        "use_strict_rest_clearance",
        "minimum_rest_clearance_mm",
        "btn_prefill_followers",
        "btn_exp_prefill_followers",
        "exp_follower_banner_title",
        "exp_follower_banner_summary",
        "exp_follower_review_hint",
        "follower_body_override",
        "skin_conform_label",
        "skin_conform_obj",
        "rigid_accessory_label",
        "rigid_accessory_obj",
        "rigid_accessory_parent",
        "rigid_accessory_anchor_vg",
        "follower_ring_names",
        "follower_soft_tie_names",
        "soft_tie_anchor_label",
        "soft_tie_obj",
        "soft_tie_anchor_obj",
        "soft_tie_anchor_vg",
        "follower_anti_poke_group",
        "follower_clearance_mm",
        "local_smooth_iterations",
        "local_smooth_req_hint",
        "follower_allow_visual_self_intersection",
        "err_solver_running_follower_edit",
        "err_no_follower_detection_snapshot",
    )
    for key in new_keys:
        assert key in i18n._STRINGS, f"Missing i18n key: {key}"
        zh, en = i18n._STRINGS[key]
        assert zh.strip() and en.strip() and zh != en, f"Invalid bilingual pair for {key}: {(zh, en)}"
        assert re.search(r"[\u4e00-\u9fff]", zh), f"ZH text missing CJK for {key}: {zh}"
        assert not re.search(r"[\u4e00-\u9fff]", en), f"EN text contains CJK for {key}: {en}"

    zh_enum = i18n._ENUMS_ZH["rigid_accessory_parent"]
    en_enum = i18n._ENUMS_EN["rigid_accessory_parent"]
    assert [x[0] for x in zh_enum] == ["CLOTH", "BODY"]
    assert [x[0] for x in en_enum] == ["CLOTH", "BODY"]
    for z_item, e_item in zip(zh_enum, en_enum):
        assert z_item[1] != e_item[1] and z_item[2] != e_item[2]


def test_prefill_dirty_overrides_cross_list_and_never_uses_global_objects(addon):
    st = _make_follower_settings(last_report_json=json.dumps({
        "skin_conform_candidates": [{"name": "Dirty"}, {"name": "Ambiguous"}, {"name": "OtherScene"}],
        "rigid_accessory_candidates": [{"name": "Ambiguous"}],
        "attachment_review_candidates": [{"name": "Dirty", "garment_role": "EXCLUDED_DIRTY"}],
    }))
    ctx = _make_ctx(st)
    ctx.scene.objects = _SceneObjects(Dirty=_make_mesh("Dirty"), Ambiguous=_make_mesh("Ambiguous"))
    op = addon.operators.NEDO_OT_prefill_detected_followers()
    op.open_panel, op.report = True, Mock()
    assert op.execute(ctx) == {"FINISHED"}
    assert not list(st.skin_conform_items) and not list(st.rigid_accessory_items)
    message = op.report.call_args.args[1]
    assert all(label in message for label in ("EXCLUDED_DIRTY", "ambiguous", "OtherScene"))


# ---------------------------------------------------------------------------
# 8. Isolated Follower Detection Snapshot & Report Provenance Validation
# ---------------------------------------------------------------------------


def test_last_detected_followers_json_property_has_skip_save():
    tree = ast.parse((BLENDER_NEDO / "properties.py").read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "NedoSceneSettings")
    ann = next(
        stmt
        for stmt in cls.body
        if isinstance(stmt, ast.AnnAssign)
        and isinstance(stmt.target, ast.Name)
        and stmt.target.id == "last_detected_followers_json"
    )
    assert isinstance(ann.annotation, ast.Call)
    opt_kw = next(kw for kw in ann.annotation.keywords if kw.arg == "options")
    assert isinstance(opt_kw.value, ast.Set)
    assert {elt.value for elt in opt_kw.value.elts if isinstance(elt, ast.Constant)} == {"SKIP_SAVE"}


def test_smart_detect_snapshot_survives_test_motion_and_proxy_report_overwrites(addon, monkeypatch):
    ops = addon.operators
    ui = import_module(addon.__name__ + ".ui")
    monkeypatch.setattr(ui, "tr", lambda c, key: key)

    body = _make_mesh("Hero_Body")
    sock = _make_mesh("Hero_Stocking_L")
    bell = _make_mesh("Hero_Bell")
    trim = _make_mesh("Hero_Trim")
    st = _make_follower_settings(body_object=body)
    ctx = _make_ctx(st)
    ctx.scene.objects = _SceneObjects(
        Hero_Body=body,
        Hero_Stocking_L=sock,
        Hero_Bell=bell,
        Hero_Trim=trim,
    )

    detect_payload = {
        "op": "api.inspect_scene",
        "ok": True,
        "active_body": "Hero_Body",
        "candidate_bodies": [{"name": "Hero_Body"}],
        "detected_soft_regions": [],
        "classified_garments": [],
        "skin_conform_candidates": [{"name": "Hero_Stocking_L", "garment_role": "SKIN_CONFORM"}],
        "rigid_accessory_candidates": [
            {"name": "Hero_Bell", "garment_role": "RIGID_ACCESSORY", "binding_domain": "body"}
        ],
        "follower_candidates": [{"name": "Hero_Trim", "garment_role": "FOLLOWER_TRIM"}],
        "attachment_review_candidates": [],
        "follow_review_candidates": [],
    }
    monkeypatch.setattr(ops, "ensure_live_preview_stopped", Mock(return_value={"ok": True, "was_active": False}))
    monkeypatch.setattr(addon.api, "inspect_scene", lambda context=None: dict(detect_payload))

    detect_op = ops.NEDO_OT_smart_detect_scene()
    detect_op.assign_clothes = False
    detect_op.report = Mock()
    assert detect_op.execute(ctx) == {"FINISHED"}

    # Snapshot dual-written with op, body_object, and all 5 candidate keys; last_report_json preserved
    snapshot = json.loads(st.last_detected_followers_json)
    assert snapshot["op"] == "nedo.smart_detect_scene"
    assert snapshot["body_object"] == "Hero_Body"
    assert len(snapshot["skin_conform_candidates"]) == 1
    assert len(snapshot["rigid_accessory_candidates"]) == 1
    assert len(snapshot["follower_candidates"]) == 1
    assert snapshot["attachment_review_candidates"] == []
    assert snapshot["follow_review_candidates"] == []
    report_json = json.loads(st.last_report_json)
    assert report_json["ok"] is True
    assert len(report_json["skin_conform_candidates"]) == 1

    # Overwrite last_report_json with non-detection reports (apply_test_motion -> build_cloth_sim_proxy)
    ops._store_report_json(st, {"op": "nedo.apply_test_motion", "ok": True, "motion": "WALK"})
    ops._store_report_json(st, {"op": "api.build_cloth_sim_proxy", "ok": True, "proxy_name": "Dress_Proxy"})

    # Express banner still renders accurately from isolated snapshot
    summary = ui._extract_detected_follower_summary(st)
    assert summary == {"skin": 1, "rigid": 1, "trim": 1, "review": 0}
    layout = _FakeLayout()
    ui._draw_express_follower_banner(layout, ctx, st)
    assert ("op", "nedo.prefill_detected_followers", True) in layout.log

    # One-click prefill imports all candidates instead of returning all-zero INFO
    prefill_op = ops.NEDO_OT_prefill_detected_followers()
    prefill_op.open_panel = True
    prefill_op.report = Mock()
    assert prefill_op.execute(ctx) == {"FINISHED"}
    assert [it.obj.name for it in st.skin_conform_items] == ["Hero_Stocking_L"]
    assert [(it.obj.name, it.parent) for it in st.rigid_accessory_items] == [("Hero_Bell", "BODY")]
    assert st.follower_ring_names == "Hero_Trim"
    level, msg = prefill_op.report.call_args.args
    assert level == {"INFO"}
    assert "skin=1, rigid=1, trims=1" in msg


def test_prefill_rejects_empty_and_non_detection_reports_with_warning(addon):
    ops = addon.operators
    ui = import_module(addon.__name__ + ".ui")

    for ui_lang, expected_token in (("EN", "Auto-Detect"), ("ZH", "智能检测")):
        for raw_report in (
            "",
            json.dumps({"op": "nedo.apply_test_motion", "ok": True, "motion": "JUMP"}),
            json.dumps({"op": "api.build_cloth_sim_proxy", "ok": True, "proxy_name": "Dress_Proxy"}),
        ):
            st = _make_follower_settings(
                last_detected_followers_json="",
                last_report_json=raw_report,
                ui_language=ui_lang,
            )
            ctx = _make_ctx(st)
            assert ui._extract_detected_follower_summary(st) == {"skin": 0, "rigid": 0, "trim": 0, "review": 0}
            op = ops.NEDO_OT_prefill_detected_followers()
            op.open_panel = True
            op.report = Mock()
            assert op.execute(ctx) == {"CANCELLED"}
            level, msg = op.report.call_args.args
            assert level == {"WARNING"}
            assert expected_token in msg


def test_body_object_switch_clears_follower_snapshot_and_hides_stale_banner(addon, monkeypatch):
    props = addon.properties
    ui = import_module(addon.__name__ + ".ui")
    ops = addon.operators
    monkeypatch.setattr(ui, "tr", lambda c, key: key)

    body_a = _make_mesh("CharA_Body")
    body_b = _make_mesh("CharB_Body")
    st = _make_follower_settings(
        body_object=body_a,
        proxy_collider_vgroup="",
        proxy_collider_scope="FULL_BODY",
        recess_vgroup="",
        auto_cage_vgroup_l="",
        auto_cage_vgroup_r="",
        last_detected_followers_json=json.dumps({
            "op": "nedo.smart_detect_scene",
            "body_object": "CharA_Body",
            "skin_conform_candidates": [{"name": "CharA_Sock"}],
            "rigid_accessory_candidates": [],
            "follower_candidates": [],
            "attachment_review_candidates": [],
            "follow_review_candidates": [],
        }),
        last_report_json=json.dumps({
            "op": "nedo.smart_detect_scene",
            "ok": True,
            "active_body": "CharA_Body",
            "skin_conform_candidates": [{"name": "CharA_Sock"}],
        }),
    )
    ctx = _make_ctx(st)

    # Before switching: banner shows CharA's candidate
    assert ui._extract_detected_follower_summary(st)["skin"] == 1

    # Switch body_object to CharB_Body and fire _on_body_object_update
    st.body_object = body_b
    props._on_body_object_update(st, ctx)
    assert st.last_detected_followers_json == ""

    # Express banner no longer displays CharA's stale candidate
    assert ui._extract_detected_follower_summary(st) == {"skin": 0, "rigid": 0, "trim": 0, "review": 0}
    layout = _FakeLayout()
    ui._draw_express_follower_banner(layout, ctx, st)
    assert layout.log == []

    # Prefill also refuses stale report from CharA
    op = ops.NEDO_OT_prefill_detected_followers()
    op.open_panel = True
    op.report = Mock()
    assert op.execute(ctx) == {"CANCELLED"}
    assert op.report.call_args.args[0] == {"WARNING"}


def test_store_detected_followers_snapshot_called_in_express_prepare():
    source = (BLENDER_NEDO / "operators.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    for cls_name in ("NEDO_OT_smart_detect_scene", "NEDO_OT_express_prepare"):
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name)
        calls = [
            node.func.id
            for node in ast.walk(cls)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        ]
        assert "store_detected_followers_snapshot" in calls, f"{cls_name} missing store_detected_followers_snapshot"

