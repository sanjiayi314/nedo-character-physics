# SPDX-License-Identifier: Apache-2.0
"""Unified cloth-proxy read-only guard, preflight safety, i18n, and AST entry-point audit."""

from __future__ import annotations

import ast
import json
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from test_llm_api_parity import _make_ctx, _make_settings, addon


_REPO_ROOT = Path(__file__).resolve().parent.parent
_BLENDER_NEDO = _REPO_ROOT / "blender_nedo"


# ---------------------------------------------------------------------------
# Helpers: realistic fake mesh + owned proxy scene that satisfies _validate()
# ---------------------------------------------------------------------------


class _FakeCollection(list):
    def get(self, name, default=None):
        for item in self:
            if getattr(item, "name", None) == name:
                return item
        return default

    def __contains__(self, item):
        if isinstance(item, str):
            return any(getattr(x, "name", None) == item for x in self)
        return super().__contains__(item)


class _FakeVerts(list):
    def __init__(self, coords: np.ndarray, groups_per_vert=None):
        coords = np.asarray(coords, dtype=np.float32)
        self._coords = coords
        groups_per_vert = groups_per_vert or [[] for _ in range(len(coords))]
        super().__init__(
            NS(co=coords[i].copy(), groups=list(groups_per_vert[i]))
            for i in range(len(coords))
        )

    def foreach_get(self, attr: str, out: np.ndarray) -> None:
        assert attr == "co"
        out[:] = self._coords.reshape(-1)


class _FakeLoopTris(list):
    def __init__(self, tris: np.ndarray):
        tris = np.asarray(tris, dtype=np.int32)
        self._tris = tris
        super().__init__(NS(vertices=tuple(int(x) for x in row)) for row in tris)

    def foreach_get(self, attr: str, out: np.ndarray) -> None:
        assert attr == "vertices"
        out[:] = self._tris.reshape(-1)


class _FakeIntAttrData:
    def __init__(self, values: np.ndarray):
        self._values = np.asarray(values, dtype=np.int32)

    def foreach_get(self, attr: str, out: np.ndarray) -> None:
        assert attr == "value"
        out[:] = self._values


class _FakeMesh:
    def __init__(self, coords: np.ndarray, tris: np.ndarray, *, source_ids=None, groups_per_vert=None):
        self.vertices = _FakeVerts(coords, groups_per_vert=groups_per_vert)
        self.loop_triangles = _FakeLoopTris(tris)
        self.polygons = [NS(vertices=tuple(int(x) for x in row)) for row in tris]
        self.edges = []
        self.library = None
        self.shape_keys = None
        self.animation_data = None
        attrs = _FakeCollection()
        if source_ids is not None:
            attrs.append(
                NS(
                    name="nedo_source_vid",
                    domain="POINT",
                    data_type="INT",
                    data=_FakeIntAttrData(source_ids),
                )
            )
        self.attributes = attrs

    def calc_loop_triangles(self) -> None:
        pass


class _FakeObj(dict):
    type = "MESH"
    library = None
    override_library = None
    mode = "OBJECT"
    parent = None
    animation_data = None
    hide_viewport = False

    def __init__(self, name: str, mesh: _FakeMesh, *, modifiers=(), vgroups=()):
        super().__init__()
        self.name = name
        self.data = mesh
        self.modifiers = _FakeCollection(modifiers)
        self.vertex_groups = _FakeCollection(vgroups)
        self.users_scene = []

    def __bool__(self):
        return True

    def __eq__(self, other):
        return self is other

    def __hash__(self):
        return id(self)

    def as_pointer(self) -> int:
        return id(self)


class _FakeScene(dict):
    def __init__(self, settings, objects):
        super().__init__()
        self.nedo_settings = settings
        self.objects = _FakeCollection(objects)
        self.frame_start = 1
        self.frame_end = 10
        self.frame_current = 1
        self.frame_subframe = 0.0

    def frame_set(self, frame: int, *, subframe: float = 0.0) -> None:
        self.frame_current = int(frame)
        self.frame_subframe = float(subframe)


def _build_proxy_scene(addon_pkg, *, ui_language: str = "EN", active_proxy: bool = True):
    """Build a minimal scene with a verifiable owned cloth proxy + receipt."""
    cp = import_module(addon_pkg.__name__ + ".cloth_proxy")

    body_coords = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 1.6]], dtype=np.float32)
    body_tris = np.array([[0, 1, 2]], dtype=np.int32)
    body = _FakeObj(
        "Body",
        _FakeMesh(body_coords, body_tris),
        modifiers=[
            NS(name="Subsurf", type="SUBSURF", show_viewport=True, show_render=True),
            NS(name="Armature", type="ARMATURE", object=NS(name="Rig"), show_viewport=True, show_render=True),
        ],
    )

    cloth_coords = np.array([[0, 0, 1.0], [0.2, 0, 1.0], [0, 0.2, 1.2]], dtype=np.float32)
    cloth_tris = np.array([[0, 1, 2]], dtype=np.int32)
    pin_vg = NS(name="Pin", index=0)
    groups = [[NS(group=0, weight=1.0)], [], []]
    high = _FakeObj(
        "Dress_High",
        _FakeMesh(cloth_coords.copy(), cloth_tris.copy(), groups_per_vert=groups),
        vgroups=[pin_vg],
    )
    proxy = _FakeObj(
        "Dress_Proxy",
        _FakeMesh(
            cloth_coords.copy(),
            cloth_tris.copy(),
            source_ids=np.array([0, 1, 2], dtype=np.int32),
            groups_per_vert=groups,
        ),
        vgroups=[pin_vg],
    )

    owner_id = "a" * 32
    settings = _make_settings(
        body_object=body,
        proxy_collider=_FakeObj("ProxyCollider", _FakeMesh(body_coords, body_tris)),
        ui_language=ui_language,
        is_running=False,
        cloth_clearance_gap_mm=2.5,
        cloth_active_index=0,
        frame_start=1,
        frame_end=10,
        iterations=30,
        body_contact_radius=0.002,
        cloth_contact_radius=0.0015,
        auto_cage_region="BUST_AUTO",
        auto_cage_rebuild_proxy=True,
    )
    cloth_slot = NS(
        obj=proxy if active_proxy else high,
        pin_vgroup="Pin",
        express_garment_type="TOP_STRAPS",
        express_pin_expand=1,
    )
    settings.cloth_items.append(cloth_slot)

    scene_objs = [body, high, proxy, settings.proxy_collider] if active_proxy else [body, high, settings.proxy_collider]
    scene = _FakeScene(settings, scene_objs)

    if active_proxy:
        x_digest = cp._digest(cloth_coords)
        t_digest = cp._digest(cloth_tris)
        proxy[cp._OWNER] = owner_id
        proxy[cp._SRC] = high
        proxy[cp._META] = json.dumps(
            {
                "slot": 0,
                "source": high.name,
                "proxy": proxy.name,
                "source_x": x_digest,
                "source_t": t_digest,
                "proxy_x": x_digest,
                "proxy_t": t_digest,
                "pin_group": "Pin",
                "source_vertices": 3,
                "source_tris": 1,
                "vertices": 3,
                "tris": 1,
                "target_tris": 4500,
                "source_pin_count": 1,
                "proxy_pin_count": 1,
                "max_pin_rest_error_mm": 0.0,
                "max_pin_weight_error": 0.0,
                "pin_identity_verified": True,
                "armature_weights_verified": True,
            }
        )
        scene[cp._RECEIPT_PREFIX + owner_id] = proxy

    view_layer = NS(objects=_FakeCollection(scene_objs), update=lambda: None)
    ctx = NS(
        scene=scene,
        view_layer=view_layer,
        preferences=NS(filepaths=NS(use_scripts_auto_execute=True), addons={}),
    )

    if active_proxy:
        cp.assert_owned_solver_receipts(ctx, settings)

    return NS(
        cp=cp,
        ctx=ctx,
        scene=scene,
        settings=settings,
        body=body,
        high=high,
        proxy=proxy,
        cloth_slot=cloth_slot,
        owner_id=owner_id,
        coords_before=cloth_coords.copy(),
        tris_before=cloth_tris.copy(),
    )


def _restore_fake_proxy(bundle) -> None:
    """Simulate restoring original cloth sources so normal execution can be verified."""
    cp = bundle.cp
    bundle.cloth_slot.obj = bundle.high
    bundle.scene.pop(cp._RECEIPT_PREFIX + bundle.owner_id, None)
    bundle.proxy.pop(cp._OWNER, None)
    if bundle.proxy in bundle.scene.objects:
        bundle.scene.objects.remove(bundle.proxy)
    assert not cp.owned_proxy_state(bundle.scene)


# ---------------------------------------------------------------------------
# 1. Static AST audit: prevent unguarded cloth mutation entry points in CI
# ---------------------------------------------------------------------------


_CLOTH_MUTATION_CALLS = {
    "enforce_cloth_rest_clearance",
    "repair_cloth_non_manifold_edges",
    "auto_pin_garment",
    "ensure_cloth_armature_binding",
    "repair_residual_cloth_cage_intersections",
    "prune_stabbing_auto_pins",
}

_GUARD_IDENTIFIERS = {
    "guard_owned_cloth_mutation",
    "_reject_if_owned_cloth_mutation",
    "_cloth_layout_guard",
    "_guard_proxy_mutation",
    "owned_proxy_state",
    "soft_body_only",
}


def _called_names(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            if isinstance(sub.func, ast.Name):
                names.add(sub.func.id)
            elif isinstance(sub.func, ast.Attribute):
                names.add(sub.func.attr)
    return names


def test_ast_audit_all_cloth_mutation_entrypoints_are_guarded():
    # 1) operators.py: every Operator class calling cloth mutators or removing/clearing cloth_items must guard
    ops_tree = ast.parse((_BLENDER_NEDO / "operators.py").read_text(encoding="utf-8"))
    checked_ops: set[str] = set()
    for node in ops_tree.body:
        if not isinstance(node, ast.ClassDef) or not node.name.startswith("NEDO_OT_"):
            continue
        exec_fn = next(
            (n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == "execute"),
            None,
        )
        if exec_fn is None:
            continue
        calls = _called_names(exec_fn)
        mutates_cloth = bool(calls & _CLOTH_MUTATION_CALLS) or node.name in {
            "NEDO_OT_cloth_remove",
            "NEDO_OT_express_soft_only",
        }
        if mutates_cloth:
            checked_ops.add(node.name)
            assert calls & _GUARD_IDENTIFIERS, (
                f"{node.name}.execute mutates cloth without invoking an owned-proxy guard!"
            )

    expected_ops = {
        "NEDO_OT_cloth_remove",
        "NEDO_OT_express_soft_only",
        "NEDO_OT_express_prepare",
        "NEDO_OT_clear_cloth_penetration",
        "NEDO_OT_repair_cloth_manifold",
        "NEDO_OT_auto_pin_cloth",
    }
    assert expected_ops.issubset(checked_ops), f"Missing expected operators in AST audit: {expected_ops - checked_ops}"

    # 2) express_tools.py: apply_preflight_fix cloth/topo branches must all guard
    et_tree = ast.parse((_BLENDER_NEDO / "express_tools.py").read_text(encoding="utf-8"))
    apply_fn = next(
        n for n in et_tree.body if isinstance(n, ast.FunctionDef) and n.name == "apply_preflight_fix"
    )
    branch_map: dict[str, list[ast.stmt]] = {}

    def _collect_if_chain(if_node: ast.If):
        if isinstance(if_node.test, ast.Compare) and isinstance(if_node.test.left, ast.Name):
            if if_node.test.left.id == "code_u" and len(if_node.test.comparators) == 1:
                comp = if_node.test.comparators[0]
                if isinstance(comp, ast.Constant) and isinstance(comp.value, str):
                    branch_map[comp.value] = if_node.body
        for sub in if_node.orelse:
            if isinstance(sub, ast.If):
                _collect_if_chain(sub)

    for stmt in ast.walk(apply_fn):
        if isinstance(stmt, ast.If):
            _collect_if_chain(stmt)

    required_fix_branches = {
        "PRE_ARMATURE_TOPO_MOD",
        "CLOTH_NON_MANIFOLD",
        "CLOTH_UNRIGGED_PIN",
        "CLOTH_SELF_INTERSECT",
        "CLOTH_CAGE_INTERSECT",
        "CLOTH_PIN_STAB",
    }
    assert required_fix_branches.issubset(branch_map.keys())
    for code in sorted(required_fix_branches):
        body_calls = set()
        for s in branch_map[code]:
            body_calls |= _called_names(s)
        assert body_calls & _GUARD_IDENTIFIERS, (
            f"apply_preflight_fix branch {code!r} is missing an owned-proxy guard!"
        )

    # 3) api.py: public functions calling cloth mutators or clearing cloth_items must guard
    api_tree = ast.parse((_BLENDER_NEDO / "api.py").read_text(encoding="utf-8"))
    checked_apis: set[str] = set()
    for node in api_tree.body:
        if not isinstance(node, ast.FunctionDef) or node.name.startswith("_"):
            continue
        calls = _called_names(node)
        if (calls & _CLOTH_MUTATION_CALLS) or node.name in {"soft_body_only", "setup_character"}:
            checked_apis.add(node.name)
            assert calls & _GUARD_IDENTIFIERS, (
                f"api.{node.name} mutates cloth without invoking an owned-proxy guard!"
            )
    assert {"auto_pin_cloth", "setup_character", "soft_body_only"}.issubset(checked_apis)


# ---------------------------------------------------------------------------
# 2. Shared guard unit tests & i18n coverage
# ---------------------------------------------------------------------------


def test_guard_owned_cloth_mutation_behavior_and_i18n(addon):
    i18n = import_module(addon.__name__ + ".i18n")
    for key in (
        "err_cloth_proxy_readonly",
        "err_cloth_proxy_readonly_targets",
        "err_solver_running_cloth_edit",
        "preflight_cloth_proxy_readonly_hint",
        "hint_restore_proxy_before_fix",
    ):
        zh, en = i18n._STRINGS[key]
        assert zh.strip() and en.strip() and zh != en

    # Clean scene -> allowed
    clean = _build_proxy_scene(addon, active_proxy=False)
    assert clean.cp.guard_owned_cloth_mutation(clean.ctx, clean.settings, targets=[clean.high]) is None

    # Running solver -> blocked
    clean.settings.is_running = True
    running_refusal = clean.cp.guard_owned_cloth_mutation(clean.ctx, clean.settings)
    assert running_refusal["blocked"] is True
    assert running_refusal["reason"] == "solver_running"
    assert running_refusal["recovery_op"] == ""
    clean.settings.is_running = False

    # Active proxy -> target-scoped filtering + bilingual messages
    b_en = _build_proxy_scene(addon, ui_language="EN", active_proxy=True)
    b_zh = _build_proxy_scene(addon, ui_language="ZH", active_proxy=True)

    # Non-proxy body target allowed when require_clean_scene=False
    assert b_en.cp.guard_owned_cloth_mutation(
        b_en.ctx, b_en.settings, targets=[b_en.body], block_on_orphan_receipt=False
    ) is None

    # Proxy target blocked in EN & ZH
    ref_en = b_en.cp.guard_owned_cloth_mutation(b_en.ctx, b_en.settings, targets=[b_en.proxy])
    ref_zh = b_zh.cp.guard_owned_cloth_mutation(b_zh.ctx, b_zh.settings, targets=[b_zh.proxy])
    assert ref_en["blocked"] is True and ref_en["recovery_op"] == "nedo.restore_cloth_sources"
    assert ref_en["affected_targets"] == ["Dress_Proxy"]
    assert "nedo.restore_cloth_sources" in ref_en["error"]
    assert "nedo.restore_cloth_sources" in ref_zh["error"]
    assert ref_en["error"] != ref_zh["error"]

    # Source mesh of active proxy is also protected
    ref_src = b_en.cp.guard_owned_cloth_mutation(b_en.ctx, b_en.settings, targets=[b_en.high])
    assert ref_src is not None and ref_src["recovery_op"] == "nedo.restore_cloth_sources"

    # Runtime text localization translates EN guard messages when UI switches to ZH
    localized = i18n.localize_runtime_text(b_zh.ctx, ref_en["error"])
    assert "nedo.restore_cloth_sources" in localized and localized != ref_en["error"]


# ---------------------------------------------------------------------------
# 3. Operators: 4 newly guarded UI operators (blocked on proxy, pass after restore)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("lang", ["EN", "ZH"])
def test_four_cloth_operators_blocked_when_proxy_active_and_work_after_restore(addon, monkeypatch, lang):
    ops = addon.operators
    b = _build_proxy_scene(addon, ui_language=lang, active_proxy=True)

    # Spy on mutating helpers to prove none execute while proxy is active
    spy_clear = Mock(return_value={"Dress_High": {"pushed_verts": 0, "pen_total": 0, "min_overall_mm": 3.0}})
    spy_manifold = Mock(return_value={"non_manifold_before": 0, "non_manifold_after": 0, "verts_added": 0})
    spy_autopin = Mock(return_value={"ok": True, "pin_vgroup": "NeDO_AutoPin", "pinned_verts": 1, "total_verts": 3, "garment_type": "TOP_STRAPS"})
    spy_soft_build = Mock(return_value={"cages": []})
    spy_preflight = Mock(return_value=[])
    spy_ensure_obj = Mock()
    spy_redraw = Mock()

    monkeypatch.setattr(ops, "enforce_cloth_rest_clearance", spy_clear)
    monkeypatch.setattr(ops, "repair_cloth_non_manifold_edges", spy_manifold)
    monkeypatch.setattr(ops, "auto_pin_garment", spy_autopin)
    monkeypatch.setattr(ops, "auto_build_soft_cages", spy_soft_build)
    monkeypatch.setattr(ops, "run_preflight_structured", spy_preflight)
    monkeypatch.setattr(ops, "ensure_object_mode", spy_ensure_obj)
    monkeypatch.setattr(ops, "_tag_view3d_redraw", spy_redraw)
    monkeypatch.setattr(ops, "ensure_cloth_armature_binding", Mock(return_value=True))
    monkeypatch.setattr(ops, "inspect_cloth_candidate", Mock(return_value={"suitability": "SUITABLE"}))
    monkeypatch.setattr(ops, "hide_helper_keep_depsgraph", Mock())
    monkeypatch.setattr(ops, "amd_requires_per_cage", Mock(return_value=False))
    monkeypatch.setattr(ops, "repair_residual_cloth_cage_intersections", Mock(return_value={}))
    monkeypatch.setattr(ops, "prune_stabbing_auto_pins", Mock(return_value={"pruned": 0}))
    monkeypatch.setattr(addon.express_tools, "_ensure_single_user_editable_mesh", Mock())
    monkeypatch.setattr(addon.api, "inspect_scene", Mock(return_value={"candidate_bodies": [{"name": "Body"}]}))

    op_specs = [
        (ops.NEDO_OT_express_prepare, {}),
        (ops.NEDO_OT_clear_cloth_penetration, {"all_garments": True}),
        (ops.NEDO_OT_repair_cloth_manifold, {}),
        (ops.NEDO_OT_auto_pin_cloth, {"expand_delta": 0}),
    ]

    # Phase 1: Active proxy -> all 4 operators cancel cleanly before any mutation
    for cls, attrs in op_specs:
        op = cls()
        for k, v in attrs.items():
            setattr(op, k, v)
        op.report = Mock()
        ret = op.execute(b.ctx)
        assert ret == {"CANCELLED"}, f"{cls.__name__} should cancel when proxy is active"
        report = json.loads(b.settings.last_report_json)
        assert report["ok"] is False
        assert report["recovery_op"] == "nedo.restore_cloth_sources"
        assert "nedo.restore_cloth_sources" in report["error"]
        assert b.settings.status_text == report["error"]
        assert op.report.call_args.args[0] == {"ERROR"}

    # Prove zero mutations occurred and proxy receipts are completely intact
    assert spy_clear.call_count == 0
    assert spy_manifold.call_count == 0
    assert spy_autopin.call_count == 0
    assert spy_soft_build.call_count == 0
    b.cp.assert_owned_solver_receipts(b.ctx, b.settings)
    x_now, t_now = b.cp._arrays(b.proxy.data)
    assert np.array_equal(x_now, b.coords_before)
    assert np.array_equal(t_now, b.tris_before)

    # Phase 2: Restore cloth sources -> all 4 operators execute normally
    _restore_fake_proxy(b)
    for cls, attrs in op_specs:
        op = cls()
        for k, v in attrs.items():
            setattr(op, k, v)
        op.report = Mock()
        ret = op.execute(b.ctx)
        assert ret == {"FINISHED"}, f"{cls.__name__} should succeed after restoring cloth sources"
    assert spy_clear.call_count >= 1
    assert spy_manifold.call_count >= 1
    assert spy_autopin.call_count >= 1
    assert spy_soft_build.call_count == 1


# ---------------------------------------------------------------------------
# 4. apply_preflight_fix: 5 newly guarded branches + body PRE_ARMATURE_TOPO_MOD allowed
# ---------------------------------------------------------------------------


def test_apply_preflight_fix_guards_five_cloth_branches_and_allows_body_topo(addon, monkeypatch):
    et = addon.express_tools
    b = _build_proxy_scene(addon, active_proxy=True)
    # Keep the originally authenticated Pin group while testing refusal.
    assert b.cloth_slot.pin_vgroup == "Pin"

    spy_move = Mock(return_value={"moved": ["Subsurf"]})
    spy_manifold = Mock(return_value={"non_manifold_before": 1, "non_manifold_after": 0, "verts_added": 1})
    spy_bind = Mock(return_value=True)
    spy_clear = Mock(return_value={})
    spy_residual = Mock(return_value={})
    spy_autopin = Mock(return_value={"pin_vgroup": et.PIN_VGROUP_DEFAULT, "pinned_verts": 1})
    spy_prune = Mock(return_value={"pruned": 0})
    spy_single = Mock()

    monkeypatch.setattr(et, "move_pre_armature_topo_modifiers", spy_move)
    monkeypatch.setattr(et, "repair_cloth_non_manifold_edges", spy_manifold)
    monkeypatch.setattr(et, "ensure_cloth_armature_binding", spy_bind)
    monkeypatch.setattr(et, "enforce_cloth_rest_clearance", spy_clear)
    monkeypatch.setattr(et, "repair_residual_cloth_cage_intersections", spy_residual)
    monkeypatch.setattr(et, "auto_pin_garment", spy_autopin)
    monkeypatch.setattr(et, "prune_stabbing_auto_pins", spy_prune)
    monkeypatch.setattr(et, "_ensure_single_user_editable_mesh", spy_single)

    # All 5 cloth/proxy branches refused (both targeted to proxy and batch scope)
    guarded_calls = [
        ("PRE_ARMATURE_TOPO_MOD", "Dress_Proxy"),
        ("PRE_ARMATURE_TOPO_MOD", ""),
        ("CLOTH_NON_MANIFOLD", "Dress_Proxy"),
        ("CLOTH_NON_MANIFOLD", ""),
        ("CLOTH_UNRIGGED_PIN", "Dress_Proxy"),
        ("CLOTH_CAGE_INTERSECT", "Dress_Proxy"),
        ("CLOTH_CAGE_INTERSECT", ""),
        ("CLOTH_PIN_STAB", "Dress_Proxy"),
        ("CLOTH_PIN_STAB", ""),
    ]
    for code, target in guarded_calls:
        res = et.apply_preflight_fix(b.ctx, b.settings, code, target=target)
        assert res["ok"] is False, f"{code}({target!r}) should be blocked while proxy active"
        assert res["recovery_op"] == "nedo.restore_cloth_sources"
        assert "nedo.restore_cloth_sources" in res["error"]

    assert spy_move.call_count == 0
    assert spy_manifold.call_count == 0
    assert spy_bind.call_count == 0
    assert spy_clear.call_count == 0
    assert spy_residual.call_count == 0
    assert spy_autopin.call_count == 0
    assert spy_single.call_count == 0
    b.cp.assert_owned_solver_receipts(b.ctx, b.settings)

    # Body-only PRE_ARMATURE_TOPO_MOD MUST still be allowed while cloth proxy is active
    body_res = et.apply_preflight_fix(b.ctx, b.settings, "PRE_ARMATURE_TOPO_MOD", target="Body")
    assert body_res["ok"] is True
    assert spy_move.call_count == 1
    b.cp.assert_owned_solver_receipts(b.ctx, b.settings)

    # After restoring cloth sources, all 5 branches succeed
    _restore_fake_proxy(b)
    # Re-pin is valid only for the generated group; after restoration
    # the source is explicitly editable again.
    b.high.vertex_groups.append(NS(name=et.PIN_VGROUP_DEFAULT, index=1))
    b.high.data.vertices[0].groups.append(NS(group=1, weight=1.0))
    b.cloth_slot.pin_vgroup = et.PIN_VGROUP_DEFAULT
    assert b.high.vertex_groups.get(et.PIN_VGROUP_DEFAULT) is not None
    assert b.cp._weights(b.high, et.PIN_VGROUP_DEFAULT)[0] == 1.0
    for code in (
        "PRE_ARMATURE_TOPO_MOD",
        "CLOTH_NON_MANIFOLD",
        "CLOTH_UNRIGGED_PIN",
        "CLOTH_CAGE_INTERSECT",
        "CLOTH_PIN_STAB",
    ):
        res = et.apply_preflight_fix(b.ctx, b.settings, code, target="Dress_High")
        assert res["ok"] is True, f"{code} should succeed after restore: {res}"


# ---------------------------------------------------------------------------
# 5. Public API: api.auto_pin_cloth
# ---------------------------------------------------------------------------


def test_api_auto_pin_cloth_guarded_on_proxy_and_works_after_restore(addon, monkeypatch):
    b = _build_proxy_scene(addon, active_proxy=True)
    spy_autopin = Mock(
        return_value={"ok": True, "pin_vgroup": "NeDO_AutoPin", "pinned_verts": 1, "total_verts": 3, "garment_type": "TOP_STRAPS"}
    )
    monkeypatch.setattr(addon.express_tools, "auto_pin_garment", spy_autopin)

    # Register objects in stubbed bpy.data.objects
    import bpy
    objs_map = {"Body": b.body, "Dress_Proxy": b.proxy, "Dress_High": b.high}
    monkeypatch.setattr(bpy.data, "objects", NS(get=lambda name, default=None: objs_map.get(name, default)))

    with pytest.raises(ValueError, match="nedo.restore_cloth_sources"):
        addon.api.auto_pin_cloth("Dress_Proxy", context=b.ctx)

    assert spy_autopin.call_count == 0
    report = json.loads(b.settings.last_report_json)
    assert report["ok"] is False
    assert report["recovery_op"] == "nedo.restore_cloth_sources"
    b.cp.assert_owned_solver_receipts(b.ctx, b.settings)

    # Restore sources -> succeeds normally
    _restore_fake_proxy(b)
    res = addon.api.auto_pin_cloth("Dress_High", context=b.ctx)
    assert res["ok"] is True
    assert spy_autopin.call_count == 1


# ---------------------------------------------------------------------------
# 6. Preflight reporting, batch fix_all_preflight_issues, and UI display
# ---------------------------------------------------------------------------


def test_preflight_marks_proxy_cloth_issues_readonly_and_batch_fix_skips_safely(addon, monkeypatch):
    b = _build_proxy_scene(addon, active_proxy=True)
    # Give proxy a pre-armature topo modifier so PRE_ARMATURE_TOPO_MOD fires on it,
    # and make body have a pre-armature topo modifier too to prove body stays auto-fixable.
    b.proxy.modifiers.append(NS(name="Subsurf", type="SUBSURF", show_viewport=True, show_render=True))
    b.proxy.modifiers.append(NS(name="Armature", type="ARMATURE", object=NS(name="Rig"), show_viewport=True, show_render=True))
    # Also add a low iterations error so fix_all_preflight_issues has a non-proxy fix to apply
    b.settings.iterations = 10

    # Mock heavy Blender geometry helpers inside exporter.run_preflight_structured
    exp = addon.exporter
    monkeypatch.setattr(exp, "inspect_mesh_manifold", lambda _mesh: (0, 0, 1))
    monkeypatch.setattr(exp, "_inspect_cloth_mesh", lambda _mesh: (2, 0, 1))  # triggers CLOTH_NON_MANIFOLD
    monkeypatch.setattr(exp, "_extract_vgroup_weights", lambda _obj, _vg: np.array([1.0, 0.0, 0.0], dtype=np.float32))
    monkeypatch.setattr(exp, "_disable_export_modifiers", lambda _objs: [])
    monkeypatch.setattr(exp, "_restore_modifiers", lambda _saved: None)
    monkeypatch.setattr(exp, "_check_v060_settings", lambda _s, _e, _w: None)
    monkeypatch.setattr(exp, "_check_gravity_sag", lambda _c, _si, _f, _w: None)
    monkeypatch.setattr(exp, "amd_requires_per_cage", lambda _c, _s: False)

    # Fake depsgraph evaluation for height check
    eval_mesh = _FakeMesh(np.array([[0, 0, 0], [0.5, 0, 0], [0, 0.5, 1.6]], dtype=np.float32), np.array([[0, 1, 2]], dtype=np.int32))
    eval_obj = NS(to_mesh=lambda: eval_mesh, to_mesh_clear=lambda: None, matrix_world=np.eye(4, dtype=np.float64))
    b.body.evaluated_get = lambda _dg: eval_obj
    b.ctx.evaluated_depsgraph_get = lambda: NS()

    # Run shallow preflight first
    issues = exp.run_preflight_structured(b.ctx, b.settings, deep=False)
    by_code_target = {(it.code, it.target): it.to_dict() for it in issues}

    # Body PRE_ARMATURE_TOPO_MOD remains auto-fixable
    assert by_code_target[("PRE_ARMATURE_TOPO_MOD", "Body")]["can_auto_fix"] is True

    # Proxy cloth PRE_ARMATURE_TOPO_MOD and CLOTH_NON_MANIFOLD are NOT auto-fixable and carry recovery_op
    for code in ("PRE_ARMATURE_TOPO_MOD", "CLOTH_NON_MANIFOLD"):
        row = by_code_target[(code, "Dress_Proxy")]
        assert row["can_auto_fix"] is False
        assert row["details"]["recovery_op"] == "nedo.restore_cloth_sources"
        assert row["details"]["proxy_readonly"] is True

    # Also verify CLOTH_UNRIGGED_PIN on owned proxy is NOT auto-fixable and carries recovery_op
    b.proxy.modifiers.clear()
    unrigged_issues = exp.run_preflight_structured(b.ctx, b.settings, deep=False)
    unrigged_map = {(it.code, it.target): it.to_dict() for it in unrigged_issues}
    unrigged_row = unrigged_map[("CLOTH_UNRIGGED_PIN", "Dress_Proxy")]
    assert unrigged_row["can_auto_fix"] is False
    assert unrigged_row["details"]["recovery_op"] == "nedo.restore_cloth_sources"
    assert unrigged_row["details"]["proxy_readonly"] is True

    # Now test deep preflight issues (CLOTH_PIN_STAB, CLOTH_CAGE_INTERSECT) on owned proxy
    b.body.modifiers.clear()
    b.proxy.modifiers.clear()
    b.settings.iterations = 30
    monkeypatch.setattr(exp, "_inspect_cloth_mesh", lambda _mesh: (0, 0, 1))
    monkeypatch.setattr(
        addon.deep_preflight,
        "run_deep_preflight_scene",
        lambda _ctx, _s, **_kw: (
            [
                "Cloth 0: 3 pins stab into soft cage 0.",
                "2 cloth triangle(s) intersect soft cage 0 (first cloth face 0).",
            ],
            [],
            {"rest_intersections": {"pair_summary": {}}},
        ),
    )
    deep_issues = exp.run_preflight_structured(b.ctx, b.settings, deep=True)
    deep_map = {it.code: it.to_dict() for it in deep_issues}
    for code in ("CLOTH_PIN_STAB", "CLOTH_CAGE_INTERSECT"):
        assert deep_map[code]["target"] == "Dress_Proxy"
        assert deep_map[code]["can_auto_fix"] is False
        assert deep_map[code]["details"]["recovery_op"] == "nedo.restore_cloth_sources"
        assert deep_map[code]["details"]["proxy_readonly"] is True

    # Batch fix_all_preflight_issues skips proxy issues cleanly, fixes SOLVER_ITERATIONS_LOW,
    # never triggers CLOTH_PROXY_RECEIPT_MISMATCH
    b.settings.iterations = 10
    spy_clear = Mock()
    spy_autopin = Mock()
    monkeypatch.setattr(addon.express_tools, "enforce_cloth_rest_clearance", spy_clear)
    monkeypatch.setattr(addon.express_tools, "auto_pin_garment", spy_autopin)

    batch_res = addon.api.fix_all_preflight_issues(context=b.ctx, deep=True)
    assert [f["code"] for f in batch_res["fixed"]] == ["SOLVER_ITERATIONS_LOW"]
    assert batch_res["failed"] == []
    skipped_codes = {row["code"]: row for row in batch_res["skipped"]}
    assert set(skipped_codes.keys()) >= {"CLOTH_PIN_STAB", "CLOTH_CAGE_INTERSECT"}
    for code in ("CLOTH_PIN_STAB", "CLOTH_CAGE_INTERSECT"):
        assert skipped_codes[code]["reason"] == "owned_cloth_proxy_readonly"
        assert skipped_codes[code]["recovery_op"] == "nedo.restore_cloth_sources"
    assert spy_clear.call_count == 0
    assert spy_autopin.call_count == 0
    assert not any(it["code"] == "CLOTH_PROXY_RECEIPT_MISMATCH" for it in batch_res["remaining_issues"])
    b.cp.assert_owned_solver_receipts(b.ctx, b.settings)


def test_ui_preflight_draws_restore_button_instead_of_autofix_for_proxy_issues(addon, monkeypatch):
    ui = import_module(addon.__name__ + ".ui")
    monkeypatch.setattr(ui, "tr", lambda _c, key: key)

    class _Op:
        pass

    class _Layout:
        def __init__(self, ops=None, parent=None):
            self.ops = ops if ops is not None else []
            self.parent = parent
            self.enabled = True

        def box(self):
            return _Layout(self.ops, self)

        def column(self, **_kw):
            return _Layout(self.ops, self)

        def row(self, **_kw):
            return _Layout(self.ops, self)

        def label(self, **_kw):
            pass

        def op_enabled(self):
            return self.enabled and (self.parent is None or self.parent.op_enabled())

        def operator(self, name, **_kw):
            self.ops.append((name, self.op_enabled()))
            return _Op()

    issues = [
        {
            "code": "CLOTH_CAGE_INTERSECT",
            "severity": "error",
            "target": "Dress_Proxy",
            "message": "Cloth triangles intersect soft cage",
            "can_auto_fix": False,
            "details": {"recovery_op": "nedo.restore_cloth_sources", "proxy_readonly": True},
        }
    ]
    for running in (False, True):
        layout = _Layout()
        st = NS(
            cloth_items=[NS(obj=NS(name="Dress_Proxy"))],
            is_running=running,
            last_preflight_issues_json=json.dumps(issues),
        )
        ui._draw_preflight_issues(layout, NS(), st)
        assert layout.ops == [("nedo.restore_cloth_sources", not running)]


def test_owned_anchor_semantics_refuse_before_live_stop_and_direct_rna_export(addon, monkeypatch):
    b = _build_proxy_scene(addon, active_proxy=True)
    spy = Mock(return_value={"ok": True, "was_active": True})
    monkeypatch.setattr(addon.api, "ensure_live_preview_stopped", spy)
    for field in ("pin_vgroup", "shrink_group", "seam_group_a", "seam_group_b"):
        with pytest.raises(ValueError, match="nedo.restore_cloth_sources"):
            addon.api.configure_cloth("Dress_Proxy", context=b.ctx, **{field:"NewGroup"})
    refused = addon.api.fix_preflight_issue("CLOTH_NON_MANIFOLD", target="Dress_Proxy", context=b.ctx)
    assert not refused["ok"] and refused["recovery_op"] == "nedo.restore_cloth_sources"
    assert spy.call_count == 0
    b.cp.assert_owned_solver_receipts(b.ctx, b.settings)
    b.cloth_slot.pin_vgroup = "NeDO_AutoPin"
    with pytest.raises(ValueError, match="Pin group changed"):
        b.cp.assert_owned_solver_receipts(b.ctx, b.settings)
