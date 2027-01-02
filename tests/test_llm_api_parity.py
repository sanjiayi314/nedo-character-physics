# SPDX-License-Identifier: Apache-2.0
"""Comprehensive unit tests for 100% Human <-> LLM feature parity in blender_nedo.api."""

from __future__ import annotations

import ast
import importlib
import json
from pathlib import Path
import sys
import tomllib
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PKG_DIR = REPO_ROOT / "blender_nedo"


class _SlotList(list):
    """Minimal list subclass emulating Blender CollectionProperty add()/remove()/clear()."""

    def remove(self, index: int) -> None:  # type: ignore[override]
        del self[index]


@pytest.fixture
def addon(monkeypatch):
    """Load blender_nedo modules with a clean isolated stubbed bpy environment."""
    pkg = types.ModuleType("_nedo_llm_parity_tests")
    pkg.__path__ = [str(PKG_DIR)]
    monkeypatch.setitem(sys.modules, pkg.__name__, pkg)

    bpy_mod = MagicMock(name="bpy")
    bpy_mod.types = SimpleNamespace(
        **{
            name: type(name, (), {})
            for name in ("Operator", "PropertyGroup", "AddonPreferences", "UIList", "Panel", "Scene", "Object", "Mesh")
        }
    )
    bpy_mod.app.background = True
    bpy_mod.data.objects = MagicMock()
    bpy_mod.data.meshes = MagicMock()
    bpy_mod.data.user_map = None
    monkeypatch.setitem(sys.modules, "bpy", bpy_mod)
    for mod_name in ("bpy.props", "bmesh", "mathutils", "mathutils.bvhtree", "gpu"):
        monkeypatch.setitem(sys.modules, mod_name, MagicMock(name=mod_name))

    try:
        for sub in ("i18n", "properties", "exporter", "express_tools", "soft_cage_builder", "operators", "api"):
            importlib.import_module(f"{pkg.__name__}.{sub}")
        yield pkg
    finally:
        for name in list(sys.modules):
            if name.startswith(pkg.__name__ + "."):
                sys.modules.pop(name, None)


def _make_settings(**overrides):
    defaults = dict(
        last_report_json="",
        last_preflight_ok=False,
        last_preflight_summary="",
        last_preflight_issues_json="",
        status_text="Idle",
        active_job_id="",
        progress=0.0,
        is_running=False,
        execution_mode="LOCAL_SOLVE",
        frame_start=1,
        frame_end=120,
        global_soft_damping=6.0,
        global_poisson=0.42,
        closeup_volume_bulk_pa=0.0,
        closeup_volume_mode="CAGE",
        body_contact_surface_samples=False,
        substeps=5,
        iterations=30,
        normalization_mode="DUAL_DOMAIN",
        recess_mode="MONOTONIC_REMESH",
        soft_cache_influence=1.0,
        draft_mode=False,
        deep_preflight=False,
        body_contact_radius=0.002,
        cloth_contact_radius=0.0015,
        ground_enabled=False,
        ground_z=0.0,
        ground_friction=0.6,
        stitch_stiffness=1000.0,
        pre_roll_seconds=0.6,
        broadphase_pair_capacity=524288, broadphase_component_filter=False, soft_pinch_recovery=False, pinch_recovery_json="",
        global_friction=0.6,
        global_damping_rate=1.5,
        use_post_release_friction=False,
        post_release_friction=0.18,
        post_release_frame=-1,
        cloth_clearance_gap_mm=2.5,
        pin_mode="OFF",
        relative_damping=False,
        short_tet_contact_filter=False,
        cage_diagnostics=False,
        sparse_target_transfer=False,
        fixed_baseline=False,
        fixed_baseline_path="",
        live_preview_transport_normals=False,
        auto_cage_region="AUTO_ALL",
        auto_cage_vgroup_l="",
        auto_cage_vgroup_r="",
        auto_cage_young_kpa=8.0,
        auto_cage_tissue_preset="UNIFORM",
        selection_region_name="Custom",
        selection_split_lr=True,
        selection_brush_radius=35,
        body_edit_purpose="NONE",
        body_object=None,
        proxy_collider=None,
        soft_items=_SlotList(),
        soft_active_index=0,
        cloth_items=_SlotList(),
        cloth_active_index=0,
        cross_stitch_items=_SlotList(),
        cross_stitch_active_index=0,
        live_preview_env_ready=False,
        live_preview_env_status="",
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _make_ctx(settings=None, **scene_overrides):
    st = settings if settings is not None else _make_settings()
    scene = SimpleNamespace(nedo_settings=st, frame_start=1, frame_end=120, frame_current=1, **scene_overrides)
    return SimpleNamespace(scene=scene, view_layer=SimpleNamespace(update=lambda: None))


def _make_symmetric_body():
    """Build a lightweight symmetric mesh with 48 vertices (left Bust, right Bust, left Glutes, extra)."""
    coords = []
    groups = []

    # 0..15: Left Bust (x > 0, y around -0.10, z around 1.15)
    for i in range(16):
        x = 0.04 + 0.01 * (i % 4)
        y = -0.10 + 0.01 * (i // 4)
        z = 1.12 + 0.01 * (i // 4)
        coords.append((x, y, z))
        groups.append([SimpleNamespace(group=0, weight=0.9)])

    # 16..31: Exact mirrored Right Bust (x < 0, same y, z)
    for i in range(16):
        x, y, z = coords[i]
        coords.append((-x, y, z))
        groups.append([SimpleNamespace(group=1, weight=0.9)])

    # 32..43: Left Glutes (z around 0.85, y around +0.10)
    for i in range(12):
        x = 0.04 + 0.01 * (i % 4)
        y = 0.10 + 0.01 * (i // 4)
        z = 0.82 + 0.01 * (i // 4)
        coords.append((x, y, z))
        groups.append([SimpleNamespace(group=2, weight=0.9)])

    # 44..45: Symmetric extra upper-chest pair (x = +0.09 and -0.09)
    coords.append((0.09, -0.08, 1.20))
    groups.append([])
    coords.append((-0.09, -0.08, 1.20))
    groups.append([])

    # 46..47: Symmetric outer-flank pair (x = +0.11 and -0.11)
    coords.append((0.11, -0.06, 1.15))
    groups.append([])
    coords.append((-0.11, -0.06, 1.15))
    groups.append([])

    verts = [
        SimpleNamespace(index=idx, co=co, groups=grps, select=False)
        for idx, (co, grps) in enumerate(zip(coords, groups))
    ]
    edges = [SimpleNamespace(vertices=(i, i + 1)) for i in range(15)] + [
        SimpleNamespace(vertices=(16 + i, 17 + i)) for i in range(15)
    ]
    vgroups = {
        "NeDO_Soft_Bust_L": SimpleNamespace(index=0, name="NeDO_Soft_Bust_L"),
        "NeDO_Soft_Bust_R": SimpleNamespace(index=1, name="NeDO_Soft_Bust_R"),
        "NeDO_Soft_Glutes_L": SimpleNamespace(index=2, name="NeDO_Soft_Glutes_L"),
    }
    mesh = SimpleNamespace(vertices=verts, edges=edges, polygons=[])
    body = SimpleNamespace(
        name="RoastDuck_Body",
        type="MESH",
        mode="OBJECT",
        data=mesh,
        vertex_groups=vgroups,
    )
    return body, np.asarray(coords, dtype=np.float64)


# ---------------------------------------------------------------------------
# 1. describe_capabilities
# ---------------------------------------------------------------------------


def test_describe_capabilities_catalog_enums_bounds_and_workflow(addon):
    api = addon.api
    ctx = _make_ctx()
    caps = api.describe_capabilities(context=ctx)

    assert caps["ok"] is True
    assert caps["op"] == "api.describe_capabilities"
    manifest_ver = tomllib.loads((PKG_DIR / "blender_manifest.toml").read_text(encoding="utf-8"))["version"]
    assert caps["version"] == manifest_ver

    # Every __all__ symbol is documented and callable on api
    assert set(caps["functions"].keys()) == set(api.__all__)
    for fn_name in api.__all__:
        assert callable(getattr(api, fn_name)), f"{fn_name} not callable"
        meta = caps["functions"][fn_name]
        assert isinstance(meta["purpose"], str) and len(meta["purpose"]) > 10
        assert isinstance(meta["key_args"], list)

    # All required enums are present and match i18n._ENUMS_EN
    enums = caps["enums"]
    required_i18n_enums = (
        "auto_cage_region",
        "recess_mode",
        "soft_preset",
        "tissue_preset",
        "cloth_preset",
        "express_garment_type",
        "express_test_motion",
        "proxy_collider_scope",
        "execution_mode",
        "normalization_mode",
        "live_preview_backend",
    )
    for key in required_i18n_enums:
        assert key in enums
        expected = [item[0] for item in addon.i18n._ENUMS_EN[key]]
        assert enums[key] == expected
    assert "SOFT_2KPA" in enums["soft_preset"]

    # Numeric bounds align with properties.py RNA limits
    bounds = caps["bounds"]
    assert bounds["kPa"] == [1.0, 100.0]
    assert bounds["global_soft_damping"] == [0.0, 30.0]
    assert bounds["global_poisson"] == [0.05, 0.49]
    assert bounds["substeps"] == [1, 30]
    assert bounds["iterations"] == [30, 200]
    assert bounds["feather_rings"] == [0, 16]
    assert bounds["frame_start"] == [0, 1_048_574]
    assert bounds["frame_end"] == [1, 1_048_574]
    assert set(enums["build_soft_region_mode"]) == {
        "AUTO_ALL",
        "BUST_AUTO",
        "GLUTES_AUTO",
        "ABDOMEN_AUTO",
        "THIGHS_AUTO",
        "ARMS_AUTO",
        "CUSTOM",
        "VGROUPS",
        "VERTICES",
        "VERT_INDICES",
        "SELECTION",
        "FROM_SELECTION",
        "BOUNDS",
    }

    # 4-step workflow
    workflow = caps["workflow"]
    assert [w["step"] for w in workflow] == [1, 2, 3, 4]
    assert all(w["calls"] for w in workflow)

    # Report stored
    assert api.get_last_report(ctx)["op"] == "api.describe_capabilities"
    assert api.get_last_report(ctx)["ok"] is True


# ---------------------------------------------------------------------------
# 2. configure_solver strict & atomic validation
# ---------------------------------------------------------------------------


def test_configure_solver_validates_strictly_and_atomically(addon):
    api = addon.api
    st = _make_settings()
    ctx = _make_ctx(st)

    res = api.configure_solver(
        execution_mode="gpudock_direct",
        frame_start=10,
        frame_end=90,
        global_soft_damping=4.0,
        global_poisson=0.40,
        substeps=6,
        iterations=40,
        normalization_mode="per_cage",
        recess_mode="monotonic_remesh",
        soft_cache_influence=0.85,
        draft_mode=True,
        body_contact_radius=0.0025,
        cloth_contact_radius=0.0018,
        context=ctx,
    )
    assert res["ok"] is True
    assert res["op"] == "api.configure_solver"
    assert st.execution_mode == "GPUDOCK_DIRECT"
    assert (st.frame_start, st.frame_end) == (10, 90)
    assert st.global_soft_damping == pytest.approx(4.0)
    assert st.global_poisson == pytest.approx(0.40)
    assert (st.substeps, st.iterations) == (6, 40)
    assert st.normalization_mode == "PER_CAGE"
    assert st.recess_mode == "MONOTONIC_REMESH"
    assert st.soft_cache_influence == pytest.approx(0.85)
    assert st.draft_mode is True
    assert st.body_contact_radius == pytest.approx(0.0025)
    assert st.cloth_contact_radius == pytest.approx(0.0018)
    assert api.get_last_report(ctx)["op"] == "api.configure_solver"

    # Snapshot before invalid calls to guarantee atomic no-mutation on ValueError
    bad_cases = [
        {"execution_mode": "CLOUD_MAGIC"},
        {"normalization_mode": "UNKNOWN"},
        {"recess_mode": "SMOOTH_MAGIC"},
        {"frame_start": -1},
        {"frame_end": 0},
        {"frame_start": 50, "frame_end": 40},
        {"frame_end": 5},  # < existing frame_start=10
        {"global_soft_damping": -0.1},
        {"global_soft_damping": 30.5},
        {"global_soft_damping": float("nan")},
        {"global_soft_damping": True},
        {"global_poisson": 0.04},
        {"global_poisson": 0.50},
        {"substeps": 0},
        {"substeps": 31},
        {"substeps": True},
        {"iterations": 29},
        {"iterations": 201},
        {"soft_cache_influence": -0.01},
        {"soft_cache_influence": 1.01},
        {"draft_mode": "yes"},
        {"body_contact_radius": 0.0001},
        {"cloth_contact_radius": 0.03},
        # Mix a valid arg with an invalid arg -> MUST NOT apply the valid arg!
        {"global_soft_damping": 12.0, "iterations": 5},
    ]
    for bad_kw in bad_cases:
        with pytest.raises(ValueError):
            api.configure_solver(context=ctx, **bad_kw)
        rep = api.get_last_report(ctx)
        assert rep["op"] == "api.configure_solver"
        assert rep["ok"] is False
        assert st.global_soft_damping == pytest.approx(4.0)
        assert st.iterations == 40
        assert (st.frame_start, st.frame_end) == (10, 90)


# ---------------------------------------------------------------------------
# 3. refine_soft_region (add/remove/bounds/mirror L/R/rebuild/slot pruning)
# ---------------------------------------------------------------------------


def test_refine_soft_region_mirror_bounds_and_slot_replacement(addon, monkeypatch):
    api = addon.api
    body, coords = _make_symmetric_body()
    foreign_body = SimpleNamespace(name="OtherBody", type="MESH", vertex_groups=body.vertex_groups, data=body.data)

    cage_bust_l = SimpleNamespace(name="NeDO_Cage_Bust_L", data=None)
    cage_bust_r = SimpleNamespace(name="NeDO_Cage_Bust_R", data=None)
    cage_glute_l = SimpleNamespace(name="NeDO_Cage_Glutes_L", data=None)
    cage_foreign = SimpleNamespace(name="NeDO_Cage_Foreign_Bust_L", data=None)

    slots = _SlotList(
        [
            SimpleNamespace(
                cage_obj=cage_foreign,
                target_body_obj=foreign_body,
                target_vgroup="NeDO_Soft_Bust_L",
                young_modulus_kpa=15.0,
                young_modulus=15000.0,
            ),
            SimpleNamespace(
                cage_obj=cage_bust_l,
                target_body_obj=body,
                target_vgroup="NeDO_Soft_Bust_L",
                young_modulus_kpa=4.5,
                young_modulus=4500.0,
                tissue_preset="ANATOMICAL_LAYERED",
                tissue_surface_softness=0.70,
                tissue_core_firmness=0.50,
                tissue_upper_support=0.40,
                gravity_scale=0.9,
                pin_attachment_mode="TRIANGLE",
            ),
            SimpleNamespace(
                cage_obj=cage_bust_r,
                target_body_obj=body,
                target_vgroup="NeDO_Soft_Bust_R",
                young_modulus_kpa=4.5,
                young_modulus=4500.0,
                tissue_preset="ANATOMICAL_LAYERED",
                tissue_surface_softness=0.70,
                tissue_core_firmness=0.50,
                tissue_upper_support=0.40,
                gravity_scale=0.9,
                pin_attachment_mode="TRIANGLE",
            ),
            SimpleNamespace(
                cage_obj=cage_glute_l,
                target_body_obj=body,
                target_vgroup="NeDO_Soft_Glutes_L",
                young_modulus_kpa=8.0,
                young_modulus=8000.0,
            ),
        ]
    )
    st = _make_settings(body_object=body, soft_items=slots, soft_active_index=3, auto_cage_young_kpa=8.0)
    ctx = _make_ctx(st)

    # Stub _select_verts_from_bounds against synthetic coords
    def _fake_bounds(_ctx, _b, bdict):
        if "min" in bdict and "max" in bdict:
            lo = np.asarray(bdict["min"], dtype=np.float64)
            hi = np.asarray(bdict["max"], dtype=np.float64)
            mask = np.all((coords >= lo[None, :]) & (coords <= hi[None, :]), axis=1)
            return [int(i) for i in np.flatnonzero(mask)]
        c = np.asarray(bdict["center"], dtype=np.float64)
        r = float(bdict["radius"])
        mask = np.linalg.norm(coords - c[None, :], axis=1) <= r
        return [int(i) for i in np.flatnonzero(mask)]

    monkeypatch.setattr(api, "_select_verts_from_bounds", _fake_bounds)
    monkeypatch.setattr(api, "ensure_object_mode", lambda _ctx, _objs: None)

    # (a) Dry-run with add_vert_indices (left only #44), add_bounds (6-float AABB selecting left #46),
    #     remove_vert_indices (#0), and mirror_lr=True -> must mirror #44 -> #45 and #46 -> #47!
    dry = api.refine_soft_region(
        "Bust",
        add_vert_indices=[44],
        add_bounds=[0.105, 0.115, -0.065, -0.055, 1.145, 1.155],
        remove_vert_indices=[0],
        mirror_lr=True,
        rebuild=False,
        context=ctx,
    )
    assert dry["ok"] is True
    assert dry["region_family"] == "Bust"
    assert dry["before_verts"] == 32
    sel_set = set(dry["selected_vert_indices"])
    assert {44, 45, 46, 47}.issubset(sel_set)
    # Vertex 0 was removed, but vertex 16 (its mirror) was still selected, so mirror_lr=True restores #0!
    assert 0 in sel_set and 16 in sel_set
    assert dry["after_verts"] == 36
    assert dry["cages"] == [] and dry["replaced_slots"] == 0

    # (b) List of bounds for remove_bounds without mirror removes cleanly
    dry_rem = api.refine_soft_region(
        "Bust",
        remove_bounds=[
            {"center": [0.04, -0.10, 1.12], "radius": 0.002},
            [-0.045, -0.035, -0.105, -0.095, 1.115, 1.125],
        ],
        mirror_lr=False,
        rebuild=False,
        context=ctx,
    )
    assert dry_rem["before_verts"] == 32
    assert dry_rem["after_verts"] == 30
    assert 0 not in dry_rem["selected_vert_indices"] and 16 not in dry_rem["selected_vert_indices"]

    # (c) rebuild=True calls build_soft_region_from_vertices with feather_rings=4, prunes old Bust slots,
    #     preserves Glutes & foreign slot, preserves existing Bust kPa/tissue when young_kpa=None!
    captured = {}

    def _fake_build(_ctx, s, vert_indices, *, region_name, auto_split_lr, feather_rings, young_kpa):
        captured["verts"] = list(vert_indices)
        captured["region_name"] = region_name
        captured["feather_rings"] = feather_rings
        captured["young_kpa"] = young_kpa
        new_l = SimpleNamespace(name="NeDO_Cage_NeDO_Sel_Bust_L", data=None)
        new_r = SimpleNamespace(name="NeDO_Cage_NeDO_Sel_Bust_R", data=None)
        for cobj, vg in ((new_l, "NeDO_Soft_NeDO_Sel_Bust_L"), (new_r, "NeDO_Soft_NeDO_Sel_Bust_R")):
            s.soft_items.append(
                SimpleNamespace(
                    cage_obj=cobj,
                    target_body_obj=body,
                    target_vgroup=vg,
                    young_modulus_kpa=8.0,
                    young_modulus=8000.0,
                    tissue_preset="UNIFORM",
                    tissue_surface_softness=0.60,
                    tissue_core_firmness=0.55,
                    tissue_upper_support=0.35,
                    gravity_scale=1.0,
                    pin_attachment_mode="AUTO",
                )
            )
        return {"cages": [{"name": new_l.name}, {"name": new_r.name}]}

    monkeypatch.setattr(api, "build_soft_region_from_vertices", _fake_build)

    rebuilt = api.refine_soft_region("Bust", add_vert_indices=[44], mirror_lr=True, rebuild=True, context=ctx)
    assert rebuilt["ok"] is True
    assert captured["region_name"] == "Bust"
    assert captured["feather_rings"] == 4
    assert captured["young_kpa"] == pytest.approx(4.5)
    assert {44, 45}.issubset(set(captured["verts"]))
    assert rebuilt["replaced_slots"] == 2
    assert len(rebuilt["cages"]) == 2
    remaining_names = [it.cage_obj.name for it in st.soft_items]
    assert "NeDO_Cage_Bust_L" not in remaining_names
    assert "NeDO_Cage_Bust_R" not in remaining_names
    assert "NeDO_Cage_Glutes_L" in remaining_names
    assert "NeDO_Cage_Foreign_Bust_L" in remaining_names
    assert "NeDO_Cage_NeDO_Sel_Bust_L" in remaining_names
    assert "NeDO_Cage_NeDO_Sel_Bust_R" in remaining_names
    # Preserved tissue & kPa on new Bust slots, and global auto_cage_young_kpa stayed 8.0
    new_slot = next(it for it in st.soft_items if it.cage_obj.name == "NeDO_Cage_NeDO_Sel_Bust_L")
    assert new_slot.young_modulus_kpa == pytest.approx(4.5)
    assert new_slot.tissue_preset == "ANATOMICAL_LAYERED"
    assert new_slot.gravity_scale == pytest.approx(0.9)
    assert st.auto_cage_young_kpa == pytest.approx(8.0)
    assert api.get_last_report(ctx)["op"] == "api.refine_soft_region"

    # (d) Validation errors store ok=False
    with pytest.raises(ValueError, match="matching 'Arms'"):
        api.refine_soft_region("Arms", context=ctx)
    assert api.get_last_report(ctx)["ok"] is False

    with pytest.raises(ValueError, match="min <= max"):
        api.refine_soft_region("Glutes", add_bounds=[1.0, 0.0, 0.0, 1.0, 0.0, 1.0], rebuild=False, context=ctx)
    assert api.get_last_report(ctx)["ok"] is False

    with pytest.raises(ValueError, match="add_vert_indices"):
        api.refine_soft_region("Glutes", add_vert_indices=[9999], rebuild=False, context=ctx)


# ---------------------------------------------------------------------------
# 4. enter_manual_selection / exit_manual_selection
# ---------------------------------------------------------------------------


def test_enter_and_exit_manual_selection_wrappers(addon, monkeypatch):
    api = addon.api
    body, _ = _make_symmetric_body()
    st = _make_settings(body_object=body)
    ctx = _make_ctx(st)

    calls = []

    def _load_soft(region_family=""):
        calls.append(("load_soft_selection", region_family))
        body.mode = "EDIT"
        st.body_edit_purpose = "SOFT_REFINE"
        st.selection_region_name = region_family or "Bust"
        return {"FINISHED"}

    def _toggle_edit(clear_selection=False, purpose=""):
        calls.append(("toggle_body_edit_mode", clear_selection, purpose))
        body.mode = "EDIT"
        st.body_edit_purpose = purpose
        return {"FINISHED"}

    def _set_brush(mode="ADD"):
        calls.append(("set_selection_brush", mode))
        return {"FINISHED"}

    def _build_sel():
        calls.append(("build_soft_from_selection",))
        body.mode = "OBJECT"
        st.body_edit_purpose = "NONE"
        st.last_report_json = json.dumps({"op": "nedo.build_soft_from_selection", "ok": True, "cages": [{"name": "C1"}]})
        return {"FINISHED"}

    def _cancel_edit():
        calls.append(("cancel_body_edit",))
        body.mode = "OBJECT"
        st.body_edit_purpose = "NONE"
        return {"FINISHED"}

    def _set_col(action="INCLUDE"):
        calls.append(("set_collider_from_selection", action))
        body.mode = "OBJECT"
        st.body_edit_purpose = "NONE"
        st.last_report_json = json.dumps({"op": "nedo.set_collider_from_selection", "ok": True, "action": action})
        return {"FINISHED"}

    api.bpy.ops.nedo.load_soft_selection.side_effect = _load_soft
    api.bpy.ops.nedo.toggle_body_edit_mode.side_effect = _toggle_edit
    api.bpy.ops.nedo.set_selection_brush.side_effect = _set_brush
    api.bpy.ops.nedo.build_soft_from_selection.side_effect = _build_sel
    api.bpy.ops.nedo.cancel_body_edit.side_effect = _cancel_edit
    api.bpy.ops.nedo.set_collider_from_selection.side_effect = _set_col
    monkeypatch.setattr(api, "_read_edit_or_obj_selection", lambda _b: [1, 2, 3, 4])

    r_ent = api.enter_manual_selection("SOFT_REFINE", region_family="Bust", brush_mode="SUB", brush_radius=50, context=ctx)
    assert r_ent["ok"] is True
    assert r_ent["purpose"] == "SOFT_REFINE"
    assert r_ent["brush_mode"] == "SUB"
    assert r_ent["brush_radius"] == 50
    assert r_ent["selected_verts"] == 4
    assert calls[:2] == [("load_soft_selection", "Bust"), ("set_selection_brush", "SUB")]

    r_apply = api.exit_manual_selection(apply=True, context=ctx)
    assert r_apply["ok"] is True
    assert r_apply["applied"] is True
    assert r_apply["mode"] == "OBJECT"
    assert r_apply["result"]["cages"] == [{"name": "C1"}]

    r_col = api.enter_manual_selection("COLLIDER", clear_selection=True, brush_mode="ADD", brush_radius=35, context=ctx)
    assert r_col["ok"] is True and r_col["purpose"] == "COLLIDER"
    r_col_apply = api.exit_manual_selection(apply=True, context=ctx)
    assert r_col_apply["ok"] is True and r_col_apply["result"]["action"] == "INCLUDE"

    r_cancel = api.exit_manual_selection(apply=False, context=ctx)
    assert r_cancel["ok"] is True and r_cancel["applied"] is False

    # Validation errors
    with pytest.raises(ValueError, match="purpose"):
        api.enter_manual_selection("INVALID_PURPOSE", context=ctx)
    assert api.get_last_report(ctx)["ok"] is False

    with pytest.raises(ValueError, match="brush_radius"):
        api.enter_manual_selection("SOFT_NEW", brush_radius=999, context=ctx)


# ---------------------------------------------------------------------------
# 5. set_helper_visibility
# ---------------------------------------------------------------------------


def test_set_helper_visibility_independent_and_query(addon, monkeypatch):
    api = addon.api
    et = addon.express_tools
    vis_map = {"Cage_L": False, "Cage_R": False, "Body_Proxy": True}

    c_l = SimpleNamespace(name="Cage_L")
    c_r = SimpleNamespace(name="Cage_R")
    proxy = SimpleNamespace(name="Body_Proxy")
    st = _make_settings(
        proxy_collider=proxy,
        soft_items=_SlotList([SimpleNamespace(cage_obj=c_l), SimpleNamespace(cage_obj=c_r)]),
    )
    ctx = _make_ctx(st)

    monkeypatch.setattr(et, "is_helper_visible", lambda _ctx, obj: bool(vis_map.get(obj.name, False)) if obj else False)
    monkeypatch.setattr(et, "show_helper_wireframe", lambda _ctx, obj, role="AUTO": vis_map.__setitem__(obj.name, True))
    monkeypatch.setattr(et, "hide_helper_keep_depsgraph", lambda _ctx, obj: vis_map.__setitem__(obj.name, False))

    q = api.set_helper_visibility(context=ctx)
    assert q["ok"] is True
    assert q["soft_cages_visible"] is False and q["proxy_visible"] is True
    assert q["count_soft"] == 2 and q["has_proxy"] is True

    r1 = api.set_helper_visibility(soft_cages=True, proxy=False, context=ctx)
    assert r1["ok"] is True
    assert r1["soft_cages_visible"] is True and r1["proxy_visible"] is False
    assert api.get_last_report(ctx)["op"] == "api.set_helper_visibility"

    with pytest.raises(ValueError, match="soft_cages"):
        api.set_helper_visibility(soft_cages="yes", context=ctx)  # type: ignore[arg-type]
    assert api.get_last_report(ctx)["ok"] is False


# ---------------------------------------------------------------------------
# 6. run_preflight & fix_all_preflight_issues
# ---------------------------------------------------------------------------


def test_run_preflight_restores_deep_flag_and_fix_all_terminates(addon, monkeypatch):
    api = addon.api
    PreflightIssue = addon.exporter.PreflightIssue
    st = _make_settings(deep_preflight=False)
    ctx = _make_ctx(st)

    # (a) run_preflight temporarily sets deep_preflight=True and restores False in finally
    seen_deep = []

    def _fake_preflight(_ctx, s, *, deep=False):
        seen_deep.append((deep, s.deep_preflight))
        return [
            PreflightIssue(code="WARN_A", severity="warning", message="Mild warning", target="Body"),
        ]

    monkeypatch.setattr(api, "run_preflight_structured", _fake_preflight)
    res_pf = api.run_preflight(deep=True, context=ctx)
    assert res_pf["ok"] is True
    assert seen_deep == [(True, True)]
    assert st.deep_preflight is False
    assert res_pf["warnings"] == ["Mild warning"]
    assert res_pf["issues"][0]["code"] == "WARN_A"
    assert res_pf["issues"][0]["can_auto_fix"] is False
    assert api.get_last_report(ctx)["op"] == "api.run_preflight"

    # Restores deep_preflight even on exception
    def _boom(_ctx, s, *, deep=False):
        assert s.deep_preflight is True
        raise RuntimeError("boom")

    monkeypatch.setattr(api, "run_preflight_structured", _boom)
    with pytest.raises(RuntimeError, match="boom"):
        api.run_preflight(deep=True, context=ctx)
    assert st.deep_preflight is False
    assert api.get_last_report(ctx)["ok"] is False

    # (b) fix_all_preflight_issues resolves chain A -> B cleanly
    state = {"issues": [
        PreflightIssue(code="ERR_A", severity="error", message="A", target="M1", fix_op="nedo.fix_preflight_issue"),
        PreflightIssue(code="WARN_NOFIX", severity="warning", message="W", target="Body"),
    ]}

    def _pf_chain(_ctx, _s, *, deep=False):
        return list(state["issues"])

    def _fix_chain(_ctx, _s, code, *, target=""):
        if code == "ERR_A":
            state["issues"] = [
                PreflightIssue(code="ERR_B", severity="error", message="B", target="M2", fix_op="nedo.fix_preflight_issue"),
                PreflightIssue(code="WARN_NOFIX", severity="warning", message="W", target="Body"),
            ]
            return {"ok": True, "fix": {"step": "A"}, "preflight_ok": False, "issues": [i.to_dict() for i in state["issues"]]}
        if code == "ERR_B":
            state["issues"] = [PreflightIssue(code="WARN_NOFIX", severity="warning", message="W", target="Body")]
            return {"ok": True, "fix": {"step": "B"}, "preflight_ok": True, "issues": [i.to_dict() for i in state["issues"]]}
        return {"ok": False, "error": "unexpected", "issues": []}

    monkeypatch.setattr(api, "run_preflight_structured", _pf_chain)
    monkeypatch.setattr(addon.express_tools, "run_preflight_fix_and_recheck", _fix_chain)

    r_all = api.fix_all_preflight_issues(context=ctx)
    assert r_all["ok"] is True
    assert r_all["preflight_ok"] is True
    assert [f["code"] for f in r_all["fixed"]] == ["ERR_A", "ERR_B"]
    assert r_all["failed"] == []
    assert [it["code"] for it in r_all["remaining_issues"]] == ["WARN_NOFIX"]

    # (c) Failing fix + stuck ok=True fix NEVER loop infinitely, and remaining_issues stay intact!
    fix_calls = []
    stuck_issues = [
        PreflightIssue(code="ERR_FAIL", severity="error", message="Cannot fix", target="T1", fix_op="nedo.fix_preflight_issue"),
        PreflightIssue(code="ERR_STUCK", severity="error", message="Stuck", target="T2", fix_op="nedo.fix_preflight_issue"),
    ]

    def _pf_stuck(_ctx, _s, *, deep=False):
        return list(stuck_issues)

    def _fix_stuck(_ctx, _s, code, *, target=""):
        fix_calls.append((code, target))
        if code == "ERR_FAIL":
            # Mimics express_tools.run_preflight_fix_and_recheck returning issues=[] on error
            return {"ok": False, "error": "stale target", "issues": []}
        # Returns ok=True yet fails to clear ERR_STUCK
        return {"ok": True, "fix": {"noop": True}, "preflight_ok": False, "issues": [i.to_dict() for i in stuck_issues]}

    monkeypatch.setattr(api, "run_preflight_structured", _pf_stuck)
    monkeypatch.setattr(addon.express_tools, "run_preflight_fix_and_recheck", _fix_stuck)

    r_stuck = api.fix_all_preflight_issues(max_fixes=10, context=ctx)
    assert fix_calls == [("ERR_FAIL", "T1"), ("ERR_STUCK", "T2")]
    assert r_stuck["ok"] is False
    assert r_stuck["preflight_ok"] is False
    assert isinstance(r_stuck["summary"], str) and "FAILED" in r_stuck["summary"]
    assert r_stuck["fixed"] == []
    assert [f["code"] for f in r_stuck["failed"]] == ["ERR_FAIL", "ERR_STUCK"]
    assert "persisted" in r_stuck["failed"][1]["error"].lower()
    assert len(r_stuck["remaining_issues"]) == 2

    with pytest.raises(ValueError, match="max_fixes"):
        api.fix_all_preflight_issues(max_fixes=0, context=ctx)


# ---------------------------------------------------------------------------
# 7. soft_body_only
# ---------------------------------------------------------------------------


def test_soft_body_only_clears_clothes_non_destructively(addon):
    api = addon.api
    dress = SimpleNamespace(name="Dress", type="MESH")
    skirt = SimpleNamespace(name="Skirt", type="MESH")
    st = _make_settings(
        cloth_items=_SlotList([SimpleNamespace(obj=dress), SimpleNamespace(obj=skirt)]),
        cross_stitch_items=_SlotList([SimpleNamespace(cloth_a_index=0, cloth_b_index=1)]),
        soft_items=_SlotList([SimpleNamespace(cage_obj=SimpleNamespace(name="Cage_L"))]),
        cloth_active_index=1,
        cross_stitch_active_index=1,
    )
    ctx = _make_ctx(st)

    res = api.soft_body_only(context=ctx)
    assert res["ok"] is True
    assert res["cleared_count"] == 2
    assert res["soft_count"] == 1
    assert len(st.cloth_items) == 0
    assert len(st.cross_stitch_items) == 0
    assert st.cloth_active_index == 0 and st.cross_stitch_active_index == 0
    assert dress.name == "Dress" and skirt.name == "Skirt"  # scene meshes untouched
    assert api.get_last_report(ctx)["op"] == "api.soft_body_only"


# ---------------------------------------------------------------------------
# 8. check_environment (targets + no secret leaks)
# ---------------------------------------------------------------------------


def test_check_environment_targets_and_no_secret_leaks(addon, monkeypatch):
    api = addon.api
    st = _make_settings()
    ctx = _make_ctx(st)

    secret_val = "SUPER_SECRET_BEARER_TOKEN_987654"
    fake_prefs = SimpleNamespace(
        api_token=secret_val,
        amd_opencl_enabled=True,
        amd_opencl_python_path="C:/opt/ocl/python.exe",
        amd_opencl_config_path="C:/opt/ocl/runtime.json",
        local_device="AMD_OPENCL",
    )
    ocl_status = SimpleNamespace(ready=False, state="unchecked", message="Check AMD OpenCL Preview before submitting.")

    gpudock_mod = importlib.import_module(f"{addon.__name__}.gpudock_client")
    ocl_mod = importlib.import_module(f"{addon.__name__}.amd_opencl_client")

    monkeypatch.setattr(addon.properties, "get_addon_preferences", lambda _c=None: fake_prefs)
    monkeypatch.setattr(ocl_mod, "opencl_status", lambda _p: ocl_status)
    monkeypatch.setattr(ocl_mod, "selected_local_device", lambda _p: "AMD_OPENCL")
    monkeypatch.setattr(gpudock_mod, "resolve_local_python", lambda _c=None: "python.exe")
    monkeypatch.setattr(
        gpudock_mod,
        "probe_local_env",
        lambda _c=None: (
            False,
            "No NVIDIA CUDA GPU detected",
            {
                "ok": False,
                "cuda_available": False,
                "solver_mode": "cuda_unavailable",
                "api_token": secret_val,
                "nested": {"cookie": secret_val, "safe": "ok"},
            },
        ),
    )
    monkeypatch.setattr(gpudock_mod, "resolve_gpudock_python", lambda _c=None: "gpudock_py.exe")
    monkeypatch.setattr(gpudock_mod, "resolve_nedo_repo_dir", lambda _c=None: "/repo")
    monkeypatch.setattr(
        gpudock_mod,
        "check_gpudock_status",
        lambda _c=None, timeout=15.0: {"ok": True, "message": "Colab ready", "auth_token": secret_val},
    )
    monkeypatch.setattr(
        api,
        "check_live_preview_env",
        lambda context=None: {"ok": True, "message": "D3D12 ready", "secret_key": secret_val},
    )

    # Single target: AMD_OPENCL (strictly read-only, no subprocess)
    r_amd = api.check_environment(target="AMD_OPENCL", context=ctx)
    assert r_amd["ok"] is True
    assert r_amd["ready"] is False
    amd_info = r_amd["results"]["AMD_OPENCL"]
    assert amd_info["enabled"] is True
    assert amd_info["configured"] is True
    assert amd_info["verified"] is False
    assert amd_info["state"] == "unchecked"

    # Full ALL probe + secret leak audit
    r_all = api.check_environment(target="ALL", context=ctx)
    assert r_all["ok"] is True
    assert r_all["ready"] is True  # LIVE_PREVIEW & GPUDOCK ready
    assert set(r_all["results"].keys()) == {"LOCAL_CUDA", "LIVE_PREVIEW", "GPUDOCK", "AMD_OPENCL"}
    assert r_all["results"]["LOCAL_CUDA"]["ready"] is False
    assert r_all["results"]["LOCAL_CUDA"]["info"]["nested"] == {"safe": "ok"}

    serialized = json.dumps(r_all) + st.last_report_json
    assert secret_val not in serialized
    for forbidden_key in ("api_token", "auth_token", "secret_key", "cookie"):
        assert forbidden_key not in serialized

    with pytest.raises(ValueError, match="target"):
        api.check_environment(target="QUANTUM_GPU", context=ctx)
    assert api.get_last_report(ctx)["ok"] is False


# ---------------------------------------------------------------------------
# 9. inspect_soft_cage_diagnostics
# ---------------------------------------------------------------------------


def test_inspect_soft_cage_diagnostics_pairing_and_filtering(addon, monkeypatch):
    api = addon.api
    body, _ = _make_symmetric_body()
    c_l = SimpleNamespace(name="NeDO_Cage_Bust_L")
    c_r = SimpleNamespace(name="NeDO_Cage_Bust_R")
    c_abd = SimpleNamespace(name="NeDO_Cage_Abdomen")

    slots = _SlotList(
        [
            SimpleNamespace(cage_obj=c_l, target_body_obj=body, target_vgroup="NeDO_Soft_Bust_L"),
            SimpleNamespace(cage_obj=c_r, target_body_obj=body, target_vgroup="NeDO_Soft_Bust_R"),
            SimpleNamespace(cage_obj=c_abd, target_body_obj=body, target_vgroup="NeDO_Soft_Abdomen"),
        ]
    )
    st = _make_settings(body_object=body, soft_items=slots)
    ctx = _make_ctx(st)

    calls = []

    def _fake_diag(body_obj, cage_obj, target_vgroup, *, partner_cage=None):
        calls.append((cage_obj.name, target_vgroup, partner_cage.name if partner_cage else None))
        out = {
            "cage_name": cage_obj.name,
            "verts": 500,
            "faces": 996,
            "watertight": True,
            "outer_front_pin_count": 0,
            "max_skin_outside_mm": 0.0,
            "max_1ring_weight_jump": 0.18,
        }
        if partner_cage is not None:
            out["mirror_symmetry_max_mm"] = 0.0
            out["mirror_symmetry_mean_mm"] = 0.0
            out["min_inter_cage_gap_mm"] = 3.6
        return out

    monkeypatch.setattr(addon.soft_cage_builder, "inspect_cage_geometry_diagnostics", _fake_diag, raising=False)

    res_all = api.inspect_soft_cage_diagnostics(context=ctx)
    assert res_all["ok"] is True
    assert res_all["count"] == 3
    assert calls == [
        ("NeDO_Cage_Bust_L", "NeDO_Soft_Bust_L", "NeDO_Cage_Bust_R"),
        ("NeDO_Cage_Bust_R", "NeDO_Soft_Bust_R", "NeDO_Cage_Bust_L"),
        ("NeDO_Cage_Abdomen", "NeDO_Soft_Abdomen", None),
    ]
    assert res_all["summary"]["all_watertight"] is True
    assert res_all["summary"]["max_outer_front_pin_count"] == 0
    assert res_all["summary"]["max_skin_outside_mm"] == 0.0
    assert res_all["summary"]["max_mirror_symmetry_mm"] == 0.0
    assert api.get_last_report(ctx)["op"] == "api.inspect_soft_cage_diagnostics"

    calls.clear()
    res_one = api.inspect_soft_cage_diagnostics("NeDO_Cage_Bust_L", context=ctx)
    assert res_one["ok"] is True and res_one["count"] == 1
    assert calls == [("NeDO_Cage_Bust_L", "NeDO_Soft_Bust_L", "NeDO_Cage_Bust_R")]

    with pytest.raises(ValueError, match="not registered"):
        api.inspect_soft_cage_diagnostics("MissingCage", context=ctx)
    assert api.get_last_report(ctx)["ok"] is False


# ---------------------------------------------------------------------------
# 10. Enriched get_status + positional apply_test_motion
# ---------------------------------------------------------------------------


def test_get_status_enriched_schema_and_positional_test_motion(addon, monkeypatch):
    api = addon.api
    body, _ = _make_symmetric_body()
    body.mode = "EDIT"
    proxy = SimpleNamespace(name="RoastDuck_Body_NeDO_Proxy")
    cage_l = SimpleNamespace(name="NeDO_Cage_Bust_L")
    dress = SimpleNamespace(name="DressMesh")

    st = _make_settings(
        body_object=body,
        proxy_collider=proxy,
        body_edit_purpose="SOFT_REFINE",
        last_preflight_ok=True,
        last_preflight_summary="OK (1 warning(s))",
        last_preflight_issues_json=json.dumps([{"code": "WARN_X", "severity": "warning", "message": "ok"}]),
        soft_items=_SlotList(
            [
                SimpleNamespace(
                    cage_obj=cage_l,
                    target_body_obj=body,
                    target_vgroup="NeDO_Soft_Bust_L",
                    preset="SOFT_4KPA",
                    young_modulus_kpa=4.0,
                    young_modulus=4000.0,
                    density=950.0,
                    gravity_scale=1.0,
                    pin_attachment_mode="AUTO",
                    tissue_preset="NATURAL_SOFT",
                    tissue_surface_softness=0.60,
                    tissue_core_firmness=0.55,
                    tissue_upper_support=0.35,
                )
            ]
        ),
        cloth_items=_SlotList(
            [
                SimpleNamespace(
                    obj=dress,
                    preset="SILK",
                    pin_vgroup="NeDO_AutoPin",
                    express_garment_type="TOP_STRAPS",
                )
            ]
        ),
    )
    ctx = _make_ctx(st)
    monkeypatch.setattr(addon.express_tools, "is_helper_visible", lambda _c, o: o is cage_l)

    status = api.get_status(ctx)
    assert status["ok"] is True
    assert status["op"] == "api.get_status"
    # Backwards-compatible legacy keys
    for key in (
        "active_job_id",
        "status_text",
        "progress",
        "is_running",
        "execution_mode",
        "frame_range",
        "last_preflight_ok",
        "last_preflight_summary",
        "auto_cage_tissue_preset",
        "soft_items",
    ):
        assert key in status
    # Enriched LLM parity keys
    assert status["body_object"] == "RoastDuck_Body"
    assert status["proxy_collider"] == "RoastDuck_Body_NeDO_Proxy"
    assert status["cloth_items"] == [
        {"name": "DressMesh", "preset": "SILK", "pin_vgroup": "NeDO_AutoPin", "garment_type": "TOP_STRAPS"}
    ]
    assert status["soft_families"] == ["Bust"]
    assert status["body_edit_mode"] is True
    assert status["body_edit_purpose"] == "SOFT_REFINE"
    assert status["helper_visibility"] == {
        "soft_cages_visible": True,
        "proxy_visible": False,
        "count_soft": 1,
        "has_proxy": True,
    }
    assert status["preflight_issues"] == [{"code": "WARN_X", "severity": "warning", "message": "ok"}]

    # Positional preset support on apply_test_motion("TWIST")
    monkeypatch.setattr(
        addon.express_tools,
        "apply_test_motion",
        lambda _c, _b, *, preset, frame_start, frame_end: {
            "ok": True,
            "preset": preset,
            "frame_range": [frame_start, frame_end],
        },
    )
    tm = api.apply_test_motion("TWIST", frame_start=1, frame_end=60, context=ctx)
    assert tm["ok"] is True and tm["preset"] == "TWIST"
    assert (st.frame_start, st.frame_end) == (1, 60)


def test_refine_edge_cases_blank_family_shrink_and_offcenter_mirror(addon, monkeypatch):
    """Verify blank region_family active-slot resolution, <35% shrink pruning, off-center X mirror, and VERT_INDICES."""
    api = addon.api
    body, coords = _make_symmetric_body()

    # Shift body off-center to X=+5.0 to verify adaptive bbox-center mirroring
    shifted_verts = [
        SimpleNamespace(index=v.index, co=(v.co[0] + 5.0, v.co[1], v.co[2]), groups=v.groups, select=False)
        for v in body.data.vertices
    ]
    shifted_mesh = SimpleNamespace(vertices=shifted_verts, edges=body.data.edges, polygons=[])
    mirrored = api._mirror_vert_indices_x(shifted_mesh, {44, 46})
    assert mirrored == {44, 45, 46, 47}

    # Blank region_family uses soft_active_index (slot 0 = Bust), and shrinking removes old Bust slots while keeping Glutes
    cage_bust_l = SimpleNamespace(name="NeDO_Cage_Bust_L", data=None)
    cage_bust_r = SimpleNamespace(name="NeDO_Cage_Bust_R", data=None)
    cage_glute_l = SimpleNamespace(name="NeDO_Cage_Glutes_L", data=None)
    slots = _SlotList(
        [
            SimpleNamespace(
                cage_obj=cage_bust_l,
                target_body_obj=body,
                target_vgroup="NeDO_Soft_Bust_L",
                young_modulus_kpa=6.0,
                young_modulus=6000.0,
            ),
            SimpleNamespace(
                cage_obj=cage_bust_r,
                target_body_obj=body,
                target_vgroup="NeDO_Soft_Bust_R",
                young_modulus_kpa=6.0,
                young_modulus=6000.0,
            ),
            SimpleNamespace(
                cage_obj=cage_glute_l,
                target_body_obj=body,
                target_vgroup="NeDO_Soft_Glutes_L",
                young_modulus_kpa=8.0,
                young_modulus=8000.0,
            ),
        ]
    )
    st = _make_settings(body_object=body, soft_items=slots, soft_active_index=0)
    ctx = _make_ctx(st)
    monkeypatch.setattr(api, "ensure_object_mode", lambda _ctx, _objs: None)

    def _fake_build_small(_ctx, s, vert_indices, *, region_name, auto_split_lr, feather_rings, young_kpa):
        c_new = SimpleNamespace(name="NeDO_Cage_NeDO_Sel_Bust", data=None)
        s.soft_items.append(
            SimpleNamespace(
                cage_obj=c_new,
                target_body_obj=body,
                target_vgroup="NeDO_Soft_NeDO_Sel_Bust",
                young_modulus_kpa=young_kpa or 6.0,
                young_modulus=(young_kpa or 6.0) * 1000.0,
            )
        )
        return {"cages": [{"name": c_new.name}]}

    monkeypatch.setattr(api, "build_soft_region_from_vertices", _fake_build_small)

    # Remove entire Right Bust (16..31) + 4 verts of Left Bust -> leaves 12 verts (0% overlap with Bust_R)
    res_shrink = api.refine_soft_region(
        "",
        remove_vert_indices=list(range(16, 32)) + [0, 1, 2, 3],
        mirror_lr=False,
        rebuild=True,
        young_kpa=3.5,
        context=ctx,
    )
    assert res_shrink["ok"] is True
    assert res_shrink["region_family"] == "Bust"
    assert res_shrink["after_verts"] == 12
    assert res_shrink["replaced_slots"] == 2
    assert [it.cage_obj.name for it in st.soft_items] == ["NeDO_Cage_Glutes_L", "NeDO_Cage_NeDO_Sel_Bust"]

    # build_soft_region supports mode="VERT_INDICES" + feather_rings and rejects NaN young_kpa
    captured_bsr = {}

    def _fake_bsr(_ctx, _s, idxs, **kw):
        captured_bsr["idxs"] = list(idxs)
        captured_bsr["kw"] = kw
        return {"cages": []}

    monkeypatch.setattr(api, "build_soft_region_from_vertices", _fake_bsr)
    r_vi = api.build_soft_region(mode="VERT_INDICES", vert_indices=list(range(12)), feather_rings=4, context=ctx)
    assert r_vi["ok"] is True
    assert captured_bsr["idxs"] == list(range(12))
    assert captured_bsr["kw"]["feather_rings"] == 4

    with pytest.raises(ValueError, match="young_kpa"):
        api.build_soft_region(mode="VERT_INDICES", vert_indices=list(range(12)), young_kpa=float("nan"), context=ctx)

    # inspect_scene returns ok=True and updates get_last_report
    empty_ctx = _make_ctx(_make_settings(), objects=[])
    insp = api.inspect_scene(empty_ctx)
    assert insp["ok"] is True and insp["op"] == "api.inspect_scene"
    assert api.get_last_report(empty_ctx)["op"] == "api.inspect_scene"


def test_astra_p1_regressions_refinement_redaction_rollback_and_validation(addon, monkeypatch):
    """Regression suite covering Astra Round-1 P1-01, P1-02, P1-03, P1-04, P1-08, P1-09, P1-13."""
    api = addon.api
    body, coords = _make_symmetric_body()

    def _fake_bounds(_ctx, _b, bdict):
        if "min" in bdict and "max" in bdict:
            lo = np.asarray(bdict["min"], dtype=np.float64)
            hi = np.asarray(bdict["max"], dtype=np.float64)
            mask = np.all((coords >= lo[None, :]) & (coords <= hi[None, :]), axis=1)
            return [int(i) for i in np.flatnonzero(mask)]
        c = np.asarray(bdict["center"], dtype=np.float64)
        r = float(bdict["radius"])
        mask = np.linalg.norm(coords - c[None, :], axis=1) <= r
        return [int(i) for i in np.flatnonzero(mask)]

    monkeypatch.setattr(api, "_select_verts_from_bounds", _fake_bounds)

    # --- P1-01 + P1-02 + P1-03: unrelated family preservation, empty-build guard, asymmetric L/R + density ---
    cage_bust_l = SimpleNamespace(name="NeDO_Cage_Bust_L", data=SimpleNamespace(users=0))
    cage_bust_r = SimpleNamespace(name="NeDO_Cage_Bust_R", data=SimpleNamespace(users=0))
    cage_glute_l = SimpleNamespace(name="NeDO_Cage_Glutes_L", data=SimpleNamespace(users=0))
    removed_objs = []
    api.bpy.data.objects.remove.side_effect = lambda obj, do_unlink=True: removed_objs.append(obj.name)

    slots = _SlotList(
        [
            SimpleNamespace(
                cage_obj=cage_bust_l,
                target_body_obj=body,
                target_vgroup="NeDO_Soft_Bust_L",
                young_modulus_kpa=3.5,
                young_modulus=3500.0,
                density=920.0,
                tissue_preset="NATURAL_SOFT",
                tissue_surface_softness=0.72,
                tissue_core_firmness=0.48,
                tissue_upper_support=0.31,
                gravity_scale=0.85,
                pin_attachment_mode="TRIANGLE",
            ),
            SimpleNamespace(
                cage_obj=cage_bust_r,
                target_body_obj=body,
                target_vgroup="NeDO_Soft_Bust_R",
                young_modulus_kpa=5.5,
                young_modulus=5500.0,
                density=1010.0,
                tissue_preset="ATHLETIC_FIRM",
                tissue_surface_softness=0.42,
                tissue_core_firmness=0.78,
                tissue_upper_support=0.62,
                gravity_scale=0.95,
                pin_attachment_mode="RIGID_KABSCH",
            ),
            SimpleNamespace(
                cage_obj=cage_glute_l,
                target_body_obj=body,
                target_vgroup="NeDO_Soft_Glutes_L",
                young_modulus_kpa=9.0,
                young_modulus=9000.0,
                density=980.0,
            ),
        ]
    )
    st = _make_settings(body_object=body, soft_items=slots, auto_cage_young_kpa=8.0)
    ctx = _make_ctx(st)
    monkeypatch.setattr(api, "ensure_object_mode", lambda _c, _o: None)

    # P1-02: empty build or missing replacement slot MUST raise and leave ALL old slots & cages intact
    for bad_res in ({"cages": []}, {"ok": False, "cages": [{"name": "Ghost"}]}, {"cages": [{"name": "Ghost"}]}):
        monkeypatch.setattr(api, "build_soft_region_from_vertices", lambda *_a, _r=bad_res, **_kw: _r)
        with pytest.raises(RuntimeError, match="replacement"):
            api.refine_soft_region("Bust", rebuild=True, context=ctx)
        assert [it.cage_obj.name for it in st.soft_items] == [
            "NeDO_Cage_Bust_L",
            "NeDO_Cage_Bust_R",
            "NeDO_Cage_Glutes_L",
        ]
        assert removed_objs == []

    # P1-01 + P1-03 + P1-02 duplicate-slot dedup:
    # add_bounds covers 100% of Glutes vertices (z in [0.80, 0.90], y in [0.05, 0.20]) — Glutes MUST survive!
    def _fake_build_asym(_ctx, s, _verts, **_kw):
        new_l = SimpleNamespace(name="NeDO_Cage_NeDO_Sel_Bust_L", data=SimpleNamespace(users=1))
        new_r = SimpleNamespace(name="NeDO_Cage_NeDO_Sel_Bust_R", data=SimpleNamespace(users=1))
        # Deliberately append a duplicate slot pointing to new_l to verify dedup without deleting new_l
        for cobj, vg in (
            (new_l, "NeDO_Soft_NeDO_Sel_Bust_L"),
            (new_l, "NeDO_Soft_NeDO_Sel_Bust_L"),
            (new_r, "NeDO_Soft_NeDO_Sel_Bust_R"),
        ):
            s.soft_items.append(
                SimpleNamespace(
                    cage_obj=cobj,
                    target_body_obj=body,
                    target_vgroup=vg,
                    young_modulus_kpa=8.0,
                    young_modulus=8000.0,
                    density=960.0,
                    tissue_preset="UNIFORM",
                    tissue_surface_softness=0.60,
                    tissue_core_firmness=0.55,
                    tissue_upper_support=0.35,
                    gravity_scale=1.0,
                    pin_attachment_mode="AUTO",
                )
            )
        return {"cages": [{"name": new_l.name}, {"name": new_r.name}]}

    monkeypatch.setattr(api, "build_soft_region_from_vertices", _fake_build_asym)
    res_ref = api.refine_soft_region(
        "Bust",
        add_bounds=[0.0, 0.15, 0.05, 0.20, 0.80, 0.90],  # 100% overlap with Glutes!
        rebuild=True,
        context=ctx,
    )
    assert res_ref["ok"] is True
    surviving_names = [it.cage_obj.name for it in st.soft_items]
    assert surviving_names == [
        "NeDO_Cage_Glutes_L",
        "NeDO_Cage_NeDO_Sel_Bust_L",
        "NeDO_Cage_NeDO_Sel_Bust_R",
    ]
    assert set(removed_objs) == {"NeDO_Cage_Bust_L", "NeDO_Cage_Bust_R"}
    assert "NeDO_Cage_Glutes_L" not in removed_objs
    assert "NeDO_Cage_NeDO_Sel_Bust_L" not in removed_objs

    # Verify asymmetric L/R material + density restoration
    slot_l = next(it for it in st.soft_items if it.cage_obj.name == "NeDO_Cage_NeDO_Sel_Bust_L")
    slot_r = next(it for it in st.soft_items if it.cage_obj.name == "NeDO_Cage_NeDO_Sel_Bust_R")
    assert slot_l.young_modulus_kpa == pytest.approx(3.5) and slot_l.density == pytest.approx(920.0)
    assert slot_l.tissue_preset == "NATURAL_SOFT" and slot_l.pin_attachment_mode == "TRIANGLE"
    assert slot_r.young_modulus_kpa == pytest.approx(5.5) and slot_r.density == pytest.approx(1010.0)
    assert slot_r.tissue_preset == "ATHLETIC_FIRM" and slot_r.pin_attachment_mode == "RIGID_KABSCH"

    # --- P1-04: normalized key stripping + value-level secret/URL/Bearer redaction ---
    gpudock_mod = importlib.import_module(f"{addon.__name__}.gpudock_client")
    monkeypatch.setattr(gpudock_mod, "resolve_local_python", lambda _c=None: "python.exe")
    monkeypatch.setattr(
        gpudock_mod,
        "probe_local_env",
        lambda _c=None: (
            False,
            "Failed https://alice:hunter2@proxy.local/run?token=tok_q123 Authorization: Bearer eyJ_SECRET_JWT",
            {
                "ok": False,
                "gpu_name": "GPU api_key=sk-99998888",
                "api-key": "SHOULD_STRIP_DASH",
                "sessionId": "SHOULD_STRIP_CAMEL",
                "privateKey": "SHOULD_STRIP_PRIV",
                "detail": "cookie=sid_secret_777; password='pw_secret_555'; Bearer raw_bearer_444",
            },
        ),
    )
    r_env = api.check_environment(target="LOCAL_CUDA", context=ctx)
    assert r_env["ok"] is True
    blob = json.dumps(r_env) + st.last_report_json
    for leak in (
        "hunter2",
        "tok_q123",
        "eyJ_SECRET_JWT",
        "sk-99998888",
        "SHOULD_STRIP_DASH",
        "SHOULD_STRIP_CAMEL",
        "SHOULD_STRIP_PRIV",
        "sid_secret_777",
        "pw_secret_555",
        "raw_bearer_444",
    ):
        assert leak not in blob, f"Leaked secret {leak!r} in check_environment output"
    assert "[REDACTED]" in r_env["results"]["LOCAL_CUDA"]["message"]

    # --- P1-08: MAXFRAME bound + atomic rollback on RNA assignment failure ---
    with pytest.raises(ValueError, match="frame_end"):
        api.configure_solver(frame_end=1_048_575, context=ctx)
    with pytest.raises(ValueError, match="frame_start"):
        api.configure_solver(frame_start=1_048_575, context=ctx)

    class _FailingSettings:
        def __init__(self):
            self.execution_mode = "LOCAL_SOLVE"
            self.frame_start = 1
            self.frame_end = 120
            self.global_soft_damping = 6.0
            self.global_poisson = 0.42
            self.substeps = 5
            self.iterations = 30
            self.normalization_mode = "DUAL_DOMAIN"
            self.recess_mode = "MONOTONIC_REMESH"
            self.soft_cache_influence = 1.0
            self.draft_mode = False
            self.body_contact_radius = 0.002
            self.cloth_contact_radius = 0.0015
            self.last_report_json = ""

        def __setattr__(self, name, value):
            if name == "substeps" and value == 12:
                raise RuntimeError("RNA rejected substeps")
            super().__setattr__(name, value)

    f_st = _FailingSettings()
    f_ctx = _make_ctx(f_st)
    with pytest.raises(RuntimeError, match="RNA rejected"):
        api.configure_solver(execution_mode="GPUDOCK_DIRECT", frame_start=5, substeps=12, context=f_ctx)
    assert f_st.execution_mode == "LOCAL_SOLVE"
    assert f_st.frame_start == 1
    assert f_st.substeps == 5
    assert api.get_last_report(f_ctx)["ok"] is False

    # --- P1-09 + P1-13: pre-mutation validation, bounds scalar/ambiguity, feather_rings > 16 ---
    mode_calls = []
    monkeypatch.setattr(api, "ensure_object_mode", lambda _c, _o: mode_calls.append(True))
    st.auto_cage_young_kpa = 8.0

    invalid_build_calls = [
        {"mode": "BOGUS_MODE", "vert_indices": [0, 1, 2], "young_kpa": 3.0},
        {"mode": "BOUNDS", "bounds": None, "young_kpa": 3.0},
        {"mode": "VERT_INDICES", "vert_indices": None, "young_kpa": 3.0},
        {"mode": "VERTICES", "vert_indices": [9999], "young_kpa": 3.0},
        {"mode": "BOUNDS", "bounds": {"center": [None, 0, 0], "radius": 0.1}, "young_kpa": 3.0},
        {"mode": "BOUNDS", "bounds": {"center": [0, 0, 0], "radius": 0.1, "min": [0, 0, 0], "max": [1, 1, 1]}},
        {"mode": "AUTO_ALL", "auto_split_lr": "yes", "young_kpa": 3.0},
        {"mode": "VERT_INDICES", "vert_indices": list(range(12)), "feather_rings": 17, "young_kpa": 3.0},
    ]
    for kw in invalid_build_calls:
        with pytest.raises(ValueError):
            api.build_soft_region(context=ctx, **kw)
        assert st.auto_cage_young_kpa == pytest.approx(8.0)
        assert mode_calls == []

    # Exception during auto_build_soft_cages restores auto_cage_young_kpa
    monkeypatch.setattr(api, "auto_build_soft_cages", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("build fail")))
    with pytest.raises(RuntimeError, match="build fail"):
        api.build_soft_region("BUST_AUTO", young_kpa=3.0, context=ctx)
    assert st.auto_cage_young_kpa == pytest.approx(8.0)

    # refine_soft_region validates feather_rings > 16 and bounds BEFORE ensure_object_mode
    mode_calls.clear()
    with pytest.raises(ValueError, match="feather_rings"):
        api.refine_soft_region("Bust", feather_rings=17, rebuild=False, context=ctx)
    assert mode_calls == []
    with pytest.raises(ValueError, match="ambiguous"):
        api.refine_soft_region(
            "Bust",
            add_bounds={"center": [0, 0, 0], "radius": 0.1, "min": [0, 0, 0], "max": [1, 1, 1]},
            rebuild=False,
            context=ctx,
        )
    assert mode_calls == []


def test_astra_round2_b01_b02_b03_b04_b07_regressions(addon, monkeypatch):
    """Regression suite covering Astra Round-2 B01, B02, B03, B04, and B07."""
    api = addon.api
    body, _coords = _make_symmetric_body()
    body.vertex_groups["NeDO_Soft_Abdomen"] = SimpleNamespace(index=3, name="NeDO_Soft_Abdomen")
    other_body = SimpleNamespace(name="OtherBody", type="MESH", mode="OBJECT", vertex_groups=body.vertex_groups, data=body.data)

    # --- B04: exact compound/JSON credential strings redacted everywhere ---
    st_sec = _make_settings()
    ctx_sec = _make_ctx(st_sec)
    gpudock_mod = importlib.import_module(f"{addon.__name__}.gpudock_client")
    monkeypatch.setattr(gpudock_mod, "resolve_local_python", lambda _c=None: "python.exe")
    monkeypatch.setattr(
        gpudock_mod,
        "probe_local_env",
        lambda _c=None: (
            False,
            'Err access_token=exampleCredential123 client_secret=exampleCredential123 {"password":"exampleCredential123"}',
            {
                "ok": False,
                "raw_json": '{"password":"exampleCredential123"}',
                "embedded": "prefix access_token=exampleCredential123&client_secret=exampleCredential123 suffix",
            },
        ),
    )
    res_sec = api.check_environment(target="LOCAL_CUDA", context=ctx_sec)
    assert res_sec["ok"] is True
    assert "exampleCredential123" not in (json.dumps(res_sec) + st_sec.last_report_json)

    # Outer exception with secret in invalid target also redacted in stored report and raised message
    with pytest.raises(ValueError) as exc_info:
        api.check_environment(target="access_token=exampleCredential123", context=ctx_sec)
    assert "exampleCredential123" not in str(exc_info.value)
    assert "exampleCredential123" not in st_sec.last_report_json

    # --- B07: vert_indices=[0,1,2] and missing CUSTOM vgroup leave stiffness & mode untouched ---
    body.mode = "EDIT"
    mode_switches = []
    monkeypatch.setattr(api, "ensure_object_mode", lambda _c, _o: mode_switches.append("OBJECT"))
    st_b7 = _make_settings(body_object=body, auto_cage_young_kpa=8.0)
    ctx_b7 = _make_ctx(st_b7)

    with pytest.raises(ValueError, match="12 distinct"):
        api.build_soft_region(mode="VERT_INDICES", vert_indices=[0, 1, 2], young_kpa=3.0, context=ctx_b7)
    assert st_b7.auto_cage_young_kpa == pytest.approx(8.0)
    assert mode_switches == []
    assert body.mode == "EDIT"

    with pytest.raises(ValueError, match="not found"):
        api.build_soft_region(mode="CUSTOM", vgroup_l="DoesNotExistVG", young_kpa=3.0, context=ctx_b7)
    assert st_b7.auto_cage_young_kpa == pytest.approx(8.0)
    assert mode_switches == []
    assert body.mode == "EDIT"

    # --- B01 + B02 + B03: shared cage with unrelated Abdomen family, provenance guard, mat rollback before delete ---
    body.mode = "OBJECT"
    shared_cage = SimpleNamespace(name="NeDO_Cage_Bust_L", data=SimpleNamespace(users=2))
    bust_r_cage = SimpleNamespace(name="NeDO_Cage_Bust_R", data=SimpleNamespace(users=1))
    removed_objs = []
    api.bpy.data.objects.remove.side_effect = lambda obj, do_unlink=True: removed_objs.append(obj.name)

    slots = _SlotList(
        [
            SimpleNamespace(
                cage_obj=shared_cage,
                target_body_obj=body,
                target_vgroup="NeDO_Soft_Bust_L",
                preset="SOFT_4KPA",
                young_modulus_kpa=4.0,
                young_modulus=4000.0,
                density=950.0,
                tissue_preset="NATURAL_SOFT",
                tissue_surface_softness=0.65,
                tissue_core_firmness=0.50,
                tissue_upper_support=0.35,
                gravity_scale=0.9,
                pin_attachment_mode="TRIANGLE",
            ),
            SimpleNamespace(
                cage_obj=bust_r_cage,
                target_body_obj=body,
                target_vgroup="NeDO_Soft_Bust_R",
                preset="SOFT_4KPA",
                young_modulus_kpa=4.0,
                young_modulus=4000.0,
                density=950.0,
                tissue_preset="NATURAL_SOFT",
                tissue_surface_softness=0.65,
                tissue_core_firmness=0.50,
                tissue_upper_support=0.35,
                gravity_scale=0.9,
                pin_attachment_mode="TRIANGLE",
            ),
            # Unrelated family sharing exact same cage object!
            SimpleNamespace(
                cage_obj=shared_cage,
                target_body_obj=body,
                target_vgroup="NeDO_Soft_Abdomen",
                preset="FIRM_13KPA",
                young_modulus_kpa=13.5,
                young_modulus=13500.0,
                density=960.0,
            ),
            # Foreign body sharing exact same cage object!
            SimpleNamespace(
                cage_obj=shared_cage,
                target_body_obj=other_body,
                target_vgroup="NeDO_Soft_Bust_L",
                preset="FIRM_15KPA",
                young_modulus_kpa=15.0,
                young_modulus=15000.0,
                density=1020.0,
            ),
        ]
    )
    st_r = _make_settings(body_object=body, soft_items=slots, auto_cage_young_kpa=8.0)
    ctx_r = _make_ctx(st_r)

    # B02 + B07: No-op builder returning pre-existing unchanged cage name MUST raise & restore auto_cage_young_kpa
    def _noop_builder(_ctx, s, _verts, *, young_kpa, **_kw):
        s.auto_cage_young_kpa = young_kpa
        return {"cages": [{"name": "NeDO_Cage_Bust_L"}]}

    monkeypatch.setattr(api, "build_soft_region_from_vertices", _noop_builder)
    with pytest.raises(RuntimeError, match="did not commit new replacement"):
        api.refine_soft_region("Bust", young_kpa=2.5, rebuild=True, context=ctx_r)
    assert st_r.auto_cage_young_kpa == pytest.approx(8.0)
    assert len(st_r.soft_items) == 4
    assert removed_objs == []

    # B03: RNA error during material restoration rolls back attributes & deletes ZERO old slots/cages
    class _ExplodingSlot:
        def __init__(self, cage_obj, body_obj, tvg):
            object.__setattr__(self, "cage_obj", cage_obj)
            object.__setattr__(self, "target_body_obj", body_obj)
            object.__setattr__(self, "target_vgroup", tvg)
            object.__setattr__(self, "preset", "MEDIUM_8KPA")
            object.__setattr__(self, "young_modulus_kpa", 8.0)
            object.__setattr__(self, "young_modulus", 8000.0)
            object.__setattr__(self, "density", 980.0)
            object.__setattr__(self, "tissue_preset", "UNIFORM")

        def __setattr__(self, name, value):
            if name == "density":
                raise RuntimeError("RNA density setter failed")
            object.__setattr__(self, name, value)

    exploding_slot_holder = []

    def _exploding_builder(_ctx, s, _verts, **_kw):
        c_new = SimpleNamespace(name="NeDO_Cage_NeDO_Sel_Bust_L", data=SimpleNamespace(users=1))
        slot = _ExplodingSlot(c_new, body, "NeDO_Soft_NeDO_Sel_Bust_L")
        exploding_slot_holder.append(slot)
        s.soft_items.append(slot)
        return {"cages": [{"name": c_new.name}]}

    monkeypatch.setattr(api, "build_soft_region_from_vertices", _exploding_builder)
    with pytest.raises(RuntimeError, match="RNA density setter failed"):
        api.refine_soft_region("Bust", rebuild=True, context=ctx_r)
    # Rolled back young_modulus_kpa on the new slot, cleaned up stray replacement slot/cage,
    # and ZERO old slots or old cages were deleted!
    assert exploding_slot_holder[0].young_modulus_kpa == pytest.approx(8.0)
    assert exploding_slot_holder[0].preset == "MEDIUM_8KPA"
    assert len(st_r.soft_items) == 4
    assert removed_objs == ["NeDO_Cage_NeDO_Sel_Bust_L"]
    removed_objs.clear()

    # B01 + B03 success: unrelated Abdomen & OtherBody slots survive untouched, shared_cage NOT deleted,
    # bust_r_cage IS deleted, and preset preserved!
    def _clean_builder(_ctx, s, _verts, **_kw):
        new_l = SimpleNamespace(name="NeDO_Cage_NeDO_Sel_Bust_L", data=SimpleNamespace(users=1))
        new_r = SimpleNamespace(name="NeDO_Cage_NeDO_Sel_Bust_R", data=SimpleNamespace(users=1))
        for cobj, vg in ((new_l, "NeDO_Soft_NeDO_Sel_Bust_L"), (new_r, "NeDO_Soft_NeDO_Sel_Bust_R")):
            s.soft_items.append(
                SimpleNamespace(
                    cage_obj=cobj,
                    target_body_obj=body,
                    target_vgroup=vg,
                    preset="MEDIUM_8KPA",
                    young_modulus_kpa=8.0,
                    young_modulus=8000.0,
                    density=980.0,
                    tissue_preset="UNIFORM",
                    tissue_surface_softness=0.60,
                    tissue_core_firmness=0.55,
                    tissue_upper_support=0.35,
                    gravity_scale=1.0,
                    pin_attachment_mode="AUTO",
                )
            )
        return {"cages": [{"name": new_l.name}, {"name": new_r.name}]}

    monkeypatch.setattr(api, "build_soft_region_from_vertices", _clean_builder)
    ok_ref = api.refine_soft_region("Bust", rebuild=True, context=ctx_r)
    assert ok_ref["ok"] is True
    assert [it.target_vgroup for it in st_r.soft_items] == [
        "NeDO_Soft_Abdomen",
        "NeDO_Soft_Bust_L",  # foreign body slot
        "NeDO_Soft_NeDO_Sel_Bust_L",
        "NeDO_Soft_NeDO_Sel_Bust_R",
    ]
    # Unrelated Abdomen and foreign body slots untouched; shared_cage NOT removed; bust_r_cage removed
    assert st_r.soft_items[0].young_modulus_kpa == pytest.approx(13.5)
    assert st_r.soft_items[1].young_modulus_kpa == pytest.approx(15.0)
    assert removed_objs == ["NeDO_Cage_Bust_R"]
    assert st_r.soft_items[2].preset == "SOFT_4KPA"
    assert st_r.soft_items[2].young_modulus_kpa == pytest.approx(4.0)


def test_astra_round3_p1_provenance_forward_rollback_redaction_mode_and_manual_entry(addon, monkeypatch):
    """Regression suite covering Astra Round-3 P1-01, P1-02, P1-03, P1-04, P1-05, and P2-01."""
    api = addon.api
    ops = addon.operators

    # --- P1-03: Single shared sanitizer between api & operators + all 5 exact credential inputs ---
    assert api._redact_secret_text is ops._redact_secret_text
    assert api._sanitize_env_payload is ops._sanitize_env_payload

    st_sec = _make_settings()
    ctx_sec = _make_ctx(st_sec)
    gpudock_mod = importlib.import_module(f"{addon.__name__}.gpudock_client")
    monkeypatch.setattr(gpudock_mod, "resolve_local_python", lambda _c=None: "python.exe")
    monkeypatch.setattr(gpudock_mod, "resolve_gpudock_python", lambda _c=None: "gpudock_py.exe")
    monkeypatch.setattr(gpudock_mod, "resolve_nedo_repo_dir", lambda _c=None: "/repo")
    monkeypatch.setattr(
        gpudock_mod,
        "probe_local_env",
        lambda _c=None: (
            False,
            "Failed: Authorization: ApiKey sensitive-value; Bearer abcde",
            {
                "ok": False,
                "access_token": "sensitive-value",
                "authorization": "Token sensitive-value",
                "detail": '{"password":"sensitive-value"}',
                "hdr": "Authorization: ApiKey sensitive-value",
                "tok": "Bearer abcde",
            },
        ),
    )
    monkeypatch.setattr(
        gpudock_mod,
        "check_gpudock_status",
        lambda _c=None, timeout=15.0: {
            "ok": False,
            "message": "Authorization: ApiKey sensitive-value Bearer abcde",
            "access_token": "sensitive-value",
            "authorization": "Token sensitive-value",
            "detail": '{"password":"sensitive-value"}',
        },
    )
    monkeypatch.setattr(
        api,
        "check_live_preview_env",
        lambda context=None: {
            "ok": False,
            "message": "Bearer abcde",
            "access_token": "sensitive-value",
            "authorization": "Token sensitive-value",
            "detail": '{"password":"sensitive-value"}',
        },
    )

    for target_name in ("LOCAL_CUDA", "GPUDOCK", "LIVE_PREVIEW"):
        r_env = api.check_environment(target=target_name, context=ctx_sec)
        assert r_env["ok"] is True
        blob = json.dumps(r_env) + st_sec.last_report_json
        assert "sensitive-value" not in blob, f"Leaked 'sensitive-value' in {target_name}: {blob}"
        assert "abcde" not in blob, f"Leaked 'abcde' in {target_name}: {blob}"

    # Outer exception path also scrubs short Bearer tokens and API keys
    for bad_target in ("Authorization: ApiKey sensitive-value", "Bearer abcde"):
        with pytest.raises(ValueError) as exc_info:
            api.check_environment(target=bad_target, context=ctx_sec)
        assert "sensitive-value" not in str(exc_info.value)
        assert "abcde" not in str(exc_info.value)
        assert "sensitive-value" not in st_sec.last_report_json
        assert "abcde" not in st_sec.last_report_json

    # --- P1-01 + P2-01: Provenance across pre_build_cage_ids/mesh_ids + orig_matched_old_cages ---
    body, _coords = _make_symmetric_body()
    mesh_l = SimpleNamespace(users=1)
    mesh_r = SimpleNamespace(users=1)
    mesh_g = SimpleNamespace(users=1)
    cage_l = SimpleNamespace(name="NeDO_Cage_Bust_L", data=mesh_l)
    cage_r = SimpleNamespace(name="NeDO_Cage_Bust_R", data=mesh_r)
    cage_g = SimpleNamespace(name="NeDO_Cage_Glutes_L", data=mesh_g)
    removed_objs: list[str] = []
    api.bpy.data.objects.remove.side_effect = lambda obj, do_unlink=True: removed_objs.append(obj.name)

    def _make_p1_slots():
        return _SlotList(
            [
                SimpleNamespace(
                    cage_obj=cage_l,
                    target_body_obj=body,
                    target_vgroup="NeDO_Soft_Bust_L",
                    preset="SOFT_4KPA",
                    young_modulus_kpa=3.5,
                    young_modulus=3500.0,
                    density=930.0,
                    tissue_preset="NATURAL_SOFT",
                    tissue_surface_softness=0.68,
                    tissue_core_firmness=0.52,
                    tissue_upper_support=0.33,
                    gravity_scale=0.90,
                    pin_attachment_mode="TRIANGLE",
                ),
                SimpleNamespace(
                    cage_obj=cage_r,
                    target_body_obj=body,
                    target_vgroup="NeDO_Soft_Bust_R",
                    preset="SOFT_4KPA",
                    young_modulus_kpa=3.5,
                    young_modulus=3500.0,
                    density=930.0,
                    tissue_preset="NATURAL_SOFT",
                    tissue_surface_softness=0.68,
                    tissue_core_firmness=0.52,
                    tissue_upper_support=0.33,
                    gravity_scale=0.90,
                    pin_attachment_mode="TRIANGLE",
                ),
                SimpleNamespace(
                    cage_obj=cage_g,
                    target_body_obj=body,
                    target_vgroup="NeDO_Soft_Glutes_L",
                    preset="MEDIUM_8KPA",
                    young_modulus_kpa=8.0,
                    young_modulus=8000.0,
                    density=960.0,
                ),
            ]
        )

    st_p1 = _make_settings(body_object=body, soft_items=_make_p1_slots(), auto_cage_young_kpa=8.0)
    ctx_p1 = _make_ctx(st_p1)
    monkeypatch.setattr(api, "ensure_object_mode", lambda _c, _o: None)

    # P1-01 adversarial case: builder appends a brand-new slot pointing to UNCHANGED (cage_l, mesh_l)
    def _unchanged_appended_builder(_ctx, s, _verts, **_kw):
        s.soft_items.append(
            SimpleNamespace(
                cage_obj=cage_l,  # Same pre-build object AND same mesh_l data!
                target_body_obj=body,
                target_vgroup="NeDO_Soft_Bust_L",
                preset="MEDIUM_8KPA",
                young_modulus_kpa=8.0,
                young_modulus=8000.0,
                density=960.0,
            )
        )
        return {"cages": [{"name": "NeDO_Cage_Bust_L"}]}

    monkeypatch.setattr(api, "build_soft_region_from_vertices", _unchanged_appended_builder)
    with pytest.raises(RuntimeError, match="did not commit new replacement"):
        api.refine_soft_region("Bust", rebuild=True, context=ctx_p1)
    # Neither Bust_R nor any cage may be deleted when replacement provenance fails!
    assert [it.cage_obj.name for it in st_p1.soft_items[:3]] == [
        "NeDO_Cage_Bust_L",
        "NeDO_Cage_Bust_R",
        "NeDO_Cage_Glutes_L",
    ]
    assert removed_objs == []

    # P2-01: in-place slot cage swap (orig_matched_old_cages) deletes unreferenced old cage_l & cage_r
    st_p2 = _make_settings(body_object=body, soft_items=_make_p1_slots(), auto_cage_young_kpa=8.0)
    ctx_p2 = _make_ctx(st_p2)
    removed_objs.clear()

    def _inplace_swap_builder(_ctx, s, _verts, **_kw):
        # Mutate slot 0 in-place to a brand-new cage object so original cage_l is orphaned!
        new_cage = SimpleNamespace(name="NeDO_Cage_Bust_New", data=SimpleNamespace(users=1))
        s.soft_items[0].cage_obj = new_cage
        s.soft_items[0].target_vgroup = "NeDO_Soft_Bust_L"
        return {"cages": [{"name": new_cage.name}]}

    monkeypatch.setattr(api, "build_soft_region_from_vertices", _inplace_swap_builder)
    res_p2 = api.refine_soft_region("Bust", rebuild=True, context=ctx_p2)
    assert res_p2["ok"] is True
    assert [it.cage_obj.name for it in st_p2.soft_items] == ["NeDO_Cage_Bust_New", "NeDO_Cage_Glutes_L"]
    assert set(removed_objs) == {"NeDO_Cage_Bust_L", "NeDO_Cage_Bust_R"}

    # --- P1-02: Forward-order rollback with Blender-like preset update hook + reused-slot baseline ---
    class _PresetHookSlot:
        """Simulates Blender NedoSoftItem._on_soft_preset_update: setting preset clobbers young_modulus_kpa."""

        _PRESET_KPA = {"MEDIUM_8KPA": 8.0, "SOFT_4KPA": 4.0, "FIRM_13KPA": 13.5}

        def __init__(
            self,
            cage_obj,
            body_obj,
            tvg,
            *,
            preset="MEDIUM_8KPA",
            kpa=6.25,
            fail_on_attr: str | None = None,
            fail_value: object = None,
        ):
            object.__setattr__(self, "cage_obj", cage_obj)
            object.__setattr__(self, "target_body_obj", body_obj)
            object.__setattr__(self, "target_vgroup", tvg)
            object.__setattr__(self, "preset", preset)
            object.__setattr__(self, "young_modulus_kpa", float(kpa))
            object.__setattr__(self, "young_modulus", float(kpa) * 1000.0)
            object.__setattr__(self, "density", 970.0)
            object.__setattr__(self, "tissue_preset", "ANATOMICAL_LAYERED")
            object.__setattr__(self, "tissue_surface_softness", 0.81)
            object.__setattr__(self, "tissue_core_firmness", 0.44)
            object.__setattr__(self, "tissue_upper_support", 0.29)
            object.__setattr__(self, "gravity_scale", 1.0)
            object.__setattr__(self, "pin_attachment_mode", "AUTO")
            object.__setattr__(self, "_fail_on_attr", fail_on_attr)
            object.__setattr__(self, "_fail_value", fail_value)

        def __setattr__(self, name, value):
            if name == object.__getattribute__(self, "_fail_on_attr") and value == object.__getattribute__(self, "_fail_value"):
                raise RuntimeError(f"RNA {name} setter rejected {value!r}")
            object.__setattr__(self, name, value)
            if name == "preset" and value in self._PRESET_KPA:
                pk = self._PRESET_KPA[value]
                object.__setattr__(self, "young_modulus_kpa", pk)
                object.__setattr__(self, "young_modulus", pk * 1000.0)

    # Case 2A: Brand-new slot rollback must apply preset FIRST then custom kPa so preset hook doesn't clobber 6.25 -> 8.0
    st_rb1 = _make_settings(body_object=body, soft_items=_make_p1_slots(), auto_cage_young_kpa=8.0)
    ctx_rb1 = _make_ctx(st_rb1)
    removed_objs.clear()
    new_hook_slot_holder: list[_PresetHookSlot] = []

    def _hook_new_builder(_ctx, s, _verts, **_kw):
        c_new = SimpleNamespace(name="NeDO_Cage_NeDO_Sel_Bust_L", data=SimpleNamespace(users=1))
        slot = _PresetHookSlot(
            c_new,
            body,
            "NeDO_Soft_NeDO_Sel_Bust_L",
            preset="MEDIUM_8KPA",
            kpa=6.25,
            fail_on_attr="gravity_scale",
            fail_value=0.90,
        )
        new_hook_slot_holder.append(slot)
        s.soft_items.append(slot)
        return {"cages": [{"name": c_new.name}]}

    monkeypatch.setattr(api, "build_soft_region_from_vertices", _hook_new_builder)
    with pytest.raises(RuntimeError, match="RNA gravity_scale setter rejected"):
        api.refine_soft_region("Bust", rebuild=True, context=ctx_rb1)
    hook_slot = new_hook_slot_holder[0]
    assert hook_slot.preset == "MEDIUM_8KPA"
    assert hook_slot.young_modulus_kpa == pytest.approx(6.25)
    assert hook_slot.young_modulus == pytest.approx(6250.0)
    assert hook_slot.tissue_preset == "ANATOMICAL_LAYERED"
    assert hook_slot.tissue_surface_softness == pytest.approx(0.81)
    # Stray newly appended slot & new cage cleaned up; ZERO old slots/cages deleted!
    assert len(st_rb1.soft_items) == 3
    assert removed_objs == ["NeDO_Cage_NeDO_Sel_Bust_L"]

    # Case 2B: Reused pre-build slot (builder swaps mesh data & mutates kPa=8.0 before RNA restore fails)
    # Rollback MUST restore pre-build kPa=3.25, NOT intermediate builder kPa=8.0!
    reused_cage = SimpleNamespace(name="NeDO_Cage_Bust_L", data=SimpleNamespace(users=1))
    reused_slot = _PresetHookSlot(
        reused_cage,
        body,
        "NeDO_Soft_Bust_L",
        preset="SOFT_4KPA",
        kpa=3.25,
        fail_on_attr="gravity_scale",
        fail_value=0.88,
    )
    object.__setattr__(reused_slot, "gravity_scale", 0.88)
    st_rb2 = _make_settings(body_object=body, soft_items=_SlotList([reused_slot]), auto_cage_young_kpa=8.0)
    ctx_rb2 = _make_ctx(st_rb2)

    def _reused_slot_builder(_ctx, s, _verts, **_kw):
        # Replace mesh data (counts as new replacement) and temporarily overwrite kPa to 8.0
        reused_cage.data = SimpleNamespace(users=1)
        object.__setattr__(reused_slot, "preset", "MEDIUM_8KPA")
        object.__setattr__(reused_slot, "young_modulus_kpa", 8.0)
        object.__setattr__(reused_slot, "young_modulus", 8000.0)
        return {"cages": [{"name": reused_cage.name}]}

    monkeypatch.setattr(api, "build_soft_region_from_vertices", _reused_slot_builder)
    with pytest.raises(RuntimeError, match="RNA gravity_scale setter rejected"):
        api.refine_soft_region("Bust", rebuild=True, context=ctx_rb2)
    assert reused_slot.preset == "SOFT_4KPA"
    assert reused_slot.young_modulus_kpa == pytest.approx(3.25)
    assert reused_slot.young_modulus == pytest.approx(3250.0)

    # --- P1-04: Non-OBJECT prior modes (SCULPT / WEIGHT_PAINT) restored on builder failure ---
    mode_log: list[str] = []

    def _fake_mode_set(*, mode="OBJECT"):
        mode_log.append(mode)
        body.mode = mode
        return {"FINISHED"}

    monkeypatch.setattr(api.bpy.ops.object, "mode_set", _fake_mode_set, raising=False)
    monkeypatch.setattr(api, "ensure_object_mode", lambda _c, objs: [setattr(o, "mode", "OBJECT") for o in objs])

    body.mode = "SCULPT"
    st_m = _make_settings(body_object=body, soft_items=_make_p1_slots(), auto_cage_young_kpa=8.0)
    ctx_m = _make_ctx(st_m)
    monkeypatch.setattr(api, "auto_build_soft_cages", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom sculpt")))
    with pytest.raises(RuntimeError, match="boom sculpt"):
        api.build_soft_region("BUST_AUTO", young_kpa=3.0, context=ctx_m)
    assert body.mode == "SCULPT"
    assert "SCULPT" in mode_log
    assert st_m.auto_cage_young_kpa == pytest.approx(8.0)

    mode_log.clear()
    body.mode = "WEIGHT_PAINT"
    monkeypatch.setattr(
        api,
        "build_soft_region_from_vertices",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom weight_paint")),
    )
    with pytest.raises(RuntimeError, match="boom weight_paint"):
        api.refine_soft_region("Bust", rebuild=True, context=ctx_m)
    assert body.mode == "WEIGHT_PAINT"
    assert "WEIGHT_PAINT" in mode_log

    # _restore_interaction_state returns False when mode_set returns CANCELLED
    body.mode = "SCULPT"
    snap_sc = api._snapshot_interaction_state(ctx_m, body)
    body.mode = "OBJECT"
    monkeypatch.setattr(api.bpy.ops.object, "mode_set", lambda *, mode="OBJECT": {"CANCELLED"}, raising=False)
    assert api._restore_interaction_state(ctx_m, snap_sc) is False

    # --- P1-05: enter_manual_selection rolls back radius, purpose, region, index, mode, helpers & mesh selection ---
    for init_mode in ("OBJECT", "SCULPT"):
        body_e, _ = _make_symmetric_body()
        body_e.mode = init_mode
        for i, v in enumerate(body_e.data.vertices):
            v.select = i in (0, 2)
        st_e = _make_settings(
            body_object=body_e,
            selection_brush_radius=25,
            body_edit_purpose="NONE",
            selection_region_name="OrigRegion",
            soft_active_index=1,
        )
        ctx_e = _make_ctx(st_e)
        helpers_restored: list[bool] = []
        mode_set_calls: list[str] = []

        def _mode_set_e(*, mode="OBJECT"):
            mode_set_calls.append(mode)
            body_e.mode = mode
            return {"FINISHED"}

        def _fake_load_sel(*, region_family=""):
            body_e.mode = "EDIT"
            st_e.body_edit_purpose = "SOFT_REFINE"
            st_e.selection_region_name = region_family or "Bust"
            st_e.soft_active_index = 0
            for v in body_e.data.vertices:
                v.select = v.index in (5, 6, 7)
            return {"FINISHED"}

        def _failing_brush(*, mode="ADD"):
            st_e.last_report_json = json.dumps({"ok": False, "error": f"Brush {mode} failed"})
            return {"CANCELLED"}

        monkeypatch.setattr(api.bpy.ops.object, "mode_set", _mode_set_e, raising=False)
        monkeypatch.setattr(api.bpy.ops.nedo, "load_soft_selection", _fake_load_sel, raising=False)
        monkeypatch.setattr(api.bpy.ops.nedo, "set_selection_brush", _failing_brush, raising=False)
        monkeypatch.setattr(
            addon.express_tools,
            "restore_helpers_after_body_edit",
            lambda _c, _s: helpers_restored.append(True),
        )

        with pytest.raises(RuntimeError, match="Brush SUB failed"):
            api.enter_manual_selection(
                purpose="SOFT_REFINE",
                region_family="Bust",
                brush_mode="SUB",
                brush_radius=60,
                context=ctx_e,
            )

        assert st_e.selection_brush_radius == 25
        assert st_e.body_edit_purpose == "NONE"
        assert st_e.selection_region_name == "OrigRegion"
        assert st_e.soft_active_index == 1
        assert body_e.mode == init_mode
        assert [v.index for v in body_e.data.vertices if v.select] == [0, 2]
        assert helpers_restored == [True]
        assert api.get_last_report(ctx_e)["ok"] is False


def test_astra_round4_p1_cross_scene_edit_flush_redaction_and_full_manual_rollback(addon, monkeypatch):
    """Regression suite covering Astra Round-4 P1-01, P1-02, P1-03, and P1-04."""
    api = addon.api

    # --- P1-01: Cross-scene deletion guard (soft_items slot in other scene + scene.objects link in other scene) ---
    body, _coords = _make_symmetric_body()
    body.vertex_groups["NeDO_Soft_Bust"] = SimpleNamespace(index=9, name="NeDO_Soft_Bust")
    cage_shared_slot = SimpleNamespace(name="NeDO_Cage_Bust_L", data=SimpleNamespace(users=1))
    cage_shared_link = SimpleNamespace(name="NeDO_Cage_Bust_R", data=SimpleNamespace(users=1))
    cage_local_only = SimpleNamespace(name="NeDO_Cage_Bust_Local", data=SimpleNamespace(users=1))

    removed_objs: list[str] = []
    api.bpy.data.objects.remove.side_effect = lambda obj, do_unlink=True: removed_objs.append(obj.name)

    slots_a = _SlotList(
        [
            SimpleNamespace(
                cage_obj=cage_shared_slot,
                target_body_obj=body,
                target_vgroup="NeDO_Soft_Bust_L",
                preset="SOFT_4KPA",
                young_modulus_kpa=4.0,
                young_modulus=4000.0,
                density=950.0,
            ),
            SimpleNamespace(
                cage_obj=cage_shared_link,
                target_body_obj=body,
                target_vgroup="NeDO_Soft_Bust_R",
                preset="SOFT_4KPA",
                young_modulus_kpa=4.0,
                young_modulus=4000.0,
                density=950.0,
            ),
            SimpleNamespace(
                cage_obj=cage_local_only,
                target_body_obj=body,
                target_vgroup="NeDO_Soft_Bust",
                preset="SOFT_4KPA",
                young_modulus_kpa=4.0,
                young_modulus=4000.0,
                density=950.0,
            ),
        ]
    )
    st_a = _make_settings(body_object=body, soft_items=slots_a, auto_cage_young_kpa=8.0)
    ctx_a = _make_ctx(st_a, objects=[body, cage_shared_slot, cage_shared_link, cage_local_only])

    # Other scene references cage_shared_slot via soft_items AND links cage_shared_link via scene.objects
    scene_b = SimpleNamespace(
        name="Scene_B",
        objects={cage_shared_link.name: cage_shared_link},
        nedo_settings=SimpleNamespace(
            soft_items=[SimpleNamespace(cage_obj=cage_shared_slot, target_body_obj=body, target_vgroup="NeDO_Soft_Bust_L")]
        ),
    )
    monkeypatch.setattr(api.bpy.data, "scenes", [ctx_a.scene, scene_b], raising=False)
    monkeypatch.setattr(api, "ensure_object_mode", lambda _c, _o: None)

    def _build_cross_scene(_ctx, s, _verts, **_kw):
        c_new = SimpleNamespace(name="NeDO_Cage_NeDO_Sel_Bust", data=SimpleNamespace(users=1))
        s.soft_items.append(
            SimpleNamespace(
                cage_obj=c_new,
                target_body_obj=body,
                target_vgroup="NeDO_Soft_NeDO_Sel_Bust",
                preset="MEDIUM_8KPA",
                young_modulus_kpa=8.0,
                young_modulus=8000.0,
                density=960.0,
            )
        )
        return {"cages": [{"name": c_new.name}]}

    monkeypatch.setattr(api, "build_soft_region_from_vertices", _build_cross_scene)
    res_cs = api.refine_soft_region("Bust", rebuild=True, context=ctx_a)
    assert res_cs["ok"] is True
    assert res_cs["replaced_slots"] == 3
    assert removed_objs == ["NeDO_Cage_Bust_Local"]
    assert "NeDO_Cage_Bust_L" not in removed_objs
    assert "NeDO_Cage_Bust_R" not in removed_objs

    # --- P1-02: refine_soft_region flushes live Edit Mode BMesh/weights BEFORE reading nv/before_set/bounds & rolls back mode ---
    body_ed, _ = _make_symmetric_body()
    # Simulate stale pre-flush mesh in EDIT mode: 0 weights on Bust_L before flush, 48 verts before flush
    for v in body_ed.data.vertices:
        v.groups = []
    body_ed.mode = "EDIT"
    cage_ed = SimpleNamespace(name="NeDO_Cage_Bust_L", data=SimpleNamespace(users=1))
    st_ed = _make_settings(
        body_object=body_ed,
        soft_items=_SlotList(
            [
                SimpleNamespace(
                    cage_obj=cage_ed,
                    target_body_obj=body_ed,
                    target_vgroup="NeDO_Soft_Bust_L",
                    preset="SOFT_4KPA",
                    young_modulus_kpa=4.0,
                    young_modulus=4000.0,
                )
            ]
        ),
    )
    ctx_ed = _make_ctx(st_ed)
    flush_calls: list[str] = []

    def _flush_edit_to_object(_c, objs):
        flush_calls.append("FLUSH")
        for o in objs:
            o.mode = "OBJECT"
        # Flush Edit Mode weights (verts 0..15) + 2 newly extruded vertices (48, 49) into body_ed.data!
        for i in range(16):
            body_ed.data.vertices[i].groups = [SimpleNamespace(group=0, weight=0.9)]
        if len(body_ed.data.vertices) == 48:
            body_ed.data.vertices.append(SimpleNamespace(index=48, co=(0.05, -0.09, 1.15), groups=[], select=False))
            body_ed.data.vertices.append(SimpleNamespace(index=49, co=(0.06, -0.09, 1.15), groups=[], select=False))

    def _mode_set_ed(*, mode="OBJECT"):
        body_ed.mode = mode
        return {"FINISHED"}

    monkeypatch.setattr(api, "ensure_object_mode", _flush_edit_to_object)
    monkeypatch.setattr(api.bpy.ops.object, "mode_set", _mode_set_ed, raising=False)

    # Syntactic error (-1) must fail BEFORE switching mode / flushing
    with pytest.raises(ValueError, match="add_vert_indices"):
        api.refine_soft_region("Bust", add_vert_indices=[-1], rebuild=False, context=ctx_ed)
    assert flush_calls == []
    assert body_ed.mode == "EDIT"

    # Valid call from EDIT mode flushes weights + newly extruded verts 48..49 and restores EDIT mode on rebuild=False
    res_ed = api.refine_soft_region("Bust", add_vert_indices=[48, 49], rebuild=False, context=ctx_ed)
    assert res_ed["ok"] is True
    assert flush_calls == ["FLUSH"]
    assert res_ed["before_verts"] == 16
    assert res_ed["after_verts"] == 18
    assert 48 in res_ed["selected_vert_indices"] and 49 in res_ed["selected_vert_indices"]
    assert body_ed.mode == "EDIT"

    # Upper-bound failure AFTER flush rolls back body_ed.mode to EDIT
    with pytest.raises(ValueError, match="<= 49"):
        api.refine_soft_region("Bust", add_vert_indices=[999], rebuild=False, context=ctx_ed)
    assert body_ed.mode == "EDIT"

    # Too-few vertices after flush rolls back body_ed.mode to EDIT
    with pytest.raises(ValueError, match="too few vertices"):
        api.refine_soft_region("Bust", remove_vert_indices=list(range(10)), rebuild=True, context=ctx_ed)
    assert body_ed.mode == "EDIT"

    # --- P1-03: Round-4 credential edge cases via api.check_environment ---
    st_sec = _make_settings()
    ctx_sec = _make_ctx(st_sec)
    gpudock_mod = importlib.import_module(f"{addon.__name__}.gpudock_client")
    monkeypatch.setattr(gpudock_mod, "resolve_local_python", lambda _c=None: "python.exe")
    monkeypatch.setattr(
        gpudock_mod,
        "probe_local_env",
        lambda _c=None: (
            False,
            'Err redis://:sensitive-value@localhost:6379/0\nCookie: theme=dark; sid=sensitive-value\nAuthorization: ApiKey "sensitive-value"',
            {
                "url": "redis://:sensitive-value@localhost:6379/0",
                "hdr_cookie": "Cookie: theme=dark; sid=sensitive-value",
                "hdr_auth": 'Authorization: ApiKey "sensitive-value"',
            },
        ),
    )
    r_env4 = api.check_environment(target="LOCAL_CUDA", context=ctx_sec)
    assert r_env4["ok"] is True
    assert "sensitive-value" not in (json.dumps(r_env4) + st_sec.last_report_json)

    # Also when probe_local_env raises an exception carrying those credentials
    monkeypatch.setattr(
        gpudock_mod,
        "probe_local_env",
        lambda _c=None: (_ for _ in ()).throw(
            RuntimeError(
                'redis://:sensitive-value@localhost:6379/0\nCookie: theme=dark; sid=sensitive-value\n'
                'Authorization: ApiKey "sensitive-value"'
            )
        ),
    )
    r_env4_exc = api.check_environment(target="LOCAL_CUDA", context=ctx_sec)
    assert r_env4_exc["ok"] is True
    assert r_env4_exc["results"]["LOCAL_CUDA"]["ready"] is False
    assert "sensitive-value" not in (json.dumps(r_env4_exc) + st_sec.last_report_json)

    # --- P1-04: enter_manual_selection full enclosing transaction rollback ---
    class _TrackedObj:
        def __init__(self, name, *, obj_type="MESH", mode="OBJECT", selected=False, hide_vp=False, hide_eye=False, data=None):
            self.name = name
            self.type = obj_type
            self.mode = mode
            self.selected = selected
            self.hide_viewport = hide_vp
            self.hide_render = True
            self._hide_eye = hide_eye
            self.data = data

        def select_set(self, val):
            self.selected = bool(val)

        def hide_get(self, view_layer=None):
            return self._hide_eye

        def hide_set(self, val, view_layer=None):
            self._hide_eye = bool(val)

    # Case 4A: Non-body active object in EDIT_MESH mode + hidden body + mixed helper visibility
    body_raw, _ = _make_symmetric_body()
    for i, v in enumerate(body_raw.data.vertices):
        v.select = i in (1, 4)
    body_m = _TrackedObj("BodyManual", mode="OBJECT", selected=False, hide_vp=True, hide_eye=True, data=body_raw.data)
    other_m = _TrackedObj("OtherMesh", mode="EDIT", selected=True, hide_vp=False, hide_eye=False)
    cage_vis = _TrackedObj("NeDO_Cage_Bust_L", hide_vp=False, hide_eye=False)
    cage_hid = _TrackedObj("NeDO_Cage_Bust_R", hide_vp=False, hide_eye=True)
    proxy_vis = _TrackedObj("BodyManual_NeDO_Proxy", hide_vp=False, hide_eye=False)

    st_4a = _make_settings(
        body_object=body_m,
        proxy_collider=proxy_vis,
        soft_items=_SlotList(
            [
                SimpleNamespace(cage_obj=cage_vis, target_body_obj=body_m, target_vgroup="NeDO_Soft_Bust_L"),
                SimpleNamespace(cage_obj=cage_hid, target_body_obj=body_m, target_vgroup="NeDO_Soft_Bust_R"),
            ]
        ),
        selection_brush_radius=28,
        body_edit_purpose="NONE",
        selection_region_name="OrigReg",
        soft_active_index=1,
    )
    vl_4a = SimpleNamespace(objects=SimpleNamespace(active=other_m))
    ts_4a = SimpleNamespace(mesh_select_mode=(True, False, False))
    ctx_4a = SimpleNamespace(
        scene=SimpleNamespace(nedo_settings=st_4a, objects=[other_m, body_m, cage_vis, cage_hid, proxy_vis]),
        view_layer=vl_4a,
        selected_objects=[other_m],
        mode="EDIT_MESH",
        tool_settings=ts_4a,
    )

    def _mode_set_4a(*, mode="OBJECT"):
        act = vl_4a.objects.active
        if act is not None:
            act.mode = mode
        ctx_4a.mode = "EDIT_MESH" if mode == "EDIT" else mode
        return {"FINISHED"}

    def _load_sel_4a(*, region_family=""):
        other_m.mode = "OBJECT"
        other_m.select_set(False)
        body_m.hide_viewport = False
        body_m.hide_set(False)
        body_m.select_set(True)
        vl_4a.objects.active = body_m
        ctx_4a.selected_objects = [body_m]
        body_m.mode = "EDIT"
        ctx_4a.mode = "EDIT_MESH"
        ts_4a.mesh_select_mode = (False, False, True)
        st_4a.body_edit_purpose = "SOFT_REFINE"
        st_4a.selection_region_name = region_family or "Bust"
        st_4a.soft_active_index = 0
        # Sub-operator hides visible helpers & mutates mesh selection
        cage_vis.hide_set(True)
        proxy_vis.hide_set(True)
        addon.express_tools._EDIT_SUSPENDED_HELPER_NAMES.update({cage_vis.name, proxy_vis.name})
        for v in body_m.data.vertices:
            v.select = v.index in (10, 11, 12)
        return {"FINISHED"}

    def _fail_brush_4a(*, mode="ADD"):
        st_4a.last_report_json = json.dumps({"ok": False, "error": "Brush rejected"})
        return {"CANCELLED"}

    addon.express_tools._EDIT_SUSPENDED_HELPER_NAMES.clear()
    monkeypatch.setattr(api.bpy.ops.object, "mode_set", _mode_set_4a, raising=False)
    monkeypatch.setattr(api.bpy.ops.nedo, "load_soft_selection", _load_sel_4a, raising=False)
    monkeypatch.setattr(api.bpy.ops.nedo, "set_selection_brush", _fail_brush_4a, raising=False)

    with pytest.raises(RuntimeError, match="Brush rejected"):
        api.enter_manual_selection(
            purpose="SOFT_REFINE",
            region_family="Bust",
            brush_mode="ADD",
            brush_radius=65,
            context=ctx_4a,
        )

    assert vl_4a.objects.active is other_m
    assert other_m.selected is True and body_m.selected is False
    assert other_m.mode == "EDIT" and body_m.mode == "OBJECT"
    assert body_m.hide_viewport is True and body_m.hide_get() is True
    assert cage_vis.hide_get() is False and cage_hid.hide_get() is True and proxy_vis.hide_get() is False
    assert ts_4a.mesh_select_mode == (True, False, False)
    assert st_4a.selection_brush_radius == 28
    assert st_4a.body_edit_purpose == "NONE"
    assert st_4a.selection_region_name == "OrigReg"
    assert st_4a.soft_active_index == 1
    assert [v.index for v in body_m.data.vertices if v.select] == [1, 4]
    assert addon.express_tools._EDIT_SUSPENDED_HELPER_NAMES == set()

    # Case 4B: Already in body Edit Mode + clear_selection=True + pre-existing suspended helpers snapshot preserved
    body_raw_b, _ = _make_symmetric_body()
    for i, v in enumerate(body_raw_b.data.vertices):
        v.select = i in (0, 3)
    body_b = _TrackedObj("BodyEditStart", mode="EDIT", selected=True, hide_vp=False, hide_eye=False, data=body_raw_b.data)
    cage_vis_b = _TrackedObj("NeDO_Cage_Glutes_L", hide_vp=False, hide_eye=False)
    cage_hid_b = _TrackedObj("NeDO_Cage_Glutes_R", hide_vp=False, hide_eye=True)

    st_4b = _make_settings(
        body_object=body_b,
        soft_items=_SlotList(
            [
                SimpleNamespace(cage_obj=cage_vis_b, target_body_obj=body_b, target_vgroup="NeDO_Soft_Glutes_L"),
                SimpleNamespace(cage_obj=cage_hid_b, target_body_obj=body_b, target_vgroup="NeDO_Soft_Glutes_R"),
            ]
        ),
        selection_brush_radius=30,
        body_edit_purpose="SOFT_REFINE",
        selection_region_name="Glutes",
        soft_active_index=0,
    )
    vl_4b = SimpleNamespace(objects=SimpleNamespace(active=body_b))
    ts_4b = SimpleNamespace(mesh_select_mode=(True, True, False))
    ctx_4b = SimpleNamespace(
        scene=SimpleNamespace(nedo_settings=st_4b, objects=[body_b, cage_vis_b, cage_hid_b]),
        view_layer=vl_4b,
        selected_objects=[body_b],
        mode="EDIT_MESH",
        tool_settings=ts_4b,
    )

    def _clear_sel_4b():
        for v in body_b.data.vertices:
            v.select = False
        ts_4b.mesh_select_mode = (False, False, True)
        cage_vis_b.hide_set(True)
        return {"FINISHED"}

    def _fail_brush_4b(*, mode="SUB"):
        st_4b.last_report_json = json.dumps({"ok": False, "error": "Edit-mode brush failed"})
        return {"CANCELLED"}

    addon.express_tools._EDIT_SUSPENDED_HELPER_NAMES.clear()
    addon.express_tools._EDIT_SUSPENDED_HELPER_NAMES.add("NeDO_Cage_PreExisting")
    monkeypatch.setattr(api.bpy.ops.nedo, "clear_body_selection", _clear_sel_4b, raising=False)
    monkeypatch.setattr(api.bpy.ops.nedo, "set_selection_brush", _fail_brush_4b, raising=False)

    with pytest.raises(RuntimeError, match="Edit-mode brush failed"):
        api.enter_manual_selection(
            purpose="SOFT_NEW",
            clear_selection=True,
            brush_mode="SUB",
            brush_radius=55,
            context=ctx_4b,
        )

    assert vl_4b.objects.active is body_b
    assert body_b.mode == "EDIT"
    assert [v.index for v in body_b.data.vertices if v.select] == [0, 3]
    assert ts_4b.mesh_select_mode == (True, True, False)
    assert cage_vis_b.hide_get() is False and cage_hid_b.hide_get() is True
    assert st_4b.selection_brush_radius == 30
    assert st_4b.body_edit_purpose == "SOFT_REFINE"
    assert addon.express_tools._EDIT_SUSPENDED_HELPER_NAMES == {"NeDO_Cage_PreExisting"}
    addon.express_tools._EDIT_SUSPENDED_HELPER_NAMES.clear()


def test_astra_round5_p1_multi_edit_bmesh_history_and_build_edit_flush(addon, monkeypatch):
    """Regression suite covering Astra Round-5 P1-03, P1-04 (multi-object Edit + BMesh history), and P1-05."""
    import sys

    api = addon.api
    ops = addon.operators

    # --- P1-03: Round-5 quoted-string/dict redaction + strict idempotency via api.check_environment ---
    s_apos = 'Probe failed: {"password":"don\'t-share-this"}'
    s_dict = "headers={'Authorization': 'ApiKey \"sensitive-value\"'}"
    for raw, leak in ((s_apos, "don't-share-this"), (s_dict, "sensitive-value")):
        once = ops._redact_secret_text(raw)
        twice = ops._redact_secret_text(once)
        assert leak not in once
        assert once == twice, f"Not idempotent: {once!r} != {twice!r}"

    st_sec = _make_settings()
    ctx_sec = _make_ctx(st_sec)
    gpudock_mod = importlib.import_module(f"{addon.__name__}.gpudock_client")
    monkeypatch.setattr(gpudock_mod, "resolve_local_python", lambda _c=None: "python.exe")
    monkeypatch.setattr(
        gpudock_mod,
        "probe_local_env",
        lambda _c=None: (False, f"{s_apos} | {s_dict}", {"err1": s_apos, "err2": s_dict}),
    )
    r_env5 = api.check_environment(target="LOCAL_CUDA", context=ctx_sec)
    assert r_env5["ok"] is True
    blob5 = json.dumps(r_env5) + st_sec.last_report_json
    assert "don't-share-this" not in blob5
    assert "sensitive-value" not in blob5

    # --- P1-04: Multi-object Edit Mode rollback + BMesh faces.active & select_history ---
    class _BMVert:
        def __init__(self, idx, select=False):
            self.index = idx
            self.select = select

    class _BMEdge:
        def __init__(self, idx, select=False):
            self.index = idx
            self.select = select

    class _BMFace:
        def __init__(self, idx, select=False):
            self.index = idx
            self.select = select

    class _BMSeq(list):
        def __init__(self, items):
            super().__init__(items)
            self.active = None

        def ensure_lookup_table(self):
            pass

        def index_update(self):
            for idx, item in enumerate(self):
                item.index = idx

    class _BMHistory(list):
        def add(self, elem):
            if elem in self:
                self.remove(elem)
            self.append(elem)

    bm_verts = _BMSeq([_BMVert(i, select=(i in (0, 3))) for i in range(6)])
    bm_edges = _BMSeq([_BMEdge(i, select=(i == 1)) for i in range(4)])
    bm_faces = _BMSeq([_BMFace(i, select=(i == 2)) for i in range(3)])
    bm_faces.active = bm_faces[2]
    bm_hist = _BMHistory([bm_verts[0], bm_edges[1], bm_faces[2]])
    fake_bm = SimpleNamespace(verts=bm_verts, edges=bm_edges, faces=bm_faces, select_history=bm_hist)

    fake_bmesh_mod = sys.modules["bmesh"]
    monkeypatch.setattr(fake_bmesh_mod, "types", SimpleNamespace(BMVert=_BMVert, BMEdge=_BMEdge, BMFace=_BMFace), raising=False)
    monkeypatch.setattr(fake_bmesh_mod, "from_edit_mesh", lambda _m: fake_bm, raising=False)
    monkeypatch.setattr(fake_bmesh_mod, "update_edit_mesh", lambda *_a, **_kw: None, raising=False)

    class _MultiObj:
        def __init__(self, name, mode="EDIT", selected=True, data=None):
            self.name = name
            self.type = "MESH"
            self.mode = mode
            self.selected = selected
            self.hide_viewport = False
            self._hide_eye = False
            self.data = data

        def select_set(self, val):
            self.selected = bool(val)

        def hide_get(self, view_layer=None):
            return self._hide_eye

        def hide_set(self, val, view_layer=None):
            self._hide_eye = bool(val)

    edit_mesh_data = SimpleNamespace(is_editmode=True, vertices=[], edges=[], polygons=[], update=lambda: None)
    body_mo = _MultiObj("BodyMulti", mode="EDIT", selected=True, data=edit_mesh_data)
    partner_mo = _MultiObj("PartnerMulti", mode="EDIT", selected=True, data=SimpleNamespace(is_editmode=True))
    all_mo = [body_mo, partner_mo]

    st_mo = _make_settings(
        body_object=body_mo,
        selection_brush_radius=32,
        body_edit_purpose="NONE",
        selection_region_name="OrigMulti",
        soft_active_index=0,
    )
    vl_mo = SimpleNamespace(objects=SimpleNamespace(active=body_mo))
    ts_mo = SimpleNamespace(mesh_select_mode=(True, False, False))
    ctx_mo = SimpleNamespace(
        scene=SimpleNamespace(nedo_settings=st_mo, objects=all_mo),
        view_layer=vl_mo,
        selected_objects=[body_mo, partner_mo],
        mode="EDIT_MESH",
        tool_settings=ts_mo,
    )

    mode_events: list[tuple[str, tuple[str, ...], str | None]] = []

    def _mode_set_mo(*, mode="OBJECT"):
        sel_names = tuple(o.name for o in all_mo if o.selected)
        act_name = vl_mo.objects.active.name if vl_mo.objects.active is not None else None
        mode_events.append((mode, sel_names, act_name))
        if mode == "OBJECT":
            for o in all_mo:
                o.mode = "OBJECT"
            edit_mesh_data.is_editmode = False
            ctx_mo.mode = "OBJECT"
        elif mode == "EDIT":
            for o in all_mo:
                o.mode = "EDIT" if o.selected else "OBJECT"
            edit_mesh_data.is_editmode = body_mo.selected
            ctx_mo.mode = "EDIT_MESH"
        return {"FINISHED"}

    def _load_sel_mo(*, region_family=""):
        # Sub-operator exits multi-object edit, drops partner_mo, enters single-object edit on body_mo,
        # and clobbers BMesh selection, faces.active & select_history!
        _mode_set_mo(mode="OBJECT")
        partner_mo.select_set(False)
        body_mo.select_set(True)
        ctx_mo.selected_objects = [body_mo]
        vl_mo.objects.active = body_mo
        _mode_set_mo(mode="EDIT")
        for v in bm_verts:
            v.select = False
        for e in bm_edges:
            e.select = False
        for f in bm_faces:
            f.select = False
        bm_faces.active = None
        bm_hist.clear()
        ts_mo.mesh_select_mode = (False, False, True)
        st_mo.body_edit_purpose = "SOFT_REFINE"
        return {"FINISHED"}

    def _fail_brush_mo(*, mode="ADD"):
        st_mo.last_report_json = json.dumps({"ok": False, "error": "Multi-edit brush failed"})
        return {"CANCELLED"}

    monkeypatch.setattr(api.bpy.ops.object, "mode_set", _mode_set_mo, raising=False)
    monkeypatch.setattr(api.bpy.ops.nedo, "load_soft_selection", _load_sel_mo, raising=False)
    monkeypatch.setattr(api.bpy.ops.nedo, "set_selection_brush", _fail_brush_mo, raising=False)

    with pytest.raises(RuntimeError, match="Multi-edit brush failed"):
        api.enter_manual_selection(purpose="SOFT_REFINE", region_family="Bust", brush_radius=50, context=ctx_mo)

    # Multi-object selection restored in OBJECT mode BEFORE re-entering EDIT mode!
    assert mode_events[-2][0] == "OBJECT"
    assert mode_events[-1] == ("EDIT", ("BodyMulti", "PartnerMulti"), "BodyMulti")
    assert body_mo.mode == "EDIT" and partner_mo.mode == "EDIT"
    assert body_mo.selected is True and partner_mo.selected is True
    assert vl_mo.objects.active is body_mo
    assert [v.index for v in bm_verts if v.select] == [0, 3]
    assert [e.index for e in bm_edges if e.select] == [1]
    assert [f.index for f in bm_faces if f.select] == [2]
    assert bm_faces.active is bm_faces[2]
    assert list(bm_hist) == [bm_verts[0], bm_edges[1], bm_faces[2]]
    assert ts_mo.mesh_select_mode == (True, False, False)
    assert st_mo.selection_brush_radius == 32
    assert st_mo.body_edit_purpose == "NONE"

    # --- P1-05: build_soft_region flushes Edit Mode topology BEFORE reading nv / upper-bound checks ---
    body_b5, _ = _make_symmetric_body()
    body_b5.mode = "EDIT"
    st_b5 = _make_settings(body_object=body_b5, auto_cage_young_kpa=8.0)
    ctx_b5 = _make_ctx(st_b5)
    flushes_b5: list[str] = []

    def _flush_b5(_c, objs):
        flushes_b5.append("FLUSH")
        for o in objs:
            o.mode = "OBJECT"
        if len(body_b5.data.vertices) == 48:
            for k in range(48, 52):
                body_b5.data.vertices.append(SimpleNamespace(index=k, co=(0.05, -0.09, 1.15), groups=[], select=False))

    def _mode_set_b5(*, mode="OBJECT"):
        body_b5.mode = mode
        return {"FINISHED"}

    captured_b5: dict[str, object] = {}

    def _fake_build_b5(_c, _s, idxs, **kw):
        captured_b5["idxs"] = list(idxs)
        return {"cages": [{"name": "NeDO_Cage_Custom"}]}

    monkeypatch.setattr(api, "ensure_object_mode", _flush_b5)
    monkeypatch.setattr(api.bpy.ops.object, "mode_set", _mode_set_b5, raising=False)
    monkeypatch.setattr(api, "build_soft_region_from_vertices", _fake_build_b5)

    # Syntactic error fails BEFORE flush
    with pytest.raises(ValueError, match="12 distinct"):
        api.build_soft_region(mode="VERT_INDICES", vert_indices=[0, 1, 2], context=ctx_b5)
    assert flushes_b5 == [] and body_b5.mode == "EDIT"

    # Newly extruded verts 48..51 succeed after Edit->Object flush!
    r_b5 = api.build_soft_region(mode="VERT_INDICES", vert_indices=list(range(40, 52)), context=ctx_b5)
    assert r_b5["ok"] is True
    assert flushes_b5 == ["FLUSH"]
    assert captured_b5["idxs"] == list(range(40, 52))

    # Out-of-range index after flush raises ValueError and restores EDIT mode!
    body_b5.mode = "EDIT"
    with pytest.raises(ValueError, match="<= 51"):
        api.build_soft_region(mode="VERT_INDICES", vert_indices=list(range(11)) + [999], context=ctx_b5)
    assert body_b5.mode == "EDIT"


def test_astra_round6_p1_sculpt_curves_unchanged_multi_edit_active_a_and_structural_json_redaction(addon, monkeypatch):
    """Regression suite covering Astra Round-6 P1-03, P2-01, P1-04, and P1-05."""
    api = addon.api

    # --- P1-03 + P2-01: Escaped embedded JSON, numeric JSON secret, and valid JSON preservation via check_environment ---
    s_escaped = r'Probe failed: {\"password\":\"abc\\\"sensitive-tail\"}'
    s_numeric = 'Probe failed: {"password":123456}'
    s_valid_json = '{"message":"Authorization: Bearer abc","ok":true}'

    st_sec = _make_settings()
    ctx_sec = _make_ctx(st_sec)
    gpudock_mod = importlib.import_module(f"{addon.__name__}.gpudock_client")
    monkeypatch.setattr(gpudock_mod, "resolve_local_python", lambda _c=None: "python.exe")
    monkeypatch.setattr(
        gpudock_mod,
        "probe_local_env",
        lambda _c=None: (
            False,
            s_valid_json,
            {"escaped": s_escaped, "numeric": s_numeric, "json_str": s_valid_json},
        ),
    )
    r_env6 = api.check_environment(target="LOCAL_CUDA", context=ctx_sec)
    assert r_env6["ok"] is True
    blob6 = json.dumps(r_env6) + st_sec.last_report_json
    for leak in ("sensitive-tail", "123456", "Bearer abc"):
        assert leak not in blob6, f"Leaked {leak!r} in check_environment output"
    # P2-01: Whole-string JSON must remain valid JSON after redaction
    parsed_msg = json.loads(r_env6["results"]["LOCAL_CUDA"]["message"])
    assert parsed_msg["ok"] is True and "Bearer abc" not in parsed_msg["message"]

    # --- P1-04: SCULPT_CURVES untouched (ZERO mode_set calls) on early enter_manual_selection failure,
    # and properly restored to SCULPT_CURVES if a later failure mutated mode ---
    class _ObjMode:
        def __init__(self, name, *, obj_type="MESH", mode="OBJECT", selected=False, data=None):
            self.name = name
            self.type = obj_type
            self.mode = mode
            self.selected = selected
            self.hide_viewport = False
            self._hide_eye = False
            self.data = data

        def select_set(self, val):
            self.selected = bool(val)

        def hide_get(self, view_layer=None):
            return self._hide_eye

        def hide_set(self, val, view_layer=None):
            self._hide_eye = bool(val)

    body_raw, _ = _make_symmetric_body()
    body_sc = _ObjMode("BodySC", mode="OBJECT", selected=False, data=body_raw.data)
    hair_curves = _ObjMode("HairCurves", obj_type="CURVES", mode="SCULPT_CURVES", selected=True)
    st_sc = _make_settings(body_object=body_sc, selection_brush_radius=24)
    vl_sc = SimpleNamespace(objects=SimpleNamespace(active=hair_curves))
    ctx_sc = SimpleNamespace(
        scene=SimpleNamespace(nedo_settings=st_sc, objects=[hair_curves, body_sc]),
        view_layer=vl_sc,
        selected_objects=[hair_curves],
        mode="SCULPT_CURVES",
        tool_settings=SimpleNamespace(mesh_select_mode=(True, False, False)),
    )
    mode_calls_sc: list[str] = []

    def _mode_set_sc(*, mode="OBJECT"):
        mode_calls_sc.append(mode)
        act = vl_sc.objects.active
        if act is not None:
            act.mode = mode
        ctx_sc.mode = mode
        return {"FINISHED"}

    def _early_cancel_load(*, region_family=""):
        st_sc.last_report_json = json.dumps({"ok": False, "error": f"No region '{region_family}'"})
        return {"CANCELLED"}

    monkeypatch.setattr(api.bpy.ops.object, "mode_set", _mode_set_sc, raising=False)
    monkeypatch.setattr(api.bpy.ops.nedo, "load_soft_selection", _early_cancel_load, raising=False)

    with pytest.raises(RuntimeError, match="Missing"):
        api.enter_manual_selection(purpose="SOFT_REFINE", region_family="Missing", brush_radius=50, context=ctx_sc)
    # Zero mode_set calls because mode/selection never changed!
    assert mode_calls_sc == []
    assert vl_sc.objects.active is hair_curves
    assert hair_curves.mode == "SCULPT_CURVES"
    assert ctx_sc.mode == "SCULPT_CURVES"
    assert st_sc.selection_brush_radius == 24

    # Late failure AFTER switching away from SCULPT_CURVES restores hair_curves back into SCULPT_CURVES!
    def _late_load_from_curves(*, region_family=""):
        hair_curves.mode = "OBJECT"
        hair_curves.select_set(False)
        body_sc.select_set(True)
        vl_sc.objects.active = body_sc
        ctx_sc.selected_objects = [body_sc]
        body_sc.mode = "EDIT"
        ctx_sc.mode = "EDIT_MESH"
        return {"FINISHED"}

    def _fail_brush_sc(*, mode="ADD"):
        st_sc.last_report_json = json.dumps({"ok": False, "error": "Late brush fail"})
        return {"CANCELLED"}

    monkeypatch.setattr(api.bpy.ops.nedo, "load_soft_selection", _late_load_from_curves, raising=False)
    monkeypatch.setattr(api.bpy.ops.nedo, "set_selection_brush", _fail_brush_sc, raising=False)

    with pytest.raises(RuntimeError, match="Late brush fail"):
        api.enter_manual_selection(purpose="SOFT_REFINE", region_family="Bust", brush_radius=50, context=ctx_sc)
    assert mode_calls_sc == ["OBJECT", "SCULPT_CURVES"]
    assert vl_sc.objects.active is hair_curves
    assert hair_curves.selected is True and body_sc.selected is False
    assert hair_curves.mode == "SCULPT_CURVES"
    assert ctx_sc.mode == "SCULPT_CURVES"

    # --- P1-05: Multi-object Edit Mode with active object A (other) + selected B (body_object):
    # flush + upper-bound validation failure in BOTH build_soft_region AND refine_soft_region preserves
    # active object A AND restores BOTH A and B back into Edit Mode! ---
    body_b_raw, _ = _make_symmetric_body()
    obj_a = _ObjMode("ActiveMesh_A", mode="EDIT", selected=True)
    obj_b = _ObjMode("BodyMesh_B", mode="EDIT", selected=True, data=body_b_raw.data)
    obj_b.vertex_groups = body_b_raw.vertex_groups
    all_ab = [obj_a, obj_b]
    cage_b = SimpleNamespace(name="NeDO_Cage_Bust_L", data=SimpleNamespace(users=1))
    st_ab = _make_settings(
        body_object=obj_b,
        soft_items=_SlotList(
            [
                SimpleNamespace(
                    cage_obj=cage_b,
                    target_body_obj=obj_b,
                    target_vgroup="NeDO_Soft_Bust_L",
                    preset="SOFT_4KPA",
                    young_modulus_kpa=4.0,
                    young_modulus=4000.0,
                )
            ]
        ),
        auto_cage_young_kpa=8.0,
    )
    vl_ab = SimpleNamespace(objects=SimpleNamespace(active=obj_a))
    ctx_ab = SimpleNamespace(
        scene=SimpleNamespace(nedo_settings=st_ab, objects=all_ab),
        view_layer=vl_ab,
        selected_objects=[obj_a, obj_b],
        mode="EDIT_MESH",
    )

    def _flush_ab(_c, objs):
        # ensure_object_mode switches everything to OBJECT and activates body_object B
        for o in all_ab:
            o.mode = "OBJECT"
        obj_a.select_set(False)
        obj_b.select_set(True)
        vl_ab.objects.active = obj_b
        ctx_ab.selected_objects = [obj_b]
        ctx_ab.mode = "OBJECT"

    def _mode_set_ab(*, mode="OBJECT"):
        if mode == "OBJECT":
            for o in all_ab:
                o.mode = "OBJECT"
            ctx_ab.mode = "OBJECT"
        elif mode == "EDIT":
            for o in all_ab:
                o.mode = "EDIT" if o.selected else "OBJECT"
            ctx_ab.selected_objects = [o for o in all_ab if o.selected]
            ctx_ab.mode = "EDIT_MESH"
        return {"FINISHED"}

    monkeypatch.setattr(api, "ensure_object_mode", _flush_ab)
    monkeypatch.setattr(api.bpy.ops.object, "mode_set", _mode_set_ab, raising=False)

    with pytest.raises(ValueError, match="<= 47"):
        api.build_soft_region(mode="VERT_INDICES", vert_indices=list(range(11)) + [999], context=ctx_ab)
    assert vl_ab.objects.active is obj_a
    assert obj_a.selected is True and obj_b.selected is True
    assert obj_a.mode == "EDIT" and obj_b.mode == "EDIT"
    assert ctx_ab.mode == "EDIT_MESH"

    with pytest.raises(ValueError, match="<= 47"):
        api.refine_soft_region("Bust", add_vert_indices=[999], rebuild=False, context=ctx_ab)
    assert vl_ab.objects.active is obj_a
    assert obj_a.selected is True and obj_b.selected is True
    assert obj_a.mode == "EDIT" and obj_b.mode == "EDIT"
    assert ctx_ab.mode == "EDIT_MESH"


def test_astra_round7_p1_07_restore_verification_warnings_p2_03_and_redaction_context(addon, monkeypatch):
    """Regression suite covering Astra Round-7 P1-03a, P1-03b, P1-06, P1-07, P2-02, and P2-03."""
    import time

    api = addon.api
    ops = addon.operators

    # --- P2-03: Obsolete helpers removed cleanly from api.py ---
    assert not hasattr(api, "_RESTORABLE_MODES")
    assert not hasattr(api, "_restore_body_mode_safe")

    # --- P1-03a + P1-03b + P1-06 + P2-02 via api.check_environment ---
    st_sec = _make_settings()
    ctx_sec = _make_ctx(st_sec)
    gpudock_mod = importlib.import_module(f"{addon.__name__}.gpudock_client")
    monkeypatch.setattr(gpudock_mod, "resolve_local_python", lambda _c=None: "python.exe")
    monkeypatch.setattr(
        gpudock_mod,
        "probe_local_env",
        lambda _c=None: (
            False,
            'Cookie: prefs=[1]; sid=example-secret | password=[123456] | password=["example-secret"] | '
            'Probe failed: {"password": abc, "ok": true}',
            {
                "https://alice:example-secret@example.test": "timeout",
                "https://bob:other-secret@example.test": "timeout2",
                "raw_cookie": "Cookie: prefs=[1]; sid=example-secret",
                "raw_pw_num": "password=[123456]",
                "raw_pw_list": 'password=["example-secret"]',
            },
        ),
    )
    r_env7 = api.check_environment(target="LOCAL_CUDA", context=ctx_sec)
    assert r_env7["ok"] is True
    blob7 = json.dumps(r_env7) + st_sec.last_report_json
    for leak in ("example-secret", "other-secret", "123456"):
        assert leak not in blob7, f"Leaked {leak!r} in check_environment output"
    # Colliding redacted dict keys preserved both entries without silent overwrite!
    info7 = r_env7["results"]["LOCAL_CUDA"]["info"]
    redacted_url_keys = [k for k in info7 if "example.test" in k]
    assert len(redacted_url_keys) == 2

    # P1-06: ReDoS linear-time guard on 4000 trailing backslashes
    t0 = time.perf_counter()
    _ = ops._redact_secret_text('{\\"password\\":\\"' + "\\" * 4000)
    assert (time.perf_counter() - t0) < 0.25

    # --- P1-07: _restore_interaction_state verifies every step & post-state, dry-run raises on restore fail,
    # and exception rollback records restore_warning while re-raising the original exception ---
    body, _ = _make_symmetric_body()
    body.mode = "EDIT"
    cage_l = SimpleNamespace(name="NeDO_Cage_Bust_L", data=SimpleNamespace(users=1))
    st = _make_settings(
        body_object=body,
        soft_items=_SlotList(
            [
                SimpleNamespace(
                    cage_obj=cage_l,
                    target_body_obj=body,
                    target_vgroup="NeDO_Soft_Bust_L",
                    preset="SOFT_4KPA",
                    young_modulus_kpa=4.0,
                    young_modulus=4000.0,
                )
            ]
        ),
        auto_cage_young_kpa=8.0,
    )
    vl = SimpleNamespace(objects=SimpleNamespace(active=body))
    ctx = SimpleNamespace(
        scene=SimpleNamespace(nedo_settings=st, objects=[body]),
        view_layer=vl,
        selected_objects=[body],
        mode="EDIT_MESH",
    )

    # 1. _restore_interaction_state returns False if active assignment or select_set raises (no silent True!)
    class _BrokenVLObjs:
        def __init__(self, cur):
            object.__setattr__(self, "_cur", cur)

        @property
        def active(self):
            return object.__getattribute__(self, "_cur")

        @active.setter
        def active(self, _val):
            raise RuntimeError("active assignment blocked")

    other = SimpleNamespace(name="Other", type="MESH", mode="OBJECT", select_set=lambda _v: None)
    ctx_broken = SimpleNamespace(
        scene=ctx.scene,
        view_layer=SimpleNamespace(objects=_BrokenVLObjs(body)),
        selected_objects=[body],
        mode="OBJECT",
    )
    snap_other = {
        "body_obj": body,
        "prev_active_obj": other,
        "prev_active_obj_mode": "OBJECT",
        "prev_selected_objs": [other],
        "prev_selected_ids": [api._obj_identity(other)],
        "prev_selected_flags": [],
        "prev_body_selected": None,
        "prev_ctx_mode": "OBJECT",
        "prev_body_mode": "OBJECT",
    }
    monkeypatch.setattr(api.bpy.ops.object, "mode_set", lambda *, mode="OBJECT": {"FINISHED"}, raising=False)
    assert api._restore_interaction_state(ctx_broken, snap_other) is False

    # 2. refine_soft_region(rebuild=False) raises RuntimeError (never ok=True) when restore fails!
    def _flush_to_obj(_c, objs):
        for o in objs:
            o.mode = "OBJECT"
        ctx.mode = "OBJECT"

    monkeypatch.setattr(api, "ensure_object_mode", _flush_to_obj)
    monkeypatch.setattr(api.bpy.ops.object, "mode_set", lambda *, mode="OBJECT": {"CANCELLED"}, raising=False)

    body.mode = "EDIT"
    ctx.mode = "EDIT_MESH"
    with pytest.raises(RuntimeError, match="restore prior Blender interaction state"):
        api.refine_soft_region("Bust", rebuild=False, context=ctx)
    rep_dry = api.get_last_report(ctx)
    assert rep_dry["ok"] is False
    assert "restore_warning" in rep_dry

    # 3. Exception rollback in refine_soft_region, build_soft_region & enter_manual_selection records
    #    restore_warning in last_report_json while preserving & re-raising the ORIGINAL exception!
    body.mode = "EDIT"
    ctx.mode = "EDIT_MESH"
    with pytest.raises(ValueError, match="<= 47"):
        api.refine_soft_region("Bust", add_vert_indices=[999], rebuild=False, context=ctx)
    rep_ref = api.get_last_report(ctx)
    assert rep_ref["ok"] is False and "<= 47" in rep_ref["error"]
    assert "restore_warning" in rep_ref

    body.mode = "EDIT"
    ctx.mode = "EDIT_MESH"
    with pytest.raises(ValueError, match="<= 47"):
        api.build_soft_region(mode="VERT_INDICES", vert_indices=list(range(11)) + [999], context=ctx)
    rep_bld = api.get_last_report(ctx)
    assert rep_bld["ok"] is False and "<= 47" in rep_bld["error"]
    assert "restore_warning" in rep_bld

    # enter_manual_selection original error preserved + restore_warning recorded when rollback mode_set cancels
    body.mode = "SCULPT"
    ctx.mode = "SCULPT"

    def _enter_edit_then_fail_brush(*, region_family=""):
        body.mode = "EDIT"
        ctx.mode = "EDIT_MESH"
        return {"FINISHED"}

    def _cancel_brush(*, mode="ADD"):
        st.last_report_json = json.dumps({"ok": False, "error": "Original brush error"})
        return {"CANCELLED"}

    monkeypatch.setattr(api.bpy.ops.nedo, "load_soft_selection", _enter_edit_then_fail_brush, raising=False)
    monkeypatch.setattr(api.bpy.ops.nedo, "set_selection_brush", _cancel_brush, raising=False)
    with pytest.raises(RuntimeError, match="Original brush error"):
        api.enter_manual_selection(purpose="SOFT_REFINE", region_family="Bust", context=ctx)
    rep_man = api.get_last_report(ctx)
    assert rep_man["ok"] is False and "Original brush error" in rep_man["error"]
    assert "restore_warning" in rep_man


def test_astra_round8_p1_07_reference_error_partial_restore_and_p1_03_edge_cases(addon, monkeypatch):
    """Regression suite covering Astra Round-8 P1-03a/b, P2-02, and P1-07 (ReferenceError + partial multi-object verify)."""
    api = addon.api

    # --- P1-03a + P1-03b + P2-02 via api.check_environment ---
    st_sec = _make_settings()
    ctx_sec = _make_ctx(st_sec)
    gpudock_mod = importlib.import_module(f"{addon.__name__}.gpudock_client")
    monkeypatch.setattr(gpudock_mod, "resolve_local_python", lambda _c=None: "python.exe")
    monkeypatch.setattr(
        gpudock_mod,
        "probe_local_env",
        lambda _c=None: (
            False,
            'Cookie: prefs={}; sid=example-secret | password="prefix[1]example-secret" | '
            '{"api key": "demo", "token": "\\q password=[1]"}',
            {
                "cookie_brace": "Cookie: prefs={}; sid=example-secret",
                "pw_bracket": 'password="prefix[1]example-secret"',
                "malformed_dict": '{"api key": "demo", "token": "\\q password=[1]"}',
                'key password="prefix[1]example-secret"': "v",
            },
        ),
    )
    r_env8 = api.check_environment(target="LOCAL_CUDA", context=ctx_sec)
    assert r_env8["ok"] is True
    blob8 = json.dumps(r_env8) + st_sec.last_report_json
    assert "example-secret" not in blob8
    assert '"demo"' not in blob8

    # --- P1-07 (1): Invalidated object raising ReferenceError in _object_selected_flag / rollback
    # MUST NOT crash rollback or replace the original exception, and MUST record restore_warning! ---
    class _DeadRefObj:
        def __init__(self, alive=True):
            object.__setattr__(self, "_alive", alive)
            object.__setattr__(self, "_mode", "EDIT")
            object.__setattr__(self, "_selected", True)

        def __getattribute__(self, name):
            if name in ("_alive", "_mode", "_selected", "__class__", "__dict__"):
                return object.__getattribute__(self, name)
            if not object.__getattribute__(self, "_alive"):
                raise ReferenceError("StructRNA of type Object has been removed")
            if name == "name":
                return "DeadObj"
            if name == "mode":
                return object.__getattribute__(self, "_mode")
            if name == "selected":
                return object.__getattribute__(self, "_selected")
            if name == "select_get":
                return lambda: object.__getattribute__(self, "_selected")
            if name == "select_set":
                return lambda v: object.__setattr__(self, "_selected", bool(v))
            return object.__getattribute__(self, name)

    dead_obj = _DeadRefObj(alive=False)
    assert api._object_selected_flag(dead_obj) is None

    body_r, _ = _make_symmetric_body()
    body_r.mode = "EDIT"
    partner_dead = _DeadRefObj(alive=True)
    st_r = _make_settings(body_object=body_r, auto_cage_young_kpa=8.0)
    vl_r = SimpleNamespace(objects=SimpleNamespace(active=partner_dead))
    ctx_r = SimpleNamespace(
        scene=SimpleNamespace(nedo_settings=st_r, objects=[partner_dead, body_r]),
        view_layer=vl_r,
        selected_objects=[partner_dead, body_r],
        mode="EDIT_MESH",
    )

    def _flush_and_kill_partner(_c, objs):
        # Partner object becomes invalidated (deleted) before builder raises original RuntimeError!
        object.__setattr__(partner_dead, "_alive", False)
        body_r.mode = "OBJECT"
        vl_r.objects.active = body_r
        ctx_r.selected_objects = [body_r]
        ctx_r.mode = "OBJECT"

    monkeypatch.setattr(api, "ensure_object_mode", _flush_and_kill_partner)
    monkeypatch.setattr(api.bpy.ops.object, "mode_set", lambda *, mode="OBJECT": {"FINISHED"}, raising=False)
    monkeypatch.setattr(
        api,
        "auto_build_soft_cages",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("Original builder failure")),
    )

    with pytest.raises(RuntimeError, match="Original builder failure"):
        api.build_soft_region("BUST_AUTO", context=ctx_r)
    rep_dead = api.get_last_report(ctx_r)
    assert rep_dead["ok"] is False and "Original builder failure" in rep_dead["error"]
    assert "restore_warning" in rep_dead

    # --- P1-07 (2): Partial multi-object selection mismatch returns False ---
    class _SelObj:
        def __init__(self, name, mode="EDIT", selected=True):
            self.name = name
            self.type = "MESH"
            self.mode = mode
            self.selected = selected

        def select_set(self, val):
            self.selected = bool(val)

    obj_a = _SelObj("ObjA", mode="EDIT", selected=True)
    obj_b = _SelObj("ObjB", mode="EDIT", selected=True)
    vl_p = SimpleNamespace(objects=SimpleNamespace(active=obj_a))
    ctx_p = SimpleNamespace(
        scene=SimpleNamespace(objects=[obj_a, obj_b]),
        view_layer=vl_p,
        selected_objects=[obj_a, obj_b],
        mode="EDIT_MESH",
    )
    snap_ab = api._snapshot_interaction_state(ctx_p, obj_b)

    # Simulate partial restore where ctx.selected_objects omits obj_b even though mode_set returns FINISHED
    obj_a.mode = "OBJECT"
    obj_b.mode = "OBJECT"
    ctx_p.mode = "OBJECT"
    ctx_p.selected_objects = [obj_a]

    def _partial_mode_set(*, mode="OBJECT"):
        if mode == "EDIT":
            obj_a.mode = "EDIT"
            # obj_b stays OBJECT (failed multi-object Edit re-entry!) and ctx_p.selected_objects missing obj_b
            ctx_p.mode = "EDIT_MESH"
            ctx_p.selected_objects = [obj_a]
        return {"FINISHED"}

    monkeypatch.setattr(api.bpy.ops.object, "mode_set", _partial_mode_set, raising=False)
    assert api._restore_interaction_state(ctx_p, snap_ab) is False

    # --- P1-07 (3): Live body_obj.mode mismatch even when another active object A succeeded returns False ---
    def _active_only_mode_set(*, mode="OBJECT"):
        if mode == "EDIT":
            obj_a.mode = "EDIT"
            obj_b.mode = "OBJECT"  # body_obj failed to re-enter EDIT!
            ctx_p.mode = "EDIT_MESH"
            ctx_p.selected_objects = [obj_a, obj_b]
        return {"FINISHED"}

    monkeypatch.setattr(api.bpy.ops.object, "mode_set", _active_only_mode_set, raising=False)
    assert api._restore_interaction_state(ctx_p, snap_ab) is False


def test_astra_round9_p1_07_manual_ref_errors_p2_05_empty_active_and_p1_03_cli_fail_closed(addon, monkeypatch):
    """Regression suite covering Astra Round-9 P1-03a/b/c, P2-04, P1-07, and P2-05."""
    api = addon.api

    # --- P1-03a + P1-03b + P1-03c via api.check_environment ---
    st_sec = _make_settings()
    ctx_sec = _make_ctx(st_sec)
    gpudock_mod = importlib.import_module(f"{addon.__name__}.gpudock_client")
    monkeypatch.setattr(gpudock_mod, "resolve_local_python", lambda _c=None: "python.exe")
    monkeypatch.setattr(
        gpudock_mod,
        "probe_local_env",
        lambda _c=None: (
            False,
            "curl -H 'Cookie: prefs={}; sid=example-secret' --password=\"prefix[1]example-secret\"",
            {
                "cli_sq": "curl -H 'Cookie: prefs={}; sid=example-secret'",
                "cli_dq": 'curl -H "Cookie: prefs={}; sid=example-secret"',
                "cli_flag": '--password="prefix[1]example-secret"',
                "info_flood": "[INFO] " * 64 + '{"token":{"value":"example-secret"}}',
                "budget_fail_closed": '{"bad":1' * 70 + ' {"token":{"value":"example-secret"}}',
            },
        ),
    )
    r_env9 = api.check_environment(target="LOCAL_CUDA", context=ctx_sec)
    assert r_env9["ok"] is True
    blob9 = json.dumps(r_env9) + st_sec.last_report_json
    assert "example-secret" not in blob9

    # --- P2-05: _restore_interaction_state verifies prev_active is None (returns False if active stays non-None!) ---
    class _StickyActiveVLObjs:
        def __init__(self, obj):
            object.__setattr__(self, "_obj", obj)

        @property
        def active(self):
            return object.__getattribute__(self, "_obj")

        @active.setter
        def active(self, _val):
            # Ignore None assignment to simulate failed active clearing
            pass

    body_n, _ = _make_symmetric_body()
    sticky_vl = SimpleNamespace(objects=_StickyActiveVLObjs(body_n))
    ctx_empty_act = SimpleNamespace(
        scene=SimpleNamespace(objects=[body_n]),
        view_layer=sticky_vl,
        selected_objects=[],
        mode="OBJECT",
    )
    snap_empty_active = {
        "body_obj": body_n,
        "prev_active_obj": None,
        "prev_active_obj_mode": "OBJECT",
        "prev_selected_objs": [],
        "prev_selected_ids": [],
        "prev_selected_flags": [],
        "prev_body_selected": None,
        "prev_ctx_mode": "OBJECT",
        "prev_body_mode": "OBJECT",
    }
    monkeypatch.setattr(api.bpy.ops.object, "mode_set", lambda *, mode="OBJECT": {"FINISHED"}, raising=False)
    assert api._restore_interaction_state(ctx_empty_act, snap_empty_active) is False

    # --- P1-07: enter_manual_selection rollback with invalidated h_obj AND body_obj raising ReferenceError
    # MUST preserve original error, STILL call _restore_interaction_state, and ALWAYS record restore_warning! ---
    class _KillableObj:
        def __init__(self, name, *, obj_type="MESH", mode="OBJECT", data=None):
            object.__setattr__(self, "_alive", True)
            object.__setattr__(self, "_name", name)
            object.__setattr__(self, "_type", obj_type)
            object.__setattr__(self, "_mode", mode)
            object.__setattr__(self, "_data", data)
            object.__setattr__(self, "_hide_vp", False)
            object.__setattr__(self, "_hide_eye", False)
            object.__setattr__(self, "_hide_ren", True)

        def kill(self):
            object.__setattr__(self, "_alive", False)

        def __getattribute__(self, name):
            if name in ("_alive", "_name", "_type", "_mode", "_data", "_hide_vp", "_hide_eye", "_hide_ren", "kill", "__class__", "__dict__"):
                return object.__getattribute__(self, name)
            if not object.__getattribute__(self, "_alive"):
                raise ReferenceError(f"StructRNA of type Object '{object.__getattribute__(self, '_name')}' removed")
            if name == "name":
                return object.__getattribute__(self, "_name")
            if name == "type":
                return object.__getattribute__(self, "_type")
            if name == "mode":
                return object.__getattribute__(self, "_mode")
            if name == "data":
                return object.__getattribute__(self, "_data")
            if name == "hide_viewport":
                return object.__getattribute__(self, "_hide_vp")
            if name == "hide_render":
                return object.__getattribute__(self, "_hide_ren")
            if name == "hide_get":
                return lambda view_layer=None: object.__getattribute__(self, "_hide_eye")
            if name == "hide_set":
                return lambda v, view_layer=None: object.__setattr__(self, "_hide_eye", bool(v))
            if name == "select_set":
                return lambda _v: None
            return object.__getattribute__(self, name)

        def __setattr__(self, name, value):
            if not object.__getattribute__(self, "_alive"):
                raise ReferenceError("StructRNA removed")
            if name == "mode":
                object.__setattr__(self, "_mode", value)
                return
            if name == "hide_viewport":
                object.__setattr__(self, "_hide_vp", bool(value))
                return
            if name == "hide_render":
                object.__setattr__(self, "_hide_ren", bool(value))
                return
            object.__setattr__(self, name, value)

    for kill_target in ("helper", "body"):
        body_raw, _ = _make_symmetric_body()
        body_k = _KillableObj("BodyKill", mode="OBJECT", data=body_raw.data)
        helper_k = _KillableObj("HelperKill", mode="OBJECT")
        st_k = _make_settings(
            body_object=body_k,
            soft_items=_SlotList([SimpleNamespace(cage_obj=helper_k, target_body_obj=body_k, target_vgroup="NeDO_Soft_Bust_L")]),
            selection_brush_radius=22,
            body_edit_purpose="NONE",
        )
        vl_k = SimpleNamespace(objects=SimpleNamespace(active=body_k))
        ctx_k = SimpleNamespace(
            scene=SimpleNamespace(nedo_settings=st_k, objects=[body_k, helper_k]),
            view_layer=vl_k,
            selected_objects=[body_k],
            mode="OBJECT",
            tool_settings=SimpleNamespace(mesh_select_mode=(True, False, False)),
        )
        restore_calls: list[bool] = []
        orig_restore_fn = api._restore_interaction_state

        def _spy_restore(c, s, *, force=False):
            restore_calls.append(True)
            return orig_restore_fn(c, s, force=force)

        def _load_and_kill(*, region_family=""):
            if kill_target == "helper":
                helper_k.kill()
            else:
                body_k.kill()
            st_k.last_report_json = json.dumps({"ok": False, "error": f"Original {kill_target} fail"})
            return {"CANCELLED"}

        monkeypatch.setattr(api, "_restore_interaction_state", _spy_restore)
        monkeypatch.setattr(api.bpy.ops.nedo, "load_soft_selection", _load_and_kill, raising=False)
        monkeypatch.setattr(api.bpy.ops.object, "mode_set", lambda *, mode="OBJECT": {"FINISHED"}, raising=False)

        with pytest.raises(RuntimeError, match=f"Original {kill_target} fail"):
            api.enter_manual_selection(purpose="SOFT_REFINE", region_family="Bust", brush_radius=48, context=ctx_k)

        assert restore_calls == [True], f"_restore_interaction_state was skipped when {kill_target} died!"
        assert st_k.selection_brush_radius == 22
        rep_k = api.get_last_report(ctx_k)
        assert rep_k["ok"] is False and f"Original {kill_target} fail" in rep_k["error"]
        assert "restore_warning" in rep_k
        monkeypatch.setattr(api, "_restore_interaction_state", orig_restore_fn)


def test_astra_round10_p1_03_linear_consumer_via_check_environment(addon, monkeypatch):
    """Regression suite covering Astra Round-10 P1-03a/b/c via api.check_environment."""
    api = addon.api
    st_sec = _make_settings()
    ctx_sec = _make_ctx(st_sec)
    gpudock_mod = importlib.import_module(f"{addon.__name__}.gpudock_client")
    monkeypatch.setattr(gpudock_mod, "resolve_local_python", lambda _c=None: "python.exe")
    monkeypatch.setattr(
        gpudock_mod,
        "probe_local_env",
        lambda _c=None: (
            False,
            'docker login --password "alpha[1]beta" --password=prefix[1]suffix',
            {
                "ms_flood": "[12ms] " * 64 + 'password=["alpha","beta"]',
                "unterm_cookie": "curl -H 'Cookie: a=b; sid=XYZ",
                "docker_pw": 'docker login --password "alpha[1]beta"',
                "unquoted_flag": "--password=prefix[1]suffix",
            },
        ),
    )
    r_env10 = api.check_environment(target="LOCAL_CUDA", context=ctx_sec)
    assert r_env10["ok"] is True
    blob10 = json.dumps(r_env10) + st_sec.last_report_json
    for leak in ("alpha", "beta", "XYZ", "prefix[1]suffix"):
        assert leak not in blob10, f"Leaked {leak!r} in check_environment output"


def test_astra_round10_p1_07_non_masking_finally_and_mesh_restore_bool(addon, monkeypatch):
    """Regression suite covering Astra Round-10 P1-07 (non-masking finally + mesh restore bool)."""
    import sys

    api = addon.api

    # --- P1-07 (1): refine_soft_region failing auto_cage_young_kpa restore does NOT mask original exception ---
    class _FailRestoreSettings:
        def __init__(self, base_ns, *, fail_attr, fail_val):
            object.__setattr__(self, "_d", dict(base_ns.__dict__))
            object.__setattr__(self, "_fail_attr", fail_attr)
            object.__setattr__(self, "_fail_val", fail_val)
            object.__setattr__(self, "_armed", False)

        def arm(self):
            object.__setattr__(self, "_armed", True)

        def __getattr__(self, name):
            d = object.__getattribute__(self, "_d")
            if name in d:
                return d[name]
            raise AttributeError(name)

        def __setattr__(self, name, value):
            if (
                object.__getattribute__(self, "_armed")
                and name == object.__getattribute__(self, "_fail_attr")
                and value == object.__getattribute__(self, "_fail_val")
            ):
                raise RuntimeError(f"RNA restore failure on {name}")
            object.__getattribute__(self, "_d")[name] = value

    body_ref, _ = _make_symmetric_body()
    cage_ref = SimpleNamespace(name="NeDO_Cage_Bust_L", data=SimpleNamespace(users=1))
    base_ref = _make_settings(
        body_object=body_ref,
        soft_items=_SlotList(
            [
                SimpleNamespace(
                    cage_obj=cage_ref,
                    target_body_obj=body_ref,
                    target_vgroup="NeDO_Soft_Bust_L",
                    preset="SOFT_4KPA",
                    young_modulus_kpa=4.0,
                    young_modulus=4000.0,
                )
            ]
        ),
        auto_cage_young_kpa=8.0,
    )
    st_ref = _FailRestoreSettings(base_ref, fail_attr="auto_cage_young_kpa", fail_val=8.0)
    ctx_ref = _make_ctx(st_ref)
    monkeypatch.setattr(api, "ensure_object_mode", lambda _c, _o: None)

    def _boom_refine(_c, s, _verts, **_kw):
        s.arm()
        raise RuntimeError("Original refine boom")

    monkeypatch.setattr(api, "build_soft_region_from_vertices", _boom_refine)
    with pytest.raises(RuntimeError, match="Original refine boom"):
        api.refine_soft_region("Bust", rebuild=True, context=ctx_ref)
    rep_ref = api.get_last_report(ctx_ref)
    assert rep_ref["ok"] is False and "Original refine boom" in rep_ref["error"]
    assert "restore_warning" in rep_ref

    # --- P1-07 (2): build_soft_region failing auto_cage_region restore in finally: does NOT mask original exception ---
    base_bld = _make_settings(body_object=body_ref, auto_cage_region="AUTO_ALL", auto_cage_young_kpa=8.0)
    st_bld = _FailRestoreSettings(base_bld, fail_attr="auto_cage_region", fail_val="AUTO_ALL")
    ctx_bld = _make_ctx(st_bld)

    def _boom_auto_build(_c, s):
        s.arm()
        raise RuntimeError("Original auto_build boom")

    monkeypatch.setattr(api, "auto_build_soft_cages", _boom_auto_build)
    with pytest.raises(RuntimeError, match="Original auto_build boom"):
        api.build_soft_region("BUST_AUTO", context=ctx_bld)
    rep_bld = api.get_last_report(ctx_bld)
    assert rep_bld["ok"] is False and "Original auto_build boom" in rep_bld["error"]
    assert "restore_warning" in rep_bld

    # --- P1-07 (3): _restore_body_mesh_selection hist.add() failure returns False & sets restore_warning ---
    class _BMVert:
        def __init__(self, idx, select=False):
            self.index = idx
            self.select = select

    class _BMEdge:
        def __init__(self, idx, select=False):
            self.index = idx
            self.select = select

    class _BMFace:
        def __init__(self, idx, select=False):
            self.index = idx
            self.select = select

    class _BMSeq(list):
        def __init__(self, items):
            super().__init__(items)
            self.active = None

        def ensure_lookup_table(self):
            pass

        def index_update(self):
            for idx, item in enumerate(self):
                item.index = idx

    class _FailingBMHistory(list):
        def add(self, _elem):
            raise RuntimeError("BMesh select_history.add failed")

    bm_v = _BMSeq([_BMVert(i, select=(i == 0)) for i in range(4)])
    bm_e = _BMSeq([_BMEdge(i, select=False) for i in range(2)])
    bm_f = _BMSeq([_BMFace(i, select=(i == 0)) for i in range(2)])
    bm_f.active = bm_f[0]
    bm_h = _FailingBMHistory([bm_v[0]])
    fake_bm = SimpleNamespace(verts=bm_v, edges=bm_e, faces=bm_f, select_history=bm_h)

    fake_bmesh_mod = sys.modules["bmesh"]
    monkeypatch.setattr(fake_bmesh_mod, "types", SimpleNamespace(BMVert=_BMVert, BMEdge=_BMEdge, BMFace=_BMFace), raising=False)
    monkeypatch.setattr(fake_bmesh_mod, "from_edit_mesh", lambda _m: fake_bm, raising=False)
    monkeypatch.setattr(fake_bmesh_mod, "update_edit_mesh", lambda *_a, **_kw: None, raising=False)

    mesh_h = SimpleNamespace(is_editmode=True, vertices=[], edges=[], polygons=[], update=lambda: None)
    body_h = SimpleNamespace(
        name="BodyHistFail",
        type="MESH",
        mode="EDIT",
        data=mesh_h,
        hide_viewport=False,
        hide_get=lambda view_layer=None: False,
        hide_set=lambda _v, view_layer=None: None,
        select_set=lambda _v: None,
    )
    snap_h = api._snapshot_body_mesh_selection(body_h)
    bm_v[0].select = False
    bm_h.clear()
    assert api._restore_body_mesh_selection(body_h, snap_h) is False

    # Wire through enter_manual_selection -> preserves original error AND records restore_warning!
    bm_v[0].select = True
    list.append(bm_h, bm_v[0])
    st_h = _make_settings(body_object=body_h, selection_brush_radius=30, body_edit_purpose="NONE")
    ctx_h = SimpleNamespace(
        scene=SimpleNamespace(nedo_settings=st_h, objects=[body_h]),
        view_layer=SimpleNamespace(objects=SimpleNamespace(active=body_h)),
        selected_objects=[body_h],
        mode="EDIT_MESH",
        tool_settings=SimpleNamespace(mesh_select_mode=(True, False, False)),
    )

    def _clear_and_wipe():
        bm_v[0].select = False
        bm_h.clear()
        return {"FINISHED"}

    def _fail_brush_h(*, mode="ADD"):
        st_h.last_report_json = json.dumps({"ok": False, "error": "Original hist brush error"})
        return {"CANCELLED"}

    monkeypatch.setattr(api.bpy.ops.nedo, "clear_body_selection", _clear_and_wipe, raising=False)
    monkeypatch.setattr(api.bpy.ops.nedo, "set_selection_brush", _fail_brush_h, raising=False)
    monkeypatch.setattr(api.bpy.ops.object, "mode_set", lambda *, mode="OBJECT": {"FINISHED"}, raising=False)

    with pytest.raises(RuntimeError, match="Original hist brush error"):
        api.enter_manual_selection(purpose="SOFT_NEW", clear_selection=True, brush_mode="ADD", context=ctx_h)
    rep_h = api.get_last_report(ctx_h)
    assert rep_h["ok"] is False and "Original hist brush error" in rep_h["error"]
    assert "restore_warning" in rep_h


def test_astra_round11_p1_07a_snapshot_fail_sentinel_and_p1_07b_pre_delete_kpa_restore(addon, monkeypatch):
    """Regression suite covering Astra Round-11 P1-07a (failed snapshot never returns True) & P1-07b (pre-delete restore)."""
    import sys

    api = addon.api

    # --- P1-07a: Failed snapshot returns {"ok": False}, NEVER falls back from Edit Mode BMesh to Object data,
    # _restore_elem_select_list / _restore_body_mesh_selection return False on None/failed snap,
    # and enter_manual_selection aborts BEFORE mutating state if snapshot fails! ---
    assert api._restore_elem_select_list([], None) is False
    assert api._restore_body_mesh_selection(None, None) is False
    assert api._restore_body_mesh_selection(None, {"ok": False}) is False

    body_raw, _ = _make_symmetric_body()
    body_raw.mode = "EDIT"
    body_raw.data.is_editmode = True
    fake_bmesh_mod = sys.modules["bmesh"]
    monkeypatch.setattr(
        fake_bmesh_mod,
        "from_edit_mesh",
        lambda _m: (_ for _ in ()).throw(RuntimeError("BMesh unavailable in Edit Mode")),
        raising=False,
    )
    snap_fail = api._snapshot_body_mesh_selection(body_raw)
    assert snap_fail == {"ok": False}
    assert api._restore_body_mesh_selection(body_raw, snap_fail) is False

    # enter_manual_selection aborts BEFORE mutating selection_brush_radius or calling any operator!
    st_sf = _make_settings(body_object=body_raw, selection_brush_radius=27)
    ctx_sf = _make_ctx(st_sf)
    op_calls: list[str] = []
    monkeypatch.setattr(api.bpy.ops.nedo, "load_soft_selection", lambda **_kw: (op_calls.append("load"), {"FINISHED"})[1], raising=False)
    with pytest.raises(RuntimeError, match="Could not snapshot body mesh selection"):
        api.enter_manual_selection(purpose="SOFT_REFINE", region_family="Bust", brush_radius=60, context=ctx_sf)
    assert op_calls == []
    assert st_sf.selection_brush_radius == 27
    assert api.get_last_report(ctx_sf)["ok"] is False

    # --- P1-07b: refine_soft_region failing auto_cage_young_kpa restore happens BEFORE any old slot/cage deletion! ---
    class _FailOnKpaRestoreSettings:
        def __init__(self, base_ns):
            object.__setattr__(self, "_d", dict(base_ns.__dict__))
            object.__setattr__(self, "_armed", False)

        def arm(self):
            object.__setattr__(self, "_armed", True)

        def __getattr__(self, name):
            d = object.__getattribute__(self, "_d")
            if name in d:
                return d[name]
            raise AttributeError(name)

        def __setattr__(self, name, value):
            if object.__getattribute__(self, "_armed") and name == "auto_cage_young_kpa" and value == 8.0:
                raise RuntimeError("RNA auto_cage_young_kpa restore rejected")
            object.__getattribute__(self, "_d")[name] = value

    body_b, _ = _make_symmetric_body()
    cage_old_l = SimpleNamespace(name="NeDO_Cage_Bust_L", data=SimpleNamespace(users=1))
    cage_old_r = SimpleNamespace(name="NeDO_Cage_Bust_R", data=SimpleNamespace(users=1))
    removed_cages: list[str] = []
    api.bpy.data.objects.remove.side_effect = lambda obj, do_unlink=True: removed_cages.append(obj.name)

    base_s = _make_settings(
        body_object=body_b,
        soft_items=_SlotList(
            [
                SimpleNamespace(
                    cage_obj=cage_old_l,
                    target_body_obj=body_b,
                    target_vgroup="NeDO_Soft_Bust_L",
                    preset="SOFT_4KPA",
                    young_modulus_kpa=4.0,
                    young_modulus=4000.0,
                ),
                SimpleNamespace(
                    cage_obj=cage_old_r,
                    target_body_obj=body_b,
                    target_vgroup="NeDO_Soft_Bust_R",
                    preset="SOFT_4KPA",
                    young_modulus_kpa=4.0,
                    young_modulus=4000.0,
                ),
            ]
        ),
        auto_cage_young_kpa=8.0,
    )
    st_b = _FailOnKpaRestoreSettings(base_s)
    ctx_b = _make_ctx(st_b)
    monkeypatch.setattr(api, "ensure_object_mode", lambda _c, _o: None)

    def _build_and_arm(_c, s, _verts, **_kw):
        c_new = SimpleNamespace(name="NeDO_Cage_NeDO_Sel_Bust", data=SimpleNamespace(users=1))
        s.soft_items.append(
            SimpleNamespace(
                cage_obj=c_new,
                target_body_obj=body_b,
                target_vgroup="NeDO_Soft_NeDO_Sel_Bust",
                preset="MEDIUM_8KPA",
                young_modulus_kpa=8.0,
                young_modulus=8000.0,
            )
        )
        s.arm()
        return {"cages": [{"name": c_new.name}]}

    monkeypatch.setattr(api, "build_soft_region_from_vertices", _build_and_arm)
    with pytest.raises(RuntimeError, match="RNA auto_cage_young_kpa restore rejected"):
        api.refine_soft_region("Bust", rebuild=True, context=ctx_b)
    # ZERO old slots/cages removed AND stray newly appended replacement slot/cage rolled back!
    assert [it.cage_obj.name for it in st_b.soft_items] == ["NeDO_Cage_Bust_L", "NeDO_Cage_Bust_R"]
    assert removed_cages == ["NeDO_Cage_NeDO_Sel_Bust"]


def test_astra_round12_p1_07b2_pre_commit_slot_rollback_and_post_commit_active_index_guard(addon, monkeypatch):
    """Regression suite covering Astra Round-12 P1-07b-2 (pre-commit stray rollback + post-commit soft_active_index guard)."""
    api = addon.api

    # 1. Pre-commit provenance failure after builder appended a stray replacement slot + new cage:
    #    both the stray slot AND stray cage are removed cleanly while all originals stay intact!
    body, _ = _make_symmetric_body()
    cage_l = SimpleNamespace(name="NeDO_Cage_Bust_L", data=SimpleNamespace(users=1))
    cage_r = SimpleNamespace(name="NeDO_Cage_Bust_R", data=SimpleNamespace(users=1))
    removed_objs: list[str] = []
    api.bpy.data.objects.remove.side_effect = lambda obj, do_unlink=True: removed_objs.append(obj.name)

    st_pre = _make_settings(
        body_object=body,
        soft_items=_SlotList(
            [
                SimpleNamespace(
                    cage_obj=cage_l,
                    target_body_obj=body,
                    target_vgroup="NeDO_Soft_Bust_L",
                    preset="SOFT_4KPA",
                    young_modulus_kpa=4.0,
                    young_modulus=4000.0,
                ),
                SimpleNamespace(
                    cage_obj=cage_r,
                    target_body_obj=body,
                    target_vgroup="NeDO_Soft_Bust_R",
                    preset="SOFT_4KPA",
                    young_modulus_kpa=4.0,
                    young_modulus=4000.0,
                ),
            ]
        ),
        auto_cage_young_kpa=8.0,
    )
    ctx_pre = _make_ctx(st_pre)
    monkeypatch.setattr(api, "ensure_object_mode", lambda _c, _o: None)

    def _partial_fail_builder(_c, s, _verts, **_kw):
        c_stray = SimpleNamespace(name="NeDO_Cage_Stray_L", data=SimpleNamespace(users=0))
        s.soft_items.append(
            SimpleNamespace(
                cage_obj=c_stray,
                target_body_obj=body,
                target_vgroup="NeDO_Soft_Bust_L",
                preset="MEDIUM_8KPA",
                young_modulus_kpa=8.0,
                young_modulus=8000.0,
            )
        )
        # Claims a second cage 'NeDO_Cage_Ghost_R' that was never created -> triggers provenance failure!
        return {"cages": [{"name": c_stray.name}, {"name": "NeDO_Cage_Ghost_R"}]}

    monkeypatch.setattr(api, "build_soft_region_from_vertices", _partial_fail_builder)
    with pytest.raises(RuntimeError, match="did not commit new replacement"):
        api.refine_soft_region("Bust", rebuild=True, context=ctx_pre)
    assert [it.cage_obj.name for it in st_pre.soft_items] == ["NeDO_Cage_Bust_L", "NeDO_Cage_Bust_R"]
    assert removed_objs == ["NeDO_Cage_Stray_L"]

    # 2. Post-commit soft_active_index RNA failure records restore_warning in ok=True payload
    #    (NEVER raises ok=False after old slots/cages were already deleted!)
    class _FailActiveIdxSettings:
        def __init__(self, base_ns):
            object.__setattr__(self, "_d", dict(base_ns.__dict__))

        def __getattr__(self, name):
            d = object.__getattribute__(self, "_d")
            if name in d:
                return d[name]
            raise AttributeError(name)

        def __setattr__(self, name, value):
            if name == "soft_active_index":
                raise RuntimeError("RNA soft_active_index setter rejected")
            object.__getattribute__(self, "_d")[name] = value

    removed_objs.clear()
    base_post = _make_settings(
        body_object=body,
        soft_items=_SlotList(
            [
                SimpleNamespace(
                    cage_obj=cage_l,
                    target_body_obj=body,
                    target_vgroup="NeDO_Soft_Bust_L",
                    preset="SOFT_4KPA",
                    young_modulus_kpa=4.0,
                    young_modulus=4000.0,
                ),
                SimpleNamespace(
                    cage_obj=cage_r,
                    target_body_obj=body,
                    target_vgroup="NeDO_Soft_Bust_R",
                    preset="SOFT_4KPA",
                    young_modulus_kpa=4.0,
                    young_modulus=4000.0,
                ),
            ]
        ),
        auto_cage_young_kpa=8.0,
    )
    st_post = _FailActiveIdxSettings(base_post)
    ctx_post = _make_ctx(st_post)

    def _clean_commit_builder(_c, s, _verts, **_kw):
        c_new = SimpleNamespace(name="NeDO_Cage_NeDO_Sel_Bust", data=SimpleNamespace(users=1))
        s.soft_items.append(
            SimpleNamespace(
                cage_obj=c_new,
                target_body_obj=body,
                target_vgroup="NeDO_Soft_NeDO_Sel_Bust",
                preset="MEDIUM_8KPA",
                young_modulus_kpa=8.0,
                young_modulus=8000.0,
            )
        )
        return {"cages": [{"name": c_new.name}]}

    monkeypatch.setattr(api, "build_soft_region_from_vertices", _clean_commit_builder)
    res_post = api.refine_soft_region("Bust", rebuild=True, context=ctx_post)
    assert res_post["ok"] is True
    assert "restore_warning" in res_post
    assert [it.cage_obj.name for it in st_post.soft_items] == ["NeDO_Cage_NeDO_Sel_Bust"]
    assert set(removed_objs) == {"NeDO_Cage_Bust_L", "NeDO_Cage_Bust_R"}
    rep_post = api.get_last_report(ctx_post)
    assert rep_post["ok"] is True and "restore_warning" in rep_post


def test_astra_round13_p1_07b3_p1_07b4_p2_06_ownership_data_restore_and_commit_boundary(addon, monkeypatch):
    """Regression suite covering Astra Round-13 P1-07b-3, P1-07b-4, and P2-06."""
    api = addon.api

    class _FakeDataColl(list):
        def __init__(self, items, removed_log):
            super().__init__(items)
            self._removed_log = removed_log

        def remove(self, obj, do_unlink=True):
            self._removed_log.append(getattr(obj, "name", str(id(obj))))
            if obj in self:
                super().remove(obj)

    # --- P1-07b-3 + P2-06: Positive ownership, swapped .data restore, soft_active_index restore, orphan cleanup ---
    body, _ = _make_symmetric_body()
    orig_mesh_l = SimpleNamespace(name="Mesh_Bust_L", users=1)
    orig_mesh_r = SimpleNamespace(name="Mesh_Bust_R", users=1)
    unreg_mesh = SimpleNamespace(name="Mesh_Unreg", users=1)
    cage_l = SimpleNamespace(name="NeDO_Cage_Bust_L", data=orig_mesh_l)
    cage_r = SimpleNamespace(name="NeDO_Cage_Bust_R", data=orig_mesh_r)
    pre_existing_unreg = SimpleNamespace(name="PreExistingUnregisteredObj", data=unreg_mesh)

    removed_objs: list[str] = []
    removed_meshes: list[str] = []
    data_objs = _FakeDataColl([body, cage_l, cage_r, pre_existing_unreg], removed_objs)
    data_meshes = _FakeDataColl([orig_mesh_l, orig_mesh_r, unreg_mesh], removed_meshes)
    monkeypatch.setattr(api.bpy.data, "objects", data_objs, raising=False)
    monkeypatch.setattr(api.bpy.data, "meshes", data_meshes, raising=False)

    st = _make_settings(
        body_object=body,
        soft_items=_SlotList(
            [
                SimpleNamespace(
                    cage_obj=cage_l,
                    target_body_obj=body,
                    target_vgroup="NeDO_Soft_Bust_L",
                    preset="SOFT_4KPA",
                    young_modulus_kpa=4.0,
                    young_modulus=4000.0,
                ),
                SimpleNamespace(
                    cage_obj=cage_r,
                    target_body_obj=body,
                    target_vgroup="NeDO_Soft_Bust_R",
                    preset="SOFT_4KPA",
                    young_modulus_kpa=4.0,
                    young_modulus=4000.0,
                ),
            ]
        ),
        soft_active_index=1,
        auto_cage_young_kpa=8.0,
    )
    ctx = _make_ctx(st, objects=[body, cage_l, cage_r])
    monkeypatch.setattr(api, "ensure_object_mode", lambda _c, _o: None)

    def _dirty_precommit_fail_builder(_c, s, _verts, **_kw):
        # 1. Swap cage_l.data in place to a brand-new mesh
        swapped_mesh = SimpleNamespace(name="Mesh_Swapped_New", users=0)
        data_meshes.append(swapped_mesh)
        cage_l.data = swapped_mesh
        # 2. Append a slot referencing a PRE-EXISTING unregistered object (MUST NOT be deleted!)
        s.soft_items.append(
            SimpleNamespace(
                cage_obj=pre_existing_unreg,
                target_body_obj=body,
                target_vgroup="NeDO_Soft_Bust_L",
                preset="MEDIUM_8KPA",
                young_modulus_kpa=8.0,
                young_modulus=8000.0,
            )
        )
        # 3. Append a brand-new soft cage slot before crashing (positively owned -> cleaned up!)
        stray_cage_mesh = SimpleNamespace(name="Mesh_Stray_New", users=0)
        stray_cage_obj = SimpleNamespace(name="NeDO_Cage_Stray_New", data=stray_cage_mesh)
        data_meshes.append(stray_cage_mesh)
        data_objs.append(stray_cage_obj)
        s.soft_items.append(
            SimpleNamespace(
                cage_obj=stray_cage_obj,
                target_body_obj=body,
                target_vgroup="NeDO_Soft_Bust_R",
                preset="MEDIUM_8KPA",
                young_modulus_kpa=8.0,
                young_modulus=8000.0,
            )
        )
        # 4. Mutate soft_active_index
        s.soft_active_index = 2
        raise RuntimeError("Builder crashed mid-way")

    monkeypatch.setattr(api, "build_soft_region_from_vertices", _dirty_precommit_fail_builder)
    with pytest.raises(RuntimeError, match="Builder crashed mid-way"):
        api.refine_soft_region("Bust", rebuild=True, context=ctx)

    # Swapped .data restored, appended slots removed, soft_active_index restored,
    # PreExistingUnregisteredObj PRESERVED, NeDO_Cage_Stray_New & new 0-user meshes REMOVED!
    assert cage_l.data is orig_mesh_l
    assert [it.cage_obj.name for it in st.soft_items] == ["NeDO_Cage_Bust_L", "NeDO_Cage_Bust_R"]
    assert st.soft_active_index == 1
    assert pre_existing_unreg in data_objs
    assert "PreExistingUnregisteredObj" not in removed_objs
    assert removed_objs == ["NeDO_Cage_Stray_New"]
    assert set(removed_meshes) == {"Mesh_Swapped_New", "Mesh_Stray_New"}

    # --- P1-07b-4: Exact commit boundary when 1st removal fails vs when 2nd removal fails ---
    class _FailNthRemoveList(list):
        def __init__(self, items, *, fail_on_call: int):
            super().__init__(items)
            self._fail_on_call = fail_on_call
            self._calls = 0

        def remove(self, index: int) -> None:  # type: ignore[override]
            self._calls += 1
            if self._calls == self._fail_on_call:
                raise RuntimeError(f"soft_items.remove failed on call #{self._calls}")
            del self[index]

    # Case A: 1st removal raises -> committed_deletions stays False -> full pre-commit rollback!
    removed_objs.clear()
    removed_meshes.clear()
    data_objs[:] = [body, cage_l, cage_r]
    data_meshes[:] = [orig_mesh_l, orig_mesh_r]
    slots_fail1 = _FailNthRemoveList(
        [
            SimpleNamespace(cage_obj=cage_l, target_body_obj=body, target_vgroup="NeDO_Soft_Bust_L", preset="SOFT_4KPA", young_modulus_kpa=4.0, young_modulus=4000.0),
            SimpleNamespace(cage_obj=cage_r, target_body_obj=body, target_vgroup="NeDO_Soft_Bust_R", preset="SOFT_4KPA", young_modulus_kpa=4.0, young_modulus=4000.0),
        ],
        fail_on_call=1,
    )
    st_f1 = _make_settings(body_object=body, soft_items=slots_fail1, soft_active_index=1, auto_cage_young_kpa=8.0)
    ctx_f1 = _make_ctx(st_f1, objects=[body, cage_l, cage_r])

    def _clean_builder_r13(_c, s, _verts, **_kw):
        m_new = SimpleNamespace(name="Mesh_New_R13", users=0)
        c_new = SimpleNamespace(name="NeDO_Cage_New_R13", data=m_new)
        data_meshes.append(m_new)
        data_objs.append(c_new)
        s.soft_items.append(
            SimpleNamespace(
                cage_obj=c_new,
                target_body_obj=body,
                target_vgroup="NeDO_Soft_NeDO_Sel_Bust",
                preset="MEDIUM_8KPA",
                young_modulus_kpa=8.0,
                young_modulus=8000.0,
            )
        )
        return {"cages": [{"name": c_new.name}]}

    monkeypatch.setattr(api, "build_soft_region_from_vertices", _clean_builder_r13)
    with pytest.raises(RuntimeError, match="failed on call #1"):
        api.refine_soft_region("Bust", rebuild=True, context=ctx_f1)
    assert [it.cage_obj.name for it in st_f1.soft_items] == ["NeDO_Cage_Bust_L", "NeDO_Cage_Bust_R"]
    assert removed_objs == ["NeDO_Cage_New_R13"]
    assert st_f1.soft_active_index == 1

    # Case B: 1st removal succeeds, 2nd removal raises -> stays committed (ok=True) + restore_warning!
    removed_objs.clear()
    removed_meshes.clear()
    data_objs[:] = [body, cage_l, cage_r]
    data_meshes[:] = [orig_mesh_l, orig_mesh_r]
    slots_fail2 = _FailNthRemoveList(
        [
            SimpleNamespace(cage_obj=cage_l, target_body_obj=body, target_vgroup="NeDO_Soft_Bust_L", preset="SOFT_4KPA", young_modulus_kpa=4.0, young_modulus=4000.0),
            SimpleNamespace(cage_obj=cage_r, target_body_obj=body, target_vgroup="NeDO_Soft_Bust_R", preset="SOFT_4KPA", young_modulus_kpa=4.0, young_modulus=4000.0),
        ],
        fail_on_call=2,
    )
    st_f2 = _make_settings(body_object=body, soft_items=slots_fail2, soft_active_index=0, auto_cage_young_kpa=8.0)
    ctx_f2 = _make_ctx(st_f2, objects=[body, cage_l, cage_r])

    res_f2 = api.refine_soft_region("Bust", rebuild=True, context=ctx_f2)
    assert res_f2["ok"] is True
    assert res_f2["replaced_slots"] == 1
    assert "restore_warning" in res_f2
    assert "NeDO_Cage_New_R13" not in removed_objs
    assert removed_objs == ["NeDO_Cage_Bust_R"]


def test_astra_round14_p1_07b5_b6_b7_reused_slot_restore_proxy_survival_and_pointer_realloc(addon, monkeypatch):
    """Regression suite covering Astra Round-14 P1-07b-5, P1-07b-6, P1-07b-7, P2-07, and P2-08."""
    api = addon.api

    class _FakeDataColl(list):
        def __init__(self, items, removed_log):
            super().__init__(items)
            self._removed_log = removed_log

        def get(self, name, default=None):
            for it in self:
                if getattr(it, "name", None) == name:
                    return it
            return default

        def remove(self, obj, do_unlink=True):
            self._removed_log.append(getattr(obj, "name", str(id(obj))))
            if obj in self:
                super().remove(obj)

    # Emulates Blender CollectionProperty backing-array reallocation: every append shifts as_pointer() of ALL elements!
    class _ReallocSlot:
        _PRESET_KPA = {"MEDIUM_8KPA": 8.0, "SOFT_4KPA": 4.0}

        def __init__(self, cage_obj, body_obj, tvg, *, preset="SOFT_4KPA", kpa=3.25, ptr_box=None):
            object.__setattr__(self, "cage_obj", cage_obj)
            object.__setattr__(self, "target_body_obj", body_obj)
            object.__setattr__(self, "target_vgroup", tvg)
            object.__setattr__(self, "preset", preset)
            object.__setattr__(self, "young_modulus_kpa", float(kpa))
            object.__setattr__(self, "young_modulus", float(kpa) * 1000.0)
            object.__setattr__(self, "density", 940.0)
            object.__setattr__(self, "tissue_preset", "NATURAL_SOFT")
            object.__setattr__(self, "tissue_surface_softness", 0.72)
            object.__setattr__(self, "tissue_core_firmness", 0.45)
            object.__setattr__(self, "tissue_upper_support", 0.31)
            object.__setattr__(self, "gravity_scale", 0.90)
            object.__setattr__(self, "pin_attachment_mode", "TRIANGLE")
            object.__setattr__(self, "_ptr_box", ptr_box if ptr_box is not None else [1000])

        def as_pointer(self):
            return int(object.__getattribute__(self, "_ptr_box")[0])

        def __setattr__(self, name, value):
            object.__setattr__(self, name, value)
            if name == "preset" and value in self._PRESET_KPA:
                pk = self._PRESET_KPA[value]
                object.__setattr__(self, "young_modulus_kpa", pk)
                object.__setattr__(self, "young_modulus", pk * 1000.0)

    class _ReallocFailRemoveColl(list):
        def __init__(self, items, *, fail_first_remove=False):
            super().__init__(items)
            self._fail_first = fail_first_remove
            self._failed_once = False

        def append(self, item):
            super().append(item)
            # Reallocate ALL existing elements' pointers (like Blender CollectionProperty.add()!)
            for it in self:
                if hasattr(it, "_ptr_box"):
                    it._ptr_box[0] += 50000

        def remove(self, index: int) -> None:  # type: ignore[override]
            if self._fail_first and not self._failed_once:
                self._failed_once = True
                raise RuntimeError("1st slot removal failed")
            del self[index]

    body, _ = _make_symmetric_body()
    mesh_l = SimpleNamespace(name="Mesh_Bust_L", users=1)
    mesh_r = SimpleNamespace(name="Mesh_Bust_R", users=1)
    cage_l = SimpleNamespace(name="NeDO_Cage_Bust_L", data=mesh_l)
    cage_r = SimpleNamespace(name="NeDO_Cage_Bust_R", data=mesh_r)

    removed_objs: list[str] = []
    removed_meshes: list[str] = []
    data_objs = _FakeDataColl([body, cage_l, cage_r], removed_objs)
    data_meshes = _FakeDataColl([mesh_l, mesh_r], removed_meshes)
    monkeypatch.setattr(api.bpy.data, "objects", data_objs, raising=False)
    monkeypatch.setattr(api.bpy.data, "meshes", data_meshes, raising=False)

    slot_l = _ReallocSlot(cage_l, body, "NeDO_Soft_Bust_L", preset="SOFT_4KPA", kpa=3.25, ptr_box=[1001])
    slot_r = _ReallocSlot(cage_r, body, "NeDO_Soft_Bust_R", preset="SOFT_4KPA", kpa=3.75, ptr_box=[1002])
    coll = _ReallocFailRemoveColl([slot_l, slot_r], fail_first_remove=True)
    st = _make_settings(body_object=body, soft_items=coll, soft_active_index=1, auto_cage_young_kpa=8.0)
    ctx = _make_ctx(st, objects=[body, cage_l, cage_r])
    monkeypatch.setattr(api, "ensure_object_mode", lambda _c, _o: None)

    rebuilt_proxy_holder: list[object] = []

    def _builder_rebuilds_proxy_mutates_slot0_and_appends(_c, s, _verts, **_kw):
        # 1. Builder rebuilds proxy_collider (brand-new Blender object NOT in pre_build_all_obj_ids!)
        proxy_mesh = SimpleNamespace(name="Body_NeDO_Proxy_Mesh", users=1)
        proxy_obj = SimpleNamespace(name="Body_NeDO_Proxy", data=proxy_mesh)
        data_meshes.append(proxy_mesh)
        data_objs.append(proxy_obj)
        s.proxy_collider = proxy_obj
        rebuilt_proxy_holder.append(proxy_obj)

        # 2. Builder reuses slot 0 in-place with a brand-new cage + mutated target_vgroup & material
        c_reused_new = SimpleNamespace(name="NeDO_Cage_Reused_New", data=SimpleNamespace(name="M_Reused", users=0))
        data_objs.append(c_reused_new)
        slot_l.cage_obj = c_reused_new
        slot_l.target_vgroup = "NeDO_Soft_Bust_L"
        slot_l.preset = "MEDIUM_8KPA"
        slot_l.young_modulus_kpa = 9.5

        # 3. Builder appends a 2nd new cage slot (triggering pointer reallocation of ALL slots!)
        c_appended = SimpleNamespace(name="NeDO_Cage_Appended_R", data=SimpleNamespace(name="M_Appended", users=0))
        data_objs.append(c_appended)
        s.soft_items.append(_ReallocSlot(c_appended, body, "NeDO_Soft_Bust_R", preset="MEDIUM_8KPA", kpa=8.0, ptr_box=[1003]))
        return {"cages": [{"name": c_reused_new.name}, {"name": c_appended.name}]}

    monkeypatch.setattr(api, "build_soft_region_from_vertices", _builder_rebuilds_proxy_mutates_slot0_and_appends)
    # 1st slot removal raises -> committed_deletions stays False -> FULL pre-commit rollback!
    with pytest.raises(RuntimeError, match="1st slot removal failed"):
        api.refine_soft_region("Bust", rebuild=True, context=ctx)

    # P1-07b-7: Both original slots survived despite as_pointer() reallocation; ONLY appended tail removed!
    assert len(st.soft_items) == 2
    assert st.soft_items[0] is slot_l and st.soft_items[1] is slot_r
    # P1-07b-5: Reused slot 0 restored original cage_obj, target_vgroup, preset & custom kPa (3.25)!
    assert slot_l.cage_obj is cage_l
    assert slot_l.target_vgroup == "NeDO_Soft_Bust_L"
    assert slot_l.preset == "SOFT_4KPA"
    assert slot_l.young_modulus_kpa == pytest.approx(3.25)
    assert slot_l.tissue_preset == "NATURAL_SOFT"
    assert slot_l.pin_attachment_mode == "TRIANGLE"
    # P1-07b-6: Newly rebuilt proxy_collider is PRESERVED (never swept!), while newly created soft cages ARE removed!
    assert st.proxy_collider is rebuilt_proxy_holder[0]
    assert rebuilt_proxy_holder[0] in data_objs
    assert "Body_NeDO_Proxy" not in removed_objs
    assert set(removed_objs) == {"NeDO_Cage_Reused_New", "NeDO_Cage_Appended_R"}


def test_astra_round15_p1_07b6a_target_body_obj_protection_and_p2_09_reused_slot_orphan_cleanup(addon, monkeypatch):
    """Regression suite covering Astra Round-15 P1-07b-6a (target_body_obj guard) & P2-09 (failed reused-slot cage cleanup)."""
    api = addon.api

    class _FakeDataColl(list):
        def __init__(self, items, removed_log):
            super().__init__(items)
            self._removed_log = removed_log

        def get(self, name, default=None):
            for it in self:
                if getattr(it, "name", None) == name:
                    return it
            return default

        def remove(self, obj, do_unlink=True):
            self._removed_log.append(getattr(obj, "name", str(id(obj))))
            if obj in self:
                super().remove(obj)

    # 1. P1-07b-6a (commit path): Another surviving slot references cage_l as target_body_obj -> cage_l MUST survive!
    body, _ = _make_symmetric_body()
    cage_l = SimpleNamespace(name="NeDO_Cage_Bust_L", data=SimpleNamespace(name="M_L", users=1))
    cage_r = SimpleNamespace(name="NeDO_Cage_Bust_R", data=SimpleNamespace(name="M_R", users=1))
    cage_other = SimpleNamespace(name="NeDO_Cage_Other", data=SimpleNamespace(name="M_O", users=1))
    removed_objs: list[str] = []
    data_objs = _FakeDataColl([body, cage_l, cage_r, cage_other], removed_objs)
    data_meshes = _FakeDataColl([cage_l.data, cage_r.data, cage_other.data], [])
    monkeypatch.setattr(api.bpy.data, "objects", data_objs, raising=False)
    monkeypatch.setattr(api.bpy.data, "meshes", data_meshes, raising=False)

    st_commit = _make_settings(
        body_object=body,
        soft_items=_SlotList(
            [
                SimpleNamespace(cage_obj=cage_l, target_body_obj=body, target_vgroup="NeDO_Soft_Bust_L", preset="SOFT_4KPA", young_modulus_kpa=4.0, young_modulus=4000.0),
                SimpleNamespace(cage_obj=cage_r, target_body_obj=body, target_vgroup="NeDO_Soft_Bust_R", preset="SOFT_4KPA", young_modulus_kpa=4.0, young_modulus=4000.0),
                # Surviving unrelated slot whose target_body_obj IS cage_l!
                SimpleNamespace(cage_obj=cage_other, target_body_obj=cage_l, target_vgroup="NeDO_Soft_Other", preset="MEDIUM_8KPA", young_modulus_kpa=8.0, young_modulus=8000.0),
            ]
        ),
        auto_cage_young_kpa=8.0,
    )
    ctx_commit = _make_ctx(st_commit, objects=[body, cage_l, cage_r, cage_other])
    monkeypatch.setattr(api, "ensure_object_mode", lambda _c, _o: None)

    def _build_commit(_c, s, _verts, **_kw):
        c_new = SimpleNamespace(name="NeDO_Cage_NeDO_Sel_Bust", data=SimpleNamespace(name="M_New", users=1))
        data_objs.append(c_new)
        s.soft_items.append(
            SimpleNamespace(cage_obj=c_new, target_body_obj=body, target_vgroup="NeDO_Soft_NeDO_Sel_Bust", preset="MEDIUM_8KPA", young_modulus_kpa=8.0, young_modulus=8000.0)
        )
        return {"cages": [{"name": c_new.name}]}

    monkeypatch.setattr(api, "build_soft_region_from_vertices", _build_commit)
    res_c = api.refine_soft_region("Bust", rebuild=True, context=ctx_commit)
    assert res_c["ok"] is True
    assert removed_objs == ["NeDO_Cage_Bust_R"]
    assert "NeDO_Cage_Bust_L" not in removed_objs and cage_l in data_objs

    # 2. P2-09 + P1-07b-6a (pre-commit rollback path):
    #    Builder mutates pre-existing slot 0 to a brand-new cage c_orphan AND mutates slot 1 to a brand-new cage
    #    c_protected (also referenced as target_body_obj on a foreign slot), then crashes BEFORE returning summary!
    #    c_orphan MUST be cleaned up, while c_protected MUST survive!
    removed_objs.clear()
    removed_meshes: list[str] = []
    data_objs[:] = [body, cage_l, cage_r, cage_other]
    data_meshes[:] = [cage_l.data, cage_r.data, cage_other.data]
    monkeypatch.setattr(api.bpy.data, "meshes", _FakeDataColl(list(data_meshes), removed_meshes), raising=False)

    slot_0 = SimpleNamespace(cage_obj=cage_l, target_body_obj=body, target_vgroup="NeDO_Soft_Bust_L", preset="SOFT_4KPA", young_modulus_kpa=4.0, young_modulus=4000.0)
    slot_1 = SimpleNamespace(cage_obj=cage_r, target_body_obj=body, target_vgroup="NeDO_Soft_Bust_R", preset="SOFT_4KPA", young_modulus_kpa=4.0, young_modulus=4000.0)
    slot_foreign = SimpleNamespace(cage_obj=cage_other, target_body_obj=body, target_vgroup="NeDO_Soft_Other", preset="MEDIUM_8KPA", young_modulus_kpa=8.0, young_modulus=8000.0)
    st_rb = _make_settings(body_object=body, soft_items=_SlotList([slot_0, slot_1, slot_foreign]), auto_cage_young_kpa=8.0)
    ctx_rb = _make_ctx(st_rb, objects=[body, cage_l, cage_r, cage_other])
    other_slot = SimpleNamespace(cage_obj=cage_other, target_body_obj=body, target_vgroup="NeDO_Soft_OtherScene")
    other_st = _make_settings(soft_items=_SlotList([other_slot]))
    other_sc = SimpleNamespace(nedo_settings=other_st, objects=[])
    monkeypatch.setattr(api.bpy.data, "scenes", [ctx_rb.scene, other_sc], raising=False)

    def _build_crash_after_reusing_slots(_c, _s, _verts, **_kw):
        c_orphan = SimpleNamespace(name="NeDO_Cage_Reused_Orphan", data=SimpleNamespace(name="M_Orphan", users=0))
        c_protected = SimpleNamespace(name="NeDO_Cage_Reused_Protected", data=SimpleNamespace(name="M_Prot", users=1))
        data_objs.extend([c_orphan, c_protected])
        slot_0.cage_obj = c_orphan
        slot_0.target_body_obj = None
        slot_1.cage_obj = c_protected
        # Another scene's soft slot references c_protected as target_body_obj (MUST protect c_protected!)
        other_slot.target_body_obj = c_protected
        raise RuntimeError("Crashed before returning summary")

    monkeypatch.setattr(api, "build_soft_region_from_vertices", _build_crash_after_reusing_slots)
    with pytest.raises(RuntimeError, match="Crashed before returning summary"):
        api.refine_soft_region("Bust", rebuild=True, context=ctx_rb)
    # Original slot cages & target_body_obj restored; c_orphan cleaned up (P2-09), c_protected preserved (P1-07b-6a)!
    assert slot_0.cage_obj is cage_l and slot_0.target_body_obj is body and slot_1.cage_obj is cage_r
    assert removed_objs == ["NeDO_Cage_Reused_Orphan"]
    assert "NeDO_Cage_Reused_Protected" not in removed_objs
    assert removed_meshes == ["M_Orphan"]

    # 3. RNA-wrapper-safe scene identity in _is_obj_linked_in_other_scene:
    #    Fresh wrapper for ctx.scene (same as_pointer(), different Python id) MUST NOT count as another scene!
    class _PtrScene:
        def __init__(self, ptr, objs):
            self._ptr = ptr
            self.objects = objs

        def as_pointer(self):
            return self._ptr

    cur_sc_a = _PtrScene(0x1000, [cage_l])
    cur_sc_wrapper = _PtrScene(0x1000, [cage_l])
    truly_other_sc = _PtrScene(0x2000, [cage_r])
    assert api._is_obj_linked_in_other_scene(cage_l, cur_sc_a, [cur_sc_wrapper, truly_other_sc]) is False
    assert api._is_obj_linked_in_other_scene(cage_r, cur_sc_a, [cur_sc_wrapper, truly_other_sc]) is True


def test_astra_round16_p1_07b6b_user_map_modifier_deps_and_fail_closed_env(addon, monkeypatch):
    """Regression suite covering Astra Round-16 P1-07b-6b (user_map + modifier/parent/constraint fallback + fail-safe) & Round-16 sanitizer via check_environment."""
    api = addon.api

    class _FakeDataColl(list):
        def __init__(self, items, removed_log):
            super().__init__(items)
            self._removed_log = removed_log

        def remove(self, obj, **_kw):
            self._removed_log.append(getattr(obj, "name", str(obj)))
            if obj in self:
                super().remove(obj)

    class _SlotList(list):
        def remove(self, idx):
            del self[idx]

    class _HashObj:
        def __init__(self, name, *, data=None, parent=None, modifiers=None, constraints=None, instance_collection=None, use_fake_user=False):
            self.name = name
            self.data = data
            self.parent = parent
            self.modifiers = list(modifiers or [])
            self.constraints = list(constraints or [])
            self.instance_collection = instance_collection
            self.use_fake_user = use_fake_user
            self.users = 1

    # --- 1. Native bpy.data.user_map protects cages used by Boolean modifier / Material / instanced SubCol,
    #        while allowing deletion of cages whose ONLY user is ctx.scene.collection or an exclusive SubCol! ---
    body, _ = _make_symmetric_body()
    cage_bool = _HashObj("NeDO_Cage_Bust_L", data=SimpleNamespace(name="M_Bool", users=0))
    cage_free = _HashObj("NeDO_Cage_Bust_R", data=SimpleNamespace(name="M_Free", users=0))
    cube_with_bool = _HashObj("CubeWithBoolean", modifiers=[SimpleNamespace(type="BOOLEAN", object=cage_bool)])
    empty_instancer = _HashObj("EmptyInstancer")

    sub_col_exclusive = _HashObj("SubColExclusive")
    sub_col_exclusive.children = []
    sub_col_exclusive.objects = [cage_free]
    sub_col_instanced = _HashObj("SubColInstanced")
    sub_col_instanced.children = []
    sub_col_instanced.objects = []
    master_col = _HashObj("SceneCollection")
    master_col.children = [sub_col_exclusive, sub_col_instanced]
    master_col.objects = [body, cage_bool, cube_with_bool, empty_instancer]

    removed_objs: list[str] = []
    removed_meshes: list[str] = []
    data_objs = _FakeDataColl([body, cage_bool, cage_free, cube_with_bool, empty_instancer], removed_objs)
    data_meshes = _FakeDataColl([cage_bool.data, cage_free.data], removed_meshes)
    monkeypatch.setattr(api.bpy.data, "objects", data_objs, raising=False)
    monkeypatch.setattr(api.bpy.data, "meshes", data_meshes, raising=False)

    st_um = _make_settings(
        body_object=body,
        soft_items=_SlotList(
            [
                SimpleNamespace(cage_obj=cage_bool, target_body_obj=body, target_vgroup="NeDO_Soft_Bust_L", preset="SOFT_4KPA", young_modulus_kpa=4.0, young_modulus=4000.0),
                SimpleNamespace(cage_obj=cage_free, target_body_obj=body, target_vgroup="NeDO_Soft_Bust_R", preset="SOFT_4KPA", young_modulus_kpa=4.0, young_modulus=4000.0),
            ]
        ),
        auto_cage_young_kpa=8.0,
    )
    ctx_um = _make_ctx(st_um, objects=[body, cage_bool, cage_free, cube_with_bool, empty_instancer])
    ctx_um.scene.collection = master_col
    monkeypatch.setattr(api.bpy.data, "scenes", [ctx_um.scene], raising=False)
    monkeypatch.setattr(api, "ensure_object_mode", lambda _c, _o: None)

    fake_umap = {
        cage_bool: {master_col, cube_with_bool},
        cage_free: {sub_col_exclusive},
        sub_col_exclusive: {master_col},
        sub_col_instanced: {master_col, empty_instancer},
    }
    monkeypatch.setattr(
        api.bpy.data,
        "user_map",
        lambda subset=None: {k: fake_umap.get(k, set()) for k in (subset or fake_umap)},
        raising=False,
    )

    # Also directly check instanced sub-collection protection
    cage_inst = _HashObj("NeDO_Cage_Instanced")
    sub_col_instanced.objects = [cage_inst]
    fake_umap[cage_inst] = {sub_col_instanced}
    assert api._is_obj_safe_to_delete_globally(cage_inst, ctx_um, st_um, set(), [ctx_um.scene]) is False

    def _build_um(_c, s, _verts, **_kw):
        c_new = _HashObj("NeDO_Cage_NeDO_Sel_Bust", data=SimpleNamespace(name="M_New", users=1))
        data_objs.append(c_new)
        s.soft_items.append(
            SimpleNamespace(cage_obj=c_new, target_body_obj=body, target_vgroup="NeDO_Soft_NeDO_Sel_Bust", preset="MEDIUM_8KPA", young_modulus_kpa=8.0, young_modulus=8000.0)
        )
        return {"cages": [{"name": c_new.name}]}

    monkeypatch.setattr(api, "build_soft_region_from_vertices", _build_um)
    res_um = api.refine_soft_region("Bust", rebuild=True, context=ctx_um)
    assert res_um["ok"] is True
    # cage_free (only in exclusive sub_col_exclusive -> master_col) deleted; cage_bool (used by CubeWithBoolean) preserved!
    assert removed_objs == ["NeDO_Cage_Bust_R"]
    assert "NeDO_Cage_Bust_L" not in removed_objs and cage_bool in data_objs

    # --- 2. user_map raising RuntimeError MUST FAIL SAFE (preserve cage + record restore_warning)! ---
    removed_objs.clear()
    cage_err = _HashObj("NeDO_Cage_Bust_Err", data=SimpleNamespace(name="M_Err", users=0))
    master_col.objects.append(cage_err)
    data_objs[:] = [body, cage_err]
    st_err = _make_settings(
        body_object=body,
        soft_items=_SlotList(
            [SimpleNamespace(cage_obj=cage_err, target_body_obj=body, target_vgroup="NeDO_Soft_Bust_L", preset="SOFT_4KPA", young_modulus_kpa=4.0, young_modulus=4000.0)]
        ),
        auto_cage_young_kpa=8.0,
    )
    ctx_err = _make_ctx(st_err, objects=[body, cage_err])
    ctx_err.scene.collection = master_col
    monkeypatch.setattr(api.bpy.data, "scenes", [ctx_err.scene], raising=False)
    monkeypatch.setattr(api.bpy.data, "user_map", lambda subset=None: (_ for _ in ()).throw(RuntimeError("user_map broken")), raising=False)

    res_err = api.refine_soft_region("Bust", rebuild=True, context=ctx_err)
    assert res_err["ok"] is True
    assert removed_objs == [] and cage_err in data_objs
    assert "restore_warning" in api.get_last_report(ctx_err)

    # --- 3. Fallback when bpy.data.user_map is unavailable: Boolean modifier / parent / constraint protect cages! ---
    monkeypatch.setattr(api.bpy.data, "user_map", None, raising=False)
    removed_objs.clear()
    body_fb, _ = _make_symmetric_body()
    cage_mod = _HashObj("NeDO_Cage_Bust_L", data=SimpleNamespace(name="M_Mod", users=0))
    cage_par = _HashObj("NeDO_Cage_Bust_R", data=SimpleNamespace(name="M_Par", users=0))
    cage_con = _HashObj("NeDO_Cage_Bust_L_Con", data=SimpleNamespace(name="M_Con", users=0))
    cage_clean = _HashObj("NeDO_Cage_Bust_R_Clean", data=SimpleNamespace(name="M_Clean", users=0))
    holder_mod = _HashObj("HolderBool", modifiers=[SimpleNamespace(type="BOOLEAN", object=cage_mod)])
    holder_par = _HashObj("HolderParent", parent=cage_par)
    holder_con = _HashObj("HolderCon", constraints=[SimpleNamespace(type="COPY_LOCATION", target=cage_con)])
    data_objs[:] = [body_fb, cage_mod, cage_par, cage_con, cage_clean, holder_mod, holder_par, holder_con]
    st_fb = _make_settings(
        body_object=body_fb,
        soft_items=_SlotList(
            [
                SimpleNamespace(cage_obj=cage_mod, target_body_obj=body_fb, target_vgroup="NeDO_Soft_Bust_L", preset="SOFT_4KPA", young_modulus_kpa=4.0, young_modulus=4000.0),
                SimpleNamespace(cage_obj=cage_par, target_body_obj=body_fb, target_vgroup="NeDO_Soft_Bust_R", preset="SOFT_4KPA", young_modulus_kpa=4.0, young_modulus=4000.0),
                SimpleNamespace(cage_obj=cage_con, target_body_obj=body_fb, target_vgroup="NeDO_Soft_Bust_L", preset="SOFT_4KPA", young_modulus_kpa=4.0, young_modulus=4000.0),
                SimpleNamespace(cage_obj=cage_clean, target_body_obj=body_fb, target_vgroup="NeDO_Soft_Bust_R", preset="SOFT_4KPA", young_modulus_kpa=4.0, young_modulus=4000.0),
            ]
        ),
        auto_cage_young_kpa=8.0,
    )
    ctx_fb = _make_ctx(st_fb, objects=list(data_objs))
    monkeypatch.setattr(api.bpy.data, "scenes", [ctx_fb.scene], raising=False)

    def _build_fb(_c, s, _verts, **_kw):
        c_new = _HashObj("NeDO_Cage_NeDO_Sel_Bust", data=SimpleNamespace(name="M_NewFB", users=1))
        data_objs.append(c_new)
        s.soft_items.append(
            SimpleNamespace(cage_obj=c_new, target_body_obj=body_fb, target_vgroup="NeDO_Soft_NeDO_Sel_Bust", preset="MEDIUM_8KPA", young_modulus_kpa=8.0, young_modulus=8000.0)
        )
        return {"cages": [{"name": c_new.name}]}

    monkeypatch.setattr(api, "build_soft_region_from_vertices", _build_fb)
    res_fb = api.refine_soft_region("Bust", rebuild=True, context=ctx_fb)
    assert res_fb["ok"] is True
    assert removed_objs == ["NeDO_Cage_Bust_R_Clean"]
    for preserved in (cage_mod, cage_par, cage_con):
        assert preserved in data_objs

    # Fallback raising an exception on modifier inspection MUST ALSO fail safe + record warning!
    class _ExplodingModsObj:
        name = "ExplodingHolder"

        @property
        def modifiers(self):
            raise RuntimeError("modifiers unreadable")

    fb_warns: list[str] = []
    data_objs.append(_ExplodingModsObj())
    assert (
        api._is_obj_safe_to_delete_globally(cage_clean, ctx_fb, st_fb, set(), [ctx_fb.scene], warnings_out=fb_warns)
        is False
    )
    assert len(fb_warns) == 1
    data_objs.pop()

    # Pre-commit rollback ALSO honors native user_map dependency protection!
    removed_objs.clear()
    slot_rb = SimpleNamespace(cage_obj=cage_clean, target_body_obj=body, target_vgroup="NeDO_Soft_Bust_L", preset="SOFT_4KPA", young_modulus_kpa=4.0, young_modulus=4000.0)
    st_rb2 = _make_settings(body_object=body, soft_items=_SlotList([slot_rb]), auto_cage_young_kpa=8.0)
    ctx_rb2 = _make_ctx(st_rb2, objects=[body, cage_clean, cube_with_bool])
    ctx_rb2.scene.collection = master_col
    monkeypatch.setattr(api.bpy.data, "scenes", [ctx_rb2.scene], raising=False)
    rb_umap: dict = {}
    monkeypatch.setattr(
        api.bpy.data,
        "user_map",
        lambda subset=None: {k: rb_umap.get(k, set()) for k in (subset or rb_umap)},
        raising=False,
    )

    def _build_rb_with_dep(_c, _s, _verts, **_kw):
        c_new_dep = _HashObj("NeDO_Cage_Stray_Referenced", data=SimpleNamespace(name="M_Ref", users=0))
        data_objs.append(c_new_dep)
        slot_rb.cage_obj = c_new_dep
        rb_umap[c_new_dep] = {master_col, cube_with_bool}
        raise RuntimeError("Rollback with external dependency")

    monkeypatch.setattr(api, "build_soft_region_from_vertices", _build_rb_with_dep)
    with pytest.raises(RuntimeError, match="Rollback with external dependency"):
        api.refine_soft_region("Bust", rebuild=True, context=ctx_rb2)
    assert slot_rb.cage_obj is cage_clean
    assert "NeDO_Cage_Stray_Referenced" not in removed_objs

    # --- 4. Round-16 fail-closed secret redaction & clean GPU status via api.check_environment ---
    st_sec = _make_settings()
    ctx_sec = _make_ctx(st_sec)
    gpudock_mod = importlib.import_module(f"{addon.__name__}.gpudock_client")
    monkeypatch.setattr(gpudock_mod, "resolve_local_python", lambda _c=None: "python.exe")
    monkeypatch.setattr(
        gpudock_mod,
        "probe_local_env",
        lambda _c=None: (
            False,
            "PASSWORD=correct,horse | --password basic -token hunter2",
            {
                "clean_gpu": "CUDA ready: NVIDIA GeForce RTX 4090 (24 GB)",
                "argv": ["docker", "run", "-e", "PASSWORD=correct horse", "image"],
                "tuple_cmd": "Command '('docker', 'login', '--password', 'hunter2')' returned non-zero exit status 1.",
                "bytes_cmd": "Command '['docker', 'login', '--password', b'hunter2']' returned non-zero exit status 1.",
                "kv_flag": "PASSWORD=basic --token hunter2",
            },
        ),
    )
    r_env16 = api.check_environment(target="LOCAL_CUDA", context=ctx_sec)
    assert r_env16["ok"] is True
    assert r_env16["results"]["LOCAL_CUDA"]["info"]["clean_gpu"] == "CUDA ready: NVIDIA GeForce RTX 4090 (24 GB)"
    blob16 = json.dumps(r_env16) + st_sec.last_report_json
    for leak in ("correct,horse", "correct horse", "hunter2"):
        assert leak not in blob16, f"Leaked {leak!r} in check_environment output"


def test_astra_round17_p1_03_scene_drivers_idprops_refcount_and_missing_child_col_fail_closed(addon, monkeypatch):
    """Regression suite for Astra Round-17 P1-03: scene drivers, camera, custom IDProps, users > n_links, and missing child col user_map fail-closed."""
    api = addon.api

    class _FakeDataColl(list):
        def __init__(self, items, removed_log):
            super().__init__(items)
            self._removed_log = removed_log

        def remove(self, obj, **_kw):
            self._removed_log.append(getattr(obj, "name", str(obj)))
            if obj in self:
                super().remove(obj)

    class _SlotList(list):
        def remove(self, idx):
            del self[idx]

    class _IDPropHolder:
        def __init__(self, name, **kwargs):
            self.name = name
            self._props = {}
            for k, v in kwargs.items():
                setattr(self, k, v)

        def keys(self):
            return list(self._props.keys())

        def __getitem__(self, k):
            return self._props[k]

        def __setitem__(self, k, v):
            self._props[k] = v

    class _CageObj:
        def __init__(self, name, *, users=1):
            self.name = name
            self.data = SimpleNamespace(name=f"M_{name}", users=0)
            self.users = users
            self.use_fake_user = False

    body, _ = _make_symmetric_body()
    cage_drv = _CageObj("NeDO_Cage_Bust_Drv", users=1)
    cage_idprop = _CageObj("NeDO_Cage_Bust_IDProp", users=2)
    cage_cam = _CageObj("NeDO_Cage_Bust_Cam", users=1)
    cage_colprop = _CageObj("NeDO_Cage_Bust_ColProp", users=1)
    cage_missing_col = _CageObj("NeDO_Cage_Bust_MissingCol", users=1)
    cage_refcount = _CageObj("NeDO_Cage_Bust_RefCount", users=2)
    cage_ok = _CageObj("NeDO_Cage_Bust_OK", users=1)

    sub_col_prop = _IDPropHolder("SubColProp", children=[], objects=[cage_colprop], use_fake_user=False)
    sub_col_prop["saved_cage"] = cage_colprop
    sub_col_missing = _IDPropHolder("SubColMissing", children=[], objects=[cage_missing_col], use_fake_user=False)
    master_col = _IDPropHolder(
        "MasterCol",
        children=[sub_col_prop, sub_col_missing],
        objects=[body, cage_drv, cage_idprop, cage_cam, cage_refcount, cage_ok],
        use_fake_user=False,
    )

    removed_objs: list[str] = []
    all_cages = [cage_drv, cage_idprop, cage_cam, cage_colprop, cage_missing_col, cage_refcount, cage_ok]
    data_objs = _FakeDataColl([body, *all_cages], removed_objs)
    data_meshes = _FakeDataColl([c.data for c in all_cages], [])
    monkeypatch.setattr(api.bpy.data, "objects", data_objs, raising=False)
    monkeypatch.setattr(api.bpy.data, "meshes", data_meshes, raising=False)

    st = _make_settings(
        body_object=body,
        soft_items=_SlotList(
            [
                SimpleNamespace(cage_obj=c, target_body_obj=body, target_vgroup="NeDO_Soft_Bust_L", preset="SOFT_4KPA", young_modulus_kpa=4.0, young_modulus=4000.0)
                for c in all_cages
            ]
        ),
        auto_cage_young_kpa=8.0,
    )
    drv_fc = SimpleNamespace(
        driver=SimpleNamespace(variables=[SimpleNamespace(targets=[SimpleNamespace(id=cage_drv)])])
    )
    scene = _IDPropHolder(
        "Scene",
        nedo_settings=st,
        collection=master_col,
        objects=list(data_objs),
        camera=cage_cam,
        animation_data=SimpleNamespace(drivers=[drv_fc]),
        frame_start=1,
        frame_end=120,
        frame_current=1,
    )
    scene["custom_ref"] = cage_idprop
    ctx = SimpleNamespace(scene=scene, view_layer=SimpleNamespace(update=lambda: None))
    monkeypatch.setattr(api.bpy.data, "scenes", [scene], raising=False)
    monkeypatch.setattr(api, "ensure_object_mode", lambda _c, _o: None)

    # Real Blender 5.4 user_map semantics: master collection links report {scene}, child col links report {sub_col}.
    # Crucially, sub_col_missing is OMITTED from user_map(subset=[sub_col_missing]) -> MUST fail closed + warn!
    def _fake_umap(subset=None):
        table = {
            cage_drv: {scene},
            cage_idprop: {scene},
            cage_cam: {scene},
            cage_colprop: {sub_col_prop},
            sub_col_prop: {scene},
            cage_missing_col: {sub_col_missing},
            # sub_col_missing intentionally omitted!
            cage_refcount: {scene},
            cage_ok: {scene},
        }
        if subset is None:
            return dict(table)
        return {k: table[k] for k in subset if k in table}

    monkeypatch.setattr(api.bpy.data, "user_map", _fake_umap, raising=False)

    def _build_r17(_c, s, _verts, **_kw):
        c_new = _CageObj("NeDO_Cage_NeDO_Sel_Bust", users=1)
        data_objs.append(c_new)
        master_col.objects.append(c_new)
        s.soft_items.append(
            SimpleNamespace(cage_obj=c_new, target_body_obj=body, target_vgroup="NeDO_Soft_NeDO_Sel_Bust", preset="MEDIUM_8KPA", young_modulus_kpa=8.0, young_modulus=8000.0)
        )
        return {"cages": [{"name": c_new.name}]}

    monkeypatch.setattr(api, "build_soft_region_from_vertices", _build_r17)
    res = api.refine_soft_region("Bust", rebuild=True, context=ctx)
    assert res["ok"] is True
    # ONLY cage_ok (users == 1 == n_scene_col_links, zero scene/col drivers/IDProps/camera, complete user_map) is deleted!
    assert removed_objs == ["NeDO_Cage_Bust_OK"]
    for protected in (cage_drv, cage_idprop, cage_cam, cage_colprop, cage_missing_col, cage_refcount):
        assert protected in data_objs, f"Protected cage {protected.name} was wrongly deleted!"
    # Missing child-collection user_map MUST record restore_warning in last_report_json!
    rep = api.get_last_report(ctx)
    assert "restore_warning" in rep and "child collection" in rep["restore_warning"]


# ---------------------------------------------------------------------------
# 18. Full cloth & solver parity, validation, preset order, rollback, & AST contract
# ---------------------------------------------------------------------------


def _make_cloth_slot(name: str = "Dress", **overrides):
    defaults = dict(
        obj=SimpleNamespace(name=name, type="MESH"),
        preset="COTTON",
        density=0.18,
        stretch_scale=1.0,
        bending_ke=2.0e-4,
        pin_vgroup="",
        pin_release_frame=-1,
        pin_stiffness=0.0,
        pin_axes="XYZ",
        shrink_ratio=1.0,
        shrink_start_frame=1,
        shrink_end_frame=37,
        shrink_group="",
        seam_group_a="",
        seam_group_b="",
        seam_open_frame=-1,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def test_configure_cloth_full_parity_preset_override_validation_and_rollback(addon):
    api = addon.api
    cloth_presets = addon.properties.CLOTH_PRESETS
    slot = _make_cloth_slot("SilkDress")
    st = _make_settings(cloth_items=_SlotList([slot]))
    ctx = _make_ctx(st)

    # 1. Update all 15 cloth physical properties in one call (preset + explicit bending_ke override)
    res = api.configure_cloth(
        "SilkDress",
        preset="silk",
        bending_ke=4.5e-5,
        pin_vgroup="PinShoulder",
        pin_release_frame=24,
        pin_stiffness=1500.0,
        pin_axes="xy",
        shrink_ratio=0.85,
        shrink_start_frame=5,
        shrink_end_frame=30,
        shrink_group="ShrinkU",
        seam_group_a="SeamL",
        seam_group_b="SeamR",
        seam_open_frame=40,
        context=ctx,
    )
    assert res["ok"] is True
    assert res["op"] == "api.configure_cloth"
    assert res["cloth"] == "SilkDress"
    assert res["preset"] == "SILK"
    # density and stretch_scale come from SILK preset; bending_ke uses explicit override
    assert res["density"] == pytest.approx(cloth_presets["SILK"]["density"])
    assert res["stretch_scale"] == pytest.approx(cloth_presets["SILK"]["stretch_scale"])
    assert res["bending_ke"] == pytest.approx(4.5e-5)
    assert res["pin_vgroup"] == "PinShoulder"
    assert res["pin_release_frame"] == 24
    assert res["pin_stiffness"] == pytest.approx(1500.0)
    assert res["pin_axes"] == "XY"
    assert res["shrink_ratio"] == pytest.approx(0.85)
    assert res["shrink_start_frame"] == 5
    assert res["shrink_end_frame"] == 30
    assert res["shrink_group"] == "ShrinkU"
    assert res["seam_group_a"] == "SeamL"
    assert res["seam_group_b"] == "SeamR"
    assert res["seam_open_frame"] == 40
    assert api.get_last_report(ctx)["op"] == "api.configure_cloth"

    # 2. CUSTOM preset does NOT overwrite existing density / stretch_scale / bending_ke
    res_custom = api.configure_cloth("SilkDress", preset="CUSTOM", density=0.35, context=ctx)
    assert res_custom["preset"] == "CUSTOM"
    assert res_custom["density"] == pytest.approx(0.35)
    assert res_custom["stretch_scale"] == pytest.approx(cloth_presets["SILK"]["stretch_scale"])
    assert res_custom["bending_ke"] == pytest.approx(4.5e-5)

    # 3. Simulated Blender RNA callback: assigning preset fires _on_cloth_preset_update
    class _CallbackClothSlot:
        def __init__(self, fail_on_attr: str | None = None):
            object.__setattr__(self, "_fail_on_attr", fail_on_attr)
            object.__setattr__(self, "obj", SimpleNamespace(name="CallbackDress", type="MESH"))
            object.__setattr__(self, "preset", "COTTON")
            object.__setattr__(self, "density", 0.42)  # custom pre-existing override
            object.__setattr__(self, "stretch_scale", 3.5)
            object.__setattr__(self, "bending_ke", 7.5e-4)
            object.__setattr__(self, "pin_vgroup", "")
            object.__setattr__(self, "pin_release_frame", -1)
            object.__setattr__(self, "pin_stiffness", 0.0)
            object.__setattr__(self, "pin_axes", "XYZ")
            object.__setattr__(self, "shrink_ratio", 1.0)
            object.__setattr__(self, "shrink_start_frame", 1)
            object.__setattr__(self, "shrink_end_frame", 37)
            object.__setattr__(self, "shrink_group", "")
            object.__setattr__(self, "seam_group_a", "")
            object.__setattr__(self, "seam_group_b", "")
            object.__setattr__(self, "seam_open_frame", -1)

        def __setattr__(self, name, value):
            if name == object.__getattribute__(self, "_fail_on_attr"):
                raise RuntimeError(f"RNA rejected {name}")
            object.__setattr__(self, name, value)
            if name == "preset" and value in cloth_presets:
                p = cloth_presets[value]
                object.__setattr__(self, "density", p["density"])
                object.__setattr__(self, "stretch_scale", p["stretch_scale"])
                object.__setattr__(self, "bending_ke", p["bending_ke"])

    cb_slot = _CallbackClothSlot()
    cb_st = _make_settings(cloth_items=_SlotList([cb_slot]))
    cb_ctx = _make_ctx(cb_st)
    cb_res = api.configure_cloth("CallbackDress", preset="SPANDEX", bending_ke=9.0e-5, context=cb_ctx)
    assert cb_res["preset"] == "SPANDEX"
    assert cb_res["density"] == pytest.approx(cloth_presets["SPANDEX"]["density"])
    assert cb_res["stretch_scale"] == pytest.approx(cloth_presets["SPANDEX"]["stretch_scale"])
    assert cb_res["bending_ke"] == pytest.approx(9.0e-5)

    # 4. Atomic rollback on RNA failure AFTER preset callback already mutated density/stretch/bending
    fail_slot = _CallbackClothSlot(fail_on_attr="seam_open_frame")
    fail_st = _make_settings(cloth_items=_SlotList([fail_slot]))
    fail_ctx = _make_ctx(fail_st)
    with pytest.raises(RuntimeError, match="RNA rejected seam_open_frame"):
        api.configure_cloth(
            "CallbackDress",
            preset="SILK",
            bending_ke=1.0e-5,
            shrink_ratio=0.7,
            seam_open_frame=25,
            context=fail_ctx,
        )
    # Original preset AND original custom material values MUST be completely restored!
    assert fail_slot.preset == "COTTON"
    assert fail_slot.density == pytest.approx(0.42)
    assert fail_slot.stretch_scale == pytest.approx(3.5)
    assert fail_slot.bending_ke == pytest.approx(7.5e-4)
    assert fail_slot.shrink_ratio == pytest.approx(1.0)
    assert fail_slot.seam_open_frame == -1
    assert api.get_last_report(fail_ctx)["ok"] is False

    # 5. Pre-mutation validation: EVERY invalid case raises ValueError and mutates ZERO fields
    snapshot_before = {k: getattr(slot, k) for k in vars(slot) if k != "obj"}
    bad_cloth_cases = [
        {"preset": "DENIM"},
        {"preset": 123},
        {"density": 0.005},
        {"density": 5.5},
        {"density": float("nan")},
        {"density": True},
        {"stretch_scale": 0.01},
        {"stretch_scale": 1001.0},
        {"stretch_scale": float("inf")},
        {"bending_ke": 1.0e-8},
        {"bending_ke": 1.5},
        {"bending_ke": False},
        {"pin_vgroup": 42},
        {"pin_release_frame": -2},
        {"pin_release_frame": True},
        {"pin_release_frame": 1_048_575},
        {"pin_stiffness": -1.0},
        {"pin_stiffness": 1.0e7},
        {"pin_stiffness": True},
        {"pin_axes": "W"},
        {"shrink_ratio": 0.0},
        {"shrink_ratio": 1.05},
        {"shrink_start_frame": -1},
        {"shrink_end_frame": -1},
        {"shrink_start_frame": True},
        {"shrink_start_frame": 40, "shrink_end_frame": 20},
        {"shrink_end_frame": 2},  # < existing shrink_start_frame=5
        {"shrink_start_frame": 35},  # > existing shrink_end_frame=30
        {"shrink_group": 99},
        {"seam_group_a": 99},
        {"seam_group_b": None if False else ["A"]},
        {"seam_open_frame": -2},
        {"seam_open_frame": True},
        {"seam_open_frame": 1_048_575},
        # Mix valid + invalid -> MUST NOT mutate the valid field!
        {"preset": "SPANDEX", "density": 0.5, "seam_open_frame": -5},
    ]
    for bad_kw in bad_cloth_cases:
        with pytest.raises(ValueError):
            api.configure_cloth("SilkDress", context=ctx, **bad_kw)
        assert api.get_last_report(ctx)["ok"] is False
        for k, expected in snapshot_before.items():
            assert getattr(slot, k) == expected, f"Field {k} mutated on invalid kwargs {bad_kw}"


def test_configure_solver_full_parity_validation_and_rollback(addon):
    api = addon.api
    st = _make_settings()
    ctx = _make_ctx(st)

    # 1. Update all 18 new solver properties (11 core + 7 advanced flags) in one call
    res = api.configure_solver(
        ground_enabled=True,
        ground_z=-0.25,
        ground_friction=0.85,
        stitch_stiffness=2500.0,
        pre_roll_seconds=1.2,
        global_friction=0.45,
        global_damping_rate=4.5,
        use_post_release_friction=True,
        post_release_friction=0.12,
        post_release_frame=35,
        cloth_clearance_gap_mm=3.5,
        pin_mode="rigid_kabsch",
        relative_damping=True,
        short_tet_contact_filter=True,
        cage_diagnostics=True,
        sparse_target_transfer=True,
        fixed_baseline=True,
        fixed_baseline_path="/tmp/fixed_baseline.zip",
        context=ctx,
    )
    assert res["ok"] is True
    assert res["op"] == "api.configure_solver"
    assert res["ground_enabled"] is True and st.ground_enabled is True
    assert res["ground_z"] == pytest.approx(-0.25) and st.ground_z == pytest.approx(-0.25)
    assert res["ground_friction"] == pytest.approx(0.85) and st.ground_friction == pytest.approx(0.85)
    assert res["stitch_stiffness"] == pytest.approx(2500.0) and st.stitch_stiffness == pytest.approx(2500.0)
    assert res["pre_roll_seconds"] == pytest.approx(1.2) and st.pre_roll_seconds == pytest.approx(1.2)
    assert res["global_friction"] == pytest.approx(0.45) and st.global_friction == pytest.approx(0.45)
    assert res["global_damping_rate"] == pytest.approx(4.5) and st.global_damping_rate == pytest.approx(4.5)
    assert res["use_post_release_friction"] is True and st.use_post_release_friction is True
    assert res["post_release_friction"] == pytest.approx(0.12) and st.post_release_friction == pytest.approx(0.12)
    assert res["post_release_frame"] == 35 and st.post_release_frame == 35
    assert res["cloth_clearance_gap_mm"] == pytest.approx(3.5) and st.cloth_clearance_gap_mm == pytest.approx(3.5)
    assert res["pin_mode"] == "RIGID_KABSCH" and st.pin_mode == "RIGID_KABSCH"
    assert res["relative_damping"] is True and st.relative_damping is True
    assert res["short_tet_contact_filter"] is True and st.short_tet_contact_filter is True
    assert res["cage_diagnostics"] is True and st.cage_diagnostics is True
    assert res["sparse_target_transfer"] is True and st.sparse_target_transfer is True
    assert res["fixed_baseline"] is True and st.fixed_baseline is True
    assert res["fixed_baseline_path"] == "/tmp/fixed_baseline.zip" and st.fixed_baseline_path == "/tmp/fixed_baseline.zip"

    # 2. Pre-mutation validation for every new parameter guarantees atomic zero-mutation
    watched_keys = (
        "ground_enabled",
        "ground_z",
        "ground_friction",
        "stitch_stiffness",
        "pre_roll_seconds",
        "global_friction",
        "global_damping_rate",
        "use_post_release_friction",
        "post_release_friction",
        "post_release_frame",
        "cloth_clearance_gap_mm",
        "pin_mode",
        "relative_damping",
        "short_tet_contact_filter",
        "cage_diagnostics",
        "sparse_target_transfer",
        "fixed_baseline",
        "fixed_baseline_path",
    )
    before = {k: getattr(st, k) for k in watched_keys}
    bad_solver_cases = [
        {"ground_enabled": "yes"},
        {"ground_z": float("nan")},
        {"ground_z": float("inf")},
        {"ground_z": True},
        {"ground_friction": -0.01},
        {"ground_friction": float("nan")},
        {"ground_friction": False},
        {"stitch_stiffness": -1.0},
        {"stitch_stiffness": 0.0},
        {"stitch_stiffness": 0.5},
        {"stitch_stiffness": float("inf")},
        {"pre_roll_seconds": -0.1},
        {"pre_roll_seconds": 5.1},
        {"global_friction": -0.1},
        {"global_friction": 2.1},
        {"global_damping_rate": -0.1},
        {"global_damping_rate": 30.1},
        {"use_post_release_friction": 1},
        {"post_release_friction": -0.01},
        {"post_release_friction": 2.5},
        {"post_release_frame": -2},
        {"post_release_frame": True},
        {"post_release_frame": 1_048_575},
        {"cloth_clearance_gap_mm": 0.4},
        {"cloth_clearance_gap_mm": 25.5},
        {"pin_mode": "MAGNET"},
        {"pin_mode": 0},
        {"relative_damping": "true"},
        {"short_tet_contact_filter": 1},
        {"cage_diagnostics": "no"},
        {"sparse_target_transfer": 0},
        {"fixed_baseline": "yes"},
        {"fixed_baseline_path": 12345},
        # Mix valid + invalid -> MUST NOT apply the valid arg
        {"ground_z": 1.0, "pin_mode": "INVALID"},
    ]
    for bad_kw in bad_solver_cases:
        with pytest.raises(ValueError):
            api.configure_solver(context=ctx, **bad_kw)
        assert api.get_last_report(ctx)["ok"] is False
        for k, expected in before.items():
            assert getattr(st, k) == expected, f"Solver field {k} mutated on invalid kwargs {bad_kw}"

    # 3. Atomic RNA rollback on mid-update RuntimeError for new solver attributes
    class _FailingExtendedSettings:
        def __init__(self):
            for k, v in vars(_make_settings()).items():
                object.__setattr__(self, k, v)

        def __setattr__(self, name, value):
            if name == "pin_mode" and value == "AUDIT":
                raise RuntimeError("RNA rejected pin_mode")
            object.__setattr__(self, name, value)

    f_st = _FailingExtendedSettings()
    f_ctx = _make_ctx(f_st)
    with pytest.raises(RuntimeError, match="RNA rejected pin_mode"):
        api.configure_solver(
            ground_enabled=True,
            ground_z=0.5,
            global_friction=0.9,
            pin_mode="AUDIT",
            relative_damping=True,
            context=f_ctx,
        )
    assert f_st.ground_enabled is False
    assert f_st.ground_z == pytest.approx(0.0)
    assert f_st.global_friction == pytest.approx(0.6)
    assert f_st.pin_mode == "OFF"
    assert f_st.relative_damping is False
    assert api.get_last_report(f_ctx)["ok"] is False


def test_describe_capabilities_cloth_and_solver_parity_and_enum_consumers(addon):
    api = addon.api
    ctx = _make_ctx()
    caps = api.describe_capabilities(context=ctx)

    bounds = caps["bounds"]
    assert bounds["cloth_density"] == [0.01, 5.0]
    assert bounds["stretch_scale"] == [0.05, 1000.0]
    assert bounds["bending_ke"] == [1.0e-7, 1.0]
    assert bounds["pin_stiffness"] == [0.0, 1.0e6]
    assert bounds["pin_release_frame"] == [-1, 1_048_574]
    assert bounds["shrink_ratio"] == [0.01, 1.0]
    assert bounds["shrink_start_frame"] == [0, 1_048_574]
    assert bounds["shrink_end_frame"] == [0, 1_048_574]
    assert bounds["seam_open_frame"] == [-1, 1_048_574]
    assert bounds["pre_roll_seconds"] == [0.0, 5.0]
    assert bounds["global_friction"] == [0.0, 2.0]
    assert bounds["global_damping_rate"] == [0.0, 30.0]
    assert bounds["post_release_friction"] == [0.0, 2.0]
    assert bounds["post_release_frame"] == [-1, 1_048_574]
    assert bounds["ground_z"] == [None, None]
    assert bounds["ground_friction"] == [0.0, None]
    assert bounds["stitch_stiffness"] == [1.0, None]
    assert bounds["cloth_clearance_gap_mm"] == [0.5, 25.0]

    # Declared enums cloth_preset and pin_mode are consumed by configure_cloth / configure_solver
    assert caps["enums"]["cloth_preset"] == ["COTTON", "SPANDEX", "SILK", "CUSTOM"]
    assert caps["enums"]["pin_mode"] == ["OFF", "AUDIT", "CORRECT", "RIGID_KABSCH"]
    assert "preset" in caps["functions"]["configure_cloth"]["key_args"]
    assert "pin_mode" in caps["functions"]["configure_solver"]["key_args"]


def test_ast_cloth_and_solver_property_parity(addon):
    """AST contract test: prevent future drift between properties.py RNA physics props and api.py."""
    props_tree = ast.parse((PKG_DIR / "properties.py").read_text(encoding="utf-8"))
    api_tree = ast.parse((PKG_DIR / "api.py").read_text(encoding="utf-8"))

    def _class_ann_props(tree: ast.Module, class_name: str) -> set[str]:
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
        return {
            stmt.target.id
            for stmt in cls.body
            if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name)
        }

    def _fn_all_args(tree: ast.Module, fn_name: str) -> tuple[set[str], set[str]]:
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fn_name)
        pos = {a.arg for a in fn.args.posonlyargs + fn.args.args}
        kw = {a.arg for a in fn.args.kwonlyargs}
        return pos, kw

    # 1. NedoClothItem: all physical and proxy-preparation properties exposed in configure_cloth
    cloth_non_physical = {
        "obj",
        "express_garment_type",
        "express_pin_expand",
    }
    cloth_all_props = _class_ann_props(props_tree, "NedoClothItem")
    cloth_physical_props = cloth_all_props - cloth_non_physical
    assert len(cloth_physical_props) == 20

    cloth_pos, cloth_kw = _fn_all_args(api_tree, "configure_cloth")
    cloth_api_props = cloth_kw - {"context"}
    assert cloth_physical_props == cloth_api_props, (
        f"NedoClothItem <-> configure_cloth drift: "
        f"missing={sorted(cloth_physical_props - cloth_api_props)}, "
        f"extra={sorted(cloth_api_props - cloth_physical_props)}"
    )

    # 2. NedoSceneSettings: 31/31 solver physical properties exposed in configure_solver
    scene_non_solver_props = {
        # UI state / toggles
        "ui_language",
        "ui_mode",
        "express_test_motion",
        "express_camera_framing",
        "show_advanced_setup",
        "show_advanced_solver",
        "show_advanced_tissue",
        "show_collider_scope_advanced",
        "body_edit_purpose",
        "show_status_details",
        # Job / runtime / status / remote Colab settings
        "gpudock_status_text",
        "local_status_text",
        "local_env_ready",
        "sync_dir",
        "cache_dir",
        "active_job_id",
        "status_text",
        "progress",
        "is_running",
        "deep_preflight",
        "max_reconnects",
        # Live preview state & telemetry
        "live_preview_active",
        "live_preview_state",
        "live_preview_status",
        "live_preview_env_ready",
        "live_preview_env_status",
        "live_preview_fps",
        "live_preview_worker_ms",
        "live_preview_min_j",
        "live_preview_param_rev",
        "live_preview_normals_status",
        # Preflight / report JSON caches
        "last_preflight_ok",
        "last_preflight_summary",
        "last_preflight_issues_json",
        "last_cloth_triage_json",
        "last_report_json",
        "pinch_recovery_json",  # read-only job receipt, not solver configuration
        # Scene object pointers & proxy / collider / auto-cage / selection setup
        "body_object",
        "proxy_collider",
        "proxy_voxel_size",
        "recess_depth",
        "recess_vgroup",
        "proxy_collider_scope",
        "proxy_collider_vgroup",
        "proxy_z_min",
        "proxy_z_max",
        "proxy_surface_offset_mm",
        "selection_region_name",
        "selection_split_lr",
        "selection_brush_radius",
        "auto_cage_region",
        "auto_cage_vgroup_l",
        "auto_cage_vgroup_r",
        "auto_cage_rebuild_proxy",
        "auto_cage_voxel_size",
        "auto_cage_preset",
        "auto_cage_young_kpa",
        "auto_cage_tissue_preset",
        "soft_mirror_sync",
        # CollectionProperties & active indices
        "cloth_items",
        "cloth_active_index",
        "soft_items",
        "soft_active_index",
        "cross_stitch_items",
        "cross_stitch_active_index",
        # Proxy strict rest clearance & structured visual follower UI settings
        "show_cloth_follower_options",
        "use_strict_rest_clearance",
        "minimum_rest_clearance_mm",
        "follower_body_override",
        "follower_ring_names",
        "follower_soft_tie_names",
        "follower_anti_poke_group",
        "follower_clearance_mm",
        "follower_allow_visual_self_intersection",
        "local_smooth_iterations",
        "skin_conform_items",
        "skin_conform_active_index",
        "rigid_accessory_items",
        "rigid_accessory_active_index",
        "soft_tie_anchor_items",
        "soft_tie_anchor_active_index",
        # Test motion & preview camera pointers
        "test_motion_target_obj",
        "test_motion_orig_action",
        "test_motion_owned_action",
        "preview_camera_obj",
    }
    scene_all_props = _class_ann_props(props_tree, "NedoSceneSettings")
    scene_solver_props = scene_all_props - scene_non_solver_props
    assert len(scene_solver_props) == 42

    solver_pos, solver_kw = _fn_all_args(api_tree, "configure_solver")
    solver_api_props = solver_kw - {"context"}
    assert scene_solver_props == solver_api_props, (
        f"NedoSceneSettings <-> configure_solver drift: "
        f"missing={sorted(scene_solver_props - solver_api_props)}, "
        f"extra={sorted(solver_api_props - scene_solver_props)}"
    )

    # 3. _API_FUNCTION_CATALOG key_args stay 100% aligned with signatures & __all__ stays 49 functions
    assert len(addon.api.__all__) == 49
    caps = addon.api.describe_capabilities(context=_make_ctx())
    cloth_catalog_args = set(caps["functions"]["configure_cloth"]["key_args"])
    assert cloth_catalog_args == (cloth_pos | cloth_api_props)
    solver_catalog_args = set(caps["functions"]["configure_solver"]["key_args"])
    assert solver_catalog_args == (solver_pos | solver_api_props)






def test_configure_solver_only_real_hot_parameters_skip_stop(addon, monkeypatch):
    from unittest.mock import Mock
    api=addon.api
    st=_make_settings()
    ctx=_make_ctx(st)
    stop=Mock(return_value={"ok": True, "was_active": True})
    monkeypatch.setattr(api,"ensure_live_preview_stopped",stop)
    report=api.configure_solver(global_soft_damping=1.5, global_poisson=0.4, context=ctx)
    assert report["ok"] and not report["live_preview_stopped"] and stop.call_count==0
    with pytest.raises(ValueError):
        api.configure_solver(stitch_stiffness=0.5,context=ctx)
    assert stop.call_count==0
    report=api.configure_solver(ground_enabled=True, context=ctx)
    assert report["ok"] and report["live_preview_stopped"] and stop.call_count==1
    with pytest.raises(ValueError):
        api.configure_cloth("missing", density=-1,context=ctx)
    assert stop.call_count==1


def test_live_preview_transport_normals_cold_strict_parity(addon, monkeypatch):
    from unittest.mock import Mock
    api = addon.api
    st = _make_settings()
    ctx = _make_ctx(st)
    stop = Mock(return_value={"ok": True, "was_active": True})
    monkeypatch.setattr(api, "ensure_live_preview_stopped", stop)
    for invalid in ("true", 1, 0, []):
        with pytest.raises(ValueError):
            api.configure_solver(context=ctx, live_preview_transport_normals=invalid)
        assert st.live_preview_transport_normals is False
    assert stop.call_count == 0
    assert api.configure_solver(context=ctx)["live_preview_transport_normals"] is False
    assert stop.call_count == 0
    result = api.configure_solver(context=ctx, live_preview_transport_normals=True)
    assert result["live_preview_transport_normals"] is True
    assert result["live_preview_stopped"] and stop.call_count == 1
    assert api.configure_solver(context=ctx, live_preview_transport_normals=True)["live_preview_transport_normals"]
    assert stop.call_count == 1
    assert api.configure_solver(context=ctx, live_preview_transport_normals=False)["live_preview_transport_normals"] is False
    assert stop.call_count == 2
    caps = api.describe_capabilities(context=ctx)
    assert "live_preview_transport_normals" in caps["functions"]["configure_solver"]["key_args"]
    assert caps["bounds"]["live_preview_transport_normals"] == [False, True]
    assert caps["parameter_semantics"]["live_preview_transport_normals"]["update"] == "cold"


def test_warm_runtime_configuration_is_local_atomic_and_discoverable(addon, monkeypatch):
    ctx = _make_ctx()
    st = ctx.scene.nedo_settings
    st.keep_remote_runtime = False
    st.reuse_remote_runtime = ""
    st.is_running = False
    monkeypatch.setattr(addon.api, "ensure_live_preview_stopped", lambda *a, **kw: pytest.fail("unexpected stop"))
    caps = addon.api.describe_capabilities(context=ctx)
    assert {"keep_remote_runtime", "reuse_remote_runtime"} <= set(caps["functions"]["configure_solver"]["key_args"])
    out = addon.api.configure_solver(context=ctx, keep_remote_runtime=True, reuse_remote_runtime="warm-id")
    assert out["reuse_remote_runtime"] == "runtimes/warm-id" and st.keep_remote_runtime
    with pytest.raises(ValueError):
        addon.api.configure_solver(context=ctx, keep_remote_runtime=False, reuse_remote_runtime="/bad/handle")
    assert st.keep_remote_runtime and st.reuse_remote_runtime == "runtimes/warm-id"
    st.is_running = True
    with pytest.raises(ValueError):
        addon.api.configure_solver(context=ctx, reuse_remote_runtime="")
    assert st.reuse_remote_runtime == "runtimes/warm-id"
    st.is_running = False
    assert addon.api.configure_solver(context=ctx, reuse_remote_runtime="")["reuse_remote_runtime"] == ""


def test_dance_preprocessing_api_and_pure_defaults(addon, monkeypatch):
    api = addon.api
    slot = SimpleNamespace(obj=SimpleNamespace(name="Dance"))
    st = _make_settings(cloth_items=[slot], preroll_frames=0, initial_overlap_exemption=False)
    ctx = _make_ctx(st)
    proxy = importlib.import_module(addon.__name__ + ".cloth_proxy")
    builds = []
    monkeypatch.setattr(proxy, "build_cloth_sim_proxy", lambda *a, **kw: builds.append(kw) or {})
    api.build_cloth_sim_proxy("Dance", context=ctx)
    assert builds == [{"target_tris":4500}]
    flags = dict(strip_inner_shell=True, sanitize_topology=True, merge_distance_m=0.0002,
                 target_tris=128, auto_clearance_mm=2.5)
    configured = api.configure_cloth("Dance", context=ctx, **flags)
    assert all(configured[k] == v for k, v in flags.items())
    for invalid in ({"auto_clearance_mm":float("nan")}, {"merge_distance_m":.002},
                    {"sanitize_topology":1}, {"target_tris":3}):
        with pytest.raises(ValueError):
            api.configure_cloth("Dance", context=ctx, **invalid)
        assert all(getattr(slot, k) == v for k, v in flags.items())
    for invalid in ({"preroll_frames":True}, {"preroll_frames":31}, {"initial_overlap_exemption":1}):
        with pytest.raises(ValueError):
            api.configure_solver(context=ctx, **invalid)
    assert st.preroll_frames == 0 and st.initial_overlap_exemption is False
    api.configure_solver(preroll_frames=15, initial_overlap_exemption=True, context=ctx)
    api.build_cloth_sim_proxy("Dance", context=ctx)
    assert builds[-1] == {**flags, "initial_overlap_exemption":True}
    api.build_cloth_sim_proxy("Dance", context=ctx, auto_clearance_mm=0, strip_inner_shell=False)
    assert "auto_clearance_mm" not in builds[-1] and "strip_inner_shell" not in builds[-1]
    seen = []
    def audit(_ctx, settings, *, deep):
        seen.append((settings.initial_overlap_exemption, deep))
        return []
    monkeypatch.setattr(api, "run_preflight_structured", audit)
    api.run_preflight(context=ctx)
    api.run_preflight(context=ctx, initial_overlap_exemption=False)
    assert seen == [(True,True), (False,False)]
    assert st.initial_overlap_exemption is True and st.deep_preflight is False


def test_proxy_clearance_fix_refuses_ambiguous_targets_and_unrelated_codes(addon, monkeypatch):
    st = _make_settings(cloth_items=[])
    ctx = _make_ctx(st)
    def unexpected(*a, **kw):
        pytest.fail("invalid repair must not stop preview or touch geometry")
    monkeypatch.setattr(addon.api, "ensure_live_preview_stopped", unexpected)
    assert not addon.api.fix_preflight_issue("CLOTH_PROXY_AUTO_CLEARANCE", target="missing",
                                             auto_clearance_mm=2.5, context=ctx)["ok"]
    with pytest.raises(ValueError, match="explicit"):
        addon.api.fix_preflight_issue("CLOTH_NON_MANIFOLD", target="Dress", auto_clearance_mm=2.5, context=ctx)


def test_dance_clearance_fix_builds_hidden_proxy_then_forces_deep_audit(addon, monkeypatch):
    api = addon.api
    obj = SimpleNamespace(name="Dance", type="MESH")
    st = _make_settings(cloth_items=[SimpleNamespace(obj=obj)])
    ctx = _make_ctx(st, objects={"Dance": obj})
    proxy = importlib.import_module(addon.__name__ + ".cloth_proxy")
    monkeypatch.setattr(proxy, "guard_owned_cloth_mutation", lambda *a, **kw: None)
    calls = []
    monkeypatch.setattr(proxy, "build_cloth_sim_proxy", lambda *a, **kw: calls.append(kw) or
                        {"clearance":{"pushed":2, "min_before_mm":0.6, "min_after_mm":2.6, "max_push_mm":2.0}})
    audits = []
    monkeypatch.setattr(addon.exporter, "run_preflight_structured",
                        lambda _c, _s, *, deep: audits.append(deep) or [])
    rep = api.fix_preflight_issue("CLOTH_CAGE_INTERSECT", target="Dance", auto_clearance_mm=2.5, context=ctx)
    assert rep["preflight_ok"] and rep["deep_rechecked"] and rep["fix"]["clearance"]["pushed"] == 2
    assert calls == [{"target_tris":4500, "auto_clearance_mm":2.5}] and audits == [True]
    # A batch fix without explicit mm must still use the proxy for an opted-in
    # garment. Never fall through to the legacy visual-mesh edit.
    st.cloth_items[0].auto_clearance_mm = 3.1
    again = api.fix_preflight_issue("CLOTH_CAGE_INTERSECT", target="Dance", context=ctx)
    assert again["preflight_ok"] and calls[-1]["auto_clearance_mm"] == 3.1 and audits == [True,True]
    blocked = api.fix_preflight_issue("CLOTH_CAGE_INTERSECT", context=ctx)
    assert not blocked["ok"] and len(calls) == 2



def test_long_dance_controls_and_receipt(addon):
    st = _make_settings()
    ctx = _make_ctx(st)
    api = addon.api
    from importlib import import_module
    control = import_module(addon.__name__ + ".cloth_controls")
    assert "broadphase_pair_capacity" not in control.export_solver_controls(st)
    assert "broadphase_component_filter" not in control.export_solver_controls(st)
    assert "soft_pinch_recovery" not in control.export_solver_controls(st)
    for bad in ({"broadphase_pair_capacity":524287}, {"broadphase_pair_capacity":2097153},
                {"broadphase_pair_capacity":True}, {"broadphase_component_filter":1}, {"soft_pinch_recovery":1}):
        with pytest.raises(ValueError):
            api.configure_solver(context=ctx, **bad)
        assert st.broadphase_pair_capacity == 524288 and st.soft_pinch_recovery is False
    report = api.configure_solver(context=ctx, broadphase_pair_capacity=1048576, broadphase_component_filter=True, soft_pinch_recovery=True)
    assert report["broadphase_pair_capacity"] == 1048576 and report["soft_pinch_recovery"]
    assert control.export_solver_controls(st)["broadphase_pair_capacity"] == 1048576
    assert control.export_solver_controls(st)["broadphase_component_filter"] is True
    assert control.export_solver_controls(st)["soft_pinch_recovery"] is True
    row = {"frame":3, "substep":2, "reduced_pair_count":4, "max_residual_penetration_mm":.1,
           "max_affected_residual_penetration_mm":.1,"max_other_cloth_residual_penetration_mm":0.,
           "max_step_displacement_mm":.02}
    rec = {"frames":[3], "entries":[row], "max_residual_penetration_mm":.1, "global_fuse":False, "policy":"unit"}
    st.active_job_id = "a"*32
    st.pinch_recovery_json = json.dumps({"job_id":st.active_job_id, "receipt":rec})
    assert api.get_status(context=ctx)["pinch_recovery_receipt"] == rec
    st.active_job_id = "b"*32
    assert api.get_status(context=ctx)["pinch_recovery_receipt"] is None
    importer = import_module(addon.__name__ + ".importer")
    fused = {**rec, "global_fuse":True}
    importer.reported_pinch_failure(st, {"job_id":"a"*32, "pinch_recovery_receipt":fused})
    assert api.get_status(context=ctx)["pinch_recovery_receipt"] is None
    importer.reported_pinch_failure(st, {"job_id":st.active_job_id, "pinch_recovery_receipt":fused})
    assert api.get_status(context=ctx)["pinch_recovery_receipt"] == fused
    with pytest.raises(ValueError, match="fused job"):
        importer.validate_pinch_recovery(fused, {"frame_start":1,"num_frames":100})
    invalid = {**row,"max_other_cloth_residual_penetration_mm":10.0}
    with pytest.raises(ValueError, match="measurement"):
        importer.validate_pinch_recovery({**rec,"entries":[invalid]})


def test_native_amd_submission_guard_checks_poised_overlap_array_not_metadata(addon, tmp_path):
    import numpy as np
    job = tmp_path / "job.npz"
    check = addon.express_tools.require_amd_overlap_compatible
    from importlib import import_module
    dp = import_module(addon.__name__ + ".deep_preflight")
    v = np.array([[0,0,0],[2,0,0],[0,2,0],[.5,.5,-.125],[.5,.5,.5],[.5,1,.5]],np.float32)
    f = np.arange(6,dtype="int32").reshape(2,3)
    arrays = {"cloth_7_rest":v,"cloth_7_frames":v[None],"cloth_7_faces":f}
    config = {"cloths":[{"index":7}]}
    dp.write_initial_overlap_receipt(arrays, config)
    def pack():
        np.savez(job, config_json=np.frombuffer(json.dumps(config).encode(),dtype=np.uint8), **arrays)
    pack()
    check(tmp_path)
    arrays["ignored_self_pairs"] = np.array([[7,1,0]],dtype="<i4")
    pack()
    with pytest.raises(ValueError, match="noncanonical"):
        check(tmp_path)
    arrays["ignored_self_pairs"] = np.array([[7,0,1]],dtype="<i4")
    arrays["cloth_7_frames"] = v[None].copy()
    arrays["cloth_7_frames"][0,3:,2] += 4
    pack()
    with pytest.raises(ValueError):
        check(tmp_path)
    arrays.pop("ignored_self_pairs")
    pack()
    with pytest.raises(ValueError, match="Missing"):
        check(tmp_path)

# Milestone C: the same installation commands are exposed via Blender and LLM API.
def test_managed_runtime_api_authorization_and_shared_operations(addon, monkeypatch):
    import inspect
    panel = importlib.import_module(f"{addon.__name__}.runtime_panel")
    expected = {
        "detect_gpu_hardware": "nedo.detect_gpu_hardware",
        "install_managed_runtime": "nedo.install_managed_runtime",
        "cancel_managed_runtime_install": "nedo.cancel_managed_runtime_install",
        "get_managed_runtime_status": "nedo.get_managed_runtime_status",
    }
    assert {c.bl_idname for c in panel._CLASSES} == set(expected.values())
    caps = addon.api.describe_capabilities(context=_make_ctx())
    assert set(caps["enums"]["managed_runtime_profile"]) == {
        "LIVE_PREVIEW", "LOCAL_CUDA", "LOCAL_AMD_OPENCL", "LOCAL_CPU"
    }
    for name in expected:
        assert name in addon.api.__all__
        assert set(caps["functions"][name]["key_args"]) == set(inspect.signature(getattr(addon.api, name)).parameters)
    probe = MagicMock(return_value={"hardware_class": "CPU"})
    install = MagicMock(return_value={"state": "queued"})
    cancel = MagicMock(return_value={"state": "cancelling"})
    status = MagicMock(return_value={"state": "succeeded", "preferences": {"applied": True}})
    monkeypatch.setattr(panel, "detect_gpu_hardware", probe)
    monkeypatch.setattr(panel, "install", install)
    monkeypatch.setattr(panel, "cancel", cancel)
    monkeypatch.setattr(panel, "status", status)
    assert addon.api.detect_gpu_hardware(base_dir="D:/isolated")["hardware_class"] == "CPU"
    probe.assert_called_once_with(base_dir="D:/isolated")
    for value in (None, False, "true", 1):
        assert not addon.api.install_managed_runtime("LOCAL_CPU", authorized=value)["ok"]
    install.assert_not_called()
    assert addon.api.install_managed_runtime("LOCAL_CPU", install_root="D:/isolated", authorized=True)["state"] == "queued"
    install.assert_called_once_with("LOCAL_CPU", install_root="D:/isolated", overwrite=False, authorized=True, lut_path=None)
    assert addon.api.cancel_managed_runtime_install()["state"] == "cancelling"
    ctx = _make_ctx()
    assert addon.api.get_managed_runtime_status(context=ctx)["preferences"]["applied"]
    status.assert_called_once_with(ctx)


def test_managed_runtime_draw_never_installs_or_probes(addon, monkeypatch):
    panel = importlib.import_module(f"{addon.__name__}.runtime_panel")
    core = importlib.import_module(f"{addon.__name__}.runtime_bootstrap")
    monkeypatch.setattr(core, "get_managed_runtime_status", lambda: {"state": "idle"})
    install = MagicMock(side_effect=AssertionError("Unexpected download"))
    detect = MagicMock(side_effect=AssertionError("Unexpected probe"))
    monkeypatch.setattr(panel, "install", install)
    monkeypatch.setattr(panel, "detect_gpu_hardware", detect)
    preferences = SimpleNamespace(managed_runtime_profile="LOCAL_CPU")
    panel.register()
    try:
        for language in ("EN", "ZH"):
            layout = MagicMock()
            panel.draw_managed_runtime(layout, _make_ctx(_make_settings(ui_language=language)), preferences)
            assert layout.box.called
    finally:
        panel.unregister()
    install.assert_not_called()
    detect.assert_not_called()


def test_managed_runtime_main_thread_poll_sets_preferences_only_on_success(addon, monkeypatch):
    panel = importlib.import_module(f"{addon.__name__}.runtime_panel")
    core = importlib.import_module(f"{addon.__name__}.runtime_bootstrap")
    prefs = SimpleNamespace()
    monkeypatch.setattr(panel, "_preferences", MagicMock(return_value=prefs))
    apply = MagicMock(return_value={"ok": True, "applied": True, "install_id": "mock-id"})
    monkeypatch.setattr(core, "apply_managed_runtime_result", apply)
    for state in ("queued", "installing", "checking", "failed", "cancelled"):
        monkeypatch.setattr(core, "get_managed_runtime_status", lambda: {"state": state})
        assert panel.status()["state"] == state
    apply.assert_not_called()
    monkeypatch.setattr(core, "get_managed_runtime_status", lambda: {"state": "succeeded", "install_id": "mock-id"})
    assert panel.status()["preferences"]["applied"]
    assert panel.status()["preferences"]["applied"]  # retain first actual receipt
    # Apply receives the authentic snapshot; no user-supplied state argument.
    apply.assert_called_once_with(prefs, {"state": "succeeded", "install_id": "mock-id"})

def test_managed_runtime_blender_offline_preference_never_schedules_install(addon, monkeypatch):
    panel = importlib.import_module(f"{addon.__name__}.runtime_panel")
    core = importlib.import_module(f"{addon.__name__}.runtime_bootstrap")
    request = MagicMock()
    monkeypatch.setattr(core, "install_managed_runtime", request)
    monkeypatch.setattr(panel.bpy.app, "online_access", False)
    receipt = addon.api.install_managed_runtime("LIVE_PREVIEW", authorized=True)
    assert not receipt["ok"] and receipt["reason"] == "ONLINE_ACCESS_DISABLED"
    assert receipt["offline_guidance"]
    request.assert_not_called()


def test_bake_preset_and_closeup_api_discovery_and_shared_operator(addon, monkeypatch):
    import inspect
    from importlib import import_module
    api = addon.api
    caps = api.describe_capabilities(context=_make_ctx())
    assert caps["enums"]["bake_preset"] == ["STANDARD", "LONG_DANCE", "CLOSEUP_HIGH_PRECISION"]
    for name in ("apply_bake_preset", "restore_bake_preset", "measure_closeup"):
        assert set(caps["functions"][name]["key_args"]) == set(inspect.signature(getattr(api, name)).parameters)
    core = import_module(addon.__name__ + ".bake_presets")
    ctx = _make_ctx()
    apply = MagicMock(return_value={"ok": True, "preset": "LONG_DANCE", "before": {}, "after": {}})
    monkeypatch.setattr(core, "apply_bake_preset", apply)
    receipt = api.apply_bake_preset("LONG_DANCE", context=ctx)
    assert receipt["ok"] and json.loads(ctx.scene.nedo_settings.last_report_json) == receipt
    apply.assert_called_once_with(ctx, ctx.scene.nedo_settings, "LONG_DANCE")
    cls = addon.operators.NEDO_OT_apply_bake_preset
    assert "UNDO" in cls.bl_options
    operator = cls()
    operator.preset_name = "LONG_DANCE"
    operator.report = MagicMock()
    assert operator.execute(ctx) == {"FINISHED"}
    assert apply.call_count == 2
    assert cls.poll(ctx)
    ctx.scene.nedo_settings.is_running = True
    assert not cls.poll(ctx)


def test_closeup_metric_api_is_measurement_not_acceptance(addon):
    api = addon.api
    rest = [[1., 0., 0.], [1., 0., .01], [1., 0., .02], [0., 1., 0.], [0., 0., 0.]]
    pos = [rest, rest]
    args = dict(rest_positions_m=rest, positions_m=pos, tet_indices=[[0, 3, 4, 1]],
                pin_indices=[4], pin_targets_m=[[0., 0., 0.]], load_frame_indices=[0],
                release_frame_indices=[1], surface_indices=[0, 1, 2, 3],
                axis_origin_m=[0.,0.,0.], axis_direction=[0.,0.,1.],
                band_center_m=.01, band_width_m=.01, sample_source="static test")
    r = api.measure_closeup(**args, context=_make_ctx())
    assert r["ok"], r
    assert r["sampled_only"] and not r["swept_verified"]
    assert r["band_indentation"]["peak_mm"] == 0.
    assert "accepted" not in r and "volume_audit" not in r
    audited = api.measure_closeup(**args, include_volume_audit=True, context=_make_ctx())
    assert audited["volume_audit"]["peak_indent_volume_pct_rest"] == pytest.approx(100.)
    assert not api.measure_closeup(**(args | {"band_indices":[1]}), context=_make_ctx())["ok"]


def test_offline_volume_control_is_validated_cold_and_locked(addon, monkeypatch):
    api = addon.api
    ctx = _make_ctx()
    st = ctx.scene.nedo_settings
    stop = MagicMock(return_value={"ok": True, "was_active": True})
    monkeypatch.setattr(api, "ensure_live_preview_stopped", stop)
    caps = api.describe_capabilities(context=ctx)
    assert caps["bounds"]["closeup_volume_bulk_pa"] == [0., 1000000.]
    assert "closeup_volume_bulk_pa" in caps["functions"]["configure_solver"]["key_args"]
    invalid = (-1., 1000001., float("nan"), float("inf"), True, "250000")
    for value in invalid:
        with pytest.raises(ValueError, match="closeup_volume_bulk_pa"):
            api.configure_solver(closeup_volume_bulk_pa=value, iterations=90, context=ctx)
        assert st.closeup_volume_bulk_pa == 0. and st.iterations == 30
    assert stop.call_count == 0
    st.is_running = True
    with pytest.raises(ValueError, match="offline safety"):
        api.configure_solver(closeup_volume_bulk_pa=250000., context=ctx)
    assert stop.call_count == 0 and st.closeup_volume_bulk_pa == 0.
    st.is_running = False
    report = api.configure_solver(closeup_volume_bulk_pa=250000., context=ctx)
    assert report["closeup_volume_bulk_pa"] == st.closeup_volume_bulk_pa == 250000.
    assert report["live_preview_stopped"] and stop.call_count == 1
    report = api.configure_solver(closeup_volume_bulk_pa=250000., context=ctx)
    assert stop.call_count == 1 and not report["live_preview_stopped"]
    report = api.configure_solver(closeup_volume_bulk_pa=0., context=ctx)
    assert report["closeup_volume_bulk_pa"] == 0. and stop.call_count == 2


def test_closeup_mode_and_face_contact_controls_are_validated_locked_and_reported(addon, monkeypatch):
    api = addon.api
    ctx = _make_ctx(_make_settings(), objects=[])
    st = ctx.scene.nedo_settings
    stop = MagicMock(return_value={"ok": True, "was_active": True})
    monkeypatch.setattr(api, "ensure_live_preview_stopped", stop)
    caps = api.describe_capabilities(context=ctx)
    assert caps["enums"]["closeup_volume_mode"] == ["CAGE", "NODAL"]
    assert caps["bounds"]["body_contact_surface_samples"] == [False, True]
    assert {"closeup_volume_mode", "body_contact_surface_samples"} <= set(
        caps["functions"]["configure_solver"]["key_args"])
    inventory = api.inspect_scene(ctx)
    assert inventory["closeup_volume_mode"] == "CAGE" and inventory["body_contact_surface_samples"] is False
    for kwargs, match in (({"closeup_volume_mode": "ANP"}, "closeup_volume_mode"),
                          ({"closeup_volume_mode": True}, "closeup_volume_mode"),
                          ({"body_contact_surface_samples": 1}, "body_contact_surface_samples"),
                          ({"body_contact_surface_samples": "True"}, "body_contact_surface_samples")):
        with pytest.raises(ValueError, match=match):
            api.configure_solver(iterations=90, context=ctx, **kwargs)
        assert (st.iterations, st.closeup_volume_mode, st.body_contact_surface_samples) == (30, "CAGE", False)
    st.is_running = True
    for kwargs in ({"closeup_volume_mode": "NODAL"}, {"body_contact_surface_samples": True}):
        with pytest.raises(ValueError, match="offline safety"):
            api.configure_solver(context=ctx, **kwargs)
    st.is_running = False
    assert stop.call_count == 0 and st.closeup_volume_mode == "CAGE"
    report = api.configure_solver(closeup_volume_mode="nodal", body_contact_surface_samples=True, context=ctx)
    assert report["closeup_volume_mode"] == st.closeup_volume_mode == "NODAL"
    assert report["body_contact_surface_samples"] is st.body_contact_surface_samples is True
    assert report["live_preview_stopped"] and stop.call_count == 1
    inventory = api.inspect_scene(ctx)
    assert inventory["closeup_volume_mode"] == "NODAL" and inventory["body_contact_surface_samples"] is True


def test_closeup_controls_roll_back_atomically(addon, monkeypatch):
    api = addon.api
    ctx = _make_ctx()
    original = ctx.scene.nedo_settings

    class RejectsFaceContact(type(original)):
        def __setattr__(self, key, value):
            if key == "body_contact_surface_samples" and value is True:
                raise RuntimeError("RNA write refused")
            super().__setattr__(key, value)

    st = RejectsFaceContact(**vars(original))
    ctx.scene.nedo_settings = st
    monkeypatch.setattr(api, "ensure_live_preview_stopped", lambda *a, **k: {"ok": True, "was_active": False})
    with pytest.raises(RuntimeError, match="refused"):
        api.configure_solver(closeup_volume_mode="NODAL", body_contact_surface_samples=True,
                             iterations=90, context=ctx)
    assert (st.iterations, st.closeup_volume_mode, st.body_contact_surface_samples) == (30, "CAGE", False)
