# SPDX-License-Identifier: Apache-2.0
"""Regression tests for unified deep preflight cloth-control semantics and hardened auto-fix safety."""

from __future__ import annotations

import importlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from test_llm_api_parity import _SlotList, _make_ctx, _make_settings, addon

REPO_ROOT = Path(__file__).resolve().parent.parent
PKG_DIR = REPO_ROOT / "blender_nedo"


def _load_deep_preflight_standalone():
    """Load blender_nedo/deep_preflight.py without bpy to verify pure NumPy/SciPy operation."""
    spec = importlib.util.spec_from_file_location(
        "_standalone_deep_preflight_cloth_controls", PKG_DIR / "deep_preflight.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


dp = _load_deep_preflight_standalone()


def _closed_box(center: np.ndarray, half: float) -> tuple[np.ndarray, np.ndarray]:
    """Axis-aligned watertight cube mesh with outward-oriented triangles."""
    cx, cy, cz = center
    s = float(half)
    verts = np.array(
        [
            [cx - s, cy - s, cz - s],
            [cx + s, cy - s, cz - s],
            [cx + s, cy + s, cz - s],
            [cx - s, cy + s, cz - s],
            [cx - s, cy - s, cz + s],
            [cx + s, cy - s, cz + s],
            [cx + s, cy + s, cz + s],
            [cx - s, cy + s, cz + s],
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.int64,
    )
    return verts, faces


def _curved_seam_mesh(*, coincident: bool = True) -> tuple[np.ndarray, np.ndarray, list[list[int]]]:
    """Two non-coplanar triangles on opposite sides of a pre-split seam that intersect if unwelded.

    Vertex 0 (side A) and vertex 3 (side B) meet at the seam point [0, 0, 0] when ``coincident=True``.
    The two triangles cross each other along a line through [0, 0, 0], so exact triangle-triangle
    intersection detects them unless vertex 0 and vertex 3 are welded by ``seam_pairs``.
    """
    gap = 0.0 if coincident else 0.005
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.2, -0.1, 0.0],
            [0.2, 0.1, 0.0],
            [gap, 0.0, 0.0],
            [0.15, 0.0, -0.1],
            [0.15, 0.0, 0.1],
        ],
        dtype=np.float32,
    )
    faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    return verts, faces, [[0, 3]]


def _write_bundle(
    tmp_path: Path,
    *,
    cloths_cfg: list[dict],
    cloth_arrays: dict[str, np.ndarray],
    cross_stitches: list[dict] | None = None,
    with_soft_cage: bool = False,
) -> Path:
    """Create a minimal exported job bundle directory for ``audit_exported_job_bundle``."""
    body_v, body_f = _closed_box(np.array([0.0, 0.0, -2.0]), 0.25)
    n_t = 3
    body_frames = np.repeat(body_v[None, :, :], n_t, axis=0)
    arrays: dict[str, np.ndarray] = {
        "body_frames": body_frames,
        "body_faces": body_f,
        **cloth_arrays,
    }
    for k, item in enumerate(cloths_cfg):
        idx = item.get("index", k)
        if (rest := arrays.get(f"cloth_{idx}_rest")) is not None:
            arrays.setdefault(f"cloth_{idx}_frames", np.repeat(rest[None], n_t, axis=0))
    softs_cfg: list[dict] = []
    if with_soft_cage:
        cage_v, cage_f = _closed_box(np.array([0.0, 0.0, 0.0]), 0.10)
        arrays["soft_0_cage_rest"] = cage_v
        arrays["soft_0_cage_faces"] = cage_f
        arrays["soft_0_pin_mask"] = np.zeros(len(cage_v), dtype=bool)
        softs_cfg.append(
            {
                "name": "Cage0",
                "young_modulus": 6000.0,
                "density": 1000.0,
                "gravity_scale": 0.0,
                "pin_attachment_mode": "rigid_kabsch",
            }
        )
    cfg = {
        "solver": {"cloth_contact_radius": 0.001, "pin_mode": "rigid_kabsch"},
        "cloths": cloths_cfg,
        "softs": softs_cfg,
        "cross_stitches": cross_stitches or [],
    }
    tmp_path.mkdir(parents=True, exist_ok=True)
    arrays["config_json"] = np.frombuffer(json.dumps(cfg).encode("utf-8"), dtype=np.uint8)
    np.savez(tmp_path / "job.npz", **arrays)
    return tmp_path


# ---------------------------------------------------------------------------
# Pure NumPy/SciPy exported bundle tests (Gate 4 & Gate 5)
# ---------------------------------------------------------------------------


def test_bundle_gate5_exempts_closed_coincident_intra_seam_and_rejects_invalid_cases(tmp_path):
    verts, faces, pairs = _curved_seam_mesh(coincident=True)

    # 1. Without seam_pairs: blocked as self-intersection
    b_unsewn = _write_bundle(
        tmp_path / "unsewn",
        cloths_cfg=[{"name": "Qipao"}],
        cloth_arrays={"cloth_0_rest": verts, "cloth_0_faces": faces},
    )
    rep_unsewn = dp.audit_exported_job_bundle(b_unsewn)
    assert not rep_unsewn["passed"]
    assert rep_unsewn["metrics"]["rest_intersections"]["cloth_cloth"] == 1

    # 2. Valid closed seam (seam_open_frame=None and >0): passes with cloth_cloth == 0
    for open_frame in (None, 12):
        sub = tmp_path / f"sewn_{open_frame}"
        sub.mkdir()
        b_sewn = _write_bundle(
            sub,
            cloths_cfg=[{"name": "Qipao", "seam_pairs": pairs, "seam_open_frame": open_frame}],
            cloth_arrays={"cloth_0_rest": verts, "cloth_0_faces": faces},
        )
        rep = dp.audit_exported_job_bundle(b_sewn)
        assert rep["passed"], rep["errors"]
        assert rep["metrics"]["rest_intersections"]["cloth_cloth"] == 0

    # 3. seam_open_frame == 0 (already open at rest frame): must NOT be exempted
    sub_open0 = tmp_path / "open_frame_0"
    sub_open0.mkdir()
    b_open0 = _write_bundle(
        sub_open0,
        cloths_cfg=[{"name": "Qipao", "seam_pairs": pairs, "seam_open_frame": 0}],
        cloth_arrays={"cloth_0_rest": verts, "cloth_0_faces": faces},
    )
    rep_open0 = dp.audit_exported_job_bundle(b_open0)
    assert not rep_open0["passed"]
    assert rep_open0["metrics"]["rest_intersections"]["cloth_cloth"] == 1

    # 4. Non-coincident seam endpoints: must NOT be exempted
    verts_gap, faces_gap, pairs_gap = _curved_seam_mesh(coincident=False)
    sub_gap = tmp_path / "non_coincident"
    sub_gap.mkdir()
    b_gap = _write_bundle(
        sub_gap,
        cloths_cfg=[{"name": "Qipao", "seam_pairs": pairs_gap, "seam_open_frame": None}],
        cloth_arrays={"cloth_0_rest": verts_gap, "cloth_0_faces": faces_gap},
    )
    rep_gap = dp.audit_exported_job_bundle(b_gap)
    assert not rep_gap["passed"]
    assert rep_gap["metrics"]["rest_intersections"]["cloth_cloth"] == 1


def test_bundle_gate5_cross_stitch_break_frame_zero_and_oob_bounds_guard(tmp_path):
    verts, faces, _ = _curved_seam_mesh(coincident=True)
    va, vb = verts[:3], verts[3:]
    tri = np.array([[0, 1, 2]], dtype=np.int64)

    # break_frame == 0 -> not exempted
    sub0 = tmp_path / "cross_break_0"
    sub0.mkdir()
    b0 = _write_bundle(
        sub0,
        cloths_cfg=[{"name": "Top"}, {"name": "Skirt"}],
        cloth_arrays={"cloth_0_rest": va, "cloth_0_faces": tri, "cloth_1_rest": vb, "cloth_1_faces": tri},
        cross_stitches=[{"cloth_a": 0, "cloth_b": 1, "pairs": [[0, 0]], "break_frame": 0, "stiffness": 2000.0}],
    )
    rep0 = dp.audit_exported_job_bundle(b0)
    assert not rep0["passed"]
    assert rep0["metrics"]["rest_intersections"]["cloth_cloth"] == 1

    # break_frame > 0 with coincident endpoints -> exempted
    sub1 = tmp_path / "cross_break_5"
    sub1.mkdir()
    b1 = _write_bundle(
        sub1,
        cloths_cfg=[{"name": "Top"}, {"name": "Skirt"}],
        cloth_arrays={"cloth_0_rest": va, "cloth_0_faces": tri, "cloth_1_rest": vb, "cloth_1_faces": tri},
        cross_stitches=[{"cloth_a": 0, "cloth_b": 1, "pairs": [[0, 0]], "break_frame": 5, "stiffness": 2000.0}],
    )
    rep1 = dp.audit_exported_job_bundle(b1)
    assert rep1["passed"], rep1["errors"]
    assert rep1["metrics"]["rest_intersections"]["cloth_cloth"] == 0

    # Out-of-bounds vertex indices in sewn_pairs are safely filtered without IndexError
    rep_oob = dp.audit_rest_intersections(
        [va, vb],
        [tri, tri],
        sewn_pairs=[(0, 1, [[0, 0], [99, 0], [-1, 0]])],
    )
    assert not rep_oob["ok"] and rep_oob["cloth_cloth"] == 1


def test_bundle_gate4_exempts_compliant_pins_and_blocks_hard_pin_stabs(tmp_path):
    # Cloth sits outside the cage at rest (frame 0) and moves a pinned vertex into cage center at frame 1-2.
    cloth_rest = np.array([[0.3, 0.0, 0.0], [0.4, 0.0, 0.0], [0.35, 0.1, 0.0]], dtype=np.float32)
    cloth_f1 = np.array([[0.0, 0.0, 0.0], [0.4, 0.0, 0.0], [0.35, 0.1, 0.0]], dtype=np.float32)
    cloth_frames = np.stack([cloth_rest, cloth_f1, cloth_f1], axis=0)
    cloth_faces = np.array([[0, 1, 2]], dtype=np.int64)
    pin_mask = np.array([True, False, False], dtype=bool)

    # Hard kinematic pin (pin_stiffness == 0.0) -> blocked by Gate 4
    sub_hard = tmp_path / "hard_pin"
    sub_hard.mkdir()
    b_hard = _write_bundle(
        sub_hard,
        cloths_cfg=[{"name": "Strap", "pin_stiffness": 0.0}],
        cloth_arrays={
            "cloth_0_rest": cloth_rest,
            "cloth_0_faces": cloth_faces,
            "cloth_0_frames": cloth_frames,
            "cloth_0_pin_mask": pin_mask,
        },
        with_soft_cage=True,
    )
    rep_hard = dp.audit_exported_job_bundle(b_hard)
    assert not rep_hard["passed"]
    assert rep_hard["metrics"]["cloth_pin_cage_clearance"]["n_stabs"] == 1
    assert rep_hard["metrics"]["cloth_pin_cage_clearance"]["compliant_pin_exempted"] == []

    # Compliant spring pin (pin_stiffness > 0.0) -> exempted by Gate 4 and recorded in metrics
    sub_comp = tmp_path / "compliant_pin"
    sub_comp.mkdir()
    b_comp = _write_bundle(
        sub_comp,
        cloths_cfg=[{"name": "Strap", "pin_stiffness": 4000.0}],
        cloth_arrays={
            "cloth_0_rest": cloth_rest,
            "cloth_0_faces": cloth_faces,
            "cloth_0_frames": cloth_frames,
            "cloth_0_pin_mask": pin_mask,
        },
        with_soft_cage=True,
    )
    rep_comp = dp.audit_exported_job_bundle(b_comp)
    assert rep_comp["passed"], rep_comp["errors"]
    g4 = rep_comp["metrics"]["cloth_pin_cage_clearance"]
    assert g4["ok"] and g4["n_stabs"] == 0
    assert g4["compliant_pin_exempted"] == [{"cloth": 0, "name": "Strap", "pin_stiffness": 4000.0}]


# ---------------------------------------------------------------------------
# Isolated Blender fixture tests (live scene Gate 4/5, exporter, auto-fix)
# ---------------------------------------------------------------------------


def _make_mesh_obj(name: str, n_verts: int, vgroups: dict[str, dict[int, float]] | None = None):
    vg_map = {}
    for idx, vg_name in enumerate(vgroups or {}):
        vg_map[vg_name] = SimpleNamespace(name=vg_name, index=idx)
    verts = []
    for vi in range(n_verts):
        groups = []
        for vg_name, weights in (vgroups or {}).items():
            if vi in weights:
                groups.append(SimpleNamespace(group=vg_map[vg_name].index, weight=float(weights[vi])))
        verts.append(SimpleNamespace(groups=groups))
    mesh = SimpleNamespace(
        vertices=verts,
        loop_triangles=[0, 1],
        calc_loop_triangles=lambda: None,
        animation_data=None,
        shape_keys=None,
    )
    return SimpleNamespace(
        name=name, type="MESH", data=mesh, vertex_groups=vg_map, animation_data=None, keys=lambda: ()
    )


def test_scene_gate4_and_gate5_align_with_solver_controls(addon, monkeypatch):
    gp = importlib.import_module(addon.__name__ + ".deep_preflight")
    verts, faces, _ = _curved_seam_mesh(coincident=True)
    cage_v, cage_f = _closed_box(np.array([0.0, 0.0, 0.0]), 0.10)
    proxy_v, proxy_f = _closed_box(np.array([0.0, 0.0, -2.0]), 0.25)

    # Frame 0: garment outside cage; frame 1: vertex 0 moves inside cage
    cloth_f0 = verts.copy()
    cloth_f0[:, 0] += 0.30
    cloth_f1 = cloth_f0.copy()
    cloth_f1[0] = np.array([0.0, 0.0, 0.0], dtype=np.float32)

    proxy_obj = _make_mesh_obj("Proxy", len(proxy_v))
    proxy_obj.get = lambda _k, default=None: default
    cage_obj = _make_mesh_obj("Cage0", len(cage_v))
    dress_obj = _make_mesh_obj(
        "Qipao",
        len(verts),
        vgroups={"SeamA": {0: 1.0}, "SeamB": {3: 1.0}, "Pin": {0: 1.0}},
    )

    def _run_scene(*, pin_stiffness: float, seam_a: str, seam_b: str, seam_open_frame: int):
        cloth_slot = SimpleNamespace(
            obj=dress_obj,
            pin_vgroup="Pin",
            pin_release_frame=-1,
            pin_stiffness=pin_stiffness,
            seam_group_a=seam_a,
            seam_group_b=seam_b,
            seam_open_frame=seam_open_frame,
        )
        soft_slot = SimpleNamespace(
            cage_obj=cage_obj,
            target_body_obj=None,
            target_vgroup="",
            pin_vgroup="",
            young_modulus=6000.0,
            density=1000.0,
            gravity_scale=0.0,
            pin_attachment_mode="rigid_kabsch",
        )
        st = _make_settings(
            frame_start=1,
            frame_end=2,
            proxy_collider=proxy_obj,
            body_object=None,
            pin_mode="rigid_kabsch",
        )
        st.cloth_items.append(cloth_slot)
        st.soft_items.append(soft_slot)
        ctx = _make_ctx(st)
        ctx.scene.frame_current = 1
        ctx.scene.frame_subframe = 0.0
        ctx.scene.frame_set = lambda fr, subframe=0.0: setattr(ctx.scene, "frame_current", int(fr))
        ctx.evaluated_depsgraph_get = lambda: None

        def _fake_eval(obj, _dg, require_orig_vert_count=False, extract_tris=False):
            if obj is proxy_obj:
                return proxy_v, None, (proxy_f if extract_tris else None)
            if obj is cage_obj:
                return cage_v, None, (cage_f if extract_tris else None)
            if obj is dress_obj:
                fr = cloth_f0 if ctx.scene.frame_current == 1 else cloth_f1
                return fr, None, (faces if extract_tris else None)
            raise AssertionError(f"Unexpected object {obj}")

        monkeypatch.setattr(addon.exporter, "_eval_object_world_nedo", _fake_eval)
        monkeypatch.setattr(addon.proxy_collider, "disable_export_modifiers", lambda objs: [])
        monkeypatch.setattr(addon.proxy_collider, "restore_modifiers", lambda saved: None)
        return gp.run_deep_preflight_scene(ctx, st, max_samples=2, include_gravity_warnings=False)

    # Valid compliant pin + closed seam -> both Gate 4 and Gate 5 pass
    errs, warns, metrics = _run_scene(pin_stiffness=5000.0, seam_a="SeamA", seam_b="SeamB", seam_open_frame=-1)
    assert not errs, errs
    assert metrics["cloth_pin_cage_clearance"]["ok"]
    assert metrics["cloth_pin_cage_clearance"]["compliant_pin_exempted"] == [
        {"cloth": 0, "name": "Qipao", "pin_stiffness": 5000.0}
    ]
    assert metrics["rest_intersections"]["ok"] and metrics["rest_intersections"]["cloth_cloth"] == 0

    # Hard pin (pin_stiffness=0) + seam opened at frame_start (rel frame 0) -> both Gate 4 & Gate 5 fail
    errs2, _, metrics2 = _run_scene(pin_stiffness=0.0, seam_a="SeamA", seam_b="SeamB", seam_open_frame=1)
    assert metrics2["cloth_pin_cage_clearance"]["n_stabs"] == 1
    assert metrics2["rest_intersections"]["cloth_cloth"] == 1
    assert any("pins stab into soft cage" in e for e in errs2)
    assert any("cloth triangle pair(s) intersect each other" in e for e in errs2)

    # Invalid seam group name -> emits warning and does NOT hide real geometry intersection error
    errs3, warns3, metrics3 = _run_scene(pin_stiffness=5000.0, seam_a="MissingGroup", seam_b="SeamB", seam_open_frame=-1)
    assert any("ignored seam exclusions" in e for e in errs3)
    assert metrics3["rest_intersections"]["cloth_cloth"] == 1
    assert any("cloth triangle pair(s) intersect each other" in e for e in errs3)


def test_exporter_targets_single_cloth_intersect_and_marks_manual_pin_stab(addon, monkeypatch):
    main_obj = _make_mesh_obj("MainDress", 4)
    deco_obj = _make_mesh_obj("Decoration", 4)
    manual_slot = SimpleNamespace(obj=main_obj, pin_vgroup="ManualPin", pin_stiffness=0.0)
    auto_slot = SimpleNamespace(obj=deco_obj, pin_vgroup="NeDO_AutoPin", pin_stiffness=0.0)

    st = _make_settings(deep_preflight=True)
    st.cloth_items.extend([manual_slot, auto_slot])
    ctx = _make_ctx(st)
    ctx.scene.frame_current = 1
    ctx.scene.frame_subframe = 0.0
    ctx.scene.frame_set = lambda *_a, **_kw: None

    # Minimal valid body & proxy stubs so shallow preflight has 0 errors and enters deep preflight
    monkeypatch.setattr(addon.exporter, "inspect_mesh_manifold", lambda _m: (0, 0, 10))
    monkeypatch.setattr(addon.exporter, "_inspect_cloth_mesh", lambda _m: (0, 0, 10))
    body_obj = _make_mesh_obj("Body", 4)
    body_obj.modifiers = []
    body_obj.dimensions = (0.4, 0.3, 1.65)
    body_obj.bound_box = [(0.0, 0.0, 0.0)] * 4 + [(0.4, 0.3, 1.65)] * 4
    class _VertList(list):
        def foreach_get(self, _attr, out):
            out[:] = np.array([0.0, 0.0, 0.0, 0.4, 0.3, 1.65], dtype=np.float32)

    body_obj.matrix_world = np.eye(4, dtype=np.float64)
    body_obj.evaluated_get = lambda _dg: body_obj
    body_obj.to_mesh = lambda: SimpleNamespace(vertices=_VertList([0, 1]))
    body_obj.to_mesh_clear = lambda: None
    proxy_obj = _make_mesh_obj("Proxy", 4)
    proxy_obj.modifiers = [SimpleNamespace(type="SURFACE_DEFORM", name="SD", target=body_obj, is_bound=True)]
    proxy_obj.get = lambda _k, default=None: default
    st.body_object = body_obj
    st.proxy_collider = proxy_obj
    st.frame_start = 1
    st.frame_end = 10
    st.iterations = 30
    st.body_contact_radius = 0.002
    st.cloth_contact_radius = 0.0015
    for obj in (main_obj, deco_obj):
        obj.modifiers = [SimpleNamespace(type="ARMATURE", name="Arm", object=SimpleNamespace(name="Rig"))]
        obj.data.polygons = [SimpleNamespace(area=0.1)]
    body_obj.data.polygons = [SimpleNamespace(area=0.1)]
    proxy_obj.data.polygons = [SimpleNamespace(area=0.1)]
    manual_slot.obj.vertex_groups = {"ManualPin": SimpleNamespace(index=0)}
    manual_slot.obj.data.vertices[0].groups = [SimpleNamespace(group=0, weight=1.0)]
    auto_slot.obj.vertex_groups = {"NeDO_AutoPin": SimpleNamespace(index=0)}
    auto_slot.obj.data.vertices[0].groups = [SimpleNamespace(group=0, weight=1.0)]
    monkeypatch.setattr(addon.exporter, "cloth_proxy_receipt_issue", lambda _c, _s: None)
    monkeypatch.setattr(addon.exporter, "_extract_vgroup_weights", lambda _o, _vg: np.array([1.0, 0.0, 0.0, 0.0]))
    monkeypatch.setattr(addon.exporter, "_disable_export_modifiers", lambda _objs: ([], [], []))
    monkeypatch.setattr(addon.exporter, "_restore_modifiers", lambda _saved: None)
    monkeypatch.setattr(addon.proxy_collider, "disable_export_modifiers", lambda _objs: ([], [], []))
    monkeypatch.setattr(addon.proxy_collider, "restore_modifiers", lambda _saved: None)
    ctx.evaluated_depsgraph_get = lambda: None
    body_verts_nedo = np.array([[0.0, 0.0, 0.0], [0.4, 1.65, 0.3], [0.0, 0.8, 0.0], [0.2, 1.2, 0.1]], dtype=np.float32)
    monkeypatch.setattr(
        addon.exporter,
        "_eval_object_world_nedo",
        lambda _o, _dg, **_kw: (body_verts_nedo, None, None),
    )

    deep_errors = [
        "Cloth 0 pins stab into soft cage 0 from frame 1 (up to 1 pins, 10.0 mm deep) before release.",
        "Cloth 1 pins stab into soft cage 0 from frame 1 (up to 1 pins, 10.0 mm deep) before release.",
        "Rest pose: 2 cloth triangle pair(s) intersect each other (first: [0, 1]); intra_cloth: [1] 'Decoration' (2).",
    ]
    deep_metrics = {
        "rest_intersections": {
            "pair_summary": {
                "intra_cloth": [{"indices": [1, 1], "names": ["Decoration", "Decoration"], "count": 2}],
                "inter_cloth": [],
            }
        }
    }
    monkeypatch.setattr(
        addon.deep_preflight,
        "run_deep_preflight_scene",
        lambda _c, _s, include_gravity_warnings=False: (deep_errors, [], deep_metrics),
    )

    issues = addon.exporter.run_preflight_structured(ctx, st, deep=True)
    by_code_target = {(it.code, it.target): it for it in issues}

    # Manual pin stab -> marked manual-only (no auto-fix op)
    manual_issue = by_code_target[("CLOTH_PIN_STAB", "MainDress")]
    assert manual_issue.fix_op == ""
    assert manual_issue.fix_label_key == "fix_manual_pin"
    assert not manual_issue.to_dict()["can_auto_fix"]
    assert manual_issue.details["manual_only"] is True
    assert manual_issue.details["manual_pin_group"] == "ManualPin"

    # AutoPin stab -> still auto-fixable with fix_repin
    auto_issue = by_code_target[("CLOTH_PIN_STAB", "Decoration")]
    assert auto_issue.fix_op == "nedo.fix_preflight_issue"
    assert auto_issue.fix_label_key == "fix_repin"

    # Single-cloth self-intersect -> target populated & labeled fix_remove_cloth (destructive)
    self_issue = by_code_target[("CLOTH_SELF_INTERSECT", "Decoration")]
    assert self_issue.fix_label_key == "fix_remove_cloth"
    d = self_issue.to_dict()
    assert d["destructive"] is True and d["batch_fix_by_default"] is False


def test_cloth_self_intersect_autofix_removes_only_target_and_guards_clear_all(addon, monkeypatch):
    main_obj = _make_mesh_obj("Main", 4)
    deco_obj = _make_mesh_obj("Decoration", 4)
    cape_obj = _make_mesh_obj("Cape", 4)

    st = _make_settings()
    st.cloth_items.extend([
        SimpleNamespace(obj=main_obj),
        SimpleNamespace(obj=deco_obj),
        SimpleNamespace(obj=cape_obj),
    ])
    stitch_target = SimpleNamespace(cloth_a_index=0, cloth_b_index=1)
    stitch_keep = SimpleNamespace(cloth_a_index=0, cloth_b_index=2)
    st.cross_stitch_items.extend([stitch_target, stitch_keep])
    ctx = _make_ctx(st)
    ctx.scene.objects = {"Main": main_obj, "Decoration": deco_obj, "Cape": cape_obj}

    # 1. Untargeted apply_preflight_fix without allow_clear_all=True refuses to clear all garments
    refused = addon.express_tools.apply_preflight_fix(ctx, st, "CLOTH_SELF_INTERSECT")
    assert not refused["ok"] and refused.get("requires_confirmation") is True
    assert len(st.cloth_items) == 3 and len(st.cross_stitch_items) == 2

    # 2. Targeted apply_preflight_fix removes ONLY Decoration, drops its stitch, and reindexes remaining stitch
    for granted in (False, "true"):
        assert not addon.express_tools.apply_preflight_fix(
            ctx, st, "CLOTH_SELF_INTERSECT", target="Decoration", allow_destructive=granted)["ok"]
    res = addon.express_tools.apply_preflight_fix(ctx, st, "CLOTH_SELF_INTERSECT",
                                                target="Decoration", allow_destructive=True)
    assert res["ok"] is True
    assert res["soft_only"] is False
    assert res["removed_cloth"] == "Decoration"
    assert res["removed_clothes"] == 1
    assert res["removed_cross_stitches"] == 1
    assert [slot.obj.name for slot in st.cloth_items] == ["Main", "Cape"]
    assert len(st.cross_stitch_items) == 1
    assert (st.cross_stitch_items[0].cloth_a_index, st.cross_stitch_items[0].cloth_b_index) == (0, 1)


def test_cloth_pin_stab_autofix_skips_compliant_and_returns_structured_manual_guidance(addon, monkeypatch):
    body_obj = _make_mesh_obj("Body", 4)
    compliant_obj = _make_mesh_obj("Strap", 4, vgroups={"NeDO_AutoPin": {0: 1.0}})
    manual_obj = _make_mesh_obj("Corset", 4, vgroups={"ManualPin": {0: 0.8}})

    st = _make_settings(body_object=body_obj)
    st.cloth_items.extend([
        SimpleNamespace(obj=compliant_obj, pin_vgroup="NeDO_AutoPin", pin_stiffness=3000.0),
        SimpleNamespace(obj=manual_obj, pin_vgroup="ManualPin", pin_stiffness=0.0),
    ])
    ctx = _make_ctx(st)
    ctx.scene.objects = {"Body": body_obj, "Strap": compliant_obj, "Corset": manual_obj}

    called = []
    monkeypatch.setattr(addon.express_tools, "auto_pin_garment", lambda *a, **kw: called.append("auto_pin"))
    monkeypatch.setattr(addon.express_tools, "prune_stabbing_auto_pins", lambda *a, **kw: called.append("prune"))

    # 1. Compliant pin cloth -> skipped cleanly with ok=True and no pin mutation
    res_comp = addon.express_tools.apply_preflight_fix(ctx, st, "CLOTH_PIN_STAB", target="Strap")
    assert res_comp["ok"] is True
    assert res_comp["skipped_compliant"] == ["Strap"]
    assert res_comp["re_pinned"] == {}
    assert not called

    # 2. Manual pin group -> returns structured ok=False with actionable suggestion, no exception, weights intact
    weights_before = [(g.group, g.weight) for g in manual_obj.data.vertices[0].groups]
    res_manual = addon.express_tools.apply_preflight_fix(ctx, st, "CLOTH_PIN_STAB", target="Corset")
    assert res_manual["ok"] is False
    assert res_manual["manual_only"] is True
    assert res_manual["manual_pin_cloths"] == [{"cloth": "Corset", "pin_vgroup": "ManualPin"}]
    assert "pin_stiffness" in res_manual["suggestion"]
    assert [(g.group, g.weight) for g in manual_obj.data.vertices[0].groups] == weights_before
    assert not called

@pytest.mark.parametrize("point_offset", [0.0, 5e-10])
def test_weld_requires_componentwise_exact_position(tmp_path, point_offset):
    v, f, pairs = _curved_seam_mesh()
    v[3, 0] = point_offset
    bundle = _write_bundle(tmp_path, cloths_cfg=[{"name": "A", "seam_pairs": pairs}],
                           cloth_arrays={"cloth_0_rest": v, "cloth_0_faces": f})
    result = dp.audit_exported_job_bundle(bundle)
    assert result["passed"] == (point_offset == 0)
    assert result["metrics"]["rest_intersections"]["cloth_cloth"] == int(point_offset != 0)


@pytest.mark.parametrize("extra", [{"seam_open_frame": False}, {"seam_open_frame": -2},
                                   {"seam_open_frame": 0.2}, {"seam_pairs": [[0, 3], [0, 3]]},
                                   {"seam_pairs": [[0, 99]]}, {"seam_pairs": [[0.0, 3.0]]}])
def test_invalid_seam_never_exempts_crossing(tmp_path, extra):
    v, f, pairs = _curved_seam_mesh()
    bundle = _write_bundle(tmp_path, cloths_cfg=[{"name": "A", "seam_pairs": pairs, **extra}],
                           cloth_arrays={"cloth_0_rest": v, "cloth_0_faces": f})
    result = dp.audit_exported_job_bundle(bundle)
    assert not result["passed"]
    assert result["metrics"]["rest_intersections"]["cloth_cloth"] == 1


def test_unbounded_junction_transitivity_and_no_input_mutation():
    v, f, _ = _curved_seam_mesh()
    v = np.vstack((v, np.repeat(v[0:1], 17, axis=0)))
    bridge = [0, *range(6, 23), 3]
    pairs = np.column_stack([bridge[:-1], bridge[1:]])[::-1].copy()
    old = [x.copy() for x in (v, f, pairs)]
    assert len(dp.find_triangle_intersections(v, f, sewn_pairs=pairs)) == 0
    assert all(np.array_equal(x, y) for x, y in zip(old, (v, f, pairs)))


def test_invalid_cross_index_and_malformed_pair_fail_closed(tmp_path):
    v, f, _ = _curved_seam_mesh()
    tri = f[:1]
    for i, overrides in enumerate(({"cloth_a": False}, {"cloth_a": 1.0}, {"cloth_a": 1}, {"pairs": [[0]]})):
        root = _write_bundle(tmp_path / str(i), cloths_cfg=[{}, {}], cloth_arrays={
            "cloth_0_rest": v[:3], "cloth_1_rest": v[3:], "cloth_0_faces": tri, "cloth_1_faces": tri},
            cross_stitches=[{"cloth_a": 0, "cloth_b": 1, "pairs": [[0, 0]], **overrides}])
        result = dp.audit_exported_job_bundle(root)
        assert not result["passed"] and result["metrics"]["rest_intersections"]["cloth_cloth"] == 1

@pytest.mark.parametrize("case", ["mismatched_f0", "missing_f0", "invalid_default_stiffness", "cross_type"])
def test_malformed_weld_controls_return_failed_receipt(tmp_path, case):
    v, f, pairs = _curved_seam_mesh()
    bundle = _write_bundle(tmp_path, cloths_cfg=[{"name": "A", "seam_pairs": pairs}],
                           cloth_arrays={"cloth_0_rest": v, "cloth_0_faces": f})
    with np.load(bundle / "job.npz", allow_pickle=False) as z:
        arrays = {name: z[name] for name in z.files}
    cfg = json.loads(arrays["config_json"].tobytes())
    if case == "mismatched_f0":
        arrays["cloth_0_frames"][0, 3, 0] += 0.002
    elif case == "missing_f0":
        del arrays["cloth_0_frames"]
    elif case == "invalid_default_stiffness":
        cfg["solver"]["stitch_stiffness"] = 0
    else:
        cfg["cross_stitches"] = 3
    arrays["config_json"] = np.frombuffer(json.dumps(cfg).encode(), dtype=np.uint8)
    np.savez(bundle / "job.npz", **arrays)
    report = dp.audit_exported_job_bundle(bundle)
    assert report["passed"] is False and report["errors"]
    if case != "cross_type":
        assert report["metrics"]["rest_intersections"]["cloth_cloth"] == 1

def test_duplicate_pin_target_refused_before_live_preview_stop(addon, monkeypatch):
    body, garment = _make_mesh_obj("Body", 4), _make_mesh_obj("Garment", 4)
    st = _make_settings(body_object=body)
    for k in (0.0, 3500.0):
        st.cloth_items.append(SimpleNamespace(obj=garment, pin_vgroup="NeDO_AutoPin", pin_stiffness=k))
    ctx = _make_ctx(st)
    ctx.scene.objects = {"Body": body, "Garment": garment}
    monkeypatch.setattr(addon.api, "ensure_live_preview_stopped",
                        lambda *a, **kw: pytest.fail("ambiguous target stopped live preview"))
    res = addon.api.fix_preflight_issue("CLOTH_PIN_STAB", target="Garment", context=ctx)
    assert not res["ok"] and "exactly one" in res["error"]


def test_scene_preroll_pose_ramp_lifecycle_and_bind_pose_clearance(addon, monkeypatch):
    gp = importlib.import_module(addon.__name__ + ".deep_preflight")
    pr = importlib.import_module(addon.__name__ + ".preroll")

    proxy_v, proxy_f = _closed_box(np.array([0.0, 0.0, 0.0]), 0.25)
    cage_v, cage_f = _closed_box(np.array([0.0, 0.0, 1.0]), 0.10)
    cloth_f = np.array([[0, 1, 2]], dtype=np.int64)
    # Bind pose: cloth cleanly outside proxy (+0.5 m); mid-motion frame_start: cloth cuts through proxy
    cloth_bind = np.array([[0.50, -0.05, 0.0], [0.60, 0.05, 0.0], [0.55, 0.0, 0.10]], dtype=np.float32)
    cloth_mid = np.array([[-0.10, -0.05, 0.0], [0.35, 0.05, 0.0], [0.10, 0.0, 0.10]], dtype=np.float32)

    proxy_obj = _make_mesh_obj("Proxy", len(proxy_v))
    proxy_obj.get = lambda _k, default=None: default
    cage_obj = _make_mesh_obj("Cage0", len(cage_v))
    dress_obj = _make_mesh_obj("DanceDress", len(cloth_bind))

    def _run(preroll_frames: int):
        events: list[tuple] = []
        ramp_state = {"open": False, "weight": 0.0, "created": 0}

        class _SpyRamp:
            def __init__(self, context):
                ramp_state["created"] += 1
                self.context = context

            def open(self, objs):
                events.append(("ramp_open", self.context.scene.frame_current, len(objs)))
                ramp_state["open"] = True
                ramp_state["weight"] = 1.0

            def set_sample(self, t, k):
                events.append(("ramp_set_sample", t, k, self.context.scene.frame_current))
                ramp_state["weight"] = 0.5 * (1.0 + np.cos(np.pi * t / k))

            def close(self):
                events.append(("ramp_close", self.context.scene.frame_current))
                ramp_state["open"] = False
                ramp_state["weight"] = 0.0

        cloth_slot = SimpleNamespace(
            obj=dress_obj,
            pin_vgroup="",
            pin_release_frame=-1,
            pin_stiffness=0.0,
            seam_group_a="",
            seam_group_b="",
            seam_open_frame=-1,
        )
        soft_slot = SimpleNamespace(
            cage_obj=cage_obj,
            target_body_obj=None,
            target_vgroup="",
            pin_vgroup="",
            young_modulus=6000.0,
            density=1000.0,
            gravity_scale=0.0,
            pin_attachment_mode="rigid_kabsch",
        )
        st = _make_settings(
            frame_start=33,
            frame_end=42,
            preroll_frames=preroll_frames,
            proxy_collider=proxy_obj,
            body_object=None,
            pin_mode="rigid_kabsch",
        )
        st.cloth_items.append(cloth_slot)
        st.soft_items.append(soft_slot)
        ctx = _make_ctx(st)
        ctx.scene.frame_current = 7
        ctx.scene.frame_subframe = 0.0

        def _frame_set(fr, subframe=0.0):
            events.append(("frame_set", int(fr)))
            ctx.scene.frame_current = int(fr)
            ctx.scene.frame_subframe = float(subframe)

        ctx.scene.frame_set = _frame_set
        ctx.evaluated_depsgraph_get = lambda: None

        def _fake_eval(obj, _dg, require_orig_vert_count=False, extract_tris=False):
            if obj is proxy_obj:
                return proxy_v, None, (proxy_f if extract_tris else None)
            if obj is cage_obj:
                events.append(("eval_cage", ramp_state["open"], ramp_state["weight"]))
                return cage_v, None, (cage_f if extract_tris else None)
            if obj is dress_obj:
                w = ramp_state["weight"]
                verts = (w * cloth_bind + (1.0 - w) * cloth_mid).astype(np.float32)
                return verts, None, (cloth_f if extract_tris else None)
            raise AssertionError(f"Unexpected object {obj}")

        monkeypatch.setattr(pr, "PoseRamp", _SpyRamp)
        monkeypatch.setattr(addon.exporter, "_eval_object_world_nedo", _fake_eval)
        monkeypatch.setattr(addon.proxy_collider, "disable_export_modifiers", lambda objs: ["saved"])
        monkeypatch.setattr(addon.proxy_collider, "restore_modifiers", lambda saved: events.append(("restore", saved)))
        res = gp.run_deep_preflight_scene(ctx, st, max_samples=6, include_gravity_warnings=False)
        return res, events, ramp_state, ctx.scene.frame_current

    # preroll_frames == 0: no PoseRamp created, mid-motion frame_start intersects proxy -> Gate 5 fails
    (errs0, _, metrics0), events0, state0, cur0 = _run(0)
    assert state0["created"] == 0
    assert errs0 and not metrics0["rest_intersections"]["ok"]
    assert metrics0["rest_intersections"]["cloth_proxy"] > 0
    assert cur0 == 7
    assert sum(1 for e in events0 if e[0] == "eval_cage") == 1

    # preroll_frames == 15: PoseRamp opens at f0=33 in bind pose, evaluates cage_rest once at bind pose,
    # ramps through pre-roll samples, closes before f0+t-k_pre, and Gate 5 passes with 0 intersections.
    (errs15, _, metrics15), events15, state15, cur15 = _run(15)
    assert not errs15, errs15
    assert metrics15["rest_intersections"]["ok"] and metrics15["rest_intersections"]["cloth_proxy"] == 0
    assert state15["created"] == 1 and not state15["open"]
    assert cur15 == 7
    assert events15[0] == ("frame_set", 33)
    assert events15[1][0] == "ramp_open" and events15[1][1] == 33
    assert ("eval_cage", True, 1.0) in events15
    assert sum(1 for e in events15 if e[0] == "eval_cage") == 1
    set_sample_events = [e for e in events15 if e[0] == "ramp_set_sample"]
    assert set_sample_events and all(0 < e[1] < 15 and e[2] == 15 for e in set_sample_events)
    close_idx = next(i for i, e in enumerate(events15) if e[0] == "ramp_close")
    post_close_frames = [e[1] for e in events15[close_idx + 1:] if e[0] == "frame_set"]
    assert post_close_frames[:-1] == [37, 42]  # sample_t=[0, 5, 10, 14, 19, 24] -> f0+t-15=[37, 42]
    assert post_close_frames[-1] == 7


def test_scene_preroll_shifts_pin_release_seam_and_cross_stitch_frames(addon, monkeypatch):
    gp = importlib.import_module(addon.__name__ + ".deep_preflight")
    pr = importlib.import_module(addon.__name__ + ".preroll")

    verts, faces, _ = _curved_seam_mesh(coincident=True)
    va, vb = verts[:3].copy(), verts[3:].copy()
    va[:, 0] += 0.30
    vb[:, 0] += 0.30
    tri = np.array([[0, 1, 2]], dtype=np.int64)
    cloth_rest = verts.copy()
    cloth_rest[:, 0] += 0.30
    cloth_stab = cloth_rest.copy()
    cloth_stab[0] = np.array([0.0, 0.0, 0.0], dtype=np.float32)

    proxy_v, proxy_f = _closed_box(np.array([0.0, 0.0, -2.0]), 0.25)
    cage_v, cage_f = _closed_box(np.array([0.0, 0.0, 0.0]), 0.10)
    proxy_obj = _make_mesh_obj("Proxy", len(proxy_v))
    proxy_obj.get = lambda _k, default=None: default
    cage_obj = _make_mesh_obj("Cage0", len(cage_v))

    class _NoopRamp:
        def __init__(self, _ctx):
            self.step = 0

        def open(self, _objs):
            self.step = 0

        def set_sample(self, t, _k):
            self.step = int(t)

        def close(self):
            self.step = -1

    # 1. Gate 4 pin_release_frame + k_pre offset:
    #    f0=33, f1=36, k_pre=15 -> num_frames=19, sample_t=0..18 (with max_samples=20).
    #    Pin stabs at job frame t=10 (during pre-roll) when pin_release_frame=33 (job frame 15).
    #    With +k_pre shift, t=10 < 15 MUST report a stab; if pin only stabs at f=35 (t=17) with
    #    pin_release_frame=35 (job frame 17), Gate 4 MUST pass.
    def _run_gate4(*, preroll_frames: int, pin_release_frame: int, stab_job_t: int):
        dress = _make_mesh_obj("Dress", len(cloth_rest), vgroups={"Pin": {0: 1.0}})
        st = _make_settings(
            frame_start=33,
            frame_end=36,
            preroll_frames=preroll_frames,
            proxy_collider=proxy_obj,
            body_object=None,
            pin_mode="rigid_kabsch",
        )
        st.cloth_items.append(SimpleNamespace(
            obj=dress, pin_vgroup="Pin", pin_release_frame=pin_release_frame,
            pin_stiffness=0.0, seam_group_a="", seam_group_b="", seam_open_frame=-1,
        ))
        st.soft_items.append(SimpleNamespace(
            cage_obj=cage_obj, target_body_obj=None, target_vgroup="", pin_vgroup="",
            young_modulus=6000.0, density=1000.0, gravity_scale=0.0, pin_attachment_mode="rigid_kabsch",
        ))
        ctx = _make_ctx(st)
        ctx.scene.frame_current = 33
        ctx.scene.frame_subframe = 0.0
        ctx.scene.frame_set = lambda fr, subframe=0.0: setattr(ctx.scene, "frame_current", int(fr))
        ctx.evaluated_depsgraph_get = lambda: None
        cur_ramp = {"inst": None}

        class _TrackRamp(_NoopRamp):
            def __init__(self, c):
                super().__init__(c)
                cur_ramp["inst"] = self

        def _eval(obj, _dg, require_orig_vert_count=False, extract_tris=False):
            if obj is proxy_obj:
                return proxy_v, None, (proxy_f if extract_tris else None)
            if obj is cage_obj:
                return cage_v, None, (cage_f if extract_tris else None)
            if obj is dress:
                inst = cur_ramp["inst"]
                if inst is not None and inst.step >= 0:
                    job_t = inst.step
                else:
                    job_t = (ctx.scene.frame_current - 33) + preroll_frames
                arr = cloth_stab if job_t == stab_job_t else cloth_rest
                return arr, None, (faces if extract_tris else None)
            raise AssertionError(obj)

        monkeypatch.setattr(pr, "PoseRamp", _TrackRamp)
        monkeypatch.setattr(addon.exporter, "_eval_object_world_nedo", _eval)
        monkeypatch.setattr(addon.proxy_collider, "disable_export_modifiers", lambda objs: [])
        monkeypatch.setattr(addon.proxy_collider, "restore_modifiers", lambda saved: None)
        return gp.run_deep_preflight_scene(ctx, st, max_samples=20, include_gravity_warnings=False)

    errs_pre_stab, _, m_pre_stab = _run_gate4(preroll_frames=15, pin_release_frame=33, stab_job_t=10)
    assert m_pre_stab["cloth_pin_cage_clearance"]["n_stabs"] == 1
    assert any("pins stab into soft cage" in e for e in errs_pre_stab)

    errs_post_rel, _, m_post_rel = _run_gate4(preroll_frames=15, pin_release_frame=35, stab_job_t=17)
    assert m_post_rel["cloth_pin_cage_clearance"]["n_stabs"] == 0
    assert not any("pins stab into soft cage" in e for e in errs_post_rel)

    # 2. Gate 5 seam_open_frame == f0 and cross_stitch break_frame == f0:
    #    With preroll_frames=0 they are open at job frame 0 (fail); with preroll_frames=15 they
    #    are shifted to job frame 15 > 0 so they remain closed at bind-pose frame 0 (pass).
    def _run_gate5_events(*, preroll_frames: int, cross: bool):
        st = _make_settings(
            frame_start=33,
            frame_end=34,
            preroll_frames=preroll_frames,
            proxy_collider=proxy_obj,
            body_object=None,
            pin_mode="rigid_kabsch",
        )
        if not cross:
            dress = _make_mesh_obj("Qipao", len(cloth_rest), vgroups={"SeamA": {0: 1.0}, "SeamB": {3: 1.0}})
            st.cloth_items.append(SimpleNamespace(
                obj=dress, pin_vgroup="", pin_release_frame=-1, pin_stiffness=0.0,
                seam_group_a="SeamA", seam_group_b="SeamB", seam_open_frame=33,
            ))
            eval_map = {dress.name: (cloth_rest, faces)}
        else:
            top = _make_mesh_obj("Top", len(va), vgroups={"JoinA": {0: 1.0}})
            skirt = _make_mesh_obj("Skirt", len(vb), vgroups={"JoinB": {0: 1.0}})
            st.cloth_items.extend([
                SimpleNamespace(obj=top, pin_vgroup="", pin_release_frame=-1, pin_stiffness=0.0,
                                seam_group_a="", seam_group_b="", seam_open_frame=-1),
                SimpleNamespace(obj=skirt, pin_vgroup="", pin_release_frame=-1, pin_stiffness=0.0,
                                seam_group_a="", seam_group_b="", seam_open_frame=-1),
            ])
            st.cross_stitch_items.append(SimpleNamespace(
                cloth_a_index=0, cloth_b_index=1, vgroup_a="JoinA", vgroup_b="JoinB",
                break_frame=33, stiffness=2000.0,
            ))
            eval_map = {top.name: (va, tri), skirt.name: (vb, tri)}
        ctx = _make_ctx(st)
        ctx.scene.frame_current = 33
        ctx.scene.frame_subframe = 0.0
        ctx.scene.frame_set = lambda fr, subframe=0.0: setattr(ctx.scene, "frame_current", int(fr))
        ctx.evaluated_depsgraph_get = lambda: None

        def _eval(obj, _dg, require_orig_vert_count=False, extract_tris=False):
            if obj is proxy_obj:
                return proxy_v, None, (proxy_f if extract_tris else None)
            arr, f_arr = eval_map[obj.name]
            return arr, None, (f_arr if extract_tris else None)

        monkeypatch.setattr(pr, "PoseRamp", _NoopRamp)
        monkeypatch.setattr(addon.exporter, "_eval_object_world_nedo", _eval)
        monkeypatch.setattr(addon.proxy_collider, "disable_export_modifiers", lambda objs: [])
        monkeypatch.setattr(addon.proxy_collider, "restore_modifiers", lambda saved: None)
        return gp.run_deep_preflight_scene(ctx, st, max_samples=4, include_gravity_warnings=False)

    e_s0, _, m_s0 = _run_gate5_events(preroll_frames=0, cross=False)
    assert e_s0 and m_s0["rest_intersections"]["cloth_cloth"] == 1
    e_s15, _, m_s15 = _run_gate5_events(preroll_frames=15, cross=False)
    assert not e_s15 and m_s15["rest_intersections"]["cloth_cloth"] == 0

    e_c0, _, m_c0 = _run_gate5_events(preroll_frames=0, cross=True)
    assert e_c0 and m_c0["rest_intersections"]["cloth_cloth"] == 1
    e_c15, _, m_c15 = _run_gate5_events(preroll_frames=15, cross=True)
    assert not e_c15 and m_c15["rest_intersections"]["cloth_cloth"] == 0


def test_scene_preroll_pose_ramp_open_error_fails_closed_and_cleans_up(addon, monkeypatch):
    gp = importlib.import_module(addon.__name__ + ".deep_preflight")
    pr = importlib.import_module(addon.__name__ + ".preroll")

    proxy_v, proxy_f = _closed_box(np.array([0.0, 0.0, 0.0]), 0.25)
    proxy_obj = _make_mesh_obj("Proxy", len(proxy_v))
    proxy_obj.get = lambda _k, default=None: default

    cleanup_order: list[str] = []

    class _FailingRamp:
        def __init__(self, _ctx):
            pass

        def open(self, _objs):
            raise ValueError("Cannot establish true pre-roll bind pose: Rig/LockedBone")

        def close(self):
            cleanup_order.append("ramp_close")

    st = _make_settings(
        frame_start=33,
        frame_end=42,
        preroll_frames=15,
        proxy_collider=proxy_obj,
        body_object=None,
        pin_mode="rigid_kabsch",
    )
    ctx = _make_ctx(st)
    ctx.scene.frame_current = 9
    ctx.scene.frame_subframe = 0.25

    def _frame_set(fr, subframe=0.0):
        if int(fr) == 9:
            cleanup_order.append("frame_restore")
        ctx.scene.frame_current = int(fr)
        ctx.scene.frame_subframe = float(subframe)

    ctx.scene.frame_set = _frame_set
    ctx.evaluated_depsgraph_get = lambda: None

    monkeypatch.setattr(pr, "PoseRamp", _FailingRamp)
    monkeypatch.setattr(addon.proxy_collider, "disable_export_modifiers", lambda objs: ["saved"])
    monkeypatch.setattr(addon.proxy_collider, "restore_modifiers", lambda saved: cleanup_order.append("restore_mods"))

    errs, warns, metrics = gp.run_deep_preflight_scene(ctx, st, max_samples=6, include_gravity_warnings=False)
    assert errs == ["Cannot establish true pre-roll bind pose: Rig/LockedBone"]
    assert warns == []
    assert set(metrics) == {
        "gravity_sag",
        "proxy_divergence",
        "pinned_base_stretch",
        "cloth_pin_cage_clearance",
        "rest_intersections",
    }
    assert all(
        v == {"skipped": True, "reason": "Cannot establish true pre-roll bind pose: Rig/LockedBone"}
        for v in metrics.values()
    )
    assert cleanup_order == ["ramp_close", "restore_mods", "frame_restore"]
    assert ctx.scene.frame_current == 9 and ctx.scene.frame_subframe == 0.25
