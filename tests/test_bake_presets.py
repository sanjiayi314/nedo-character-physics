# SPDX-License-Identifier: Apache-2.0
"""Exercise real preset entrypoints and shared control validators without Blender."""
import importlib
import json
from pathlib import Path
import sys
from threading import Lock
from types import ModuleType, SimpleNamespace as NS

import numpy as np
import pytest

from test_llm_api_parity import addon

ROOT = Path(__file__).resolve().parents[1] / "blender_nedo"


@pytest.fixture
def env(monkeypatch):
    pkg = ModuleType("_preset_test")
    pkg.__path__ = [str(ROOT)]
    monkeypatch.setitem(sys.modules, pkg.__name__, pkg)
    watcher = NS(lock=Lock(), bridge_proc=None)
    operators = ModuleType(pkg.__name__ + ".operators")
    operators._WATCHER = watcher
    monkeypatch.setitem(sys.modules, operators.__name__, operators)
    live = ModuleType(pkg.__name__ + ".live_preview")
    calls = []
    live.ensure_live_preview_stopped = lambda ctx, reason: calls.append(reason) or {"ok": True, "was_active": True}
    monkeypatch.setitem(sys.modules, live.__name__, live)
    proxies = ModuleType(pkg.__name__ + ".cloth_proxy")
    proxies.guard_owned_cloth_mutation = lambda *a, **kw: None
    monkeypatch.setitem(sys.modules, proxies.__name__, proxies)
    p = importlib.import_module(pkg.__name__ + ".bake_presets")
    settings = NS(**p._STANDARD_SCENE, is_running=False, frame_start=1, frame_end=90,
                  cloth_items=[])
    cloth = NS(**p._STANDARD_CLOTH, obj=NS(name="Gown"), shrink_ratio=1.,
               shrink_start_frame=1, shrink_end_frame=37, shrink_group="",
               seam_group_a="", seam_group_b="", seam_open_frame=-1)
    settings.cloth_items.append(cloth)
    context = NS(scene=NS(name="Scene", nedo_settings=settings))
    return NS(p=p, settings=settings, context=context, cloth=cloth, watcher=watcher,
              live=live, calls=calls, proxies=proxies)


def apply(e, preset):
    return e.p.apply_bake_preset(e.context, e.settings, preset)


def restore(e, receipt):
    return e.p.restore_bake_preset(e.context, e.settings, receipt)


def test_standard_noop_and_no_authored_material_override(env):
    env.cloth.stretch_scale = 47.
    r = apply(env, "STANDARD")
    assert r["before"] == r["after"]
    assert r["changes"] == {}
    assert env.cloth.stretch_scale == 47.
    assert env.calls == ["apply_bake_preset"]


def test_long_dance_real_fields_and_json_restore(env):
    env.settings.substeps = 7
    env.cloth.target_tris = 7500
    before = env.p._snapshot(env.settings)
    r = json.loads(json.dumps(apply(env, "LONG_DANCE")))
    assert env.settings.preroll_frames == 15
    assert env.settings.initial_overlap_exemption and env.settings.soft_pinch_recovery
    assert env.settings.deep_preflight and env.settings.use_strict_rest_clearance
    assert env.cloth.strip_inner_shell and env.cloth.sanitize_topology
    assert env.cloth.auto_clearance_mm == 2.5
    assert r["changes"]["preroll_frames"] == {"before": 0, "after": 15}
    assert restore(env, r)["restored"]
    assert env.p._snapshot(env.settings) == before


def test_closeup_respects_existing_dat_floor(env):
    r = apply(env, "CLOSEUP_HIGH_PRECISION")
    assert env.settings.substeps == 8 and env.settings.iterations == 90
    assert env.settings.iterations >= 30
    assert env.settings.closeup_volume_bulk_pa == 250000.
    assert restore(env, r)["restored"]  # reversible even after enabling the new field
    assert env.settings.closeup_volume_bulk_pa == 0.
    r = apply(env, "CLOSEUP_HIGH_PRECISION")
    assert env.settings.global_poisson == .47
    assert env.settings.closeup_volume_mode == "NODAL"
    assert env.settings.body_contact_surface_samples is True
    assert env.settings.preroll_frames == 0
    assert not env.settings.draft_mode
    assert env.cloth.target_tris == 9000
    assert "DAT minimum" in " ".join(r["notes"])


@pytest.mark.parametrize("kind", ["scene", "worker", "live", "owned", "invalid"])
def test_failure_before_mutation(env, kind):
    if kind == "scene":
        env.settings.is_running = True
    if kind == "worker":
        env.watcher.bridge_proc = NS(poll=lambda: None)
    if kind == "live":
        env.live.ensure_live_preview_stopped = lambda *_a, **_kw: {"ok": False}
    if kind == "owned":
        env.proxies.guard_owned_cloth_mutation = lambda *_a, **_kw: {"error": "owned"}
    if kind == "invalid":
        env.cloth.seam_open_frame = 0
    before = env.p._snapshot(env.settings)
    with pytest.raises((ValueError, RuntimeError)):
        apply(env, "LONG_DANCE")
    assert env.p._snapshot(env.settings) == before


def test_stale_and_invalid_receipt_do_not_mutate(env):
    r = apply(env, "LONG_DANCE")
    env.settings.substeps = 6
    with pytest.raises(ValueError, match="stale"):
        restore(env, r)
    env.settings.substeps = 5
    r["before"]["scene"]["frame_start"] = 40
    with pytest.raises(ValueError, match="fields"):
        restore(env, r)
    assert env.settings.preroll_frames == 15


def test_atomic_rollback_when_rna_clamps(env):
    class Clamp(NS):
        def __setattr__(self, key, value):
            if key == "target_tris" and value == 9000:
                value = 8000
            super().__setattr__(key, value)
    env.settings.cloth_items = [Clamp(**vars(env.cloth))]
    before = env.p._snapshot(env.settings)
    with pytest.raises(RuntimeError, match="round-trip"):
        apply(env, "CLOSEUP_HIGH_PRECISION")
    assert env.p._snapshot(env.settings) == before


def _mesh(cloth):
    # Two actual disjoint seam groups, unambiguous paired positions, varying U.
    points = [(0,0,0), (0,1,0), (1,0,0), (1,1,0)]
    verts = [NS(co=np.asarray(p), groups=[NS(group=0 if i < 2 else 1, weight=1.),
             NS(group=2, weight=float(i % 2))]) for i, p in enumerate(points)]
    data = NS(vertices=verts, calc_loop_triangles=lambda: None,
              loop_triangles=[NS(vertices=(0,1,2)), NS(vertices=(1,3,2))])
    cloth.obj = NS(name="Gown", type="MESH", data=data, matrix_world=np.eye(3),
                   vertex_groups={k: NS(index=i) for i,k in enumerate(("A","B","U"))})
    cloth.seam_group_a, cloth.seam_group_b = "A", "B"
    cloth.seam_open_frame = 0
    cloth.shrink_ratio, cloth.shrink_group = .9, "U"


def test_real_cloth_control_validator_preserves_seam_zero_and_shrink(env):
    _mesh(env.cloth)
    r = apply(env, "LONG_DANCE")
    assert env.cloth.seam_open_frame == 0
    assert env.cloth.shrink_ratio == .9
    assert r["ok"]
    env.cloth.shrink_end_frame = env.cloth.shrink_start_frame
    with pytest.raises(ValueError, match="later end"):
        apply(env, "STANDARD")
    assert env.settings.preroll_frames == 15


def test_invalid_seam_rejected(env):
    _mesh(env.cloth)
    env.cloth.seam_group_b = "A"
    with pytest.raises(ValueError, match="disjoint"):
        apply(env, "LONG_DANCE")
    assert not env.calls


@pytest.mark.parametrize("preset", ["STANDARD", "LONG_DANCE"])
def test_old_presets_disable_offline_volume_and_restore_authored_value(env, preset):
    env.settings.closeup_volume_bulk_pa = 250000.
    before = env.p._snapshot(env.settings)
    receipt = json.loads(json.dumps(apply(env, preset)))
    assert receipt["version"] == 3
    assert env.settings.closeup_volume_bulk_pa == 0.
    assert receipt["changes"]["closeup_volume_bulk_pa"] == {"before": 250000., "after": 0.}
    from importlib import import_module
    export = import_module(env.p.__package__ + ".cloth_controls").export_solver_controls
    assert "closeup_volume_bulk_pa" not in export(env.settings)
    assert restore(env, receipt)["restored"]
    assert env.p._snapshot(env.settings) == before
    assert export(env.settings)["closeup_volume_bulk_pa"] == 250000.


def test_version_one_receipt_migration_is_checked_not_a_stale_bulk_reset(env):
    env.settings.substeps = 7
    receipt = apply(env, "LONG_DANCE")
    receipt["version"] = 1
    for snapshot in (receipt["before"], receipt["after"]):
        for key in ("closeup_volume_bulk_pa", "closeup_volume_mode", "body_contact_surface_samples"):
            del snapshot["scene"][key]
    env.settings.closeup_volume_bulk_pa = 200000.
    with pytest.raises(ValueError, match="stale"):
        restore(env, receipt)
    assert env.settings.closeup_volume_bulk_pa == 200000.
    env.settings.closeup_volume_bulk_pa = 0.
    assert restore(env, receipt)["restored"]
    assert env.settings.substeps == 7


@pytest.mark.parametrize("invalid", [-1., 1000001., float("nan"), float("inf"), True, "250000"])
def test_offline_bulk_export_rejects_invalid_authoring_state(env, invalid):
    env.settings.closeup_volume_bulk_pa = invalid
    from importlib import import_module
    export = import_module(env.p.__package__ + ".cloth_controls").export_solver_controls
    with pytest.raises(ValueError, match="closeup_volume_bulk_pa"):
        export(env.settings)


def _closeup_sample_payload():
    rest = [[1., 0., 0.], [1., 0., .01], [1., 0., .02], [0., 1., 0.], [0., 0., 0.]]
    motion = [rest, [v[:] for v in rest], rest]
    motion[1][1][0] -= .002
    motion[1][0][0] += .001
    motion[1][2][0] += .001
    return dict(
        rest_positions_m=rest,
        positions_m=motion,
        tet_indices=[[0, 3, 4, 1]],
        pin_indices=[4],
        pin_targets_m=[[0., 0., 0.]],
        load_frame_indices=[1],
        release_frame_indices=[2],
        surface_indices=[0, 1, 2, 3],
        axis_origin_m=[0., 0., 0.],
        axis_direction=[0., 0., 1.],
        band_center_m=.01,
        band_width_m=.01,
        sample_source="unit test sample",
    )


def _run_measure_closeup(addon, filepath, *, saved=True, lang="EN", abspath_fn=None):
    ops = importlib.import_module(f"{addon.__name__}.bake_preset_ops")
    i18n = importlib.import_module(f"{addon.__name__}.i18n")
    ops.bpy.data.is_saved = saved
    ops.bpy.path.abspath.reset_mock()
    ops.bpy.path.abspath.side_effect = abspath_fn
    settings = NS(last_report_json="", ui_language=lang)
    ctx = NS(scene=NS(nedo_settings=settings))
    op = ops.NEDO_OT_measure_closeup()
    op.filepath = filepath
    reported = []
    op.report = lambda kinds, message: reported.append((kinds, message))
    outcome = op.execute(ctx)
    receipt = json.loads(settings.last_report_json)
    return outcome, receipt, reported, ctx, i18n, ops


def test_measure_closeup_resolves_relative_path_when_saved(addon, tmp_path):
    sample_file = tmp_path / "samples" / "closeup.json"
    sample_file.parent.mkdir(parents=True)
    sample_file.write_text(json.dumps(_closeup_sample_payload()), encoding="utf-8")
    calls = []

    def resolve(path):
        calls.append(path)
        return str(tmp_path / path[2:])

    outcome, receipt, reported, ctx, i18n, _ops = _run_measure_closeup(
        addon, "  //samples/closeup.json  ", saved=True, abspath_fn=resolve
    )
    assert calls == ["//samples/closeup.json"]
    assert outcome == {"FINISHED"}
    assert receipt["op"] == "api.measure_closeup"
    assert receipt["ok"] is True
    assert receipt["sampled_only"] is True
    assert reported == [({"INFO"}, i18n.tr(ctx, "closeup_measure_done"))]


@pytest.mark.parametrize("lang", ["EN", "ZH"])
def test_measure_closeup_rejects_relative_path_when_unsaved(addon, lang):
    def forbid_abspath(_path):
        raise AssertionError("bpy.path.abspath must not be called for unsaved .blend files")

    outcome, receipt, reported, ctx, i18n, _ops = _run_measure_closeup(
        addon, "//sample.json", saved=False, lang=lang, abspath_fn=forbid_abspath
    )
    expected = i18n.tr(ctx, "closeup_measure_unsaved_path")
    assert outcome == {"CANCELLED"}
    assert receipt == {"op": "api.measure_closeup", "ok": False, "error": expected}
    assert reported == [({"ERROR"}, expected)]


def test_measure_closeup_accepts_absolute_path(addon, tmp_path):
    sample_file = tmp_path / "sample.json"
    sample_file.write_text(json.dumps(_closeup_sample_payload()), encoding="utf-8")

    def forbid_abspath(_path):
        raise AssertionError("bpy.path.abspath should not be called for absolute paths")

    outcome, receipt, reported, ctx, i18n, _ops = _run_measure_closeup(
        addon, str(sample_file), saved=False, abspath_fn=forbid_abspath
    )
    assert outcome == {"FINISHED"}
    assert receipt["op"] == "api.measure_closeup"
    assert receipt["ok"] is True
    assert reported == [({"INFO"}, i18n.tr(ctx, "closeup_measure_done"))]


@pytest.mark.parametrize("bad_path", ["", "   "])
@pytest.mark.parametrize("lang", ["EN", "ZH"])
def test_measure_closeup_rejects_blank_path(addon, bad_path, lang):
    outcome, receipt, reported, ctx, i18n, _ops = _run_measure_closeup(
        addon, bad_path, saved=True, lang=lang
    )
    expected = i18n.tr(ctx, "closeup_measure_empty_path")
    assert outcome == {"CANCELLED"}
    assert receipt == {"op": "api.measure_closeup", "ok": False, "error": expected}
    assert reported == [({"ERROR"}, expected)]


def test_measure_closeup_missing_path_returns_cancelled_and_stores_receipt(addon, tmp_path):
    missing = tmp_path / "does_not_exist.json"
    outcome, receipt, reported, _ctx, _i18n, _ops = _run_measure_closeup(
        addon, str(missing), saved=True
    )
    assert outcome == {"CANCELLED"}
    assert receipt["op"] == "api.measure_closeup"
    assert receipt["ok"] is False
    assert receipt["error"]
    assert reported == [({"ERROR"}, receipt["error"])]


def _export(env, settings=None):
    module = importlib.import_module(env.p.__package__ + ".cloth_controls")
    return module.export_solver_controls(env.settings if settings is None else settings)


NEW_KEYS = ("closeup_volume_mode", "body_contact_surface_samples")


@pytest.mark.parametrize("preset,substeps,extra", [
    ("STANDARD", 5, {}),
    ("LONG_DANCE", 5, {"preroll_frames": 15, "deep_preflight": True, "use_strict_rest_clearance": True,
                       "broadphase_pair_capacity": 1048576, "initial_overlap_exemption": True,
                       "soft_pinch_recovery": True}),
])
def test_legacy_presets_keep_every_field_and_export_no_new_keys(env, preset, substeps, extra):
    env.settings.closeup_volume_mode = "NODAL"
    env.settings.body_contact_surface_samples = True
    apply(env, preset)
    assert env.p._snapshot(env.settings)["scene"] == dict(
        substeps=substeps, iterations=30, global_poisson=0.42, global_soft_damping=6.0,
        closeup_volume_bulk_pa=0.0, closeup_volume_mode="CAGE", body_contact_surface_samples=False,
        preroll_frames=0, draft_mode=False, deep_preflight=False, use_strict_rest_clearance=False,
        minimum_rest_clearance_mm=2.5, broadphase_pair_capacity=524288, initial_overlap_exemption=False,
        soft_pinch_recovery=False) | extra
    assert not set(NEW_KEYS) & set(_export(env))


@pytest.mark.parametrize("bulk,mode,surface,expected", [
    (0.0, "CAGE", False, {}),
    (0.0, "NODAL", False, {}),
    (250000.0, "CAGE", False, {}),
    (250000.0, "NODAL", False, {"closeup_volume_mode": "nodal"}),
    (0.0, "CAGE", True, {"body_contact_surface_samples": True}),
    (250000.0, "NODAL", True, {"closeup_volume_mode": "nodal", "body_contact_surface_samples": True}),
])
def test_new_closeup_keys_are_exported_only_when_active(env, bulk, mode, surface, expected):
    env.settings.closeup_volume_bulk_pa = bulk
    env.settings.closeup_volume_mode = mode
    env.settings.body_contact_surface_samples = surface
    result = _export(env)
    assert {key: result[key] for key in NEW_KEYS if key in result} == expected


def test_export_of_settings_without_new_attributes_is_unchanged(env):
    legacy = NS(**{k: v for k, v in vars(env.settings).items() if k not in NEW_KEYS})
    assert _export(env, legacy) == {}


@pytest.mark.parametrize("key,value", [
    ("closeup_volume_mode", "nodal"), ("closeup_volume_mode", "ANP"), ("closeup_volume_mode", 1),
    ("body_contact_surface_samples", 1), ("body_contact_surface_samples", "True"),
])
def test_new_closeup_controls_reject_invalid_authoring_state(env, key, value):
    setattr(env.settings, key, value)
    with pytest.raises(ValueError, match=key):
        _export(env)


def test_closeup_receipt_round_trips_as_version_three(env):
    before = env.p._snapshot(env.settings)
    receipt = json.loads(json.dumps(apply(env, "CLOSEUP_HIGH_PRECISION")))
    assert receipt["version"] == 3
    assert receipt["changes"]["closeup_volume_mode"] == {"before": "CAGE", "after": "NODAL"}
    assert receipt["changes"]["body_contact_surface_samples"] == {"before": False, "after": True}
    assert _export(env) == {"broadphase_pair_capacity": 1048576, "closeup_volume_bulk_pa": 250000.0,
                            "closeup_volume_mode": "nodal", "body_contact_surface_samples": True}
    assert restore(env, receipt)["restored"]
    assert env.p._snapshot(env.settings) == before
    assert _export(env) == {}


def _as_version_two(receipt):
    """The exact schema written by the previous release: no mode or face-contact fields."""
    old = json.loads(json.dumps(receipt))
    old["version"] = 2
    for snapshot in (old["before"], old["after"]):
        for key in NEW_KEYS:
            del snapshot["scene"][key]
    return old


def test_version_two_closeup_receipt_migrates_with_newer_controls_disabled(env):
    before = env.p._snapshot(env.settings)
    applied = apply(env, "CLOSEUP_HIGH_PRECISION")
    # The state a version 2 CLOSEUP apply left behind: poisson 0.47, newer controls at their defaults.
    env.settings.global_poisson = 0.47
    applied["after"]["scene"]["global_poisson"] = 0.47
    env.settings.closeup_volume_mode, env.settings.body_contact_surface_samples = "CAGE", False
    old = _as_version_two(applied)
    env.settings.body_contact_surface_samples = True
    with pytest.raises(ValueError, match="stale"):
        restore(env, old)
    assert env.settings.global_poisson == 0.47
    env.settings.body_contact_surface_samples = False
    assert restore(env, old)["restored"]
    assert env.p._snapshot(env.settings) == before


@pytest.mark.parametrize("version", [1, 2])
def test_old_receipt_versions_reject_newer_schema_fields(env, version):
    receipt = apply(env, "LONG_DANCE")
    receipt["version"] = version  # a version 3 body labelled as older
    with pytest.raises(ValueError, match=f"version {version}"):
        restore(env, receipt)
    assert env.settings.preroll_frames == 15


@pytest.mark.parametrize("key,value", [
    ("closeup_volume_mode", "ANP"), ("closeup_volume_mode", None), ("body_contact_surface_samples", 0),
])
def test_receipt_cannot_write_invalid_closeup_controls(env, key, value):
    receipt = apply(env, "CLOSEUP_HIGH_PRECISION")
    receipt["before"]["scene"][key] = value
    with pytest.raises(ValueError, match=key):
        restore(env, receipt)
    assert env.settings.closeup_volume_mode == "NODAL"


def test_unknown_receipt_version_is_rejected(env):
    receipt = apply(env, "LONG_DANCE")
    receipt["version"] = 4
    with pytest.raises(ValueError, match="Invalid bake preset restore receipt"):
        restore(env, receipt)
