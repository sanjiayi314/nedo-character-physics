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
    assert receipt["version"] == 2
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
        del snapshot["scene"]["closeup_volume_bulk_pa"]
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
