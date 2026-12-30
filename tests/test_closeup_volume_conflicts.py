# SPDX-License-Identifier: Apache-2.0
"""Full-chain mutual-exclusion tests for closeup_volume_bulk_pa preflight, export, bridge, and runner."""

from __future__ import annotations

import importlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from nedo_hybrid.manifest import save_job_npz, write_manifest
from nedo_hybrid import runner as nedo_runner
from worker import gpudock_bridge as bridge

from test_llm_api_parity import _SlotList, _make_ctx, _make_settings, addon

REPO_ROOT = Path(__file__).resolve().parent.parent
PKG_DIR = REPO_ROOT / "blender_nedo"


def _load_deep_preflight_standalone():
    spec = importlib.util.spec_from_file_location(
        "_standalone_deep_preflight_closeup_conflicts", PKG_DIR / "deep_preflight.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


dp = _load_deep_preflight_standalone()


def _closed_box(center: np.ndarray, half: float) -> tuple[np.ndarray, np.ndarray]:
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


def _write_bundle(
    root: Path,
    *,
    bulk_pa: float = 0.0,
    draft_mode: bool = False,
    with_soft_cage: bool = False,
) -> Path:
    body_v, body_f = _closed_box(np.array([0.0, 0.0, -2.0]), 0.25)
    n_t = 3
    arrays: dict[str, np.ndarray] = {
        "body_frames": np.repeat(body_v[None, :, :], n_t, axis=0),
        "body_faces": body_f,
    }
    cloth_v = np.array([[0.0, 0.0, 1.0], [0.2, 0.0, 1.0], [0.0, 0.2, 1.0]], dtype=np.float32)
    cloth_f = np.array([[0, 1, 2]], dtype=np.int64)
    arrays["cloth_0_rest"] = cloth_v
    arrays["cloth_0_frames"] = np.repeat(cloth_v[None, :, :], n_t, axis=0)
    arrays["cloth_0_faces"] = cloth_f
    arrays["cloth_0_pin_mask"] = np.zeros(len(cloth_v), dtype=bool)
    cloths_cfg = [{"index": 0, "name": "Dress", "pin_stiffness": 0.0, "pin_axes": "XYZ"}]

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

    solver_cfg: dict[str, object] = {
        "cloth_contact_radius": 0.001,
        "pin_mode": "rigid_kabsch",
        "draft_mode": draft_mode,
    }
    if bulk_pa > 0.0:
        solver_cfg["closeup_volume_bulk_pa"] = bulk_pa

    cfg = {
        "job_id": root.name,
        "num_frames": n_t,
        "solver": solver_cfg,
        "cloths": cloths_cfg,
        "softs": softs_cfg,
        "cross_stitches": [],
    }
    root.mkdir(parents=True, exist_ok=True)
    save_job_npz(root / "job.npz", arrays, cfg)
    write_manifest(root, ["job.npz"], job_id=root.name)
    (root / "ready.flag").write_text(f"{root.name}\n", encoding="utf-8")
    return root


def _make_mesh_obj(name: str):
    coords = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.65]], dtype=np.float32)

    class _Verts:
        def __len__(self):
            return len(coords)

        def foreach_get(self, attr, buf):
            buf[:] = coords.ravel()

    data = SimpleNamespace(
        vertices=_Verts(),
        polygons=[SimpleNamespace(vertices=(0, 1, 2))],
        loop_triangles=[SimpleNamespace(vertices=(0, 1, 2))],
        calc_loop_triangles=lambda: None,
        shape_keys=None,
        animation_data=None,
    )
    obj = SimpleNamespace(
        name=name,
        type="MESH",
        data=data,
        modifiers=[],
        vertex_groups={},
        parent=None,
        hide_viewport=False,
        hide_render=False,
        animation_data=None,
        matrix_world=np.eye(4, dtype=np.float64),
        keys=lambda: [],
    )
    obj.evaluated_get = lambda dg: obj
    obj.to_mesh = lambda: data
    obj.to_mesh_clear = lambda: None
    return obj


def _patch_minimal_preflight_env(addon, monkeypatch):
    cloth_proxy_mod = importlib.import_module(addon.__name__ + ".cloth_proxy")
    monkeypatch.setattr(addon.exporter, "cloth_proxy_receipt_issue", lambda ctx, st: None)
    monkeypatch.setattr(addon.exporter, "inspect_mesh_manifold", lambda data: (0, 0, 12))
    monkeypatch.setattr(addon.exporter, "_inspect_cloth_mesh", lambda data: (0, 0, 12))
    monkeypatch.setattr(addon.exporter, "_find_pre_armature_topology_modifiers", lambda obj: [])
    monkeypatch.setattr(addon.exporter, "_disable_export_modifiers", lambda objs: [])
    monkeypatch.setattr(addon.exporter, "_restore_modifiers", lambda saved: None)
    monkeypatch.setattr(addon.exporter, "_check_v060_settings", lambda st, errs, warns: None)
    monkeypatch.setattr(addon.exporter, "_check_gravity_sag", lambda ctx, softs, f0, warns: None)
    monkeypatch.setattr(addon.exporter, "amd_requires_per_cage", lambda ctx, st: False)
    monkeypatch.setattr(cloth_proxy_mod, "is_owned_cloth_proxy", lambda obj: False)


def _setup_ctx(st):
    ctx = _make_ctx(st)
    ctx.scene.frame_current = 1
    ctx.scene.frame_subframe = 0.0
    ctx.scene.frame_set = lambda fr, subframe=0.0: None
    ctx.evaluated_depsgraph_get = lambda: None
    return ctx


# ---------------------------------------------------------------------------
# 1. Exporter structured preflight & export blocking
# ---------------------------------------------------------------------------


def test_preflight_flags_closeup_volume_conflicts_and_allows_valid_scene(addon, monkeypatch):
    _patch_minimal_preflight_env(addon, monkeypatch)
    proxy = _make_mesh_obj("Proxy")
    body = _make_mesh_obj("Body")
    cloth = _make_mesh_obj("Dress")
    cage = _make_mesh_obj("SoftCage")
    cage.vertex_groups = {"Pin": object()}
    body.vertex_groups = {"SoftTarget": object()}
    monkeypatch.setattr(addon.exporter, "_extract_vgroup_weights", lambda obj, vg: np.array([1.0], dtype=np.float32))

    # Case A: cloth-only + closeup_volume_bulk_pa > 0 -> CLOSEUP_VOLUME_NEEDS_SOFT_CAGE
    st = _make_settings(
        proxy_collider=proxy,
        body_object=body,
        closeup_volume_bulk_pa=250000.0,
        draft_mode=False,
        cloth_items=_SlotList([SimpleNamespace(obj=cloth, pin_vgroup="")]),
        soft_items=_SlotList([]),
    )
    ctx = _setup_ctx(st)
    issues = addon.exporter.run_preflight_structured(ctx, st, deep=False)
    by_code = {it.code: it for it in issues}
    assert "CLOSEUP_VOLUME_NEEDS_SOFT_CAGE" in by_code
    assert "CLOSEUP_VOLUME_DRAFT_CONFLICT" not in by_code
    issue_cage = by_code["CLOSEUP_VOLUME_NEEDS_SOFT_CAGE"]
    assert issue_cage.severity == "error"
    assert issue_cage.fix_op == "nedo.fix_preflight_issue"
    assert issue_cage.fix_label_key == "fix_disable_closeup_volume"

    # Case B: cloth-only + draft_mode=True + closeup_volume_bulk_pa > 0 -> both codes
    st.draft_mode = True
    issues_both = addon.exporter.run_preflight_structured(ctx, st, deep=False)
    codes_both = {it.code for it in issues_both}
    assert {"CLOSEUP_VOLUME_NEEDS_SOFT_CAGE", "CLOSEUP_VOLUME_DRAFT_CONFLICT"} <= codes_both

    # Case C: soft cage present + draft_mode=True -> only CLOSEUP_VOLUME_DRAFT_CONFLICT
    st.soft_items = _SlotList(
        [
            SimpleNamespace(
                cage_obj=cage,
                target_body_obj=body,
                pin_vgroup="Pin",
                target_vgroup="SoftTarget",
            )
        ]
    )
    issues_draft = addon.exporter.run_preflight_structured(ctx, st, deep=False)
    by_code_draft = {it.code: it for it in issues_draft}
    assert "CLOSEUP_VOLUME_DRAFT_CONFLICT" in by_code_draft
    assert "CLOSEUP_VOLUME_NEEDS_SOFT_CAGE" not in by_code_draft
    assert by_code_draft["CLOSEUP_VOLUME_DRAFT_CONFLICT"].fix_op == "nedo.fix_preflight_issue"
    assert by_code_draft["CLOSEUP_VOLUME_DRAFT_CONFLICT"].fix_label_key == "fix_disable_closeup_volume"

    # Case D: soft cage present + draft_mode=False -> no closeup volume conflict
    st.draft_mode = False
    issues_ok = addon.exporter.run_preflight_structured(ctx, st, deep=False)
    codes_ok = {it.code for it in issues_ok}
    assert "CLOSEUP_VOLUME_NEEDS_SOFT_CAGE" not in codes_ok
    assert "CLOSEUP_VOLUME_DRAFT_CONFLICT" not in codes_ok


def test_export_job_bundle_blocks_closeup_volume_conflicts_before_mkdir(addon, monkeypatch, tmp_path):
    cloth_proxy_mod = importlib.import_module(addon.__name__ + ".cloth_proxy")
    monkeypatch.setattr(cloth_proxy_mod, "assert_owned_solver_receipts", lambda ctx, st: None)
    proxy = _make_mesh_obj("Proxy")
    cloth = _make_mesh_obj("Dress")
    cage = _make_mesh_obj("SoftCage")

    st = _make_settings(
        proxy_collider=proxy,
        closeup_volume_bulk_pa=250000.0,
        draft_mode=False,
        cloth_items=_SlotList([SimpleNamespace(obj=cloth)]),
        soft_items=_SlotList([]),
    )
    ctx = _make_ctx(st)
    with pytest.raises(ValueError, match="CLOSEUP_VOLUME_NEEDS_SOFT_CAGE"):
        addon.exporter.export_job_bundle(ctx, st, tmp_path)
    assert not (tmp_path / "inbox").exists()

    st.soft_items = _SlotList([SimpleNamespace(cage_obj=cage, target_body_obj=proxy)])
    st.draft_mode = True
    with pytest.raises(ValueError, match="CLOSEUP_VOLUME_DRAFT_CONFLICT"):
        addon.exporter.export_job_bundle(ctx, st, tmp_path)
    assert not (tmp_path / "inbox").exists()


# ---------------------------------------------------------------------------
# 2. Express one-click fix + automatic recheck + i18n
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "code,draft_mode,has_cage",
    [
        ("CLOSEUP_VOLUME_NEEDS_SOFT_CAGE", False, False),
        ("CLOSEUP_VOLUME_DRAFT_CONFLICT", True, True),
    ],
)
def test_express_one_click_fix_disables_closeup_volume_and_rechecks_green(
    addon, monkeypatch, code, draft_mode, has_cage
):
    _patch_minimal_preflight_env(addon, monkeypatch)
    proxy = _make_mesh_obj("Proxy")
    body = _make_mesh_obj("Body")
    cloth = _make_mesh_obj("Dress")
    cage = _make_mesh_obj("SoftCage")
    cage.vertex_groups = {"Pin": object()}
    body.vertex_groups = {"SoftTarget": object()}
    monkeypatch.setattr(addon.exporter, "_extract_vgroup_weights", lambda obj, vg: np.array([1.0], dtype=np.float32))

    softs = (
        _SlotList(
            [
                SimpleNamespace(
                    cage_obj=cage,
                    target_body_obj=body,
                    pin_vgroup="Pin",
                    target_vgroup="SoftTarget",
                )
            ]
        )
        if has_cage
        else _SlotList([])
    )
    st = _make_settings(
        proxy_collider=proxy,
        body_object=body,
        closeup_volume_bulk_pa=250000.0,
        draft_mode=draft_mode,
        deep_preflight=False,
        cloth_items=_SlotList([SimpleNamespace(obj=cloth, pin_vgroup="")]),
        soft_items=softs,
    )
    ctx = _setup_ctx(st)

    before_issues = addon.exporter.run_preflight_structured(ctx, st, deep=False)
    assert any(it.code == code for it in before_issues)

    res = addon.express_tools.run_preflight_fix_and_recheck(ctx, st, code)
    assert res["ok"] is True
    assert res["fix"]["closeup_volume_bulk_pa"] == 0.0
    assert st.closeup_volume_bulk_pa == 0.0
    assert res["preflight_ok"] is True
    assert st.last_preflight_ok is True
    assert not any(it["code"] == code for it in res["issues"])


def test_i18n_contains_closeup_volume_conflict_keys(addon):
    strings = addon.i18n._STRINGS
    for key in (
        "fix_disable_closeup_volume",
        "issue_CLOSEUP_VOLUME_NEEDS_SOFT_CAGE",
        "issue_CLOSEUP_VOLUME_DRAFT_CONFLICT",
    ):
        assert key in strings
        zh, en = strings[key]
        assert zh.strip() and en.strip()


# ---------------------------------------------------------------------------
# 3. Bake preset receipt notes
# ---------------------------------------------------------------------------


def test_closeup_preset_receipt_notes_warn_only_when_no_valid_soft_cage(monkeypatch):
    from threading import Lock
    from types import ModuleType
    import sys

    pkg = ModuleType("_preset_conflict_test")
    pkg.__path__ = [str(PKG_DIR)]
    monkeypatch.setitem(sys.modules, pkg.__name__, pkg)
    operators = ModuleType(pkg.__name__ + ".operators")
    operators._WATCHER = SimpleNamespace(lock=Lock(), bridge_proc=None)
    monkeypatch.setitem(sys.modules, operators.__name__, operators)
    live = ModuleType(pkg.__name__ + ".live_preview")
    live.ensure_live_preview_stopped = lambda ctx, reason: {"ok": True, "was_active": False}
    monkeypatch.setitem(sys.modules, live.__name__, live)
    proxies = ModuleType(pkg.__name__ + ".cloth_proxy")
    proxies.guard_owned_cloth_mutation = lambda *a, **kw: None
    monkeypatch.setitem(sys.modules, proxies.__name__, proxies)

    bp = importlib.import_module(pkg.__name__ + ".bake_presets")
    settings = SimpleNamespace(
        **bp._STANDARD_SCENE,
        is_running=False,
        frame_start=1,
        frame_end=30,
        cloth_items=[],
        soft_items=[],
    )
    ctx = SimpleNamespace(scene=SimpleNamespace(name="Scene", nedo_settings=settings))

    receipt_no_cage = bp.apply_bake_preset(ctx, settings, "CLOSEUP_HIGH_PRECISION")
    assert receipt_no_cage["version"] == 2
    assert settings.closeup_volume_bulk_pa == 250000.0
    assert any("CLOSEUP_VOLUME_NEEDS_SOFT_CAGE" in note for note in receipt_no_cage["notes"])

    assert bp.restore_bake_preset(ctx, settings, receipt_no_cage)["restored"]
    settings.soft_items = [SimpleNamespace(cage_obj=SimpleNamespace(type="MESH", name="Cage0"))]
    receipt_with_cage = bp.apply_bake_preset(ctx, settings, "CLOSEUP_HIGH_PRECISION")
    assert receipt_with_cage["version"] == 2
    assert not any("CLOSEUP_VOLUME_NEEDS_SOFT_CAGE" in note for note in receipt_with_cage["notes"])


# ---------------------------------------------------------------------------
# 4. Deep preflight (bundle audit & scene)
# ---------------------------------------------------------------------------


def test_deep_preflight_bundle_audit_rejects_closeup_volume_conflicts(tmp_path):
    # Cloth-only + closeup_volume_bulk_pa > 0
    b_no_soft = _write_bundle(tmp_path / "no_soft", bulk_pa=250000.0, draft_mode=False, with_soft_cage=False)
    rep_no_soft = dp.audit_exported_job_bundle(b_no_soft)
    assert rep_no_soft["passed"] is False
    assert any("CLOSEUP_VOLUME_NEEDS_SOFT_CAGE" in err for err in rep_no_soft["errors"])

    # Soft cage + draft_mode=True + closeup_volume_bulk_pa > 0
    b_draft = _write_bundle(tmp_path / "draft_conflict", bulk_pa=250000.0, draft_mode=True, with_soft_cage=True)
    rep_draft = dp.audit_exported_job_bundle(b_draft)
    assert rep_draft["passed"] is False
    assert any("CLOSEUP_VOLUME_DRAFT_CONFLICT" in err for err in rep_draft["errors"])

    # Soft cage + draft_mode=False + closeup_volume_bulk_pa > 0 -> no closeup conflict errors
    b_valid = _write_bundle(tmp_path / "valid", bulk_pa=250000.0, draft_mode=False, with_soft_cage=True)
    rep_valid = dp.audit_exported_job_bundle(b_valid)
    assert not any("CLOSEUP_VOLUME_" in err for err in rep_valid["errors"])


def test_deep_preflight_scene_flags_closeup_volume_conflicts(addon, monkeypatch):
    dp_addon = importlib.import_module(addon.__name__ + ".deep_preflight")
    proxy_mod = importlib.import_module(addon.__name__ + ".proxy_collider")
    monkeypatch.setattr(proxy_mod, "disable_export_modifiers", lambda objs: [])
    monkeypatch.setattr(proxy_mod, "restore_modifiers", lambda saved: None)

    box_v, box_f = _closed_box(np.array([0.0, 0.0, 0.0]), 0.15)
    eye = np.eye(4, dtype=np.float32)

    def _fake_eval(obj, dg, **kwargs):
        return box_v.copy(), eye, (box_f.copy() if kwargs.get("extract_tris") else None)

    monkeypatch.setattr(addon.exporter, "_eval_object_world_nedo", _fake_eval)

    proxy = _make_mesh_obj("Proxy")
    cage = _make_mesh_obj("SoftCage")

    st = _make_settings(
        proxy_collider=proxy,
        body_object=None,
        frame_start=1,
        frame_end=2,
        closeup_volume_bulk_pa=250000.0,
        draft_mode=False,
        cloth_items=_SlotList([]),
        soft_items=_SlotList([]),
    )
    ctx = _make_ctx(st)
    ctx.scene.frame_current = 1
    ctx.scene.frame_subframe = 0.0
    ctx.scene.frame_set = lambda fr, subframe=0.0: None
    ctx.evaluated_depsgraph_get = lambda: None

    errs_no_cage, _w, _m = dp_addon.run_deep_preflight_scene(ctx, st, max_samples=2)
    assert any("CLOSEUP_VOLUME_NEEDS_SOFT_CAGE" in e for e in errs_no_cage)
    assert not any("CLOSEUP_VOLUME_DRAFT_CONFLICT" in e for e in errs_no_cage)

    st.draft_mode = True
    st.soft_items = _SlotList(
        [
            SimpleNamespace(
                cage_obj=cage,
                target_body_obj=None,
                pin_vgroup="",
                target_vgroup="",
                young_modulus=6000.0,
                density=1000.0,
                gravity_scale=0.0,
                pin_attachment_mode="rigid_kabsch",
            )
        ]
    )
    errs_draft, _w, _m = dp_addon.run_deep_preflight_scene(ctx, st, max_samples=2)
    assert any("CLOSEUP_VOLUME_DRAFT_CONFLICT" in e for e in errs_draft)
    assert not any("CLOSEUP_VOLUME_NEEDS_SOFT_CAGE" in e for e in errs_draft)


# ---------------------------------------------------------------------------
# 5. GPUDock bridge --draft early guard
# ---------------------------------------------------------------------------


def test_gpudock_draft_config_npy_rejects_closeup_volume_bulk_pa():
    payload_conflict = json.dumps(
        {"solver": {"closeup_volume_bulk_pa": 250000.0, "substeps": 8, "iterations": 90}}
    ).encode("utf-8")
    with pytest.raises(ValueError, match="CLOSEUP_VOLUME_DRAFT_CONFLICT"):
        bridge._draft_config_npy(payload_conflict)

    for bad in (-1.0, 1_000_001.0, True):
        payload_bad = json.dumps({"solver": {"closeup_volume_bulk_pa": bad}}).encode("utf-8")
        with pytest.raises(ValueError, match="closeup_volume_bulk_pa"):
            bridge._draft_config_npy(payload_bad)

    for ok_solver in ({}, {"closeup_volume_bulk_pa": 0.0, "substeps": 8, "iterations": 90}):
        payload_ok = json.dumps({"solver": ok_solver}).encode("utf-8")
        npy_bytes = bridge._draft_config_npy(payload_ok)
        assert npy_bytes.startswith(b"\x93NUMPY\x01\x00")


def test_gpudock_stage_draft_inbox_rejects_before_staging_ready(tmp_path):
    inbox = _write_bundle(tmp_path / "inbox" / "job_closeup", bulk_pa=250000.0, draft_mode=False, with_soft_cage=True)
    manifest = bridge.verify_manifest(inbox)
    with pytest.raises(ValueError, match="CLOSEUP_VOLUME_DRAFT_CONFLICT"):
        bridge._stage_draft_inbox(inbox, manifest, tmp_path / "stage")
    staged = tmp_path / "stage" / "draft" / inbox.name
    assert not (staged / "ready.flag").exists()
    assert not (staged / "job.npz").exists()


# ---------------------------------------------------------------------------
# 6. Runner early rejection before _prepare_job_meshes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "draft_mode,with_soft_cage,expected_match",
    [
        (True, True, "full offline solver budget"),
        (False, False, "requires a soft-body tetrahedral cage"),
    ],
)
def test_runner_rejects_closeup_volume_conflicts_before_meshing(
    tmp_path, monkeypatch, draft_mode, with_soft_cage, expected_match
):
    inbox = _write_bundle(
        tmp_path / "inbox" / "early_reject_job",
        bulk_pa=250000.0,
        draft_mode=draft_mode,
        with_soft_cage=with_soft_cage,
    )
    outbox = tmp_path / "outbox"

    def _fail_if_meshing(*args, **kwargs):
        raise AssertionError("_prepare_job_meshes must not be called for conflicting closeup_volume_bulk_pa")

    monkeypatch.setattr(nedo_runner, "_prepare_job_meshes", _fail_if_meshing)

    with pytest.raises(ValueError, match=expected_match):
        nedo_runner.run_job_dir(inbox, outbox, mock_solve=False)

    assert not (outbox / "done.flag").exists()
    status = json.loads((outbox / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "failed"
