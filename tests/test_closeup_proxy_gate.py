# SPDX-License-Identifier: Apache-2.0
"""Signed close-up gate: rigid render skin under the garment must not stand above the proxy."""

from __future__ import annotations

import importlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from test_llm_api_parity import _make_ctx, _make_settings, addon
from test_preflight_cloth_controls import _closed_box, _make_mesh_obj, dp


def _sphere(radius, stacks=24, slices=48):
    """Closed UV sphere with outward triangles."""
    theta = np.linspace(0, np.pi, stacks + 1)[1:-1]
    phi = np.linspace(0, 2 * np.pi, slices, endpoint=False)
    rings = [np.stack([np.sin(t) * np.cos(phi), np.full(slices, np.cos(t)), np.sin(t) * np.sin(phi)], 1)
             for t in theta]
    v = np.concatenate([[[0, 1, 0]], *rings, [[0, -1, 0]]]) * radius
    faces = [(0, 1 + (j + 1) % slices, 1 + j) for j in range(slices)]
    for i in range(len(theta) - 1):
        for j in range(slices):
            a, b = 1 + i * slices + j, 1 + i * slices + (j + 1) % slices
            faces += [(a, b, a + slices), (b, b + slices, a + slices)]
    last, south = 1 + (len(theta) - 1) * slices, len(v) - 1
    faces += [(south, last + j, last + (j + 1) % slices) for j in range(slices)]
    return v, np.array(faces, np.int64)


BODY, FACES = _sphere(0.10)
FRONT = BODY[:, 0] / 0.10 > 0.85          # the patch a garment covers on +x
CENTRE = BODY[:, 0] / 0.10 > 0.95         # the dented middle of that patch
GARMENT = BODY[FRONT] * 1.02              # 2 mm above the skin


def _dented(depth=0.005):
    proxy = BODY.copy()
    proxy[CENTRE] *= 1 - depth / 0.10
    return proxy


def _gap(proxy, mask=None, cloth=GARMENT, **kwargs):
    mask = np.ones(len(BODY), bool) if mask is None else mask
    return dp.audit_closeup_proxy_signed_gap(BODY, proxy, FACES, mask, [cloth], **kwargs)


def test_well_wrapped_proxy_passes():
    result = _gap(BODY * 0.99)  # 1 mm inside the skin everywhere
    assert result["ok"] and result["level"] == "ok" and not result["skipped"]
    assert result["covered_vertices"] > 0 and result["protruding_vertices"] == 0
    assert 0.8 < result["max_protrusion_mm"] <= 1.01 and result["limit_mm"] == 2.0


def test_proxy_outside_the_skin_is_negative_and_passes():
    result = _gap(BODY * 1.05)
    assert result["ok"] and -5.01 < result["max_protrusion_mm"] < -4.0


def test_five_mm_dent_under_garment_is_blocked():
    result = _gap(_dented())
    assert not result["ok"] and result["level"] == "error"
    assert result["max_protrusion_mm"] == pytest.approx(5.0, abs=0.2)
    assert result["protruding_vertices"] > 0 and CENTRE[result["worst_vertex"]]
    assert "proxy_voxel_size" in result["message"] and "recess" in result["message"]


def test_soft_vertices_and_uncovered_areas_are_exempt():
    soft = _gap(_dented(), mask=~CENTRE)          # the cage owns the recess there
    assert soft["ok"] and soft["protruding_vertices"] == 0
    away = _gap(_dented(), cloth=GARMENT * np.array([-1.0, 1.0, 1.0]))  # garment on the back
    assert away["ok"] and away["protruding_vertices"] == 0
    nothing = _gap(_dented(), cloth=GARMENT + 1.0)
    assert nothing["ok"] and nothing["skipped"] and nothing["covered_vertices"] == 0


def test_search_radius_and_limit_are_respected():
    assert _gap(_dented(), max_protrusion_mm=6.0)["ok"]
    far = BODY[FRONT] * 1.3  # 30 mm above the skin
    assert _gap(_dented(), cloth=far)["skipped"]
    assert not _gap(_dented(), cloth=far, search_radius_mm=45.0)["ok"]


@pytest.mark.parametrize("bad", [
    {"non_soft_mask": np.ones(3, bool)}, {"proxy_faces": np.empty((0, 3), int)},
    {"body_render_rest": np.full((len(BODY), 3), np.nan)},
])
def test_invalid_inputs_fail_closed(bad):
    args = dict(body_render_rest=BODY, proxy_rest=BODY, proxy_faces=FACES,
                non_soft_mask=np.ones(len(BODY), bool), cloth_rest_list=[GARMENT]) | bad
    with pytest.raises(ValueError):
        dp.audit_closeup_proxy_signed_gap(**args)


@pytest.mark.parametrize("extra,gated", [
    ({}, False),
    ({"closeup_volume_bulk_pa": 0.0}, False),
    ({"closeup_volume_bulk_pa": 250000.0}, True),
    ({"body_contact_surface_samples": True}, True),
])
def test_exported_bundle_runs_gate_only_for_closeup_jobs(tmp_path, extra, gated):
    config = {"num_frames": 1, "solver": {"pin_mode": "off", **extra}, "softs": [], "cross_stitches": [],
              "cloths": [{"index": 0}]}
    garment_v, garment_f = _sphere(0.104, 12, 24)
    np.savez(tmp_path / "job.npz", config_json=np.frombuffer(json.dumps(config).encode(), np.uint8),
             body_frames=_dented()[None].astype(np.float32), body_faces=FACES.astype(np.int32),
             cloth_0_rest=garment_v.astype(np.float32), cloth_0_faces=garment_f.astype(np.int32),
             cloth_0_frames=garment_v[None].astype(np.float32), cloth_0_pin_mask=np.zeros(len(garment_v), bool))
    report = dp.audit_exported_job_bundle(tmp_path, body_render_frames=BODY[None],
                                          non_soft_mask=np.ones(len(BODY), bool))
    errors = [e for e in report["errors"] if e.startswith("Close-up proxy gap")]
    assert bool(errors) is gated
    assert ("closeup_proxy_signed_gap" in report["metrics"]) is gated
    if gated:
        without_body = dp.audit_exported_job_bundle(tmp_path)
        assert without_body["metrics"]["closeup_proxy_signed_gap"] == {"skipped": True}


@pytest.mark.parametrize("bulk,surface,soft_patch,expected", [
    (0.0, False, False, None),    # STANDARD / LONG_DANCE: gate never runs
    (250000.0, False, False, False),
    (0.0, True, False, False),
    (250000.0, True, True, True),  # the same dent under a soft-cage weight is exempt
])
def test_scene_preflight_runs_signed_gate(addon, monkeypatch, bulk, surface, soft_patch, expected):
    gp = importlib.import_module(addon.__name__ + ".deep_preflight")
    proxy = _dented().astype(np.float32)
    garment_v, garment_f = _sphere(0.104, 12, 24)
    cage_v, cage_f = _closed_box(np.array([0.0, 0.0, -2.0]), 0.05)
    patch = {int(i): 1.0 for i in np.flatnonzero(CENTRE)}
    body_obj = _make_mesh_obj("Body", len(BODY), vgroups={"Soft": patch if soft_patch else {}, "Recess": patch})
    proxy_obj = _make_mesh_obj("Proxy", len(proxy))
    proxy_obj.get = lambda _key, default=None: default
    cage_obj = _make_mesh_obj("Cage", len(cage_v))
    dress = _make_mesh_obj("Dress", len(garment_v))
    st = _make_settings(frame_start=1, frame_end=1, proxy_collider=proxy_obj, body_object=body_obj,
                        pin_mode="rigid_kabsch", recess_vgroup="Recess",
                        closeup_volume_bulk_pa=bulk, body_contact_surface_samples=surface)
    st.cloth_items.append(SimpleNamespace(obj=dress, pin_vgroup="", pin_release_frame=-1, pin_stiffness=0.0,
                                          seam_group_a="", seam_group_b="", seam_open_frame=-1))
    st.soft_items.append(SimpleNamespace(cage_obj=cage_obj, target_body_obj=body_obj, target_vgroup="Soft",
                                         pin_vgroup="", young_modulus=6000.0, density=1000.0,
                                         gravity_scale=0.0, pin_attachment_mode="rigid_kabsch"))
    ctx = _make_ctx(st)
    ctx.scene.frame_current, ctx.scene.frame_subframe = 1, 0.0
    ctx.scene.frame_set = lambda frame, subframe=0.0: None
    ctx.evaluated_depsgraph_get = lambda: None
    meshes = {id(proxy_obj): (proxy, FACES), id(body_obj): (BODY.astype(np.float32), FACES),
              id(cage_obj): (cage_v, cage_f), id(dress): (garment_v.astype(np.float32), garment_f)}

    def evaluate(obj, _dg, require_orig_vert_count=False, extract_tris=False):
        verts, faces = meshes[id(obj)]
        return verts, None, faces if extract_tris else None

    monkeypatch.setattr(addon.exporter, "_eval_object_world_nedo", evaluate)
    monkeypatch.setattr(addon.proxy_collider, "disable_export_modifiers", lambda objs: [])
    monkeypatch.setattr(addon.proxy_collider, "restore_modifiers", lambda saved: None)
    errors, _warnings, metrics = gp.run_deep_preflight_scene(ctx, st, max_samples=1, include_gravity_warnings=False)
    blocked = [e for e in errors if e.startswith("Close-up proxy gap")]
    if expected is None:
        assert "closeup_proxy_signed_gap" not in metrics and not blocked
    else:
        assert metrics["closeup_proxy_signed_gap"]["ok"] is expected
        assert bool(blocked) is not expected
