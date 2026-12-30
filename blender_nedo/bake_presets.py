# SPDX-License-Identifier: Apache-2.0
"""Explicit, reversible offline bake settings; never rebuild or edit authored meshes.

The preset changes the real scene/cloth controls consumed by export and the
explicit Build Cloth Simulation Proxy path. Selecting a preset alone is not
a proof that a garment, proxy or resulting bake is physically valid.
"""
from __future__ import annotations

import math
from numbers import Real

# Exactly the existing RNA defaults for owned fields. Do not add automatic
# callbacks or alter the legacy default export path.
_STANDARD_SCENE = dict(
    substeps=5, iterations=30, global_poisson=0.42, global_soft_damping=6.0,
    closeup_volume_bulk_pa=0.0, closeup_volume_mode="CAGE", body_contact_surface_samples=False,
    preroll_frames=0, draft_mode=False, deep_preflight=False,
    use_strict_rest_clearance=False, minimum_rest_clearance_mm=2.5,
    broadphase_pair_capacity=524288, initial_overlap_exemption=False, soft_pinch_recovery=False,
)
_STANDARD_CLOTH = dict(
    strip_inner_shell=False, sanitize_topology=False, merge_distance_m=0.0001,
    auto_clearance_mm=0.0, target_tris=4500,
)
_PRESETS = {
    "STANDARD": (_STANDARD_SCENE, _STANDARD_CLOTH),
    "LONG_DANCE": (
        dict(_STANDARD_SCENE, substeps=5, preroll_frames=15, deep_preflight=True,
             use_strict_rest_clearance=True, broadphase_pair_capacity=1048576,
             initial_overlap_exemption=True, soft_pinch_recovery=True),
        dict(_STANDARD_CLOTH, strip_inner_shell=True, sanitize_topology=True,
             auto_clearance_mm=2.5),
    ),
    "CLOSEUP_HIGH_PRECISION": (
        # Keep Poisson 0.47 for inversion safety on real gravity-loaded characters;
        # nodal (ANP) volume preservation localizes bulge without sacrificing minJ.
        dict(_STANDARD_SCENE, substeps=8, iterations=90, global_poisson=0.47,
             closeup_volume_bulk_pa=250000.0, closeup_volume_mode="NODAL",
             body_contact_surface_samples=True,
             preroll_frames=0, deep_preflight=True, use_strict_rest_clearance=True,
             broadphase_pair_capacity=1048576),
        dict(_STANDARD_CLOTH, strip_inner_shell=True, sanitize_topology=True,
             auto_clearance_mm=2.5, target_tris=9000),
    ),
}
BAKE_PRESETS = tuple(_PRESETS)
_RECEIPT_VERSION = 3
# Scene fields each older receipt schema did not have yet; they migrate as disabled.
_FIELDS_ADDED_SINCE = {
    1: ("closeup_volume_bulk_pa", "closeup_volume_mode", "body_contact_surface_samples"),
    2: ("closeup_volume_mode", "body_contact_surface_samples"),
}
_ITERATION_NOTE = (
    "15-20 optimizer iterations cannot satisfy the existing P0-2 DAT minimum "
    "of 30; CLOSEUP_HIGH_PRECISION budgets 90, without relaxing that gate."
)


def _equal(a, b):
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    if isinstance(a, float) or isinstance(b, float):
        return (isinstance(a, Real) and isinstance(b, Real)
                and math.isclose(a, b, rel_tol=1e-7, abs_tol=1e-10))
    return a == b


def _snapshot(settings):
    return {
        "scene": {key: getattr(settings, key) for key in _STANDARD_SCENE},
        "cloth": [
            {"object": str(getattr(getattr(slot, "obj", None), "name", "")),
             "values": {key: getattr(slot, key) for key in _STANDARD_CLOTH}}
            for slot in settings.cloth_items
        ],
    }


def _matches(a, b):
    return (a.keys() == b.keys()
            and a["scene"].keys() == b["scene"].keys()
            and all(_equal(v, b["scene"][k]) for k, v in a["scene"].items())
            and len(a["cloth"]) == len(b["cloth"])
            and all(x["object"] == y["object"] and x["values"].keys() == y["values"].keys()
                    and all(_equal(v, y["values"][k]) for k, v in x["values"].items())
                    for x, y in zip(a["cloth"], b["cloth"])))


def _assign(settings, snap):
    for key, value in snap["scene"].items():
        if not _equal(getattr(settings, key), value):
            setattr(settings, key, value)
    for slot, row in zip(settings.cloth_items, snap["cloth"]):
        for key, value in row["values"].items():
            if not _equal(getattr(slot, key), value):
                setattr(slot, key, value)
    if not _matches(snap, _snapshot(settings)):
        raise RuntimeError("Bake preset assignment did not round-trip through scene RNA.")


def _assign_atomic(settings, before, target):
    try:
        _assign(settings, target)
    except Exception as exc:
        try:
            _assign(settings, before)
        except Exception as rollback:
            raise RuntimeError(f"Bake preset assignment failed and rollback failed: {rollback}") from exc
        raise


def _check_idle(context, settings):
    if context.scene.nedo_settings != settings:
        raise ValueError("Bake preset settings must belong to the active scene.")
    # The scene flag is the authoritative normal lock; additionally guard the
    # worker bridge even if the flag has become stale.
    from .operators import _WATCHER
    with _WATCHER.lock:
        proc = _WATCHER.bridge_proc
        if getattr(settings, "is_running", False) or (proc is not None and proc.poll() is None):
            raise ValueError("Finish or cancel the current offline NeDO Bake before changing presets.")


def _validate_controls(settings):
    from .cloth_controls import _has_seam_config, export_cloth_controls, export_solver_controls
    import numpy as np

    export_solver_controls(settings)
    for item in settings.cloth_items:
        ratio = float(item.shrink_ratio)
        if not math.isfinite(ratio) or not 0.01 <= ratio <= 1.0:
            raise ValueError("Cloth shrink ratio must be finite and between .01 and 1.")
        if ratio < 1 and (item.shrink_start_frame < 0 or item.shrink_end_frame <= item.shrink_start_frame):
            raise ValueError("Active shrink requires nonnegative start and a later end frame.")
        if ratio == 1 and not _has_seam_config(item):
            continue
        obj = item.obj
        if obj is None or getattr(obj, "type", None) != "MESH":
            raise ValueError("Active seam or shrink controls require a cloth mesh.")
        mesh = obj.data
        mesh.calc_loop_triangles()
        # Same material-coordinate and one-to-one seam contract as real export.
        # This is a conservative authoring-rest check; evaluated F0 and complete
        # trajectory are still audited at export, never certified by a preset.
        arrays = {
            "cloth_0_faces": np.asarray([tuple(t.vertices) for t in mesh.loop_triangles], dtype=np.int32).reshape(-1, 3),
            "cloth_0_rest": np.asarray([tuple(obj.matrix_world @ v.co) for v in mesh.vertices], dtype=np.float64),
        }
        if not len(arrays["cloth_0_faces"]) or not np.isfinite(arrays["cloth_0_rest"]).all():
            raise ValueError("Active seam or shrink controls require finite, triangulated cloth geometry.")
        export_cloth_controls(item, obj, 0, arrays, int(settings.frame_start),
                              int(settings.frame_end) - int(settings.frame_start) + 1)


def _transition(context, settings, before, target, reason):
    _check_idle(context, settings)
    _validate_controls(settings)
    changed_cloth = any(not all(_equal(v, a["values"][k]) for k, v in b["values"].items())
                        for a, b in zip(before["cloth"], target["cloth"]))
    if changed_cloth:
        from .cloth_proxy import guard_owned_cloth_mutation
        refused = guard_owned_cloth_mutation(context, settings, require_clean_scene=True)
        if refused:
            raise ValueError(str(refused["error"]))
    from .live_preview import ensure_live_preview_stopped
    guard = ensure_live_preview_stopped(context, reason=reason)
    if not guard.get("ok", False):
        raise RuntimeError(f"Bake preset blocked: Live Preview cleanup failed ({guard.get('error') or guard.get('cleanup_errors')}).")
    _check_idle(context, settings)
    if not _matches(before, _snapshot(settings)):
        raise RuntimeError("Bake settings changed during Live Preview cleanup; retry explicitly.")
    _assign_atomic(settings, before, target)
    return bool(guard.get("was_active", False))


def apply_bake_preset(context, settings, preset):
    """Apply only owned controls and return a JSON-serializable restore receipt."""
    if not isinstance(preset, str) or preset not in _PRESETS:
        raise ValueError(f"Unknown offline bake preset: {preset!r}.")
    _check_idle(context, settings)
    before = _snapshot(settings)
    scene, cloth = _PRESETS[preset]
    target = {"scene": dict(scene), "cloth": [
        {"object": row["object"], "values": dict(cloth)} for row in before["cloth"]
    ]}
    stopped = _transition(context, settings, before, target, "apply_bake_preset")
    notes = []
    if preset != "STANDARD":
        notes.append("Proxy preparation options will be used on explicit proxy build; no geometry rebuilt by preset.")
        notes.append("Broadphase capacity is a request subject to existing device/memory limits.")
    if preset == "CLOSEUP_HIGH_PRECISION":
        notes.append(_ITERATION_NOTE)
        notes.append("Enables 250000 Pa nodal (ANP) volume preservation with Poisson 0.47, and rigid body contact at cloth edge midpoints and centroids, for offline baking only. Measure the actual accepted bake: volume, contact, inversion, and convergence are not guaranteed by a preset.")
        notes.append("Deep pre-flight rejects a proxy recessed more than 2 mm below the rigid body surface under the garment.")
        notes.append("For authored tight bands, review actual material stretch, stitch stiffness, and shrink schedule; these are not overridden by the preset.")
    after = _snapshot(settings)
    changes = {key: {"before": val, "after": after["scene"][key]} for key, val in before["scene"].items() if not _equal(val, after["scene"][key])}
    for i, (old, new) in enumerate(zip(before["cloth"], after["cloth"])):
        for key, val in old["values"].items():
            if not _equal(val, new["values"][key]):
                changes[f"cloth[{i}].{key}"] = {"object": old["object"], "before": val, "after": new["values"][key]}
    return {"ok": True, "version": _RECEIPT_VERSION, "preset": preset, "changes": changes,
            "scene_name": str(context.scene.name),
            "before": before, "after": after,
            "live_preview_stopped": stopped, "notes": notes}


def _validate_receipt_snapshot(snap):
    # Never allow a receipt to write arbitrary RNA, or out-of-range values.
    if not isinstance(snap, dict) or snap.keys() != {"scene", "cloth"} or not isinstance(snap["cloth"], list):
        raise ValueError("Invalid bake preset receipt.")
    scene_ranges = {
        "substeps": (1, 30), "iterations": (30, 200), "global_poisson": (.05, .49),
        "global_soft_damping": (0., 30.), "preroll_frames": (0, 30),
        "closeup_volume_bulk_pa": (0., 1000000.),
        "minimum_rest_clearance_mm": (2.5, 25.), "broadphase_pair_capacity": (524288, 2097152),
    }
    cloth_ranges = {"merge_distance_m": (0., .001), "auto_clearance_mm": (0., 20.),
                    "target_tris": (4, 2147483647)}
    choices = {"closeup_volume_mode": ("CAGE", "NODAL")}
    def validate(values, defaults, ranges):
        if not isinstance(values, dict) or values.keys() != defaults.keys():
            raise ValueError("Invalid bake preset receipt fields.")
        for key, value in values.items():
            kind = type(defaults[key])
            if kind in (int, bool):
                valid = type(value) is kind
            elif kind is str:
                valid = type(value) is str and value in choices[key]
            else:
                valid = type(value) in (int, float) and math.isfinite(value)
            if valid and key in ranges:
                lo, hi = ranges[key]
                valid = (lo <= value <= hi or _equal(value, lo) or _equal(value, hi))
            if not valid:
                raise ValueError(f"Invalid bake preset receipt value for {key}.")
    validate(snap["scene"], _STANDARD_SCENE, scene_ranges)
    for row in snap["cloth"]:
        if not isinstance(row, dict) or row.keys() != {"object", "values"} or not isinstance(row["object"], str):
            raise ValueError("Invalid bake preset cloth receipt.")
        validate(row["values"], _STANDARD_CLOTH, cloth_ranges)


def restore_bake_preset(context, settings, receipt):
    """Restore only an intact receipt for this scene and unchanged preset fields."""
    _check_idle(context, settings)
    if (not isinstance(receipt, dict) or receipt.get("version") not in (*_FIELDS_ADDED_SINCE, _RECEIPT_VERSION)
            or receipt.get("ok") is not True or receipt.get("preset") not in _PRESETS
            or receipt.get("scene_name") != str(context.scene.name)):
        raise ValueError("Invalid bake preset restore receipt for this scene.")
    before, after = receipt.get("before"), receipt.get("after")
    added = _FIELDS_ADDED_SINCE.get(receipt["version"])
    if added:
        # Migrate only the exact old schema. The stale check below then requires
        # the newer controls to be disabled in the current scene.
        def migrate(snap):
            old_keys = _STANDARD_SCENE.keys() - set(added)
            if (not isinstance(snap, dict) or snap.keys() != {"scene", "cloth"}
                    or not isinstance(snap["scene"], dict) or snap["scene"].keys() != old_keys):
                raise ValueError(f"Invalid version {receipt['version']} bake preset receipt fields.")
            return dict(snap, scene=dict(snap["scene"], **{key: _STANDARD_SCENE[key] for key in added}))
        before, after = migrate(before), migrate(after)
    _validate_receipt_snapshot(before)
    _validate_receipt_snapshot(after)
    current = _snapshot(settings)
    if not _matches(after, current):
        raise ValueError("Preset settings or cloth slots changed; refusing stale restore receipt.")
    if [r["object"] for r in before["cloth"]] != [r["object"] for r in after["cloth"]]:
        raise ValueError("Invalid bake preset restore cloth identities.")
    stopped = _transition(context, settings, current, before, "restore_bake_preset")
    return {"ok": True, "preset": receipt["preset"], "restored": True,
            "live_preview_stopped": stopped, "after": _snapshot(settings)}
