# SPDX-License-Identifier: Apache-2.0
"""Self-contained Pre-Flight checker, coordinate/manifest protocol, and job bundle exporter."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import re
import shutil
import time
import uuid
import zipfile

import bmesh
import bpy
import numpy as np

from .cloth_controls import export_cloth_controls, export_solver_controls, _has_seam_config
from .deep_preflight import gravity_sag_warning
from .proxy_collider import (
    TOPOLOGY_CHANGING_MODIFIER_TYPES,
    disable_export_modifiers,
    ensure_object_mode,
    inspect_mesh_manifold,
    restore_modifiers,
)

_SAFE_JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_HEIGHT_MIN_M = 1.2
_HEIGHT_MAX_M = 2.2
_HEIGHT_ERR_MIN_M = 0.20
_HEIGHT_ERR_MAX_M = 3.5
_ZERO_AREA_EPS = 1.0e-12


def amd_requires_per_cage(context, settings) -> bool:
    """Legacy multi-cage restriction for Local AMD, unless separately opted in."""
    if (str(getattr(settings, "execution_mode", "")) != "LOCAL_SOLVE"
            or len(settings.soft_items) <= 1
            or str(getattr(settings, "normalization_mode", "DUAL_DOMAIN")).upper() == "PER_CAGE"):
        return False
    from .amd_opencl_client import DEVICE, selected_local_device
    from .properties import amd_opencl_experimental_normalization_enabled, get_addon_preferences

    prefs = get_addon_preferences(context)
    return selected_local_device(prefs) == DEVICE and not amd_opencl_experimental_normalization_enabled(prefs)


# ---------------------------------------------------------------------------
# Self-contained coordinate & manifest protocol (matches nedo_hybrid 100%)
# ---------------------------------------------------------------------------


def bl_to_nedo(pts: np.ndarray) -> np.ndarray:
    """Right-handed orthonormal rotation (det=+1): Blender Z-up -> NeDO Y-up (x, z, -y)."""
    arr = np.asarray(pts, dtype=np.float32)
    if arr.ndim < 1 or arr.shape[-1] != 3:
        raise ValueError(f"Expected array with shape (..., 3), got {arr.shape}.")
    out = np.empty_like(arr, dtype=np.float32)
    out[..., 0] = arr[..., 0]
    out[..., 1] = arr[..., 2]
    out[..., 2] = -arr[..., 1]
    return out


def nedo_to_bl(pts: np.ndarray) -> np.ndarray:
    """Exact inverse right-handed rotation: NeDO Y-up -> Blender Z-up (x, -z, y)."""
    arr = np.asarray(pts, dtype=np.float32)
    if arr.ndim < 1 or arr.shape[-1] != 3:
        raise ValueError(f"Expected array with shape (..., 3), got {arr.shape}.")
    out = np.empty_like(arr, dtype=np.float32)
    out[..., 0] = arr[..., 0]
    out[..., 1] = -arr[..., 2]
    out[..., 2] = arr[..., 1]
    return out


def pin_release_frame_to_job(pin_release_frame: int | None, frame_start: int) -> int | None:
    """Convert a 1-based Blender ``pin_release_frame`` to the 0-based exported frame index.

    ``None``, ``-1`` (and ``0``) mean "never release" and export ``None``. Otherwise returns
    ``max(0, pin_release_frame - frame_start)`` so a release at/before the first exported frame
    frees the cloth from frame 0 (matches ``nedo_hybrid.runner`` semantics).
    """
    if pin_release_frame is None:
        return None
    value = int(pin_release_frame)
    if value <= 0:
        return None
    return max(0, value - int(frame_start))


# ---------------------------------------------------------------------------
# v0.6.0 config fields (read with getattr so they work before the PropertyGroup fields exist)
# ---------------------------------------------------------------------------

VALID_PIN_MODES = ("off", "audit", "correct", "rigid_kabsch")
_VALID_PIN_AXES_CHARS = frozenset("XYZ")
_DEFAULT_CROSS_STITCH_STIFFNESS = 2000.0


def normalize_pin_mode(raw: object) -> str:
    """Lower-case a Blender ``pin_mode`` enum value; only the four solver modes are accepted."""
    mode = str(raw if raw is not None else "OFF").strip().lower()
    if mode not in VALID_PIN_MODES:
        raise ValueError(f"Unsupported pin_mode {raw!r}; expected one of {VALID_PIN_MODES}.")
    return mode


def normalize_pin_axes(raw: object) -> str:
    """Validate a cloth ``pin_axes`` string (Blender axis convention, e.g. ``"XYZ"``, ``"Z"``, ``"XY"``)."""
    axes = str(raw if raw is not None else "XYZ").strip().upper() or "XYZ"
    if not set(axes) <= _VALID_PIN_AXES_CHARS or len(set(axes)) != len(axes):
        raise ValueError(f"pin_axes must be a non-repeating combination of X, Y, Z, got {raw!r}.")
    return axes


def _finite_float(
    value: object,
    name: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    positive: bool = False,
) -> float:
    out = float(value)  # type: ignore[arg-type]
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    if positive and out <= 0.0:
        raise ValueError(f"{name} must be > 0, got {value!r}.")
    if minimum is not None and out < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}.")
    if maximum is not None and out > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {value!r}.")
    return out


def _post_release_friction_enabled(settings) -> bool:
    """False only when the scene's ``use_post_release_friction`` toggle exists and is off.

    Lightweight settings objects without that attribute (scripts, unit tests) keep honouring a bare
    ``post_release_friction`` value.
    """
    return bool(getattr(settings, "use_post_release_friction", True))


def export_v060_solver_fields(settings, frame_start: int) -> dict[str, object]:
    """``solver`` additions: draft_mode, post_release_friction/frame (0-based) and normalised pin_mode."""
    enabled = _post_release_friction_enabled(settings)
    friction = getattr(settings, "post_release_friction", None) if enabled else None
    if friction is not None:
        friction = _finite_float(friction, "post_release_friction", minimum=0.0)
    return {
        "pin_mode": normalize_pin_mode(getattr(settings, "pin_mode", "OFF")),
        "draft_mode": bool(getattr(settings, "draft_mode", False)),
        "post_release_friction": friction,
        "post_release_frame": (
            pin_release_frame_to_job(getattr(settings, "post_release_frame", None), frame_start) if enabled else None
        ),
    }


def export_v060_soft_fields(item) -> dict[str, object]:
    """Per-soft additions: ``gravity_scale`` (float, default 1.0) and ``pin_attachment_mode`` (default 'auto')."""
    mode = str(getattr(item, "pin_attachment_mode", "auto") or "auto").strip().lower()
    return {
        "gravity_scale": _finite_float(getattr(item, "gravity_scale", 1.0), "gravity_scale", minimum=0.0, maximum=1.0),
        "pin_attachment_mode": mode,
    }


VALID_TISSUE_PRESETS = ("UNIFORM", "NATURAL_SOFT", "ANATOMICAL_LAYERED", "ATHLETIC_FIRM")
_DEFAULT_TISSUE_SURFACE_SOFTNESS = 0.60
_DEFAULT_TISSUE_CORE_FIRMNESS = 0.55
_DEFAULT_TISSUE_UPPER_SUPPORT = 0.35
_SPINE_UP_BONE_PRIORITY = (
    "spine_03",
    "def-spine.003",
    "spine.003",
    "cf_j_spine03",
    "cf_s_spine03",
    "j_bip_c_upperchest",
    "mixamorig:spine2",
    "upper_chest",
    "upperchest",
    "chest",
    "j_bip_c_chest",
    "上半身2",
    "上半身",
    "spine_02",
    "def-spine.002",
    "spine.002",
    "cf_j_spine02",
    "mixamorig:spine1",
    "spine2",
    "spine_01",
    "def-spine.001",
    "spine.001",
    "cf_j_spine01",
    "j_bip_c_spine",
    "mixamorig:spine",
    "def-spine",
    "spine",
    "torso",
)
_SPINE_EXCLUDE_TOKENS = ("breast", "bust", "nipple", "twist", "helper", "ik", "ctrl", "pelvis", "hip")


def normalize_tissue_preset(raw: object) -> str:
    """Validate and upper-case a soft-item ``tissue_preset`` enum value."""
    preset = str(raw if raw is not None else "UNIFORM").strip().upper() or "UNIFORM"
    if preset not in VALID_TISSUE_PRESETS:
        raise ValueError(
            f"Unsupported tissue_preset {raw!r}; expected one of {VALID_TISSUE_PRESETS}."
        )
    return preset


def _clamped_unit_float(value: object, name: str, default: float) -> float:
    if value is None:
        return float(default)
    out = float(value)  # type: ignore[arg-type]
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return max(0.0, min(1.0, out))


def _derive_spine_up_axis_nedo(body_obj, depsgraph=None) -> list[float]:
    """Derive a unit up-axis in NeDO Y-up space from ``body_obj``'s armature spine direction.

    Prefers evaluated ``pose.bones`` (``head`` -> ``tail``) at the current/start frame via
    ``depsgraph`` so posed or tilted start frames align with evaluated ``cage_v0``, falling
    back to rest ``data.bones`` (``head_local`` -> ``tail_local``) and finally ``[0, 1, 0]``.
    """
    if body_obj is None:
        return [0.0, 1.0, 0.0]

    arm_obj = None
    for mod in getattr(body_obj, "modifiers", ()) or ():
        if getattr(mod, "type", None) == "ARMATURE":
            cand = getattr(mod, "object", None)
            if cand is not None and getattr(cand, "type", None) == "ARMATURE":
                arm_obj = cand
                break
    if arm_obj is None:
        parent = getattr(body_obj, "parent", None)
        if parent is not None and getattr(parent, "type", None) == "ARMATURE":
            arm_obj = parent

    arm_data = getattr(arm_obj, "data", None) if arm_obj is not None else None
    bones = getattr(arm_data, "bones", None) if arm_data is not None else None
    if not bones:
        return [0.0, 1.0, 0.0]

    arm_eval = arm_obj
    if depsgraph is not None and hasattr(arm_obj, "evaluated_get"):
        try:
            ev = arm_obj.evaluated_get(depsgraph)
            if ev is not None:
                arm_eval = ev
        except Exception:
            arm_eval = arm_obj

    bones_by_lower: dict[str, object] = {}
    ordered_bones: list[object] = []
    for bone in bones:
        bname = str(getattr(bone, "name", "") or "")
        if bname:
            bones_by_lower.setdefault(bname.lower(), bone)
            ordered_bones.append(bone)

    candidates: list[object] = []
    seen_ids: set[int] = set()
    for key in _SPINE_UP_BONE_PRIORITY:
        bone = bones_by_lower.get(key)
        if bone is not None and id(bone) not in seen_ids:
            seen_ids.add(id(bone))
            candidates.append(bone)

    for bone in ordered_bones:
        if id(bone) in seen_ids:
            continue
        low = str(getattr(bone, "name", "")).lower()
        if any(tok in low for tok in _SPINE_EXCLUDE_TOKENS):
            continue
        if any(tok in low for tok in ("chest", "spine", "上半身", "torso")):
            seen_ids.add(id(bone))
            candidates.append(bone)

    mw_eval = getattr(arm_eval, "matrix_world", None)
    mw_rest = getattr(arm_obj, "matrix_world", None)
    mw = mw_eval if mw_eval is not None else mw_rest
    if mw is None:
        return [0.0, 1.0, 0.0]

    pose_bones = getattr(getattr(arm_eval, "pose", None), "bones", None)
    if not pose_bones:
        pose_bones = getattr(getattr(arm_obj, "pose", None), "bones", None)

    def _world_pair_to_nedo_unit(head_l, tail_l, mat_world) -> list[float] | None:
        if head_l is None or tail_l is None or mat_world is None:
            return None
        try:
            head_w = mat_world @ head_l
            tail_w = mat_world @ tail_l
            vec_bl = np.array(
                [float(tail_w.x - head_w.x), float(tail_w.y - head_w.y), float(tail_w.z - head_w.z)],
                dtype=np.float32,
            )
            vec_nedo = bl_to_nedo(vec_bl).astype(np.float64)
            norm = float(np.linalg.norm(vec_nedo))
            if math.isfinite(norm) and norm > 1e-6:
                unit = vec_nedo / norm
                return [float(unit[0]), float(unit[1]), float(unit[2])]
        except Exception:
            return None
        return None

    for bone in candidates:
        bname = str(getattr(bone, "name", "") or "")
        if pose_bones is not None and bname:
            try:
                pbone = pose_bones.get(bname)
            except Exception:
                pbone = None
            if pbone is not None:
                unit = _world_pair_to_nedo_unit(
                    getattr(pbone, "head", None),
                    getattr(pbone, "tail", None),
                    mw,
                )
                if unit is not None:
                    return unit
        unit = _world_pair_to_nedo_unit(
            getattr(bone, "head_local", None),
            getattr(bone, "tail_local", None),
            mw_rest if mw_rest is not None else mw,
        )
        if unit is not None:
            return unit

    return [0.0, 1.0, 0.0]


def export_v070_soft_fields(item, body_obj=None, *, depsgraph=None) -> dict[str, object]:
    """Per-soft v0.7.0 anatomical tissue fields (100% UNIFORM default for legacy scenes)."""
    return {
        "tissue_preset": normalize_tissue_preset(getattr(item, "tissue_preset", "UNIFORM")),
        "tissue_surface_softness": _clamped_unit_float(
            getattr(item, "tissue_surface_softness", _DEFAULT_TISSUE_SURFACE_SOFTNESS),
            "tissue_surface_softness",
            _DEFAULT_TISSUE_SURFACE_SOFTNESS,
        ),
        "tissue_core_firmness": _clamped_unit_float(
            getattr(item, "tissue_core_firmness", _DEFAULT_TISSUE_CORE_FIRMNESS),
            "tissue_core_firmness",
            _DEFAULT_TISSUE_CORE_FIRMNESS,
        ),
        "tissue_upper_support": _clamped_unit_float(
            getattr(item, "tissue_upper_support", _DEFAULT_TISSUE_UPPER_SUPPORT),
            "tissue_upper_support",
            _DEFAULT_TISSUE_UPPER_SUPPORT,
        ),
        "tissue_up_axis": _derive_spine_up_axis_nedo(body_obj, depsgraph=depsgraph),
    }


def export_v060_cloth_fields(item) -> dict[str, object]:
    """Per-cloth additions: ``pin_stiffness`` (default 0.0) and ``pin_axes`` (default 'XYZ')."""
    return {
        "pin_stiffness": _finite_float(getattr(item, "pin_stiffness", 0.0), "pin_stiffness", minimum=0.0),
        "pin_axes": normalize_pin_axes(getattr(item, "pin_axes", "XYZ")),
    }


def match_cross_stitch_pairs(
    rest_a: np.ndarray,
    rest_b: np.ndarray,
    ids_a: np.ndarray,
    ids_b: np.ndarray,
) -> list[list[int]]:
    """Pair every vertex of ``ids_a`` (cloth A) with its nearest ``ids_b`` vertex (cloth B) at rest.

    Same rigor as ``cloth_controls._pair_seam``: both sides must be non-empty and equally large, a
    tie for the nearest vertex is an error and the matching must be one-to-one. Pairs are sorted by
    the cloth-A vertex id so the export is deterministic. The two cloths are different meshes, so
    equal vertex ids on both sides are fine.
    """
    a = np.asarray(ids_a, dtype=np.int64)
    b = np.asarray(ids_b, dtype=np.int64)
    if not len(a) or len(a) != len(b):
        raise ValueError("Cross-stitch sides must be non-empty vertex groups of the same size.")
    ra = np.asarray(rest_a, dtype=np.float64)
    rb = np.asarray(rest_b, dtype=np.float64)
    a = np.sort(a)
    pairs: list[tuple[int, int]] = []
    for start in range(0, len(a), 64):
        rows = a[start:start + 64]
        delta = ra[rows][:, None, :] - rb[b][None, :, :]
        d2 = np.einsum("ijk,ijk->ij", delta, delta)
        if np.any((d2 == d2.min(axis=1, keepdims=True)).sum(axis=1) > 1):
            raise ValueError("Ambiguous nearest vertices across cross-stitch. Align the two sides.")
        pairs.extend(zip(rows.tolist(), b[d2.argmin(axis=1)].tolist()))
    if len({j for _, j in pairs}) != len(a):
        raise ValueError("Cross-stitch pairing is not one-to-one. Align matching vertices on both sides.")
    return [[int(i), int(j)] for i, j in pairs]


def export_cross_stitches(settings, cloth_items, arrays: dict[str, np.ndarray], frame_start: int) -> list[dict[str, object]]:
    """Resolve the scene ``cross_stitch_items`` collection into ``config["cross_stitches"]`` entries."""
    out: list[dict[str, object]] = []
    for n, item in enumerate(getattr(settings, "cross_stitch_items", []) or []):
        a = int(getattr(item, "cloth_a_index"))
        b = int(getattr(item, "cloth_b_index"))
        if a == b:
            raise ValueError(f"Cross-stitch #{n + 1}: cloth_a and cloth_b must be different cloths (use seams for one cloth).")
        for idx in (a, b):
            if not 0 <= idx < len(cloth_items):
                raise ValueError(f"Cross-stitch #{n + 1}: cloth index {idx} is out of range (0..{len(cloth_items) - 1}).")
        sides = []
        for idx, vg_attr in ((a, "vgroup_a"), (b, "vgroup_b")):
            obj = cloth_items[idx].obj
            vg = str(getattr(item, vg_attr, "") or "")
            if not vg or vg not in obj.vertex_groups:
                raise ValueError(f"Cross-stitch #{n + 1}: vertex group {vg!r} does not exist on cloth '{obj.name}'.")
            sides.append(np.flatnonzero(_extract_vgroup_weights(obj, vg) > 0.0))
        pairs = match_cross_stitch_pairs(arrays[f"cloth_{a}_rest"], arrays[f"cloth_{b}_rest"], sides[0], sides[1])
        if not pairs:
            raise ValueError(f"Cross-stitch #{n + 1} has no vertex pairs.")
        out.append(
            {
                "cloth_a": a,
                "cloth_b": b,
                "pairs": pairs,
                "break_frame": pin_release_frame_to_job(getattr(item, "break_frame", -1), frame_start),
                "stiffness": _finite_float(
                    getattr(item, "stiffness", _DEFAULT_CROSS_STITCH_STIFFNESS), "cross-stitch stiffness", positive=True
                ),
            }
        )
    return out


def validate_safe_relpath(name: str) -> str:
    """Validate that a manifest filename is a safe relative path with no traversal."""
    if not isinstance(name, str) or not name or "\x00" in name:
        raise ValueError(f"Invalid manifest filename: {name!r}")
    if "\\" in name or name.startswith("/") or name.startswith("~") or ":" in name:
        raise ValueError(f"Unsafe manifest path (absolute or drive/backslash): {name!r}")
    parts = name.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise ValueError(f"Unsafe manifest path traversal segment: {name!r}")
    return name


def validate_job_id(job_id: str) -> str:
    """Validate that job_id is a safe single path segment."""
    if not isinstance(job_id, str) or not _SAFE_JOB_ID_RE.match(job_id) or ".." in job_id:
        raise ValueError(f"Unsafe job_id: {job_id!r}")
    return job_id


def sha256_file(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file in chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def write_manifest(
    dir_path: str | Path,
    filenames: list[str],
    job_id: str,
    version: int = 1,
) -> Path:
    """Write manifest.json with exact byte sizes and SHA-256 hashes."""
    root = Path(dir_path).resolve()
    validate_job_id(job_id)

    entries: list[dict[str, object]] = []
    for raw_name in filenames:
        rel_name = validate_safe_relpath(raw_name)
        file_path = (root / rel_name).resolve()
        try:
            file_path.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"Manifest path escapes directory: {rel_name!r}") from exc
        if not file_path.is_file():
            raise FileNotFoundError(f"Manifest target missing: {file_path}")
        entries.append(
            {
                "name": rel_name,
                "size": int(file_path.stat().st_size),
                "sha256": sha256_file(file_path),
            }
        )

    payload = {
        "job_id": job_id,
        "version": int(version),
        "files": entries,
    }
    manifest_path = root / "manifest.json"
    tmp_path = root / "manifest.json.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, manifest_path)
    return manifest_path


def verify_manifest(dir_path: str | Path) -> dict:
    """Strictly verify manifest.json: safe paths, exact file sizes, and SHA-256 digests."""
    root = Path(dir_path).resolve()
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"Missing manifest.json in {root}")

    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Corrupt manifest.json in {root}: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError("manifest.json root must be a JSON object.")

    job_id = data.get("job_id")
    validate_job_id(job_id)
    version = data.get("version")
    if not isinstance(version, int) or isinstance(version, bool) or version < 1:
        raise ValueError(f"Invalid manifest version: {version!r}")
    files = data.get("files")
    if not isinstance(files, list) or len(files) == 0:
        raise ValueError("manifest.json must contain a non-empty 'files' list.")

    seen_names: set[str] = set()
    for entry in files:
        if not isinstance(entry, dict):
            raise ValueError("Invalid entry in manifest.json 'files'.")
        rel_name = validate_safe_relpath(entry.get("name", ""))
        if rel_name in seen_names:
            raise ValueError(f"Duplicate filename in manifest: {rel_name!r}")
        seen_names.add(rel_name)
        expected_size = entry.get("size")
        expected_sha = entry.get("sha256")
        if not isinstance(expected_size, int) or isinstance(expected_size, bool) or expected_size < 0:
            raise ValueError(f"Invalid size in manifest for {rel_name!r}")
        if not isinstance(expected_sha, str) or not _SHA256_HEX_RE.match(expected_sha):
            raise ValueError(f"Invalid sha256 in manifest for {rel_name!r}")

        candidate = (root / rel_name).resolve()
        try:
            candidate.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"Path traversal detected for {rel_name!r}") from exc

        if not candidate.is_file():
            raise ValueError(f"Manifest file missing: {rel_name}")

        actual_size = int(candidate.stat().st_size)
        if actual_size != expected_size:
            raise ValueError(
                f"Size mismatch for {rel_name}: expected {expected_size}, got {actual_size}"
            )

        actual_sha = sha256_file(candidate)
        if not hmac.compare_digest(actual_sha.lower(), expected_sha.lower()):
            raise ValueError(
                f"SHA-256 mismatch for {rel_name}: expected {expected_sha}, got {actual_sha}"
            )

    return data


def save_job_npz(path: str | Path, arrays: dict[str, np.ndarray], config: dict) -> Path:
    """Save job.npz with UTF-8 uint8 config_json strictly compatible with allow_pickle=False."""
    out_path = Path(path)
    config_bytes = json.dumps(config, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    payload: dict[str, np.ndarray] = {
        "config_json": np.frombuffer(config_bytes, dtype=np.uint8).copy()
    }
    for key, arr in arrays.items():
        np_arr = np.asarray(arr)
        if np_arr.dtype == object:
            raise ValueError(f"Array {key!r} has object dtype, forbidden by allow_pickle=False.")
        payload[key] = np_arr

    tmp_path = out_path.with_suffix(".npz.tmp")
    with open(tmp_path, "wb") as f:
        np.savez_compressed(f, **payload)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, out_path)
    return out_path


# ---------------------------------------------------------------------------
# Blender mesh evaluation & anti-feedback-loop helpers (P1-7)
# ---------------------------------------------------------------------------

_disable_export_modifiers = disable_export_modifiers
_restore_modifiers = restore_modifiers


def _find_pre_armature_topology_modifiers(obj: bpy.types.Object) -> list[str]:
    """Return enabled topology-changing modifier names placed BEFORE an ARMATURE modifier."""
    last_armature_idx = max(
        (i for i, m in enumerate(obj.modifiers) if m.type == "ARMATURE"), default=-1
    )
    if last_armature_idx <= 0:
        return []
    return [
        m.name
        for i, m in enumerate(obj.modifiers)
        if i < last_armature_idx
        and m.type in TOPOLOGY_CHANGING_MODIFIER_TYPES
        and (m.show_viewport or m.show_render)
    ]


def _extract_vgroup_weights(obj: bpy.types.Object, vgroup_name: str) -> np.ndarray:
    """Return float32[N_orig] weights for vgroup_name on obj.data."""
    nv = len(obj.data.vertices)
    weights = np.zeros(nv, dtype=np.float32)
    if not vgroup_name or vgroup_name not in obj.vertex_groups:
        return weights
    vg_idx = obj.vertex_groups[vgroup_name].index
    for i, vert in enumerate(obj.data.vertices):
        for grp in vert.groups:
            if grp.group == vg_idx:
                weights[i] = float(np.clip(grp.weight, 0.0, 1.0))
                break
    return weights


def _eval_object_world_nedo(
    obj: bpy.types.Object,
    depsgraph: bpy.types.Depsgraph,
    *,
    require_orig_vert_count: bool = False,
    extract_tris: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Evaluate object at current frame -> (world_nedo[N,3], inv_world_bl[4,4], tris[F,3]|None)."""
    eval_obj = obj.evaluated_get(depsgraph)
    eval_mesh = eval_obj.to_mesh()
    try:
        nv = len(eval_mesh.vertices)
        orig_nv = len(obj.data.vertices)
        if require_orig_vert_count and nv != orig_nv:
            raise RuntimeError(
                f"Vertex count mismatch on '{obj.name}': evaluated={nv}, original={orig_nv}. "
                "A topology-changing modifier remained active during export."
            )

        local_flat = np.empty(nv * 3, dtype=np.float32)
        eval_mesh.vertices.foreach_get("co", local_flat)
        local_bl = local_flat.reshape((nv, 3))

        mat_world = np.array(eval_obj.matrix_world, dtype=np.float64)
        world_bl = (local_bl.astype(np.float64) @ mat_world[:3, :3].T + mat_world[:3, 3]).astype(
            np.float32
        )
        world_nedo = bl_to_nedo(world_bl)
        inv_world = np.array(eval_obj.matrix_world.inverted(), dtype=np.float32)

        tris: np.ndarray | None = None
        if extract_tris:
            eval_mesh.calc_loop_triangles()
            ntri = len(eval_mesh.loop_triangles)
            tri_flat = np.empty(ntri * 3, dtype=np.int32)
            eval_mesh.loop_triangles.foreach_get("vertices", tri_flat)
            tris = tri_flat.reshape((ntri, 3))

        return world_nedo, inv_world, tris
    finally:
        eval_obj.to_mesh_clear()


def _inspect_cloth_mesh(mesh: bpy.types.Mesh) -> tuple[int, int, int]:
    """Return (non_manifold_edges, zero_area_faces, total_faces) for a cloth mesh."""
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        non_manifold = sum(1 for e in bm.edges if len(e.link_faces) > 2)
        zero_area = sum(1 for f in bm.faces if f.calc_area() <= _ZERO_AREA_EPS)
        return non_manifold, zero_area, len(bm.faces)
    finally:
        bm.free()


# ---------------------------------------------------------------------------
# Pre-flight validation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PreflightIssue:
    """Structured pre-flight diagnostic enabling localized display and one-click fixes."""

    code: str
    severity: str  # "error" | "warning" | "info"
    message: str
    target: str = ""
    fix_op: str = ""
    fix_label_key: str = ""
    details: dict | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "target": self.target,
            "fix_op": self.fix_op,
            "fix_label_key": self.fix_label_key,
            "can_auto_fix": bool(self.fix_op),
            **({"details": self.details} if self.details else {}),
            **({"destructive": True, "batch_fix_by_default": False}
               if self.fix_label_key in {"fix_soft_only", "fix_remove_cloth"} else {}),
        }


class PreflightIssues(list):
    """Legacy list of issues plus diagnostics that are not themselves problems."""
    def __init__(self):
        super().__init__()
        self.metrics = {}


def _finish_preflight_issues(settings,issues):
    if hasattr(settings, "last_preflight_issues_json"):
        try:
            settings.last_preflight_issues_json = json.dumps(
                [it.to_dict() for it in issues], ensure_ascii=False, separators=(",", ":")
            )
        except Exception:
            pass

    return issues


def cloth_proxy_receipt_issue(context, settings):
    """Same actionable identity diagnostic in preflight and before any launch side effects."""
    from .cloth_proxy import assert_owned_solver_receipts
    try:
        assert_owned_solver_receipts(context, settings)
    except (ValueError, KeyError, TypeError, ReferenceError, RuntimeError) as exc:
        reason = str(exc).strip().rstrip(".")
        message = reason if "restore" in reason.casefold() else (
            f"Garment proxy no longer matches its registered solver slot: {reason}. "
            "Use Restore garment sources, then recheck before submitting")
        return PreflightIssue("CLOTH_PROXY_RECEIPT_MISMATCH", "error", message + ".",
                              details={"recovery_op": "nedo.restore_cloth_sources"})
    return None


def _active_closeup_volume_bulk_pa(settings) -> float:
    """Return positive finite ``closeup_volume_bulk_pa`` when enabled, else ``0.0``."""
    raw = getattr(settings, "closeup_volume_bulk_pa", 0.0)
    if isinstance(raw, (bool, np.bool_)) or not isinstance(raw, (int, float, np.integer, np.floating)):
        return 0.0
    val = float(raw)
    if not math.isfinite(val) or val <= 0.0:
        return 0.0
    return val


def _has_valid_soft_cage(settings) -> bool:
    """Return True when at least one soft-body slot references a valid MESH cage."""
    return any(
        getattr(item, "cage_obj", None) is not None
        and getattr(item.cage_obj, "type", None) == "MESH"
        for item in (getattr(settings, "soft_items", ()) or ())
    )


def run_preflight_structured(
    context: bpy.types.Context,
    settings,
    *,
    deep: bool = False,
) -> list[PreflightIssue]:
    """Validate scene configuration and return structured ``PreflightIssue`` items."""
    # A rest exemption is geometry-dependent; shallow checks cannot authorize it.
    deep = deep or getattr(settings, "initial_overlap_exemption", False) is True
    # Include preliminary checks in the foreground budget; a timeout is never a pass.
    budget_started = time.monotonic()
    budget_deadline = budget_started + .23
    issues = PreflightIssues()
    scene = context.scene

    def _err(
        code: str,
        message: str,
        *,
        target: str = "",
        fix_op: str = "",
        fix_label_key: str = "",
        details: dict | None = None,
    ) -> None:
        issues.append(
            PreflightIssue(
                code=code,
                severity="error",
                message=message,
                target=target,
                fix_op=fix_op,
                fix_label_key=fix_label_key, details=details,
            )
        )

    def _warn(
        code: str,
        message: str,
        *,
        target: str = "",
        fix_op: str = "",
        fix_label_key: str = "",
        details: dict | None = None,
    ) -> None:
        issues.append(
            PreflightIssue(
                code=code,
                severity="warning",
                message=message,
                target=target,
                fix_op=fix_op,
                fix_label_key=fix_label_key, details=details,
            )
        )

    # Receipt/identity drift must fail before geometry budgets (including the
    # fast AMD rejection) and before a deleted slot is mistaken for soft-only.
    ownership_issue = cloth_proxy_receipt_issue(context, settings)
    if ownership_issue is not None:
        issues.append(ownership_issue)
        return _finish_preflight_issues(settings, issues)

    # 1. Frame range & solver sanity
    frame_start = int(settings.frame_start)
    frame_end = int(settings.frame_end)
    if frame_end < frame_start:
        _err(
            "FRAME_RANGE_INVALID",
            f"Invalid frame range: frame_end ({frame_end}) < frame_start ({frame_start}).",
            fix_op="nedo.fix_preflight_issue",
            fix_label_key="fix_sync_frames",
        )

    if float(settings.body_contact_radius) <= 0.0:
        _err(
            "CONTACT_RADIUS_INVALID",
            "body_contact_radius must be > 0.",
            fix_op="nedo.fix_preflight_issue",
            fix_label_key="fix_reset_contact",
        )
    if float(settings.cloth_contact_radius) <= 0.0:
        _err(
            "CONTACT_RADIUS_INVALID",
            "cloth_contact_radius must be > 0.",
            fix_op="nedo.fix_preflight_issue",
            fix_label_key="fix_reset_contact",
        )
    if int(settings.iterations) < 30:
        _err(
            "SOLVER_ITERATIONS_LOW",
            f"Solver iterations={settings.iterations} is below P0-2 minimum (30 required with DAT=True).",
            fix_op="nedo.fix_preflight_issue",
            fix_label_key="fix_iterations",
        )

    closeup_bulk_pa = _active_closeup_volume_bulk_pa(settings)
    if closeup_bulk_pa > 0.0:
        if not _has_valid_soft_cage(settings):
            _err(
                "CLOSEUP_VOLUME_NEEDS_SOFT_CAGE",
                f"Offline volume preservation (closeup_volume_bulk_pa={closeup_bulk_pa:g} Pa) "
                "requires at least one valid soft-body cage.",
                fix_op="nedo.fix_preflight_issue",
                fix_label_key="fix_disable_closeup_volume",
            )
        if bool(getattr(settings, "draft_mode", False)):
            _err(
                "CLOSEUP_VOLUME_DRAFT_CONFLICT",
                f"Offline volume preservation (closeup_volume_bulk_pa={closeup_bulk_pa:g} Pa) "
                "cannot be combined with Draft Mode.",
                fix_op="nedo.fix_preflight_issue",
                fix_label_key="fix_disable_closeup_volume",
            )

    if len(settings.cloth_items) == 0 and len(settings.soft_items) == 0:
        _err(
            "NO_SIM_ITEMS",
            "Add at least one cloth object or soft-body cage before solving.",
        )

    # Optional negative-only check. A dense garment can prove the total cannot
    # fit before we read target, body, or cage arrays. Non-AMD and shallow
    # callers do not touch this path. A miss/timeout never admits the job.
    cloth_probe = None
    if (deep and str(getattr(settings,"execution_mode",""))=="LOCAL_SOLVE"
            and len(settings.soft_items) and not any(i.severity=="error" for i in issues)):
        from .amd_opencl_client import DEVICE, selected_local_device
        from .properties import get_addon_preferences
        if selected_local_device(get_addon_preferences(context))==DEVICE:
            from .amd_broadphase_preflight import prime_cloth_rejection, confirmed_cloth_rejection
            try:
                cloth_probe = prime_cloth_rejection(context,settings)
                hard = confirmed_cloth_rejection(cloth_probe,deadline=min(budget_deadline,time.monotonic()+.075))
            except Exception:
                hard = None  # ordinary preflight below reports any malformed input
            if hard is not None:
                hard["checks_deferred"] = True
                hard["call_s"] = time.monotonic()-budget_started
                issues.metrics["amd_broadphase"] = hard
                _err("AMD_BROADPHASE_EXCEEDED",hard["message"],target=hard["target"],details=hard)
                _warn("DEEP_SKIPPED","Remaining preflight checks deferred: the cloth alone exceeds the AMD capacity.")
                return _finish_preflight_issues(settings,issues)

    # 2. Proxy collider & height check (catches mmd_tools 1.0 vs 0.08 scale error)
    proxy_obj = settings.proxy_collider
    body_obj = settings.body_object
    body_has_armature = bool(
        body_obj is not None
        and body_obj.type == "MESH"
        and any(m.type == "ARMATURE" and m.object is not None for m in body_obj.modifiers)
    )
    if proxy_obj is None or proxy_obj.type != "MESH":
        _err(
            "PROXY_MISSING",
            "Proxy Collider is missing. Generate or assign a watertight proxy mesh.",
            fix_op="nedo.fix_preflight_issue" if body_obj is not None else "",
            fix_label_key="fix_build_proxy",
        )
    else:
        b_edges, nm_edges, f_cnt = inspect_mesh_manifold(proxy_obj.data)
        if f_cnt == 0 or b_edges > 0 or nm_edges > 0:
            _err(
                "PROXY_NOT_WATERTIGHT",
                f"Proxy Collider '{proxy_obj.name}' is not watertight "
                f"(faces={f_cnt}, boundary_edges={b_edges}, non_manifold_edges={nm_edges}).",
                target=proxy_obj.name,
                fix_op="nedo.fix_preflight_issue" if body_obj is not None else "",
                fix_label_key="fix_build_proxy",
            )
        for mod in proxy_obj.modifiers:
            if mod.type == "SURFACE_DEFORM":
                if mod.target is None:
                    _err(
                        "PROXY_UNBOUND",
                        f"Proxy Collider '{proxy_obj.name}' SURFACE_DEFORM modifier '{mod.name}' "
                        "has no target object assigned.",
                        target=proxy_obj.name,
                        fix_op="nedo.fix_preflight_issue" if body_obj is not None else "",
                        fix_label_key="fix_build_proxy",
                    )
                elif not mod.is_bound:
                    _err(
                        "PROXY_UNBOUND",
                        f"Proxy Collider '{proxy_obj.name}' SURFACE_DEFORM modifier '{mod.name}' "
                        "is unbound; re-generate or re-bind proxy collider.",
                        target=proxy_obj.name,
                        fix_op="nedo.fix_preflight_issue" if body_obj is not None else "",
                        fix_label_key="fix_build_proxy",
                    )
                elif body_obj is None or mod.target != body_obj:
                    body_name = body_obj.name if body_obj is not None else "<None>"
                    _err(
                        "PROXY_TARGET_MISMATCH",
                        f"Proxy Collider '{proxy_obj.name}' SURFACE_DEFORM target "
                        f"'{mod.target.name}' != Body Object '{body_name}'; "
                        "re-generate proxy for the current body.",
                        target=proxy_obj.name,
                        fix_op="nedo.fix_preflight_issue" if body_obj is not None else "",
                        fix_label_key="fix_build_proxy",
                    )

    if body_obj is not None and body_obj.type == "MESH":
        pre_topo_body = _find_pre_armature_topology_modifiers(body_obj)
        if pre_topo_body:
            _err(
                "PRE_ARMATURE_TOPO_MOD",
                f"Body '{body_obj.name}' has topology-changing modifier(s) {pre_topo_body} "
                "placed BEFORE ARMATURE; move them after ARMATURE or apply them.",
                target=body_obj.name,
                fix_op="nedo.fix_preflight_issue",
                fix_label_key="fix_move_mod",
            )

    height_obj = body_obj if (body_obj is not None and body_obj.type == "MESH") else proxy_obj
    if height_obj is not None and height_obj.type == "MESH":
        orig_frame = int(scene.frame_current)
        orig_subframe = float(scene.frame_subframe)
        saved_mods = _disable_export_modifiers([height_obj])
        try:
            scene.frame_set(frame_start)
            depsgraph = context.evaluated_depsgraph_get()
            eval_obj = height_obj.evaluated_get(depsgraph)
            eval_mesh = eval_obj.to_mesh()
            try:
                nv = len(eval_mesh.vertices)
                if nv == 0:
                    _err("BODY_EMPTY", f"Character mesh '{height_obj.name}' has 0 vertices.", target=height_obj.name)
                else:
                    local_flat = np.empty(nv * 3, dtype=np.float32)
                    eval_mesh.vertices.foreach_get("co", local_flat)
                    local_bl = local_flat.reshape((nv, 3)).astype(np.float64)
                    mat_w = np.array(eval_obj.matrix_world, dtype=np.float64)
                    world_z = local_bl @ mat_w[2, :3] + mat_w[2, 3]
                    z_height = float(np.max(world_z) - np.min(world_z))
                    if z_height < _HEIGHT_ERR_MIN_M or z_height > _HEIGHT_ERR_MAX_M:
                        hint = ""
                        if z_height > 5.0 or z_height < _HEIGHT_ERR_MIN_M:
                            hint = " (Check mmd_tools/FBX import scale: 0.08 m vs 1.0 causes 12.5x error!)"
                        _err(
                            "BODY_SCALE_INVALID",
                            f"Character Z height on '{height_obj.name}' is {z_height:.3f} m, "
                            f"outside valid [{_HEIGHT_ERR_MIN_M:.2f}, {_HEIGHT_ERR_MAX_M:.1f}] m{hint}",
                            target=height_obj.name,
                            fix_op="nedo.fix_preflight_issue" if body_obj is not None else "",
                            fix_label_key="fix_scale" if body_obj is not None else "",
                        )
                    elif z_height < _HEIGHT_MIN_M or z_height > _HEIGHT_MAX_M:
                        _warn(
                            "BODY_SCALE_NONSTANDARD",
                            f"Character Z height on '{height_obj.name}' is {z_height:.3f} m, "
                            f"outside standard full-body [{_HEIGHT_MIN_M:.1f}, {_HEIGHT_MAX_M:.1f}] m "
                            "(normal for cropped torsos/busts, seated poses, or tall/chibi characters).",
                            target=height_obj.name,
                        )
            finally:
                eval_obj.to_mesh_clear()
        finally:
            _restore_modifiers(saved_mods)
            scene.frame_set(orig_frame, subframe=orig_subframe)

    # 3. MMD SDEF autoexec & shape-key override warnings
    if body_obj is not None and body_obj.type == "MESH":
        has_drivers = (
            body_obj.animation_data is not None and len(body_obj.animation_data.drivers) > 0
        ) or (
            body_obj.data.animation_data is not None
            and len(body_obj.data.animation_data.drivers) > 0
        )
        has_mmd_props = any(k.startswith("mmd_") for k in body_obj.keys())
        if has_drivers or has_mmd_props:
            autoexec = getattr(
                getattr(context.preferences, "filepaths", None),
                "use_scripts_auto_execute",
                True,
            )
            if not autoexec:
                _warn(
                    "MMD_AUTOEXEC_DISABLED",
                    "MMD/driver-driven body detected while 'Auto Run Python Scripts' is disabled; "
                    "enable it so SDEF/MMD drivers evaluate accurately.",
                    target=body_obj.name,
                )

        shape_keys = getattr(body_obj.data, "shape_keys", None)
        if shape_keys is not None and len(shape_keys.key_blocks) > 1 and len(settings.soft_items) > 0:
            _warn(
                "BODY_SHAPE_KEYS_OVERRIDE",
                f"Body '{body_obj.name}' has shape keys: shape keys inside the soft-body vertex group "
                "will be overridden by NeDO_SoftBody_Cache (vertices outside the group stay intact).",
                target=body_obj.name,
            )

    # 4. Cloth checks
    from .cloth_proxy import RECOVERY_OP_RESTORE_CLOTH_SOURCES, is_owned_cloth_proxy  # noqa: PLC0415
    from .i18n import tr as _tr  # noqa: PLC0415

    proxy_readonly_hint = _tr(context, "preflight_cloth_proxy_readonly_hint")
    proxy_readonly_details = {
        "recovery_op": RECOVERY_OP_RESTORE_CLOTH_SOURCES,
        "proxy_readonly": True,
    }

    for idx, item in enumerate(settings.cloth_items):
        c_obj = item.obj
        if c_obj is None or c_obj.type != "MESH":
            _err("CLOTH_MISSING", f"Cloth item #{idx + 1} has no valid MESH object assigned.")
            continue
        is_proxy_cloth = is_owned_cloth_proxy(c_obj)
        pre_topo_cloth = _find_pre_armature_topology_modifiers(c_obj)
        if pre_topo_cloth:
            _err(
                "PRE_ARMATURE_TOPO_MOD",
                f"Cloth '{c_obj.name}' has topology-changing modifier(s) {pre_topo_cloth} "
                "placed BEFORE ARMATURE; move them after ARMATURE or apply them."
                + (proxy_readonly_hint if is_proxy_cloth else ""),
                target=c_obj.name,
                fix_op="" if is_proxy_cloth else "nedo.fix_preflight_issue",
                fix_label_key="" if is_proxy_cloth else "fix_move_mod",
                details=dict(proxy_readonly_details) if is_proxy_cloth else None,
            )
        nm_edges, zero_faces, total_faces = _inspect_cloth_mesh(c_obj.data)
        if total_faces == 0:
            _err("CLOTH_EMPTY", f"Cloth '{c_obj.name}' has 0 faces.", target=c_obj.name)
        if nm_edges > 0:
            _err(
                "CLOTH_NON_MANIFOLD",
                f"Cloth '{c_obj.name}' has {nm_edges} non-manifold edge(s) (len(link_faces) > 2). "
                "Click 'Repair Non-Manifold Seams' in Cloth Garments before solving."
                + (proxy_readonly_hint if is_proxy_cloth else ""),
                target=c_obj.name,
                fix_op="" if is_proxy_cloth else "nedo.fix_preflight_issue",
                fix_label_key="" if is_proxy_cloth else "fix_repair_cloth",
                details=dict(proxy_readonly_details) if is_proxy_cloth else None,
            )
        if zero_faces > 0:
            if zero_faces == total_faces:
                _err(
                    "CLOTH_ALL_DEGENERATE",
                    f"Cloth '{c_obj.name}' has only zero-area degenerate faces ({zero_faces}).",
                    target=c_obj.name,
                )
            else:
                _warn(
                    "CLOTH_DEGENERATE_FACES",
                    f"Cloth '{c_obj.name}' has {zero_faces} zero-area face(s); sanitizer will drop them via sim_to_orig.",
                    target=c_obj.name,
                )

        if item.pin_vgroup:
            if item.pin_vgroup not in c_obj.vertex_groups:
                _err(
                    "CLOTH_PIN_MISSING",
                    f"Cloth '{c_obj.name}' pin vertex group '{item.pin_vgroup}' does not exist.",
                    target=c_obj.name,
                )
            else:
                w = _extract_vgroup_weights(c_obj, item.pin_vgroup)
                if not np.any(w > 0.0):
                    _err(
                        "CLOTH_PIN_EMPTY",
                        f"Cloth '{c_obj.name}' pin vertex group '{item.pin_vgroup}' has 0 weighted vertices.",
                        target=c_obj.name,
                    )
                elif body_has_armature:
                    cloth_has_arm = any(
                        m.type == "ARMATURE" and m.object is not None for m in c_obj.modifiers
                    )
                    if not cloth_has_arm and c_obj.parent is None:
                        _warn(
                            "CLOTH_UNRIGGED_PIN",
                            f"Cloth '{c_obj.name}' has pins ('{item.pin_vgroup}') but no ARMATURE modifier; "
                            "pinned vertices may stay frozen in world space instead of following the character."
                            + (proxy_readonly_hint if is_proxy_cloth else ""),
                            target=c_obj.name,
                            fix_op="" if is_proxy_cloth else "nedo.fix_preflight_issue",
                            fix_label_key="" if is_proxy_cloth else "fix_bind_cloth",
                            details=dict(proxy_readonly_details) if is_proxy_cloth else None,
                        )

        has_auto_disabled = any(
            (m.type == "MESH_CACHE" and m.name.startswith("NeDO_"))
            or (m.type in TOPOLOGY_CHANGING_MODIFIER_TYPES)
            for m in c_obj.modifiers
        )
        if has_auto_disabled:
            _warn(
                "CLOTH_MODIFIERS_TEMP_DISABLED",
                f"Cloth '{c_obj.name}' has existing NeDO cache or topology-changing modifiers; "
                "they will be temporarily disabled during export and restored afterward.",
                target=c_obj.name,
            )

    # 5. Soft-body cage checks
    for idx, item in enumerate(settings.soft_items):
        cage = item.cage_obj
        target = item.target_body_obj
        if cage is None or cage.type != "MESH":
            _err("SOFT_CAGE_MISSING", f"Soft item #{idx + 1} has no valid Soft Cage MESH assigned.")
        else:
            b_edges, nm_edges, f_cnt = inspect_mesh_manifold(cage.data)
            if f_cnt == 0 or b_edges > 0 or nm_edges > 0:
                _err(
                    "SOFT_CAGE_NOT_WATERTIGHT",
                    f"Soft cage '{cage.name}' must be a closed manifold mesh "
                    f"(faces={f_cnt}, boundary_edges={b_edges}, non_manifold_edges={nm_edges}).",
                    target=cage.name,
                )
            if not item.pin_vgroup or item.pin_vgroup not in cage.vertex_groups:
                _err(
                    "SOFT_PIN_MISSING",
                    f"Soft cage '{cage.name}' requires a valid pin_vgroup (got {item.pin_vgroup!r}).",
                    target=cage.name,
                )
            else:
                pin_w = _extract_vgroup_weights(cage, item.pin_vgroup)
                if not np.any(pin_w > 0.0):
                    _err(
                        "SOFT_PIN_EMPTY",
                        f"Soft cage '{cage.name}' pin_vgroup '{item.pin_vgroup}' is empty (0 weighted vertices).",
                        target=cage.name,
                    )

        if target is None or target.type != "MESH":
            _err("SOFT_TARGET_MISSING", f"Soft item #{idx + 1} has no valid Target Body MESH assigned.")
        else:
            if target != body_obj:
                pre_topo_tgt = _find_pre_armature_topology_modifiers(target)
                if pre_topo_tgt:
                    _err(
                        "PRE_ARMATURE_TOPO_MOD",
                        f"Soft target body '{target.name}' has topology-changing modifier(s) "
                        f"{pre_topo_tgt} placed BEFORE ARMATURE; move them after ARMATURE or apply them.",
                        target=target.name,
                        fix_op="nedo.fix_preflight_issue",
                        fix_label_key="fix_move_mod",
                    )
            if not item.target_vgroup or item.target_vgroup not in target.vertex_groups:
                _err(
                    "SOFT_TARGET_VG_MISSING",
                    f"Soft target body '{target.name}' requires a valid target_vgroup "
                    f"(got {item.target_vgroup!r}).",
                    target=target.name,
                )
            else:
                tgt_w = _extract_vgroup_weights(target, item.target_vgroup)
                if not np.any(tgt_w > 0.0):
                    _err(
                        "SOFT_TARGET_VG_EMPTY",
                        f"Soft target body '{target.name}' target_vgroup '{item.target_vgroup}' "
                        "is empty (0 weighted vertices).",
                        target=target.name,
                    )

    # 6. v0.6.0 checks, AMD OpenCL multi-cage compatibility, and gravity-sag estimate
    v060_errors: list[str] = []
    v060_warnings: list[str] = []
    _check_v060_settings(settings, v060_errors, v060_warnings)
    _check_gravity_sag(context, settings.soft_items, frame_start, v060_warnings)
    for msg in v060_errors:
        _err("SOLVER_SETTING_INVALID", msg)
    for msg in v060_warnings:
        _warn("SOLVER_SETTING_WARNING", msg)

    if amd_requires_per_cage(context, settings):
        _err(
            "AMD_REQUIRES_PER_CAGE",
            "AMD OpenCL Preview with >1 soft cage requires Optimizer Mode = Per-Cage (PER_CAGE).",
            fix_op="nedo.fix_preflight_issue",
            fix_label_key="fix_amd_per_cage",
        )

    has_errors = any(it.severity == "error" for it in issues)
    if deep and not has_errors and str(getattr(settings, "execution_mode", "")) == "LOCAL_SOLVE":
        from .amd_opencl_client import DEVICE, selected_local_device
        from .properties import get_addon_preferences
        if selected_local_device(get_addon_preferences(context)) == DEVICE:
            from .amd_broadphase_preflight import assess_scene_budget
            try:
                budget = assess_scene_budget(context, settings, deadline=budget_deadline, cloth_probe=cloth_probe)
            except Exception as exc:
                budget = {"state":"FAILED", "message": f"AMD budget check failed: {exc}"}
            issues.metrics["amd_broadphase"] = budget
            state = budget["state"]
            msg = str(budget.get("message") or state)
            kw = {"target":str(budget.get("target") or ""), "details":budget}
            if state == "EXCEEDED":
                _err("AMD_BROADPHASE_EXCEEDED", msg, **kw)
            elif state != "COMPLETE":
                _err("AMD_BROADPHASE_PENDING" if state=="PENDING" else "AMD_BROADPHASE_FAILED", msg, **kw)
            elif budget.get("near_limit"):
                _warn("AMD_BROADPHASE_NEAR_LIMIT", msg, **kw)
            has_errors = any(it.severity == "error" for it in issues)
    if deep:
        if has_errors:
            _warn("DEEP_SKIPPED", "Deep pre-flight skipped: fix the errors above first.")
        else:
            orig_frame = int(scene.frame_current)
            orig_subframe = float(scene.frame_subframe)
            existing_warn_msgs = [it.message for it in issues if it.severity == "warning"]
            try:
                from .deep_preflight import run_deep_preflight_scene

                try:
                    d_errors, d_warnings, _metrics = run_deep_preflight_scene(
                        context, settings, include_gravity_warnings=False
                    )
                except TypeError as exc:
                    if exc.__traceback__.tb_next is not None or (
                        "unexpected keyword argument 'include_gravity_warnings'" not in str(exc)
                    ):
                        raise
                    d_errors, d_warnings, _metrics = run_deep_preflight_scene(context, settings)
                    d_warnings = [m for m in d_warnings if m not in existing_warn_msgs]
                if isinstance(_metrics, dict) and isinstance(_metrics.get("rest_intersections"), dict):
                    issues.metrics["pair_summary"] = _metrics["rest_intersections"].get("pair_summary", {})
                    overlap = _metrics["rest_intersections"].get("initial_overlap_info") or {}
                    if overlap.get("count", 0):
                        issues.metrics["initial_overlap_info"] = overlap
                        issues.append(PreflightIssue(
                            "CLOTH_INITIAL_OVERLAP", "info",
                            f"[deep] {overlap['count']} bounded initial cloth overlap pair(s); "
                            "new intersections are not exempt.", details=overlap))
                import re as _re

                active_slots = [
                    it
                    for it in getattr(settings, "cloth_items", ())
                    if it.obj is not None and it.obj.type == "MESH" and it.obj.data is not None
                ]
                active_cloths = [it.obj for it in active_slots]
                cloth_tri_spans: list[tuple[int, int, str]] = []
                tri_cursor = 0
                for c_ob in active_cloths:
                    c_ob.data.calc_loop_triangles()
                    nt = len(c_ob.data.loop_triangles)
                    cloth_tri_spans.append((tri_cursor, tri_cursor + nt, c_ob.name))
                    tri_cursor += nt

                def _cloth_target_by_idx(msg_str: str) -> str:
                    m_idx = _re.search(r"[Cc]loth\s+(\d+)", msg_str)
                    if m_idx:
                        ci = int(m_idx.group(1))
                        if 0 <= ci < len(active_cloths):
                            return active_cloths[ci].name
                    return active_cloths[0].name if len(active_cloths) == 1 else ""

                def _cloth_target_by_face(msg_str: str) -> str:
                    m_face = _re.search(r"first cloth face\s+(\d+)", msg_str)
                    if m_face:
                        fi = int(m_face.group(1))
                        for lo_t, hi_t, cname in cloth_tri_spans:
                            if lo_t <= fi < hi_t:
                                return cname
                    return active_cloths[0].name if len(active_cloths) == 1 else ""

                owned_cloth_names = {c_ob.name for c_ob in active_cloths if is_owned_cloth_proxy(c_ob)}

                def _is_proxy_cloth_target(target_name: str) -> bool:
                    return (target_name in owned_cloth_names) if target_name else bool(owned_cloth_names)

                for m in d_errors:
                    if "Proxy vs non-soft body divergence" in m:
                        _err(
                            "PROXY_DIVERGENCE",
                            f"[deep] {m}",
                            fix_op="nedo.fix_preflight_issue",
                            fix_label_key="fix_proxy_visibility",
                        )
                    elif "pins stab into soft cage" in m:
                        tgt = _cloth_target_by_idx(m)
                        proxy_tgt = _is_proxy_cloth_target(tgt)
                        slots = [it for it in active_slots if it.obj.name == tgt]
                        auto = len(slots) == 1 and getattr(slots[0], "pin_vgroup", "") == "NeDO_AutoPin"
                        manual = {"manual_only": True,
                                  "manual_pin_group": getattr(slots[0], "pin_vgroup", "") if len(slots) == 1 else ""}
                        _err(
                            "CLOTH_PIN_STAB", f"[deep] {m}" + (proxy_readonly_hint if proxy_tgt else ""),
                            target=tgt,
                            fix_op="nedo.fix_preflight_issue" if auto and not proxy_tgt else "",
                            fix_label_key="" if proxy_tgt else ("fix_repin" if auto else "fix_manual_pin"),
                            details=dict(proxy_readonly_details) if proxy_tgt else (None if auto else manual),
                        )
                    elif "cloth triangle pair(s) intersect each other" in m:
                        summary = (_metrics.get("rest_intersections") or {}).get("pair_summary", {})
                        rows = summary.get("intra_cloth") or []
                        names = rows[0].get("names", []) if len(rows) == 1 and not summary.get("inter_cloth") else []
                        target = names[0] if len(names) == 2 and names[0] == names[1] else ""
                        if target and sum(obj.name == target for obj in active_cloths) != 1:
                            target = ""
                        readonly = bool(target) and target in owned_cloth_names
                        _err(
                            "CLOTH_SELF_INTERSECT", f"[deep] {m}" + (proxy_readonly_hint if readonly else ""),
                            target=target, fix_op="" if readonly else "nedo.fix_preflight_issue",
                            fix_label_key="" if readonly else ("fix_remove_cloth" if target else "fix_soft_only"),
                            details={"pair_summary": summary, **(proxy_readonly_details if readonly else {})},
                        )
                    elif "intersect soft cage" in m:
                        tgt = _cloth_target_by_face(m)
                        proxy_tgt = _is_proxy_cloth_target(tgt)
                        _err(
                            "CLOTH_CAGE_INTERSECT",
                            f"[deep] {m}" + (proxy_readonly_hint if proxy_tgt else ""),
                            target=tgt,
                            fix_op="" if proxy_tgt else "nedo.fix_preflight_issue",
                            fix_label_key="" if proxy_tgt else "fix_push_cloth",
                            details=dict(proxy_readonly_details) if proxy_tgt else None,
                        )
                    elif "start inside soft cage" in m:
                        tgt = _cloth_target_by_idx(m)
                        proxy_tgt = _is_proxy_cloth_target(tgt)
                        _err(
                            "CLOTH_CAGE_INTERSECT",
                            f"[deep] {m}" + (proxy_readonly_hint if proxy_tgt else ""),
                            target=tgt,
                            fix_op="" if proxy_tgt else "nedo.fix_preflight_issue",
                            fix_label_key="" if proxy_tgt else "fix_push_cloth",
                            details=dict(proxy_readonly_details) if proxy_tgt else None,
                        )
                    elif "CLOSEUP_VOLUME_NEEDS_SOFT_CAGE" in m:
                        _err(
                            "CLOSEUP_VOLUME_NEEDS_SOFT_CAGE",
                            f"[deep] {m}",
                            fix_op="nedo.fix_preflight_issue",
                            fix_label_key="fix_disable_closeup_volume",
                        )
                    elif "CLOSEUP_VOLUME_DRAFT_CONFLICT" in m:
                        _err(
                            "CLOSEUP_VOLUME_DRAFT_CONFLICT",
                            f"[deep] {m}",
                            fix_op="nedo.fix_preflight_issue",
                            fix_label_key="fix_disable_closeup_volume",
                        )
                    else:
                        _err("DEEP_PREFLIGHT_ERROR", f"[deep] {m}")
                for m in d_warnings:
                    _warn("DEEP_PREFLIGHT_WARNING", f"[deep] {m}")
            except Exception as exc:
                _err("DEEP_PREFLIGHT_FAILED", f"Deep pre-flight could not run: {type(exc).__name__}: {exc}")
            finally:
                if (scene.frame_current, scene.frame_subframe) != (orig_frame, orig_subframe):
                    scene.frame_set(orig_frame, subframe=orig_subframe)

    return _finish_preflight_issues(settings,issues)


def run_preflight_checks(
    context: bpy.types.Context,
    settings,
    *,
    deep: bool = False,
) -> tuple[bool, list[str], list[str]]:
    """Validate scene configuration before exporting to NeDO.

    Returns (ok, errors, warnings). `ok` is True iff `errors` is empty. Delegates to
    ``run_preflight_structured`` so both legacy callers and Express one-click fixes stay in sync.
    """
    issues = run_preflight_structured(context, settings, deep=deep)
    errors = [it.message for it in issues if it.severity == "error"]
    warnings = [it.message for it in issues if it.severity == "warning"]
    return len(errors) == 0, errors, warnings


def _check_gravity_sag(context, soft_items, frame_start: int, warnings: list[str]) -> None:
    items = [item for item in soft_items if item.cage_obj is not None and item.cage_obj.type == "MESH"]
    if not items:
        return
    scene = context.scene
    orig_frame = int(scene.frame_current)
    orig_subframe = float(scene.frame_subframe)
    saved = _disable_export_modifiers([item.cage_obj for item in items])
    try:
        scene.frame_set(frame_start)
        depsgraph = context.evaluated_depsgraph_get()
        for item in items:
            cage = item.cage_obj
            try:
                rest, _inverse, _faces = _eval_object_world_nedo(cage, depsgraph)
                if not len(rest):
                    continue
                depth = float(np.min(np.ptp(rest.astype(np.float64), axis=0)))
                _sag, msg = gravity_sag_warning(
                    cage.name, depth, float(item.young_modulus), float(item.density),
                    float(getattr(item, "gravity_scale", 1.0)),
                )
            except (ValueError, TypeError, ReferenceError):
                continue
            if msg:
                warnings.append(msg)
    finally:
        _restore_modifiers(saved)
        scene.frame_set(orig_frame, subframe=orig_subframe)


def _check_v060_settings(settings, errors: list[str], warnings: list[str]) -> None:
    """Validate the v0.6.0 per-item / solver fields without requiring them to exist."""
    try:
        normalize_pin_mode(getattr(settings, "pin_mode", "OFF"))
    except ValueError as exc:
        errors.append(str(exc))
    friction = getattr(settings, "post_release_friction", None) if _post_release_friction_enabled(settings) else None
    if friction is not None and not (math.isfinite(float(friction)) and float(friction) >= 0.0):
        errors.append("post_release_friction must be a finite value >= 0.")
    for idx, item in enumerate(settings.soft_items):
        gs = getattr(item, "gravity_scale", 1.0)
        if not (math.isfinite(float(gs)) and 0.0 <= float(gs) <= 1.0):
            errors.append(f"Soft item #{idx + 1} gravity_scale must be finite and in [0, 1], got {gs!r}.")
        try:
            export_v070_soft_fields(item)
        except ValueError as exc:
            errors.append(f"Soft item #{idx + 1}: {exc}")
    for idx, item in enumerate(settings.cloth_items):
        try:
            export_v060_cloth_fields(item)
        except ValueError as exc:
            errors.append(f"Cloth item #{idx + 1}: {exc}")
    cloth_items = settings.cloth_items
    if getattr(settings, "ground_enabled", False) and not any(
        getattr(getattr(item, "obj", None), "type", None) == "MESH" for item in cloth_items
    ):
        errors.append("Ground contact needs a registered cloth mesh. Disable Ground Contact for a Soft-Body Only solve.")
    stitches = getattr(settings, "cross_stitch_items", ()) or ()
    n_cloth = len(cloth_items)
    stiffnesses = set()
    for n, st in enumerate(stitches):
        a, b = int(getattr(st, "cloth_a_index", -1)), int(getattr(st, "cloth_b_index", -1))
        if a == b or not (0 <= a < n_cloth and 0 <= b < n_cloth):
            errors.append(f"Cross-stitch #{n + 1} needs two different valid cloth items (got {a} and {b}).")
            continue
        counts = []
        for idx, attr in ((a, "vgroup_a"), (b, "vgroup_b")):
            obj = cloth_items[idx].obj
            vg = str(getattr(st, attr, "") or "")
            if obj is None or obj.type != "MESH" or vg not in obj.vertex_groups:
                errors.append(f"Cross-stitch #{n + 1}: vertex group {vg!r} is missing on cloth item #{idx + 1}.")
                continue
            count = np.count_nonzero(_extract_vgroup_weights(obj, vg) > 0.0)
            if count == 0:
                errors.append(f"Cross-stitch #{n + 1}: vertex group {vg!r} on '{obj.name}' is empty (0 positive-weight vertices).")
            counts.append(count)
        if len(counts) == 2 and all(counts) and counts[0] != counts[1]:
            errors.append(
                f"Cross-stitch #{n + 1} needs equal positive-weight vertex counts (got {counts[0]} and {counts[1]})."
            )
        try:
            stiffness = _finite_float(getattr(st, "stiffness", _DEFAULT_CROSS_STITCH_STIFFNESS), "stiffness", positive=True)
        except ValueError as exc:
            errors.append(f"Cross-stitch #{n + 1}: {exc}")
        else:
            if len(counts) == 2 and counts[0] == counts[1] > 0:
                stiffnesses.add(stiffness)

    try:
        has_seam = any(_has_seam_config(c) for c in cloth_items)
    except ValueError as exc:
        errors.append(str(exc))
        has_seam = False
    seam_stiffness = None
    if has_seam:
        try:
            seam_stiffness = _finite_float(
                getattr(settings, "stitch_stiffness", 1000.0),
                "stitch_stiffness",
                positive=True,
            )
            if seam_stiffness < 1:
                raise ValueError("stitch_stiffness must be finite and >= 1")
        except ValueError as exc:
            errors.append(str(exc))

    if (
        stiffnesses
        and seam_stiffness is not None
        and any(getattr(c, "seam_group_a", "") and getattr(c, "seam_group_b", "") for c in cloth_items)
    ):
        stiffnesses.add(seam_stiffness)
    if len(stiffnesses) > 1:
        warnings.append(
            "Mixed stitch stiffness values are configured. StitchEnergy uses a single stiffness "
            "equal to the maximum across active cross-stitch and seam groups."
        )

    release_frame = getattr(settings, "post_release_frame", -1)
    if friction is not None and (release_frame is None or int(release_frame) < 0):
        events = (
            *(getattr(c, "pin_release_frame", None) for c in cloth_items),
            *(getattr(c, "seam_open_frame", None) for c in cloth_items),
            *(getattr(st, "break_frame", None) for st in stitches),
        )
        if not any(frame is not None and int(frame) >= 0 for frame in events):
            warnings.append(
                "Post-release friction will never trigger without a pin release, seam opening, "
                "cross-stitch break, or explicit post_release_frame."
            )


# ---------------------------------------------------------------------------
# Job bundle exporter
# ---------------------------------------------------------------------------


def _job_normalization_mode(settings, frozen_normalization_mode: str | None = None) -> str:
    selected = settings.normalization_mode if frozen_normalization_mode is None else frozen_normalization_mode
    mode = str(selected).lower()
    if mode not in {"dual_domain", "unified", "per_cage"}:
        raise ValueError(f"Unsupported optimizer mode: {mode}")
    return mode


def _skin_patch_topology(triangles, active):
    """Compact the triangles touching a soft group, keeping the fixed one-ring."""
    faces = triangles[active[triangles].any(axis=1)]
    owned = np.flatnonzero(active)
    rim = np.unique(faces[~active[faces]])
    indices = np.empty(len(active), dtype=np.int32)
    indices[owned] = np.arange(len(owned))
    indices[rim] = len(owned) + np.arange(len(rim))
    return indices[faces], rim


def _read_mesh_local_coords(mesh: bpy.types.Mesh) -> np.ndarray:
    """Read bind-pose local vertex coordinates ``(N, 3)`` from a Blender mesh."""
    nv = len(mesh.vertices)
    flat = np.empty(nv * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", flat)
    return flat.reshape((nv, 3))


def _kabsch_rotation(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Compute proper orthogonal rotation ``R`` (``det=+1``) with ``dst_c ~= src_c @ R.T``.

    Falls back to identity when input is degenerate (<3 verts, non-finite, zero-scale, or collinear).
    """
    eye = np.eye(3, dtype=np.float64)
    src_arr = np.asarray(src, dtype=np.float64)
    dst_arr = np.asarray(dst, dtype=np.float64)
    if (
        src_arr.ndim != 2
        or dst_arr.ndim != 2
        or src_arr.shape != dst_arr.shape
        or src_arr.shape[1] != 3
        or src_arr.shape[0] < 3
        or not np.isfinite(src_arr).all()
        or not np.isfinite(dst_arr).all()
    ):
        return eye
    src_c = src_arr - src_arr.mean(axis=0)
    dst_c = dst_arr - dst_arr.mean(axis=0)
    if np.allclose(src_c, dst_c, rtol=0.0, atol=1e-12):
        return eye
    src_scale = float(np.linalg.norm(src_c))
    dst_scale = float(np.linalg.norm(dst_c))
    if src_scale <= 1e-12 or dst_scale <= 1e-12:
        return eye
    src_n = src_c / src_scale
    dst_n = dst_c / dst_scale
    _, s_src, _ = np.linalg.svd(src_n, full_matrices=False)
    _, s_dst, _ = np.linalg.svd(dst_n, full_matrices=False)
    if s_src[0] <= 1e-12 or s_src[1] <= 1e-6 * s_src[0]:
        return eye
    if s_dst[0] <= 1e-12 or s_dst[1] <= 1e-6 * s_dst[0]:
        return eye
    u, s_cov, vt = np.linalg.svd(src_n.T @ dst_n)
    if s_cov[0] <= 1e-12 or s_cov[1] <= 1e-6 * s_cov[0]:
        return eye
    rot = vt.T @ u.T
    if np.linalg.det(rot) < 0.0:
        u[:, -1] = -u[:, -1]
        rot = vt.T @ u.T
    if not np.isfinite(rot).all():
        return eye
    return rot


def _skin_patch_outward_axis_bl(
    bind_axis_local: np.ndarray,
    bind_local_active: np.ndarray,
    eval_world_nedo_active: np.ndarray,
    inv_world_bl: np.ndarray,
) -> np.ndarray:
    """Rotate bind-pose body-local outward axis to evaluated pose and return Blender world vector."""
    axis_local = np.asarray(bind_axis_local, dtype=np.float64)
    inv_m3 = np.asarray(inv_world_bl[:3, :3], dtype=np.float64)
    if axis_local.shape != (3,) or not np.isfinite(axis_local).all():
        return np.linalg.solve(inv_m3, axis_local)
    eval_world_bl = nedo_to_bl(eval_world_nedo_active).astype(np.float64)
    if (
        eval_world_bl.ndim == 2
        and eval_world_bl.shape[1] == 3
        and eval_world_bl.shape[0] >= 3
        and np.isfinite(eval_world_bl).all()
    ):
        eval_local_c = (eval_world_bl - eval_world_bl.mean(axis=0)) @ inv_m3.T
        rot_local = _kabsch_rotation(bind_local_active, eval_local_c)
        if not np.array_equal(rot_local, np.eye(3, dtype=np.float64)):
            axis_local = rot_local @ axis_local
    return np.linalg.solve(inv_m3, axis_local)


def export_job_bundle(
    context: bpy.types.Context,
    settings,
    sync_dir: str | Path,
    *,
    frozen_normalization_mode: str | None = None,
) -> tuple[str, Path]:
    """Export animated proxy collider, cloth garments, and soft cages to inbox/<job_id>/."""
    from .cloth_proxy import assert_owned_solver_receipts
    assert_owned_solver_receipts(context, settings)  # also protects direct API export
    scene = context.scene
    frame_start = int(settings.frame_start)
    frame_end = int(settings.frame_end)
    if frame_end < frame_start:
        raise ValueError(f"Invalid frame range: {frame_start}..{frame_end}")
    from .preroll import PoseRamp, count, mark_timeline
    k_pre = count(getattr(settings, "preroll_frames", 0))
    num_frames = frame_end - frame_start + 1 + k_pre

    proxy_obj = settings.proxy_collider
    if proxy_obj is None or proxy_obj.type != "MESH":
        raise ValueError("settings.proxy_collider must be assigned before exporting.")

    cloth_items = list(settings.cloth_items)
    soft_items = list(settings.soft_items)
    if not cloth_items and not soft_items:
        raise ValueError("At least one cloth item or soft-body item is required to export.")

    closeup_bulk_pa = _active_closeup_volume_bulk_pa(settings)
    if closeup_bulk_pa > 0.0:
        if not _has_valid_soft_cage(settings):
            raise ValueError(
                "CLOSEUP_VOLUME_NEEDS_SOFT_CAGE: closeup_volume_bulk_pa > 0 requires at least one valid "
                "soft-body cage. Disable Offline Volume Bulk (set closeup_volume_bulk_pa = 0) or add a "
                "soft-body cage before exporting."
            )
        if bool(getattr(settings, "draft_mode", False)):
            raise ValueError(
                "CLOSEUP_VOLUME_DRAFT_CONFLICT: closeup_volume_bulk_pa > 0 cannot be combined with "
                "draft_mode=True. Disable Offline Volume Bulk (set closeup_volume_bulk_pa = 0) or turn "
                "off Draft Mode before exporting."
            )

    sync_root = Path(bpy.path.abspath(str(sync_dir))).resolve()
    job_id = uuid.uuid4().hex
    inbox_job_dir = sync_root / "inbox" / job_id
    inbox_job_dir.mkdir(parents=True, exist_ok=True)

    # Collect objects whose NeDO caches and post-ARMATURE topology modifiers must be disabled
    objects_to_sanitize: list[bpy.types.Object] = [proxy_obj]
    if settings.body_object is not None:
        objects_to_sanitize.append(settings.body_object)
    for mod in proxy_obj.modifiers:
        if mod.type == "SURFACE_DEFORM" and mod.target is not None:
            objects_to_sanitize.append(mod.target)
    for item in cloth_items:
        if item.obj is None or item.obj.type != "MESH":
            raise ValueError("All cloth_items must reference valid MESH objects.")
        objects_to_sanitize.append(item.obj)
    for item in soft_items:
        if item.cage_obj is None or item.cage_obj.type != "MESH":
            raise ValueError("All soft_items must reference valid Soft Cage MESH objects.")
        if item.target_body_obj is None or item.target_body_obj.type != "MESH":
            raise ValueError("All soft_items must reference valid Target Body MESH objects.")
        objects_to_sanitize.append(item.cage_obj)
        objects_to_sanitize.append(item.target_body_obj)

    ensure_object_mode(context, objects_to_sanitize)
    orig_frame = int(scene.frame_current)
    orig_subframe = float(scene.frame_subframe)
    saved_modifiers = _disable_export_modifiers(objects_to_sanitize)
    sparse = None
    ramp = PoseRamp(context) if k_pre else None
    try:
        fps = float(scene.render.fps) / float(scene.render.fps_base or 1.0)

        # Evaluate frame_start first to determine shapes and rest topology
        scene.frame_set(frame_start)
        if ramp is not None:
            ramp.open(objects_to_sanitize)
        depsgraph = context.evaluated_depsgraph_get()

        body_v0, _body_inv0, body_faces = _eval_object_world_nedo(
            proxy_obj, depsgraph, require_orig_vert_count=False, extract_tris=True
        )
        assert body_faces is not None
        nb = body_v0.shape[0]
        body_frames = np.empty((num_frames, nb, 3), dtype=np.float32)
        body_frames[0] = body_v0

        arrays: dict[str, np.ndarray] = {
            "body_faces": body_faces.astype(np.int32),
        }

        cloth_configs: list[dict[str, object]] = []
        cloth_frame_buffers: list[tuple[np.ndarray, np.ndarray]] = []
        for k, item in enumerate(cloth_items):
            c_obj = item.obj
            c_v0, c_inv0, c_faces = _eval_object_world_nedo(
                c_obj, depsgraph, require_orig_vert_count=True, extract_tris=True
            )
            assert c_faces is not None
            nc = c_v0.shape[0]
            c_frames = np.empty((num_frames, nc, 3), dtype=np.float32)
            c_invs = np.empty((num_frames, 4, 4), dtype=np.float32)
            c_frames[0] = c_v0
            c_invs[0] = c_inv0
            pin_mask = (
                _extract_vgroup_weights(c_obj, item.pin_vgroup) > 0.0
                if item.pin_vgroup
                else np.zeros(nc, dtype=bool)
            )
            arrays[f"cloth_{k}_rest"] = c_v0.copy()
            arrays[f"cloth_{k}_faces"] = c_faces.astype(np.int32)
            arrays[f"cloth_{k}_pin_mask"] = pin_mask.astype(bool)
            cloth_frame_buffers.append((c_frames, c_invs))
            cloth_configs.append(
                {
                    "index": k,
                    "name": c_obj.name,
                    "output_pc2": f"cloth_{k}.pc2",
                    "preset": str(item.preset),
                    "density": float(item.density),
                    "stretch_scale": float(item.stretch_scale),
                    "bending_ke": float(item.bending_ke),
                    "pin_vgroup": str(item.pin_vgroup or ""),
                    "pin_release_frame": pin_release_frame_to_job(
                        getattr(item, "pin_release_frame", -1), frame_start
                    ),
                    "num_vertices": int(nc),
                    "num_faces": int(c_faces.shape[0]),
                    **export_v060_cloth_fields(item),
                    **export_cloth_controls(item, c_obj, k, arrays, frame_start, num_frames),
                }
            )

        soft_configs: list[dict[str, object]] = []
        if soft_items and getattr(settings, "sparse_target_transfer", False):
            from .sparse_transport import SparseExport
            sparse = SparseExport(job_id, sync_root, frame_start - k_pre, frame_end)
        # Gather all regions before allocating per-target animation buffers.
        unique_target_buffers: list[tuple[int, bpy.types.Object, np.ndarray, np.ndarray]] = []
        target_slots: dict[int, list[int]] = {}
        skin_rims: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
        min_normal_offset = float(settings.body_contact_radius) + 0.0015
        for j, item in enumerate(soft_items):
            cage_obj = item.cage_obj
            tgt_obj = item.target_body_obj

            cage_v0, _cage_inv0, cage_faces = _eval_object_world_nedo(
                cage_obj, depsgraph, require_orig_vert_count=True, extract_tris=True
            )
            assert cage_faces is not None
            ns = cage_v0.shape[0]
            nt = len(tgt_obj.data.vertices)
            pin_mask = _extract_vgroup_weights(cage_obj, item.pin_vgroup) > 0.0
            if not np.any(pin_mask):
                raise ValueError(
                    f"Soft cage '{cage_obj.name}' pin_vgroup '{item.pin_vgroup}' has 0 weighted vertices."
                )
            tgt_weights = _extract_vgroup_weights(tgt_obj, item.target_vgroup)
            if not np.any(tgt_weights > 0.0):
                raise ValueError(
                    f"Soft target body '{tgt_obj.name}' target_vgroup '{item.target_vgroup}' "
                    "has 0 weighted vertices."
                )

            slots = target_slots.setdefault(tgt_obj.as_pointer(), [])
            slots.append(j)
            ref_j = slots[0]

            arrays[f"soft_{j}_cage_rest"] = cage_v0.copy()
            arrays[f"soft_{j}_cage_faces"] = cage_faces.astype(np.int32)
            arrays[f"soft_{j}_pin_mask"] = pin_mask.astype(bool)
            arrays[f"soft_{j}_target_weights"] = tgt_weights.astype(np.float32)
            s_cfg_entry: dict[str, object] = {
                "index": j,
                "cage_name": cage_obj.name,
                "target_body_name": tgt_obj.name,
                "target_vgroup": str(item.target_vgroup),
                "pin_vgroup": str(item.pin_vgroup),
                "output_pc2": f"soft_{j}_body.pc2",
                "preset": str(item.preset),
                "young_modulus": float(item.young_modulus),
                "density": float(item.density),
                "min_normal_offset": float(min_normal_offset),
                "num_cage_vertices": int(ns),
                "num_cage_faces": int(cage_faces.shape[0]),
                "num_target_vertices": int(nt),
            }
            s_cfg_entry.update(export_v060_soft_fields(item))
            s_cfg_entry.update(export_v070_soft_fields(item, body_obj=tgt_obj, depsgraph=depsgraph))
            if ref_j != j:
                s_cfg_entry["target_frames_ref"] = int(ref_j)
            soft_configs.append(s_cfg_entry)

        for slots in target_slots.values():
            ref_j = slots[0]
            tgt_obj = soft_items[ref_j].target_body_obj
            undercuts = [j for j in slots if soft_items[j].cage_obj.get("nedo_undercut")]
            tgt_v0, tgt_inv0, triangles = _eval_object_world_nedo(
                tgt_obj, depsgraph, require_orig_vert_count=True, extract_tris=bool(undercuts)
            )
            # Carry just the adjacent fixed samples. Sparse transfers have no
            # other representation of these boundary conditions.
            bind_local_bl = _read_mesh_local_coords(tgt_obj.data) if undercuts else None
            for j in undercuts:
                key = f"soft_{j}_skin_"
                active = arrays[f"soft_{j}_target_weights"] > 0
                faces, rim = _skin_patch_topology(triangles, active)
                if not len(faces):
                    continue
                assert bind_local_bl is not None
                axis_bl = _skin_patch_outward_axis_bl(
                    soft_items[j].cage_obj["nedo_outward_dir"],
                    bind_local_bl[active],
                    tgt_v0[active],
                    tgt_inv0,
                )
                arrays[key + "axis"] = bl_to_nedo(axis_bl)
                arrays[key + "triangles"] = faces
                fixed = np.empty((num_frames, len(rim), 3), dtype=np.float32)
                fixed[0] = tgt_v0[rim]
                arrays[key + "rim"] = fixed
                skin_rims.setdefault(ref_j, []).append((rim, fixed))
            nt = len(tgt_v0)
            if sparse is not None:
                nt = sparse.add_target(ref_j, tgt_obj, slots, soft_configs, arrays)
                tgt_v0 = sparse.append(ref_j, tgt_v0, tgt_inv0)
            tgt_frames = np.empty((num_frames, nt, 3), dtype=np.float32)
            tgt_invs = np.empty((num_frames, 4, 4), dtype=np.float32)
            tgt_frames[0] = tgt_v0
            tgt_invs[0] = tgt_inv0
            unique_target_buffers.append((ref_j, tgt_obj, tgt_frames, tgt_invs))

        # Evaluate remaining frames frame_start + 1 .. frame_end
        for t in range(1, num_frames):
            if ramp is not None and t < k_pre:
                ramp.set_sample(t, k_pre)
            else:
                if ramp is not None:
                    ramp.close()
                    ramp = None
                scene.frame_set(frame_start + t - k_pre)
            depsgraph = context.evaluated_depsgraph_get()

            bv, _, _ = _eval_object_world_nedo(
                proxy_obj, depsgraph, require_orig_vert_count=False, extract_tris=False
            )
            if bv.shape[0] != nb:
                raise RuntimeError(
                    f"Proxy collider '{proxy_obj.name}' vertex count changed at frame "
                    f"{frame_start + t}: expected {nb}, got {bv.shape[0]}."
                )
            body_frames[t] = bv

            for k, item in enumerate(cloth_items):
                cv, cinv, _ = _eval_object_world_nedo(
                    item.obj, depsgraph, require_orig_vert_count=True, extract_tris=False
                )
                c_frames, c_invs = cloth_frame_buffers[k]
                c_frames[t] = cv
                c_invs[t] = cinv

            # Evaluate each unique target body once per frame!
            for _ref_j, tgt_obj, tgt_frames, tgt_invs in unique_target_buffers:
                tv, tinv, _ = _eval_object_world_nedo(
                    tgt_obj, depsgraph, require_orig_vert_count=True, extract_tris=False
                )
                tgt_frames[t] = sparse.append(_ref_j, tv, tinv) if sparse is not None else tv
                tgt_invs[t] = tinv
                for rim, fixed in skin_rims.get(_ref_j, ()):
                    fixed[t] = tv[rim]

        arrays["body_frames"] = body_frames
        for k, (c_frames, c_invs) in enumerate(cloth_frame_buffers):
            arrays[f"cloth_{k}_frames"] = c_frames
            arrays[f"cloth_{k}_inv_world"] = c_invs
        for ref_j, _tgt_obj, tgt_frames, tgt_invs in unique_target_buffers:
            arrays[f"soft_{ref_j}_target_frames"] = tgt_frames
            arrays[f"soft_{ref_j}_target_inv_world"] = tgt_invs

        # The explicit AMD submission captures this before sampling frames.
        # No permission bit goes into the job: only the existing mode field.
        norm_mode = _job_normalization_mode(settings, frozen_normalization_mode)
        config = {
            "schema_version": 1,
            "job_id": job_id,
            "fps": float(fps),
            "frame_start": frame_start,
            "frame_end": frame_end,
            "num_frames": num_frames,
            "solver": {
                "substeps": int(settings.substeps),
                "pre_roll_seconds": float(settings.pre_roll_seconds),
                "iterations": int(settings.iterations),
                "normalization_mode": norm_mode,
                "fixed_baseline": bool(getattr(settings, "fixed_baseline", False)),
                "cage_diagnostics": bool(getattr(settings, "cage_diagnostics", False)),
                "relative_damping": bool(getattr(settings, "relative_damping", False)),
                "short_tet_contact_filter": bool(getattr(settings, "short_tet_contact_filter", False)),
                "global_friction": float(settings.global_friction),
                "global_poisson": float(settings.global_poisson),
                "damping_rate": float(getattr(settings, "global_damping_rate", 1.5)),
                "soft_damping": float(getattr(settings, "global_soft_damping", 10.0)),
                "body_contact_radius": float(settings.body_contact_radius),
                "cloth_contact_radius": float(settings.cloth_contact_radius),
                **export_v060_solver_fields(settings, frame_start),
                **export_solver_controls(settings),
            },
            "body": {
                "object_name": proxy_obj.name,
                "source_body_name": (
                    settings.body_object.name if settings.body_object is not None else proxy_obj.name
                ),
                "num_vertices": int(nb),
                "num_faces": int(body_faces.shape[0]),
            },
            "cloths": cloth_configs,
            "softs": soft_configs,
            "cross_stitches": export_cross_stitches(settings, cloth_items, arrays, frame_start),
        }

        mark_timeline(config, k_pre)
        if config["solver"]["pin_mode"] != "off" or config["solver"]["cage_diagnostics"]:
            from .proxy_motion import audit_proxy_motion
            config["body"]["motion_audit"] = audit_proxy_motion(body_frames, body_faces, frame_start - k_pre)
        if sparse is not None:
            config["sparse_targets"] = sparse.finish(arrays, cloth_configs)
        payload = ["job.npz"]
        prior = getattr(settings, "fixed_baseline_path", "")
        if config["solver"]["fixed_baseline"] and prior:
            src = Path(bpy.path.abspath(prior)).resolve()
            if not src.is_file() or src.stat().st_size > 512_000_000 or not zipfile.is_zipfile(src):
                raise ValueError("Select a valid fixed_baseline.zip generated by a previous solve")
            with zipfile.ZipFile(src) as zf:
                names = zf.namelist()
                if not names or any(not re.fullmatch(r"[a-f0-9]{64}\.(mesh|order)\.npz", n) for n in names):
                    raise ValueError("Unexpected files in fixed baseline archive")
            dest = inbox_job_dir / "fixed_baseline.zip"
            shutil.copyfile(src, dest)
            config["fixed_baseline_sha256"] = sha256_file(dest)
            payload.append(dest.name)
        if getattr(settings, "initial_overlap_exemption", False) is True:
            from .deep_preflight import write_initial_overlap_receipt
            write_initial_overlap_receipt(arrays, config)
        save_job_npz(inbox_job_dir / "job.npz", arrays, config)
        write_manifest(inbox_job_dir, payload, job_id=job_id, version=1)

        # Two-phase commit: ready.flag MUST be written LAST
        ready_path = inbox_job_dir / "ready.flag"
        with open(ready_path, "w", encoding="utf-8") as f:
            f.write(f"{job_id}\n")
            f.flush()
            os.fsync(f.fileno())

        return job_id, inbox_job_dir
    finally:
        if ramp is not None:
            ramp.close()
        _restore_modifiers(saved_modifiers)
        scene.frame_set(orig_frame, subframe=orig_subframe)
        if sparse is not None:
            sparse.close()
