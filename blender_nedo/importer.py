# SPDX-License-Identifier: Apache-2.0
"""Verified PC2 result importer and Blender 4.2+ / 5.x MESH_CACHE modifier binder."""

from __future__ import annotations

from pathlib import Path
import hashlib
import json
import math
import os
import shutil
import struct
import tempfile
import uuid

import bpy
import numpy as np

from .exporter import (
    TOPOLOGY_CHANGING_MODIFIER_TYPES,
    validate_job_id,
    validate_safe_relpath,
    verify_manifest,
)
from .private_paths import resolve_private_subdir
from .proxy_collider import ensure_object_mode
from .safe_npz import (
    DEFAULT_JOB_MAX_BYTES,
    DEFAULT_JOB_MAX_MEMBERS,
    DEFAULT_MAX_META_JSON_BYTES,
    open_safe_npz,
)


PC2_MAGIC = b"POINTCACHE2\x00"
PC2_HEADER_STRUCT = struct.Struct("<12siiffi")
PC2_HEADER_SIZE = PC2_HEADER_STRUCT.size  # 32 bytes
RESULT_REPORTS = {"run_identity.json", "cage_diagnostics.json", "dynamic_pins.json", "fixed_baseline.zip"}


def read_pc2_header(path: str | Path) -> dict[str, object]:
    """Read and strictly validate a Point Cache 2 (.pc2) file header and byte length."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"PC2 file not found: {p}")

    file_size = int(p.stat().st_size)
    if file_size < PC2_HEADER_SIZE:
        raise ValueError(f"PC2 file too small ({file_size} bytes): {p}")

    with open(p, "rb") as f:
        header_bytes = f.read(PC2_HEADER_SIZE)

    magic, version, num_points, start_frame, sample_rate, num_samples = PC2_HEADER_STRUCT.unpack(
        header_bytes
    )
    if magic != PC2_MAGIC:
        raise ValueError(f"Invalid PC2 magic {magic!r} in {p}")
    if version != 1:
        raise ValueError(f"Unsupported PC2 version {version} in {p}")
    if num_points <= 0 or num_samples <= 0:
        raise ValueError(
            f"Invalid PC2 dimensions (num_points={num_points}, num_samples={num_samples}) in {p}"
        )
    if not np.isfinite(start_frame) or not np.isfinite(sample_rate) or sample_rate <= 0.0:
        raise ValueError(
            f"Invalid PC2 timing (start_frame={start_frame}, sample_rate={sample_rate}) in {p}"
        )

    expected_size = PC2_HEADER_SIZE + int(num_points) * int(num_samples) * 3 * 4
    if file_size != expected_size:
        raise ValueError(
            f"PC2 byte size mismatch in {p}: expected {expected_size}, got {file_size}"
        )

    return {
        "file_version": int(version),
        "num_points": int(num_points),
        "start_frame": float(start_frame),
        "sample_rate": float(sample_rate),
        "num_samples": int(num_samples),
    }


def read_pc2(path: str | Path) -> tuple[dict[str, object], np.ndarray]:
    """Read and validate a full .pc2 file -> (header_dict, float32[T, N, 3])."""
    p = Path(path)
    header = read_pc2_header(p)
    num_samples = int(header["num_samples"])
    num_points = int(header["num_points"])
    with open(p, "rb") as f:
        f.seek(PC2_HEADER_SIZE)
        raw = f.read()
    frames = np.frombuffer(raw, dtype="<f4").reshape((num_samples, num_points, 3)).copy()
    if not np.all(np.isfinite(frames)):
        raise ValueError(f"PC2 file contains NaN/Inf coordinates: {p}")
    return header, frames


def _local_cache_candidate(settings, outbox_job_dir: Path) -> Path:
    """Compute the cache destination lexically, without following filesystem links."""
    raw = (getattr(settings, "cache_dir", "") or "//nedo_cache").strip()
    if raw.startswith("//") and not bpy.data.filepath:
        rel_suffix = raw[2:].lstrip("/\\") or "nedo_cache"
        # Place adjacent to sync root if outbox_job_dir lives inside <sync>/outbox/<id>, else private cache
        if outbox_job_dir.parent.name == "outbox":
            return outbox_job_dir.parent.parent / rel_suffix
        return resolve_private_subdir(rel_suffix)
    return Path(bpy.path.abspath(raw))


def _resolve_local_cache_root(settings, outbox_job_dir: Path) -> Path:
    """Historical resolver for ordinary CPU/CUDA/GPUDock imports."""
    return _local_cache_candidate(settings, outbox_job_dir).resolve()


def _move_modifier_to_index(
    context: bpy.types.Context,
    obj: bpy.types.Object,
    mod_name: str,
    target_index: int,
) -> None:
    """Move a modifier to target_index cleanly in headless and GUI contexts."""
    total = len(obj.modifiers)
    if total <= 1:
        return
    clamped = max(0, min(int(target_index), total - 1))
    current_idx = next((i for i, m in enumerate(obj.modifiers) if m.name == mod_name), -1)
    if current_idx < 0 or current_idx == clamped:
        return
    with context.temp_override(
        object=obj,
        active_object=obj,
        selected_objects=[obj],
        selected_editable_objects=[obj],
    ):
        bpy.ops.object.modifier_move_to_index(modifier=mod_name, index=clamped)


def _configure_mesh_cache_modifier(
    context: bpy.types.Context,
    obj: bpy.types.Object,
    mod_name: str,
    pc2_path: Path,
    frame_start: float,
    *,
    vertex_group: str = "",
    factor: float = 1.0,
    place_after_armature: bool = False,
    soft_slot_offset: int = 0,
) -> bpy.types.Modifier:
    """Create or update a MESH_CACHE modifier with verified Blender 4.2–5.4 identity settings."""
    mod = obj.modifiers.get(mod_name)
    if mod is not None and mod.type != "MESH_CACHE":
        obj.modifiers.remove(mod)
        mod = None
    if mod is None:
        mod = obj.modifiers.new(mod_name, "MESH_CACHE")

    # Keep modifier inactive while repositioning so Blender never evaluates it
    # after a topology-changing modifier (e.g. SOLIDIFY/SUBSURF) before moving.
    mod.show_viewport = False
    mod.show_render = False

    # Position modifier cleanly in stack BEFORE activating cache evaluation:
    # `exporter.py` evaluates target/cloth AFTER all deform modifiers (including ARMATURE
    # and CORRECTIVE_SMOOTH) and BEFORE post-ARMATURE topology modifiers (SOLIDIFY/SUBSURF/
    # MULTIRES/NODES/BOOLEAN/...). Place MESH_CACHE strictly at that exact boundary so
    # post-Armature CORRECTIVE_SMOOTH never double-smooths cached soft regions.
    last_armature_idx = max(
        (i for i, m in enumerate(obj.modifiers) if m.type == "ARMATURE"), default=-1
    )
    first_topo_idx = next(
        (
            i
            for i, m in enumerate(obj.modifiers)
            if m.type in TOPOLOGY_CHANGING_MODIFIER_TYPES and i > last_armature_idx
        ),
        None,
    )

    cur_idx = next(i for i, m in enumerate(obj.modifiers) if m.name == mod.name)
    if first_topo_idx is not None:
        desired_idx = first_topo_idx if cur_idx > first_topo_idx else max(0, first_topo_idx - 1)
    else:
        desired_idx = len(obj.modifiers) - 1
    _move_modifier_to_index(context, obj, mod.name, desired_idx)

    # Verified Blender 4.2–5.4 identity PC2 MESH_CACHE settings (zero double rotation)
    mod.cache_format = "PC2"
    mod.filepath = str(pc2_path)
    mod.deform_mode = "OVERWRITE"
    mod.interpolation = "LINEAR"
    mod.time_mode = "FRAME"
    mod.play_mode = "SCENE"
    mod.forward_axis = "POS_Y"
    mod.up_axis = "POS_Z"
    mod.flip_axis = (False, False, False)
    mod.frame_start = float(frame_start)
    mod.frame_scale = 1.0
    mod.vertex_group = str(vertex_group or "")
    mod.factor = max(0.0, min(1.0, float(factor)))
    mod.show_viewport = True
    mod.show_render = True

    return mod


def attach_pc2_mesh_cache(
    context: bpy.types.Context,
    obj: bpy.types.Object,
    pc2_path: str | Path,
    *,
    mod_name: str = "NeDO_Cloth_Cache",
    frame_start: float = 1.0,
    vertex_group: str = "",
    factor: float = 1.0,
) -> bpy.types.Modifier:
    """Bind a verified-layout PC2 file to ``obj`` with the standard NeDO MESH_CACHE settings.

    Public reuse point of the importer's modifier binder (stack placement after ARMATURE and
    before post-armature topology modifiers, identity axes, ``OVERWRITE``). The PC2 point count
    must equal the object's vertex count. Also used by the thin-layer follower bake.
    """
    if obj is None or obj.type != "MESH":
        raise ValueError("attach_pc2_mesh_cache requires a MESH object.")
    header = read_pc2_header(pc2_path)
    if int(header["num_points"]) != len(obj.data.vertices):
        raise ValueError(
            f"PC2 vertex count mismatch for '{obj.name}': PC2 has {header['num_points']}, "
            f"Blender mesh has {len(obj.data.vertices)}."
        )
    ensure_object_mode(context, [obj])
    return _configure_mesh_cache_modifier(
        context,
        obj,
        mod_name,
        Path(pc2_path),
        frame_start=float(frame_start),
        vertex_group=vertex_group,
        factor=factor,
    )


def attach_thin_follower_pc2(scene, body_obj, garment_obj, out_pc2_path, **kwargs) -> dict:
    """Bake and attach a thin-layer soft follower cache (see ``garment_transfer``).

    Keyword arguments are forwarded unchanged, including ``midline_x`` (``None`` = auto-centred on the
    rest body's X extent) and ``outer_ribbon_obj`` (its own ``NeDO_*`` cache stays enabled).
    """
    from .garment_transfer import attach_thin_follower_pc2 as _impl

    return _impl(scene, body_obj, garment_obj, out_pc2_path, **kwargs)


def upsample_ribbon_sim_to_pc2(
    sim_pc2_path: str | Path,
    out_pc2_path: str | Path,
    comps,
    nr_sim: int,
    nw_sim: int,
    nr_dst: int,
    nw_dst: int,
    row_ids,
    col_ids,
) -> dict[str, object]:
    """Read a subsampled sim-proxy PC2, C2-upsample it to the dense ribbon grid and write the PC2."""
    from .garment_transfer import upsample_grid_pc2, write_pc2

    header, frames = read_pc2(sim_pc2_path)
    dense = upsample_grid_pc2(frames, comps, nr_sim, nw_sim, nr_dst, nw_dst, row_ids, col_ids)
    write_pc2(
        out_pc2_path,
        dense,
        start_frame=float(header["start_frame"]),
        sample_rate=float(header["sample_rate"]),
    )
    return {"num_points": int(dense.shape[1]), "num_samples": int(dense.shape[0]), "path": str(out_pc2_path)}


def _bounded_pc2_header(path: Path) -> dict[str, object]:
    """Validate all coordinate words with bounded memory on the strict local route."""
    header = read_pc2_header(path)
    with path.open("rb") as f:
        f.seek(PC2_HEADER_SIZE)
        while raw := f.read(1 << 20):
            if len(raw) % 4 or not np.isfinite(np.frombuffer(raw, dtype="<f4")).all():
                raise ValueError("AMD PC2 has invalid coordinate words: " + path.name)
    return header


def _copy_and_verify_outbox_locally(
    outbox_dir: Path,
    cache_root: Path,
    settings=None,
    *,
    expected_manifest_sha256: str | None = None,
    locked_amd_destination: bool = False,
) -> tuple[dict, Path, dict[str, Path], dict[str, dict[str, object]]]:
    """Copy manifest + listed files to local cache FIRST, then verify SHA-256 & PC2 locally.

    Eliminates TOCTOU races where remote/Drive files change between verification and copy/read.
    """
    if locked_amd_destination:
        from .amd_rebind import _dir as _amd_dir, _file as _amd_file, _json as _amd_json, _small as _amd_small
        outbox_dir = _amd_dir(outbox_dir)
        cache_root = _amd_dir(cache_root, allow_missing=True)
        src_manifest_path = _amd_file(outbox_dir, "manifest.json")
    else:
        src_manifest_path = outbox_dir / "manifest.json"
        if not src_manifest_path.is_file():
            raise ValueError(f"Missing manifest.json in {outbox_dir}")
    try:
        manifest_bytes = _amd_small(src_manifest_path) if locked_amd_destination else src_manifest_path.read_bytes()
        if expected_manifest_sha256 is not None and hashlib.sha256(manifest_bytes).hexdigest() != expected_manifest_sha256:
            raise ValueError("The live AMD outbox manifest changed before staging.")
        raw_manifest = _amd_json(manifest_bytes) if locked_amd_destination else json.loads(manifest_bytes.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"Corrupt manifest.json in {outbox_dir}: {exc}") from exc
    if not isinstance(raw_manifest, dict):
        raise ValueError("manifest.json root must be a JSON object.")

    job_id = validate_job_id(raw_manifest.get("job_id"))
    if locked_amd_destination and (job_id != outbox_dir.name or os.path.lexists(cache_root / job_id)):
        raise ValueError("The AMD result requires a fresh per-job cache directory.")
    files = raw_manifest.get("files")
    if not isinstance(files, list) or len(files) == 0:
        raise ValueError("manifest.json must contain a non-empty 'files' list.")

    rel_names: list[str] = []
    seen: set[str] = set()
    for entry in files:
        if not isinstance(entry, dict):
            raise ValueError("Invalid entry in manifest.json 'files'.")
        rel = validate_safe_relpath(entry.get("name", ""))
        if rel in seen:
            raise ValueError(f"Duplicate filename in manifest: {rel!r}")
        seen.add(rel)
        if locked_amd_destination:
            _amd_file(outbox_dir, rel)
        else:
            src = (outbox_dir / rel).resolve()
            try:
                src.relative_to(outbox_dir)
            except ValueError as exc:
                raise ValueError(f"Path traversal detected for {rel!r}") from exc
            if not src.is_file():
                raise ValueError(f"Manifest file missing: {rel}")
        rel_names.append(rel)

    if locked_amd_destination:
        if any(name.lower().endswith(".sparse.pc2") for name in rel_names):
            raise ValueError("AMD verified caches require ordinary PC2 output.")
        sparse = False
    else:
        from .sparse_transport import baseline_root, expand_verified
        sparse = (any(name.endswith(".sparse.pc2") for name in rel_names)
                  or (baseline_root() / job_id / "targets.json").is_file())
        if sparse and outbox_dir.parent.name == "outbox" and cache_root.is_relative_to(outbox_dir.parent.parent):
            cache_root = baseline_root().parent / "cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    if locked_amd_destination:
        _amd_dir(cache_root)
    staging_dir = cache_root / f".staging_{job_id}_{uuid.uuid4().hex[:8]}"
    if not locked_amd_destination:
        staging_dir = staging_dir.resolve()
    staging_dir.mkdir(parents=True, exist_ok=False)

    try:
        # Write the exact manifest_bytes read once above (zero TOCTOU re-read of remote manifest)
        (staging_dir / "manifest.json").write_bytes(manifest_bytes)
        for rel in rel_names:
            if locked_amd_destination:
                src = _amd_file(outbox_dir, rel)
                dst = staging_dir / rel
            else:
                src = (outbox_dir / rel).resolve()
                dst = (staging_dir / rel).resolve()
                dst.relative_to(staging_dir)
                dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

        # Verify exact byte sizes & SHA-256 strictly on the immutable local copies
        manifest = verify_manifest(staging_dir)
        verified_names = {entry["name"] for entry in manifest["files"]}
        if verified_names != set(rel_names):
            raise ValueError(
                f"Manifest file list changed during staging: expected {sorted(rel_names)}, "
                f"verified {sorted(verified_names)}"
            )

        if sparse:
            return expand_verified(staging_dir, cache_root, manifest, settings)

        # Validate every local PC2 payload strictly before promoting or mutating Blender scene
        pc2_headers: dict[str, dict[str, object]] = {}
        for rel in rel_names:
            if rel.lower().endswith(".pc2"):
                if locked_amd_destination:
                    pc2_headers[rel] = _bounded_pc2_header(staging_dir / rel)
                else:
                    header, _frames = read_pc2(staging_dir / rel)
                    pc2_headers[rel] = header

        local_job_cache = cache_root / job_id
        if locked_amd_destination:
            # Never overwrite or follow a pre-existing destination.
            local_job_cache.mkdir(exist_ok=False)
        else:
            local_job_cache = local_job_cache.resolve()
            local_job_cache.mkdir(parents=True, exist_ok=True)
        final_paths: dict[str, Path] = {}
        for rel in rel_names:
            if rel.lower().endswith(".pc2") or rel == "metrics.json" or rel in RESULT_REPORTS:
                src_staged, dst_final = staging_dir / rel, local_job_cache / rel
                if not locked_amd_destination:
                    src_staged, dst_final = src_staged.resolve(), dst_final.resolve()
                    dst_final.relative_to(local_job_cache)
                    dst_final.parent.mkdir(parents=True, exist_ok=True)
                os.replace(src_staged, dst_final)
                final_paths[rel] = dst_final

        os.replace(staging_dir / "manifest.json", local_job_cache / "manifest.json")
        return manifest, local_job_cache, final_paths, pc2_headers
    finally:
        if locked_amd_destination:
            # Staging is the exact owned child. Do not follow a replacement.
            try:
                _amd_dir(staging_dir)
            except (OSError, ValueError):
                pass
            else:
                shutil.rmtree(staging_dir, ignore_errors=True)
        elif staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)


def _resolve_exported_frame_start(
    outbox_dir: Path,
    copied_paths: dict[str, Path],
    job_id: str,
    settings,
) -> float:
    """Resolve exported frame_start from outbox metrics.json or sibling inbox job.npz before settings fallback."""
    # 1. Explicit frame_start recorded in outbox/metrics.json (preferred when present)
    metrics_candidates = [p for p in (copied_paths.get("metrics.json"), outbox_dir / "metrics.json") if p is not None]
    for mpath in metrics_candidates:
        if mpath.is_file():
            try:
                mdata = json.loads(mpath.read_text(encoding="utf-8"))
                if isinstance(mdata, dict):
                    raw_fs = mdata.get("frame_start")
                    if isinstance(raw_fs, (int, float)) and not isinstance(raw_fs, bool) and np.isfinite(raw_fs):
                        return float(raw_fs)
            except (OSError, json.JSONDecodeError, ValueError):
                pass

    # 2. Sibling inbox/<job_id>/job.npz config_json (exact exported frame_start across all solve modes)
    if outbox_dir.parent.name == "outbox":
        inbox_root = outbox_dir.parent.parent / "inbox"
        cand_ids = [job_id]
        if outbox_dir.name and outbox_dir.name not in cand_ids:
            cand_ids.append(outbox_dir.name)
        for cid in cand_ids:
            if not cid:
                continue
            npz_path = inbox_root / cid / "job.npz"
            if npz_path.is_file():
                try:
                    with open_safe_npz(
                        npz_path,
                        max_compressed_bytes=DEFAULT_JOB_MAX_BYTES,
                        max_uncompressed_bytes=DEFAULT_JOB_MAX_BYTES,
                        max_members=DEFAULT_JOB_MAX_MEMBERS,
                        max_member_bytes={"config_json": DEFAULT_MAX_META_JSON_BYTES},
                    ) as z:
                        if "config_json" in z:
                            cfg_arr = np.asarray(z["config_json"])
                            if cfg_arr.dtype == np.uint8 and cfg_arr.ndim == 1:
                                cfg = json.loads(cfg_arr.tobytes().decode("utf-8"))
                                if isinstance(cfg, dict):
                                    raw_fs = cfg.get("frame_start")
                                    if (
                                        isinstance(raw_fs, (int, float))
                                        and not isinstance(raw_fs, bool)
                                        and np.isfinite(raw_fs)
                                    ):
                                        return float(raw_fs)
                except Exception:
                    pass

    return float(settings.frame_start)


def _playback_schedule(outbox, job_id, metrics, locked):
    """Check the accepted timeline against a same-job input when available."""
    from .preroll import timeline

    reported = timeline(metrics)
    if locked:
        # The live completion guard binds the verified metrics timeline to the
        # sealed original job. Retain original bytes, derive only display samples.
        return reported
    original = None
    original_present = False
    if outbox.parent.name == "outbox":
        source = outbox.parent.parent / "inbox" / validate_job_id(job_id) / "job.npz"
        if source.is_file():
            from .safe_npz import open_job_npz_raw, uint8_npy_payload
            with open_job_npz_raw(source, DEFAULT_MAX_META_JSON_BYTES) as ar:
                raw = ar.read_member_bytes("config_json", DEFAULT_MAX_META_JSON_BYTES)
            cfg = json.loads(uint8_npy_payload(raw))
            original = timeline(cfg)
            if original and cfg.get("job_id") != job_id:
                raise ValueError("Sibling pre-roll input job ID does not match the verified outbox.")
            original_present = True
    if reported and original_present and original != reported:
        raise ValueError("Exported and accepted pre-roll timelines disagree.")
    return original or reported


def _prepare_playback(paths, headers, cache, schedule, *, locked=False):
    """Leave verified outbox bytes and manifest untouched; publish only complete derived files."""
    from .preroll import crop_pc2

    staged = Path(tempfile.mkdtemp(prefix=".stage-trim-", dir=cache))
    final = cache / ("preroll_playback" if locked else "preroll_playback_" + uuid.uuid4().hex)
    if locked and os.path.lexists(final):
        raise ValueError("A verified AMD pre-roll derivative destination already exists.")
    try:
        result = {}
        for name in headers:
            # Relative paths were verified by the import manifest. Jobs use flat
            # PC2 outputs; do not let an unrelated file overwrite a derivative.
            if Path(name).name != name:
                raise ValueError("Pre-roll expects flat named PC2 outputs.")
            crop_pc2(paths[name], staged / name, schedule)
            result[name] = final / name
        os.replace(staged, final)
        return {**paths, **result}
    finally:
        if staged.exists():
            shutil.rmtree(staged)


def _owned_sim_target(obj):
    getter = getattr(obj, "get", None)
    value = getter("nedo_cloth_proxy_owner") if callable(getter) else None
    return isinstance(value, str) and len(value) == 32


def import_job_result(
    context: bpy.types.Context,
    settings,
    outbox_job_dir: str | Path,
    *,
    expected_manifest_sha256: str | None = None,
    expected_cache_root: Path | None = None,
) -> list[str]:
    """Verify and bind caches. A live AMD import uses only its sealed paths and manifest."""
    owned = [it.obj for it in getattr(settings, "cloth_items", ()) if _owned_sim_target(it.obj)]
    from .cloth_proxy import assert_owned_solver_receipts
    assert_owned_solver_receipts(context, settings)
    locked_amd = expected_cache_root is not None
    if locked_amd:
        if expected_manifest_sha256 is None:
            raise ValueError("The original AMD manifest and cache destination must both be frozen.")
        outbox_dir, cache_root = Path(outbox_job_dir), Path(expected_cache_root)
    else:
        outbox_dir = Path(outbox_job_dir).resolve()
        cache_root = _resolve_local_cache_root(settings, outbox_dir)
        # An ordinary re-import must not overwrite the previous visual session's source PC2.
        # Never change the sealed destination for a verified AMD job.
        if owned:
            cache_root = cache_root / "proxy_imports" / uuid.uuid4().hex

    manifest, _local_job_cache, copied_paths, pc2_headers = _copy_and_verify_outbox_locally(
        outbox_dir, cache_root, settings,
        **({"expected_manifest_sha256": expected_manifest_sha256} if expected_manifest_sha256 is not None else {}),
        **({"locked_amd_destination": True} if locked_amd else {}),
    )

    m_data = {}
    combined_soft_keys: set[str] = set()
    metrics_fp = copied_paths.get("metrics.json")
    if locked_amd:
        from .amd_rebind import _json as _amd_json, _small as _amd_small
        m_data = _amd_json(_amd_small(metrics_fp))
        frame_start = m_data["frame_start"]
        if type(frame_start) is not int:
            raise ValueError("No exact AMD frame start in the verified output.")
        combined_soft_keys = set(m_data.get("combined_soft_targets", {}))
    elif metrics_fp is not None and metrics_fp.is_file():
        try:
            decoded = json.loads(metrics_fp.read_text(encoding="utf-8"))
            if isinstance(decoded, dict):
                m_data = decoded
            cst = m_data.get("combined_soft_targets")
            if isinstance(cst, dict):
                combined_soft_keys = {str(k) for k in cst.keys()}
        except Exception:
            pass

    playback_schedule = _playback_schedule(outbox_dir, manifest["job_id"], m_data, locked_amd)
    if playback_schedule:
        copied_paths = _prepare_playback(copied_paths, pc2_headers, _local_job_cache, playback_schedule, locked=locked_amd)
        if locked_amd:
            frame_start = playback_schedule[1]

    recovery = validate_pinch_recovery(m_data.get("pinch_recovery_receipt"), m_data)
    if not locked_amd and getattr(settings, "soft_pinch_recovery", False) and recovery is None:
        raise ValueError("Imported result does not contain the requested pinch recovery receipt.")
    # Pre-validate all target objects, vertex counts, and vertex groups BEFORE mutating scene
    cloth_plan: list[tuple[int, bpy.types.Object, str, Path]] = []
    for k, item in enumerate(settings.cloth_items):
        pc2_name = f"cloth_{k}.pc2"
        if pc2_name not in copied_paths:
            continue
        c_obj = item.obj
        if c_obj is None or c_obj.type != "MESH":
            raise ValueError(f"Cloth item #{k} object is missing during import.")
        expected_nv = len(c_obj.data.vertices)
        actual_nv = int(pc2_headers[pc2_name]["num_points"])
        if actual_nv != expected_nv:
            raise ValueError(
                f"PC2 vertex count mismatch for cloth '{c_obj.name}': "
                f"PC2 has {actual_nv}, Blender mesh has {expected_nv}."
            )
        cloth_plan.append((k, c_obj, pc2_name, copied_paths[pc2_name]))

    soft_plan: list[tuple[int, bpy.types.Object, str, str, Path]] = []
    for j, item in enumerate(settings.soft_items):
        pc2_name = f"soft_{j}_body.pc2"
        if pc2_name not in copied_paths:
            continue
        tgt_obj = item.target_body_obj
        if tgt_obj is None or tgt_obj.type != "MESH":
            raise ValueError(f"Soft item #{j} target_body_obj is missing during import.")
        expected_nv = len(tgt_obj.data.vertices)
        actual_nv = int(pc2_headers[pc2_name]["num_points"])
        if actual_nv != expected_nv:
            raise ValueError(
                f"PC2 vertex count mismatch for target body '{tgt_obj.name}': "
                f"PC2 has {actual_nv}, Blender mesh has {expected_nv}."
            )
        is_combined = str(j) in combined_soft_keys
        if not is_combined and item.target_vgroup and item.target_vgroup not in tgt_obj.vertex_groups:
            raise ValueError(
                f"Target vertex group '{item.target_vgroup}' missing on '{tgt_obj.name}'."
            )
        vg_use = "" if is_combined else str(item.target_vgroup or "")
        soft_plan.append((j, tgt_obj, vg_use, pc2_name, copied_paths[pc2_name]))

    # Clear stale NeDO_* MESH_CACHE modifiers on all objects being updated so
    # previously stacked caches (e.g. NeDO_SoftBody_1_Cache) never linger.
    target_objs = [p[1] for p in cloth_plan] + [p[1] for p in soft_plan]
    ensure_object_mode(context, target_objs)
    # Leave old visual-session modifiers alive until the entire group is installed.
    # Keeping the original RNA objects also preserves persistent IDs on rollback.
    old = []
    before = {obj.as_pointer(): {m.as_pointer() for m in obj.modifiers} for obj in target_objs} if owned else {}
    try:
        seen_cleared: set[int] = set()
        for obj in target_objs:
            ptr = obj.as_pointer()
            if ptr in seen_cleared:
                continue
            seen_cleared.add(ptr)
            stale = [m for m in obj.modifiers if m.type == "MESH_CACHE" and m.name.startswith("NeDO_")]
            for mod in stale:
                if not owned:
                    obj.modifiers.remove(mod)
                else:
                    old.append((obj, mod, mod.name, mod.show_viewport, mod.show_render))
                    mod.name = "_NeDO_previous_" + uuid.uuid4().hex
                    mod.show_viewport = False
                    mod.show_render = False

        if not locked_amd:
            job_id = str(manifest.get("job_id", "") or outbox_dir.name)
            frame_start = (playback_schedule[1] if playback_schedule else
                           _resolve_exported_frame_start(outbox_dir, copied_paths, job_id, settings))
        attached: list[str] = []

        # Attach NeDO_Cloth_Cache on each cloth item
        for _k, c_obj, pc2_name, pc2_path in cloth_plan:
            mod = _configure_mesh_cache_modifier(
                context,
                c_obj,
                "NeDO_Cloth_Cache",
                pc2_path,
                frame_start=frame_start,
                vertex_group="",
                factor=1.0,
                place_after_armature=False,
            )
            attached.append(f"{c_obj.name}:{mod.name} ({pc2_name})")

        # Attach NeDO_SoftBody_Cache on each soft-body target body (AFTER ARMATURE, with vertex_group)
        soft_influence = max(0.0, min(1.0, float(getattr(settings, "soft_cache_influence", 1.0))))
        soft_slots_per_target: dict[int, int] = {}
        for j, tgt_obj, target_vgroup, pc2_name, pc2_path in soft_plan:
            ptr = tgt_obj.as_pointer()
            slot = soft_slots_per_target.get(ptr, 0)
            soft_slots_per_target[ptr] = slot + 1
            mod_name = "NeDO_SoftBody_Cache" if slot == 0 else f"NeDO_SoftBody_{j}_Cache"

            mod = _configure_mesh_cache_modifier(
                context,
                tgt_obj,
                mod_name,
                pc2_path,
                frame_start=frame_start,
                vertex_group=target_vgroup,
                factor=soft_influence,
                place_after_armature=True,
                soft_slot_offset=slot,
            )
            attached.append(f"{tgt_obj.name}:{mod.name} ({pc2_name}, vg={target_vgroup})")

        context.view_layer.update()
    except Exception:
        if owned:
            for obj in target_objs:
                for mod in list(obj.modifiers):
                    if mod.type == "MESH_CACHE" and mod.name.startswith("NeDO_") and mod.as_pointer() not in before[obj.as_pointer()]:
                        obj.modifiers.remove(mod)
            for obj, mod, name, viewport, render in old:
                mod.name = name; mod.show_viewport = viewport; mod.show_render = render
            context.view_layer.update()
        raise
    for obj, mod, name, viewport, render in old:
        obj.modifiers.remove(mod)
    if hasattr(settings, "pinch_recovery_json"):
        settings.pinch_recovery_json = json.dumps({"job_id": manifest["job_id"], "receipt": recovery}, allow_nan=False) if recovery is not None else ""
    return attached


def validate_pinch_recovery(receipt, metrics=None):
    """Only retain a bounded structured worker result; no heuristic success claims."""
    if receipt is None:
        return None
    if type(receipt) is not dict or set(receipt) != {
            "frames", "entries", "max_residual_penetration_mm", "global_fuse", "policy"}:
        raise ValueError("Invalid pinch recovery receipt fields.")
    frames, entries = receipt["frames"], receipt["entries"]
    if (type(frames) is not list or len(frames) > 4096 or
            any(type(f) is not int or not -30 <= f <= 1_048_574 for f in frames) or
            frames != sorted(set(frames)) or type(entries) is not list or len(entries) > 32768 or
            type(receipt["global_fuse"]) is not bool or type(receipt["policy"]) is not str or
            not 0 < len(receipt["policy"]) <= 128):
        raise ValueError("Invalid pinch recovery receipt bounds.")
    def number(v):
        return type(v) in (int, float) and math.isfinite(v) and v >= 0
    if not number(receipt["max_residual_penetration_mm"]):
        raise ValueError("Invalid residual penetration in recovery receipt.")
    rows = set()
    max_depth = 0.
    for entry in entries:
        if type(entry) is not dict or set(entry) != {
                "frame", "substep", "reduced_pair_count", "max_residual_penetration_mm", "max_step_displacement_mm",
                "max_affected_residual_penetration_mm", "max_other_cloth_residual_penetration_mm"}:
            raise ValueError("Invalid pinch recovery entry.")
        f, sub, pairs = entry["frame"], entry["substep"], entry["reduced_pair_count"]
        if (type(f) is not int or f not in frames or type(sub) is not int or not 0 <= sub <= 30 or
                type(pairs) is not int or not 0 <= pairs <= 2097152 or
                not number(entry["max_residual_penetration_mm"]) or not number(entry["max_step_displacement_mm"]) or
                not number(entry["max_affected_residual_penetration_mm"]) or
                not number(entry["max_other_cloth_residual_penetration_mm"]) or
                entry["max_residual_penetration_mm"] != max(entry["max_affected_residual_penetration_mm"],
                                                           entry["max_other_cloth_residual_penetration_mm"])):
            raise ValueError("Invalid local recovery measurement.")
        rows.add(f)
        max_depth = max(max_depth, entry["max_residual_penetration_mm"])
    if sorted(rows) != frames or max_depth != receipt["max_residual_penetration_mm"]:
        raise ValueError("Inconsistent pinch recovery totals.")
    if isinstance(metrics, dict) and type(metrics.get("frame_start")) is int and type(metrics.get("num_frames")) is int:
        s = metrics["frame_start"]
        if any(not s <= f < s + metrics["num_frames"] for f in frames):
            raise ValueError("Recovery frame is outside the verified solver range.")
    if metrics is not None and receipt["global_fuse"]:
        raise ValueError("A fused job cannot publish successful caches.")
    return receipt


def reported_pinch_failure(settings, msg):
    """Record an explicitly failed current-worker receipt; never authorize import."""
    if str(msg.get("job_id", "")) != str(getattr(settings, "active_job_id", "")):
        return
    try:
        receipt = validate_pinch_recovery(msg.get("pinch_recovery_receipt"))
        if receipt and receipt["global_fuse"] and hasattr(settings, "pinch_recovery_json"):
            settings.pinch_recovery_json = json.dumps({"job_id":msg["job_id"], "receipt":receipt}, allow_nan=False)
    except (ValueError, TypeError, OverflowError):
        pass


def current_pinch_recovery(settings):
    """Display/report only the current job's committed or expressly failed receipt."""
    raw = str(getattr(settings, "pinch_recovery_json", "") or "")
    if not raw or len(raw) > 4 << 20:
        return None
    try:
        record = json.loads(raw)
        if record.get("job_id") != str(getattr(settings, "active_job_id", "")):
            return None
        return validate_pinch_recovery(record.get("receipt"))
    except (AttributeError, TypeError, ValueError, OverflowError):
        return None


def rebind_verified_amd_caches(context, settings, proof) -> list[str]:
    """Restore original local PC2 playback; this does not revalidate world animation.

    Do not copy from a user-selected path or clear an unrelated modifier.
    All bytes, index-ordered scene targets and original worker evidence were
    checked by amd_rebind.authenticate_rebind before passing this internal plan.
    """
    from .amd_rebind import _cache_playback
    by_object: dict[str, list[dict]] = {}
    targets: dict[str, bpy.types.Object] = {}
    missing = []
    for row in proof.rows:
        by_object.setdefault(row["object"], []).append(row)
    for name, rows in by_object.items():
        ob = context.scene.objects.get(name)
        if ob is None or ob.type != "MESH" or getattr(ob, "mode", "OBJECT") != "OBJECT":
            raise ValueError("Use Object Mode on the original AMD cache targets before rebinding.")
        targets[name] = ob
        intended = {r["modifier"] for r in rows}
        if any(m.type == "MESH_CACHE" and m.name.startswith("NeDO_") and m.name not in intended for m in ob.modifiers):
            raise ValueError("This target has a different NeDO cache. Clear it explicitly before rebinding.")
        absent = [r for r in rows if ob.modifiers.get(r["modifier"]) is None]
        indices = [r["index"] for r in rows]
        if len(set(indices)) != len(indices) or any(
            type(i) is not int or not 0 <= i < len(ob.modifiers) + len(absent) for i in indices
        ):
            raise ValueError("The original AMD cache order cannot be restored safely.")
        for r in rows:
            mod = ob.modifiers.get(r["modifier"])
            pc2_path = proof.cache / r["leaf"]
            if len(ob.data.vertices) != r["points"]:
                raise ValueError("AMD target indices changed before rebind.")
            if mod is None:
                missing.append((name, ob, r, pc2_path))
                continue
            current_index = next(j for j, m in enumerate(ob.modifiers) if m == mod)
            if (
                mod.type != "MESH_CACHE"
                or mod.cache_format != "PC2"
                # This path comes from the current .blend, not the authenticated plan.
                # Blender's relative-path expansion and the comparison must remain lexical.
                or Path(bpy.path.abspath(mod.filepath)) != pc2_path
                or mod.vertex_group != r["group"]
                or _cache_playback(mod) != r["playback"]
                or mod.frame_start != proof.frame_start
                or mod.frame_scale != 1.0
                or (mod.deform_mode, mod.interpolation, mod.time_mode, mod.play_mode) != ("OVERWRITE", "LINEAR", "FRAME", "SCENE")
                or (mod.forward_axis, mod.up_axis, tuple(mod.flip_axis)) != ("POS_Y", "POS_Z", (False, False, False))
                or current_index != r["index"] - sum(q["index"] < r["index"] for q in absent)
            ):
                raise ValueError("An existing AMD cache binding was changed. Remove that binding explicitly to restore it.")
    created: list[tuple[bpy.types.Object, str]] = []
    attached: list[str] = []
    try:
        for name, ob, r, pc2_path in sorted(missing, key=lambda x: (x[0], x[2]["index"])):
            if ob.modifiers.get(r["modifier"]) is not None:
                raise ValueError("A target changed while rebinding the verified AMD cache.")
            created.append((ob, r["modifier"]))
            mod = _configure_mesh_cache_modifier(
                context, ob, r["modifier"], pc2_path, frame_start=proof.frame_start,
                vertex_group=r["group"], factor=r["playback"]["factor"],
                place_after_armature=r["soft"], soft_slot_offset=r["slot"],
            )
            if hasattr(mod, "invert_vertex_group"):
                mod.invert_vertex_group = r["playback"]["invert_group"]
            mod.show_viewport = r["playback"]["show_viewport"]
            mod.show_render = r["playback"]["show_render"]
            if _cache_playback(mod) != r["playback"]:
                raise ValueError("Could not restore the exact AMD modifier playback settings.")
            _move_modifier_to_index(context, ob, r["modifier"], r["index"])
            attached.append(f"{name}:{mod.name} ({r['leaf']})")
        for name, rows in by_object.items():
            ob = targets[name]
            stack = [mod.name for mod in ob.modifiers]
            if any(stack[r["index"]] != r["modifier"] for r in rows):
                raise ValueError("Could not restore the exact AMD cache stack order.")
        context.view_layer.update()
    except Exception:
        for ob, name in reversed(created):
            mod = ob.modifiers.get(name)
            if mod is not None:
                ob.modifiers.remove(mod)
        context.view_layer.update()
        raise
    if hasattr(settings, "pinch_recovery_json"):
        recovery = getattr(proof, "pinch_recovery_receipt", None)
        settings.pinch_recovery_json = json.dumps({"job_id": proof.job_id, "receipt": recovery}, allow_nan=False) if recovery is not None else ""
    return attached


def refresh_visual_followers(context, settings):
    """Refresh only owned visual outputs, never mutate a verified solver binding."""
    if not any(_owned_sim_target(it.obj) for it in getattr(settings, "cloth_items", ())):
        return []
    from .cloth_proxy import refresh_bound_followers
    try:
        return list(refresh_bound_followers(context, settings))
    except Exception as exc:
        return [f"Visual follower refresh incomplete: {exc}"]


def clear_nedo_caches(context: bpy.types.Context, settings) -> list[str]:
    """Remove all NeDO_* MESH_CACHE modifiers from objects referenced in settings."""
    if getattr(settings, "is_running", False):
        raise ValueError("Finish or cancel the active solver before clearing caches.")
    removed: list[str] = []
    targets: list[bpy.types.Object] = []
    if settings.body_object is not None:
        targets.append(settings.body_object)
    for item in settings.cloth_items:
        if item.obj is not None:
            targets.append(item.obj)
    for item in settings.soft_items:
        if item.target_body_obj is not None:
            targets.append(item.target_body_obj)

    # Plan and validate the *whole* operation before mutating a single shared
    # data block. The owned restoration may refuse, even if its slot disappeared.
    from .cloth_proxy import owned_proxy_state, precheck_owned_restore, clear_owned_cloth_followers
    recover_owned = owned_proxy_state(context.scene)
    if recover_owned:
        precheck_owned_restore(context, settings)
    plan = []
    seen: set[int] = set()
    for obj in targets:
        ptr = obj.as_pointer()
        if ptr in seen:
            continue
        seen.add(ptr)
        to_remove = [
            m for m in obj.modifiers if m.type == "MESH_CACHE" and m.name.startswith("NeDO_")
        ]
        if not to_remove:
            continue
        if any(sc != context.scene for sc in getattr(obj, "users_scene", ())):
            raise ValueError(f"Cache cleanup refused: {obj.name} is shared with another scene. "
                             "Make a single-scene copy first; no caches were removed.")
        if (not getattr(obj, "is_editable", True) or getattr(obj, "library", None)
                or getattr(obj, "override_library", None)):
            raise ValueError(f"Cache cleanup refused: {obj.name} is linked or not locally editable.")
        plan.append((obj, to_remove))

    for obj, to_remove in plan:
        for mod in to_remove:
            removed.append(f"{obj.name}:{mod.name}")
            obj.modifiers.remove(mod)
    if recover_owned:
        removed.extend(clear_owned_cloth_followers(context, settings))
    context.view_layer.update()
    return removed
