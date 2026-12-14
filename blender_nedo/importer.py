# SPDX-License-Identifier: Apache-2.0
"""Verified PC2 result importer and Blender 4.2+ / 5.x MESH_CACHE modifier binder."""

from __future__ import annotations

from pathlib import Path
import json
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
from .proxy_collider import ensure_object_mode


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


def _resolve_local_cache_root(settings, outbox_job_dir: Path) -> Path:
    """Resolve local cache_dir cleanly even when the current .blend file is unsaved."""
    raw = (getattr(settings, "cache_dir", "") or "//nedo_cache").strip()
    if raw.startswith("//") and not bpy.data.filepath:
        rel_suffix = raw[2:].lstrip("/\\") or "nedo_cache"
        # Place adjacent to sync root if outbox_job_dir lives inside <sync>/outbox/<id>, else temp
        if outbox_job_dir.parent.name == "outbox":
            return (outbox_job_dir.parent.parent / rel_suffix).resolve()
        return (Path(tempfile.gettempdir()) / rel_suffix).resolve()
    return Path(bpy.path.abspath(raw)).resolve()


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


def _copy_and_verify_outbox_locally(
    outbox_dir: Path,
    cache_root: Path,
    settings=None,
) -> tuple[dict, Path, dict[str, Path], dict[str, dict[str, object]]]:
    """Copy manifest + listed files to local cache FIRST, then verify SHA-256 & PC2 locally.

    Eliminates TOCTOU races where remote/Drive files change between verification and copy/read.
    """
    src_manifest_path = outbox_dir / "manifest.json"
    if not src_manifest_path.is_file():
        raise ValueError(f"Missing manifest.json in {outbox_dir}")
    try:
        manifest_bytes = src_manifest_path.read_bytes()
        raw_manifest = json.loads(manifest_bytes.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"Corrupt manifest.json in {outbox_dir}: {exc}") from exc
    if not isinstance(raw_manifest, dict):
        raise ValueError("manifest.json root must be a JSON object.")

    job_id = validate_job_id(raw_manifest.get("job_id"))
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
        src = (outbox_dir / rel).resolve()
        try:
            src.relative_to(outbox_dir)
        except ValueError as exc:
            raise ValueError(f"Path traversal detected for {rel!r}") from exc
        if not src.is_file():
            raise ValueError(f"Manifest file missing: {rel}")
        rel_names.append(rel)

    from .sparse_transport import baseline_root, expand_verified
    sparse = (any(name.endswith(".sparse.pc2") for name in rel_names)
              or (baseline_root() / job_id / "targets.json").is_file())
    if sparse and outbox_dir.parent.name == "outbox" and cache_root.is_relative_to(outbox_dir.parent.parent):
        cache_root = baseline_root().parent / "cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    staging_dir = (cache_root / f".staging_{job_id}_{uuid.uuid4().hex[:8]}").resolve()
    staging_dir.mkdir(parents=True, exist_ok=False)

    try:
        # Write the exact manifest_bytes read once above (zero TOCTOU re-read of remote manifest)
        (staging_dir / "manifest.json").write_bytes(manifest_bytes)
        for rel in rel_names:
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
                header, _frames = read_pc2(staging_dir / rel)
                pc2_headers[rel] = header

        local_job_cache = (cache_root / job_id).resolve()
        local_job_cache.mkdir(parents=True, exist_ok=True)
        final_paths: dict[str, Path] = {}
        for rel in rel_names:
            if rel.lower().endswith(".pc2") or rel == "metrics.json" or rel in RESULT_REPORTS:
                src_staged = (staging_dir / rel).resolve()
                dst_final = (local_job_cache / rel).resolve()
                dst_final.relative_to(local_job_cache)
                dst_final.parent.mkdir(parents=True, exist_ok=True)
                os.replace(src_staged, dst_final)
                final_paths[rel] = dst_final

        os.replace(staging_dir / "manifest.json", local_job_cache / "manifest.json")
        return manifest, local_job_cache, final_paths, pc2_headers
    finally:
        if staging_dir.exists():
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
                    with np.load(npz_path, allow_pickle=False) as z:
                        if "config_json" in z.files:
                            cfg = json.loads(bytes(z["config_json"].tolist()).decode("utf-8"))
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


def import_job_result(
    context: bpy.types.Context,
    settings,
    outbox_job_dir: str | Path,
) -> list[str]:
    """Copy & verify outbox manifest/SHA-256 locally, clear stale caches, and attach MESH_CACHE."""
    outbox_dir = Path(outbox_job_dir).resolve()
    cache_root = _resolve_local_cache_root(settings, outbox_dir)

    manifest, _local_job_cache, copied_paths, pc2_headers = _copy_and_verify_outbox_locally(
        outbox_dir, cache_root, settings
    )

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

    combined_soft_keys: set[str] = set()
    metrics_fp = copied_paths.get("metrics.json")
    if metrics_fp is not None and metrics_fp.is_file():
        try:
            m_data = json.loads(metrics_fp.read_text(encoding="utf-8"))
            cst = m_data.get("combined_soft_targets")
            if isinstance(cst, dict):
                combined_soft_keys = {str(k) for k in cst.keys()}
        except Exception:
            pass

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
    seen_cleared: set[int] = set()
    for obj in target_objs:
        ptr = obj.as_pointer()
        if ptr in seen_cleared:
            continue
        seen_cleared.add(ptr)
        stale = [m for m in obj.modifiers if m.type == "MESH_CACHE" and m.name.startswith("NeDO_")]
        for mod in stale:
            obj.modifiers.remove(mod)

    job_id = str(manifest.get("job_id", "") or outbox_dir.name)
    frame_start = _resolve_exported_frame_start(outbox_dir, copied_paths, job_id, settings)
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
    return attached


def clear_nedo_caches(context: bpy.types.Context, settings) -> list[str]:
    """Remove all NeDO_* MESH_CACHE modifiers from objects referenced in settings."""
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

    seen: set[int] = set()
    for obj in targets:
        ptr = obj.as_pointer()
        if ptr in seen:
            continue
        seen.add(ptr)
        to_remove = [
            m for m in obj.modifiers if m.type == "MESH_CACHE" and m.name.startswith("NeDO_")
        ]
        for mod in to_remove:
            removed.append(f"{obj.name}:{mod.name}")
            obj.modifiers.remove(mod)

    context.view_layer.update()
    return removed
