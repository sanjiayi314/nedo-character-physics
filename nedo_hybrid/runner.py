"""End-to-end NeDO hybrid simulation job runner (GPU NeDO + deterministic CPU mock-solve).

Contract (matches ``blender_nedo/exporter.py``, ``blender_nedo/importer.py``, and
``worker/folder_watcher.py``):
- Input directory ``inbox/<job_id>/``: ``job.npz`` (loaded strictly with ``allow_pickle=False``),
  ``manifest.json`` (SHA-256 verified before execution), optional ``cancel.flag``.
- Output directory ``outbox/<job_id>/``:
  1. ``status.json`` progress updates (``queued`` -> ``meshing`` -> ``solving`` -> ``exporting``
     -> ``done`` | ``failed`` | ``cancelled``).
  2. ``cloth_{k}.pc2`` and ``soft_{j}_body.pc2`` in Blender object-local coordinates
     (``startFrame=0.0``, ``sampleRate=1.0``).
  3. ``metrics.json``.
  4. ``manifest.json`` covering all output files (written BEFORE ``done.flag``).
  5. ``done.flag`` written LAST (two-phase Drive commit, P1-9).

CLI usage:
    python -m nedo_hybrid.runner \\
        --inbox-dir <inbox_job_dir> \\
        --outbox-dir <outbox_job_dir> \\
        [--weights <path_to_checkpoint.pt>] \\
        [--checkpoint-dir <dir>] \\
        [--mock-solve]
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import time
import warnings
from typing import Any

import numpy as np

from . import baseline
from .coords import nedo_world_to_bl_local_frames
from .manifest import load_job_npz, save_job_npz, validate_safe_job_id, verify_manifest, write_manifest
from .pc2 import write_pc2
from .sparse_transport import validate_sparse_targets
from .sanitizer import (
    SanitizeResult,
    check_cloth_body_clearance,
    restore_orig_cloth_frames,
)
from .tet_builder import (
    TetBuildResult,
    apply_barycentric_skinning,
    build_soft_body_tets,
    evaluate_attachment_targets,
)
from .tissue_field import (
    TissueConfig,
    TissueFieldResult,
    compute_tissue_field,
    parse_tissue_config,
)

_SAFE_PC2_BASENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}\.pc2$")


class _JobCancelled(Exception):
    """Internal signal raised when ``cancel.flag`` is detected."""


class _JobPaused(Exception):
    """A requested diagnostic cut has been checkpointed but must never be imported."""


def _atomic_write_json(path: Path, payload: dict[str, Any], *, strict: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    tmp = path.parent / f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except OSError:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        if strict:
            raise
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())


def _write_status(
    outbox_dir: Path,
    job_id: str,
    state: str,
    *,
    progress: float = 0.0,
    message: str = "",
    frame: int = 0,
    total_frames: int = 0,
    error: str | None = None,
    stage: str | None = None,
    pinch_recovery_receipt: dict[str,Any] | None = None,
) -> None:
    payload: dict[str, Any] = {
        "job_id": job_id,
        "state": state,
        "progress": round(max(0.0, min(1.0, float(progress))), 4),
        "message": str(message),
        "frame": int(frame),
        "total_frames": int(total_frames),
        "updated_at": round(time.time(), 3),
    }
    if error is not None:
        payload["error"] = str(error)
    if pinch_recovery_receipt is not None:
        payload["pinch_recovery_receipt"] = pinch_recovery_receipt
    if stage is not None:
        payload["stage"] = stage
    _atomic_write_json(outbox_dir / "status.json", payload)


def _check_cancelled(cancel_flag: Path | None) -> None:
    if cancel_flag is not None and cancel_flag.is_file():
        raise _JobCancelled("cancel.flag detected")


def _validate_output_pc2_name(raw_name: Any, outbox_dir: Path, seen: set[str]) -> str:
    """Validate that an untrusted ``output_pc2`` config value is a single safe ``.pc2`` basename."""
    if not isinstance(raw_name, str) or not raw_name or "\x00" in raw_name:
        raise ValueError(f"Invalid output_pc2 filename: {raw_name!r}")
    if "/" in raw_name or "\\" in raw_name or ":" in raw_name or ".." in raw_name:
        raise ValueError(f"Unsafe output_pc2 filename (path traversal forbidden): {raw_name!r}")
    if not _SAFE_PC2_BASENAME_RE.fullmatch(raw_name):
        raise ValueError(
            f"Unsafe output_pc2 filename {raw_name!r}: must be a single safe basename ending in '.pc2'"
        )
    key = raw_name.casefold()
    dos_stem = key.split(".",1)[0]
    if dos_stem in {"con","prn","aux","nul"} or re.fullmatch(r"(?:com|lpt)[1-9]",dos_stem):
        raise ValueError(f"Reserved Windows output_pc2 device filename: {raw_name!r}")
    if key in seen:
        raise ValueError(f"Duplicate output_pc2 filename in job config: {raw_name!r}")

    resolved_outbox = outbox_dir.resolve()
    target = (resolved_outbox / raw_name).resolve()
    if target.parent != resolved_outbox:
        raise ValueError(f"output_pc2 escapes outbox directory: {raw_name!r}")

    seen.add(key)
    return raw_name


def _array_sha256(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for arr in arrays:
        contig = np.ascontiguousarray(arr)
        digest.update(str(contig.dtype).encode("ascii"))
        digest.update(str(contig.shape).encode("ascii"))
        digest.update(contig.tobytes())
    return digest.hexdigest()


def _atomic_save_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp.{os.getpid()}.npy")
    try:
        np.save(tmp_path, array, allow_pickle=False)
        try:
            os.replace(tmp_path, path)
        except OSError:
            # FUSE / Google Drive fallback when rename over existing file fails.
            np.save(path, array, allow_pickle=False)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


_FRAMES_FORMAT_CHUNKED_V1 = "chunked_v1"


def _save_frames_chunk(
    chunks_dir: Path,
    out_frames: np.ndarray,
    start: int,
    end: int,
) -> dict[str, Any]:
    """Atomically write an immutable frame slice ``out_frames[start:end]`` and return its manifest entry."""
    if not (0 <= start < end <= out_frames.shape[0]):
        raise ValueError(
            f"Invalid checkpoint chunk range [{start}, {end}) for num_frames={out_frames.shape[0]}"
        )
    chunk_slice = np.ascontiguousarray(out_frames[start:end])
    filename = f"chunk_{start:06d}_{end:06d}.npy"
    _atomic_save_npy(chunks_dir / filename, chunk_slice)
    return {
        "start": int(start),
        "end": int(end),
        "filename": filename,
        "sha256": baseline.array_digest(chunk_slice),
    }


def _load_chunked_frames(
    chunks_dir: Path,
    metadata: dict[str, Any],
    out_frames: np.ndarray,
    resume_frame: int,
) -> list[dict[str, Any]]:
    """Validate chunk manifest and copy verified chunk files into ``out_frames[:resume_frame]``."""
    frames_shape = metadata.get("frames_shape")
    if (
        not isinstance(frames_shape, (list, tuple))
        or len(frames_shape) != out_frames.ndim
        or not all(type(dim) is int for dim in frames_shape)
        or tuple(frames_shape) != tuple(out_frames.shape)
    ):
        raise ValueError(
            f"Checkpoint frames_shape mismatch: shape={frames_shape!r}, expected={list(out_frames.shape)!r}"
        )

    raw_chunks = metadata.get("frames_chunks")
    if not isinstance(raw_chunks, (list, tuple)):
        raise ValueError("Checkpoint frames_chunks must be a list")

    resolved_chunks_dir = chunks_dir.resolve()
    restored_manifest: list[dict[str, Any]] = []
    expected_start = 0

    for entry in raw_chunks:
        if not isinstance(entry, dict):
            raise ValueError("Checkpoint chunk manifest entry must be a dict")
        start = entry.get("start")
        end = entry.get("end")
        filename = entry.get("filename")
        expected_sha256 = entry.get("sha256")
        if type(start) is not int or type(end) is not int:
            raise ValueError(f"Checkpoint chunk start/end must be ints: {entry!r}")
        if start != expected_start or end <= start or end > resume_frame:
            raise ValueError(
                f"Checkpoint chunk range [{start}, {end}) is not contiguous within [0, {resume_frame}) "
                f"(expected start={expected_start})"
            )
        if (
            not isinstance(filename, str)
            or not filename
            or filename in {".", ".."}
            or Path(filename).name != filename
        ):
            raise ValueError(f"Invalid checkpoint chunk filename: {filename!r}")
        if not isinstance(expected_sha256, str) or not expected_sha256:
            raise ValueError(f"Invalid checkpoint chunk sha256 for {filename!r}")

        chunk_path = (resolved_chunks_dir / filename).resolve()
        if chunk_path.parent != resolved_chunks_dir or not chunk_path.is_file():
            raise ValueError(f"Missing checkpoint chunk file: {filename!r}")

        chunk = np.load(chunk_path, allow_pickle=False)
        expected_chunk_shape = (end - start, *out_frames.shape[1:])
        if chunk.shape != expected_chunk_shape or chunk.dtype != out_frames.dtype:
            raise ValueError(
                f"Checkpoint chunk {filename!r} shape/dtype mismatch: "
                f"got ({chunk.shape}, {chunk.dtype}), expected ({expected_chunk_shape}, {out_frames.dtype})"
            )
        if not np.isfinite(chunk).all():
            raise ValueError(f"Checkpoint chunk {filename!r} contains non-finite values")
        if baseline.array_digest(chunk) != expected_sha256:
            raise ValueError(f"Checkpoint chunk {filename!r} SHA-256 digest mismatch")

        out_frames[start:end] = chunk
        restored_manifest.append({
            "start": start,
            "end": end,
            "filename": filename,
            "sha256": expected_sha256,
        })
        expected_start = end

    if expected_start != resume_frame:
        raise ValueError(
            f"Checkpoint chunks cover [0, {expected_start}) instead of [0, {resume_frame})"
        )
    return restored_manifest


def _load_cached_soft_tets(
    mesh_cache_path: Path,
    job_id: str,
    soft_input_hashes: dict[int, str],
) -> dict[int, TetBuildResult] | None:
    """Reload deterministic persisted ``TetBuildResult`` meshes from ``checkpoint_dir`` if valid."""
    if not mesh_cache_path.is_file():
        return None
    try:
        meta, arrs = load_job_npz(mesh_cache_path)
    except Exception as exc:
        warnings.warn(f"Ignoring corrupt mesh cache {mesh_cache_path}: {exc}", stacklevel=2)
        return None

    if meta.get("schema_version") != 1 or meta.get("job_id") != job_id:
        return None
    cached_hashes = meta.get("soft_input_hashes") or {}
    if len(cached_hashes) != len(soft_input_hashes):
        return None
    for idx, expected_h in soft_input_hashes.items():
        if cached_hashes.get(str(idx)) != expected_h:
            return None

    results: dict[int, TetBuildResult] = {}
    quality_map = meta.get("quality_stats") or {}
    try:
        for idx in soft_input_hashes:
            prefix = f"soft_{idx}_"
            results[idx] = TetBuildResult(
                vertices=np.ascontiguousarray(arrs[prefix + "vertices"], dtype=np.float32),
                tets=np.ascontiguousarray(arrs[prefix + "tets"], dtype=np.int64),
                boundary_faces=np.ascontiguousarray(arrs[prefix + "boundary_faces"], dtype=np.int64),
                pin_mask=np.ascontiguousarray(arrs[prefix + "pin_mask"], dtype=bool),
                attachment_body_ids=np.ascontiguousarray(arrs[prefix + "attachment_body_ids"], dtype=np.int64),
                attachment_barycentric=np.ascontiguousarray(arrs[prefix + "attachment_barycentric"], dtype=np.float32),
                attachment_offsets=np.ascontiguousarray(arrs[prefix + "attachment_offsets"], dtype=np.float32),
                skin_tets=np.ascontiguousarray(arrs[prefix + "skin_tets"], dtype=np.int64),
                skin_weights=np.ascontiguousarray(arrs[prefix + "skin_weights"], dtype=np.float32),
                quality_stats=dict(quality_map.get(str(idx)) or {}),
            )
    except KeyError as exc:
        warnings.warn(f"Incomplete mesh cache {mesh_cache_path} ({exc}); rebuilding tets.", stacklevel=2)
        return None
    return results


def _save_cached_soft_tets(
    mesh_cache_path: Path,
    job_id: str,
    soft_input_hashes: dict[int, str],
    softs: list[_PreparedSoft],
    *,
    strict: bool = False,
) -> None:
    arrs: dict[str, np.ndarray] = {}
    quality_map: dict[str, dict[str, Any]] = {}
    for s in softs:
        tr = s.tet_result
        prefix = f"soft_{s.index}_"
        arrs[prefix + "vertices"] = np.ascontiguousarray(tr.vertices, dtype=np.float32)
        arrs[prefix + "tets"] = np.ascontiguousarray(tr.tets, dtype=np.int64)
        arrs[prefix + "boundary_faces"] = np.ascontiguousarray(tr.boundary_faces, dtype=np.int64)
        arrs[prefix + "pin_mask"] = np.ascontiguousarray(tr.pin_mask, dtype=bool)
        arrs[prefix + "attachment_body_ids"] = np.ascontiguousarray(tr.attachment_body_ids, dtype=np.int64)
        arrs[prefix + "attachment_barycentric"] = np.ascontiguousarray(tr.attachment_barycentric, dtype=np.float32)
        arrs[prefix + "attachment_offsets"] = np.ascontiguousarray(tr.attachment_offsets, dtype=np.float32)
        arrs[prefix + "skin_tets"] = np.ascontiguousarray(tr.skin_tets, dtype=np.int64)
        arrs[prefix + "skin_weights"] = np.ascontiguousarray(tr.skin_weights, dtype=np.float32)
        quality_map[str(s.index)] = dict(tr.quality_stats)
    meta = {
        "schema_version": 1,
        "job_id": job_id,
        "soft_input_hashes": {str(k): v for k, v in soft_input_hashes.items()},
        "quality_stats": quality_map,
        "content_digest": baseline.geometry_digest([], softs),
    }
    try:
        save_job_npz(mesh_cache_path, arrs, meta)
    except OSError as exc:
        if strict:
            raise
        warnings.warn(f"Failed to persist mesh cache {mesh_cache_path}: {exc}", stacklevel=2)


def validate_initial_gpu_geometry(
    initial_positions: Any,
    cloth_faces: Any,
    tet_boundary_faces: Any,
    num_cloth_verts: int,
    body_verts0: np.ndarray,
    body_faces: np.ndarray,
    *,
    body_contact_radius: float = 0.002,
    cloth_contact_radius: float = 0.0015,
    allowed_initial_face_pairs=(),
    certify_separation=False,
) -> dict[str, Any]:
    """Fail-fast pre-DAT check for initial cloth/tet intersections and body penetration."""
    from .hybrid_solver import count_domain_intersections

    pos_np = (
        initial_positions.detach().cpu().numpy()
        if hasattr(initial_positions, "detach")
        else np.asarray(initial_positions)
    ).astype(np.float32, copy=False)
    cf_np = (
        cloth_faces.detach().cpu().numpy()
        if hasattr(cloth_faces, "detach")
        else np.asarray(cloth_faces)
    ).astype(np.int64, copy=False).reshape(-1, 3)
    tf_np = (
        tet_boundary_faces.detach().cpu().numpy()
        if hasattr(tet_boundary_faces, "detach")
        else np.asarray(tet_boundary_faces)
    ).astype(np.int64, copy=False).reshape(-1, 3)

    init_ct, init_cc = count_domain_intersections(pos_np, cf_np, tf_np,
        **({"allowed_initial_face_pairs":allowed_initial_face_pairs} if allowed_initial_face_pairs else {}),
        **({"certify_separation":True} if certify_separation else {}))
    if init_ct > 0 or init_cc > 0:
        raise ValueError(
            f"Pre-DAT initial geometry has triangle interpenetrations "
            f"(cloth_tet={init_ct}, cloth_cloth={init_cc}); fix rest-pose clearance before solving."
        )

    clearance_report: dict[str, Any] = {
        "initial_intersections": {
            "cloth_tet_intersections": int(init_ct),
            "cloth_cloth_intersections": int(init_cc),
        }
    }

    b_verts = np.asarray(body_verts0, dtype=np.float32)
    b_faces = np.asarray(body_faces, dtype=np.int64)
    if len(b_verts) > 0 and len(b_faces) > 0:
        nc = int(num_cloth_verts)
        if nc > 0:
            cloth_clr = check_cloth_body_clearance(
                pos_np[:nc],
                b_verts,
                b_faces,
                min_gap=float(cloth_contact_radius),
            )
            clearance_report["cloth_body"] = cloth_clr
            if int(cloth_clr["penetrating_count"]) > 0:
                raise ValueError(
                    f"Pre-DAT rest cloth penetrates body collider: {cloth_clr['message']}"
                )

        if len(tf_np) > 0:
            tet_surface_ids = np.unique(tf_np.ravel())
            tet_clr = check_cloth_body_clearance(
                pos_np[tet_surface_ids],
                b_verts,
                b_faces,
                min_gap=float(body_contact_radius),
            )
            clearance_report["tet_boundary_body"] = tet_clr
            if int(tet_clr["penetrating_count"]) > 0:
                raise ValueError(
                    f"Pre-DAT rest soft-body boundary penetrates body collider: {tet_clr['message']}"
                )

    return clearance_report


def _cleanup_job_checkpoints(checkpoint_dir: Path | None, job_id: str) -> None:
    if checkpoint_dir is None:
        return
    ckpt_dir = Path(checkpoint_dir)
    for fname in (f"{job_id}_state.pt", f"{job_id}_frames.npy", f"{job_id}_mesh_cache.npz"):
        target = ckpt_dir / fname
        if target.exists():
            try:
                target.unlink()
            except OSError:
                pass
    chunks_dir = ckpt_dir / f"{job_id}_frames_chunks"
    if chunks_dir.exists():
        try:
            shutil.rmtree(chunks_dir)
        except OSError:
            pass


@dataclass
class _PreparedCloth:
    index: int
    name: str
    output_pc2: str
    density: float
    stretch_scale: float
    bending_ke: float
    sanitize: SanitizeResult
    orig_frames: np.ndarray  # (T, N_orig, 3) float32 NeDO world
    sim_frames_init: np.ndarray  # (T, M, 3) float32 NeDO world
    sim_pin_mask: np.ndarray  # (M,) bool
    inv_world: np.ndarray  # (T, 4, 4) float32 Blender inv world
    vert_slice: slice
    # 0-based animation frame at which this cloth's kinematic pins are released (None = never).
    pin_release_frame: int | None = None
    material_u: np.ndarray | None = None
    pin_stiffness: float = 0.0
    pin_axes: tuple[bool, bool, bool] = (True, True, True)


@dataclass
class _PreparedSoft:
    index: int
    cage_name: str
    target_body_name: str
    output_pc2: str
    young_modulus: float
    density: float
    min_normal_offset: float
    tet_result: TetBuildResult
    target_frames: np.ndarray  # (T, N_target, 3) float32 NeDO world
    target_weights: np.ndarray  # (N_target,) float32
    target_inv_world: np.ndarray  # (T, 4, 4) float32 Blender inv world
    vert_slice: slice  # slice inside tet domain [0, Nt)
    gravity_scale: float = 1.0
    tissue_config: TissueConfig = field(default_factory=TissueConfig)
    tissue_field: TissueFieldResult | None = None


def _kabsch_rigid(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute rigid transform ``dst ~= (src - c_src) @ R.T + c_dst`` via SVD."""
    src64 = np.asarray(src, dtype=np.float64)
    dst64 = np.asarray(dst, dtype=np.float64)
    c_src = src64.mean(axis=0)
    c_dst = dst64.mean(axis=0)
    if len(src64) < 3:
        return np.eye(3, dtype=np.float64), c_src, c_dst
    a = src64 - c_src
    b = dst64 - c_dst
    h = a.T @ b
    u, _, vt = np.linalg.svd(h)
    rot = vt.T @ u.T
    if np.linalg.det(rot) < 0.0:
        vt[-1, :] *= -1.0
        rot = vt.T @ u.T
    return rot, c_src, c_dst


def _parse_pin_release_frame(raw: Any, num_frames: int) -> int | None:
    """Normalize ``config["clothes"][k]["pin_release_frame"]`` (0-based exported frame index).

    ``None`` / absent / negative / ``>= num_frames`` all mean "never released inside this job"
    and return ``None`` (identical to v0.4.1 behavior). A value ``f_rel`` in ``[0, num_frames)``
    holds the cloth's kinematic pins for frames ``< f_rel`` and frees them at ``f >= f_rel``
    (``0`` means the cloth is free from the very first frame).
    """
    if raw is None or isinstance(raw, bool):
        return None
    f_rel = int(raw)
    if f_rel < 0 or f_rel >= int(num_frames):
        return None
    return f_rel


def _pin_release_schedule(cloths: list[_PreparedCloth], *, hard_only: bool = False) -> dict[int, int]:
    """Map ``cloth list position -> release frame`` for cloths that release inside the job."""
    return {
        pos: int(c.pin_release_frame)
        for pos, c in enumerate(cloths)
        if c.pin_release_frame is not None and (not hard_only or c.pin_stiffness == 0.0)
    }


def _released_cloths_at(schedule: dict[int, int], frame: int) -> frozenset[int]:
    """Cloth list positions whose pins are released when solving animation ``frame``."""
    return frozenset(pos for pos, f_rel in schedule.items() if f_rel <= frame)


def _peek_checkpoint_frame_index(ckpt_path: Path | None) -> int | None:
    """Best-effort read of ``frame_index`` from a resume checkpoint (``None`` if unreadable)."""
    if ckpt_path is None or not Path(ckpt_path).is_file():
        return None
    try:
        import torch

        raw = torch.load(Path(ckpt_path), map_location="cpu", weights_only=True)
        return int(raw["frame_index"])
    except Exception:
        return None


def _skin_target(soft, tet_frames, arrays):
    """Generate the unweighted PC2 samples for one cage's active target."""
    skinned = apply_barycentric_skinning(
        tet_frames, soft.tet_result.skin_tets, soft.tet_result.skin_weights
    )
    key = f"soft_{soft.index}_skin_"
    if key + "triangles" not in arrays:
        return skinned

    from .skin_transfer import SkinPatch

    active = soft.target_weights > 0
    weights = soft.target_weights[active, None].astype(np.float64)
    rim = arrays[key + "rim"]
    if rim.ndim != 3 or rim.shape[::2] != (len(skinned), 3) or not np.isfinite(rim).all():
        raise ValueError("Invalid animated skin patch rim")
    patch = None
    for frame, samples in enumerate(skinned):
        base = soft.target_frames[frame, active].astype(np.float64)
        pose = np.concatenate([base, rim[frame]])
        if patch is None:
            patch = SkinPatch(arrays[key + "triangles"], weights[:, 0], pose, arrays[key + "axis"])
        delta = patch.transfer(pose, (samples - base) * weights)
        # Blender's MESH_CACHE (or the combined-target compositor below)
        # applies the original artist group exactly once.
        skinned[frame] = base + delta / weights
    return skinned


def _prepare_job_meshes(
    config: dict[str, Any],
    arrays: dict[str, np.ndarray],
    outbox_dir: Path,
    cancel_flag: Path | None,
    *,
    checkpoint_dir: Path | None = None,
    job_id: str | None = None,
    frozen: baseline.PortableBaseline | None = None,
) -> tuple[list[_PreparedCloth], list[_PreparedSoft], int, int]:
    """Sanitize cloth garments and tetrahedralize soft-body cages (reusing cached tets on resume)."""
    body_frames = np.asarray(arrays["body_frames"], dtype=np.float32)
    body_faces = np.asarray(arrays["body_faces"], dtype=np.int64)
    num_frames = int(config["num_frames"])
    if body_frames.shape[0] != num_frames:
        raise ValueError(
            f"body_frames frame count {body_frames.shape[0]} != config num_frames {num_frames}"
        )

    seen_pc2_names: set[str] = set()
    from .cloth_controls import parse_compliant_pin, sanitize_garment
    from .dynamic_pins import rigid_attachment_mask
    from .soft_gravity import parse_gravity_scale

    soft_cfgs = config.get("softs") or []
    rigid_attachment_mask(config, soft_cfgs)
    gravity_scales = [parse_gravity_scale(item.get("gravity_scale")) for item in soft_cfgs]
    prepared_cloths: list[_PreparedCloth] = []
    cloth_cursor = 0
    for k, item in enumerate(config.get("cloths") or []):
        _check_cancelled(cancel_flag)
        idx = int(item.get("index", k))
        output_pc2 = _validate_output_pc2_name(
            item.get("output_pc2", f"cloth_{idx}.pc2"),
            outbox_dir,
            seen_pc2_names,
        )
        c_rest = np.asarray(arrays[f"cloth_{idx}_rest"], dtype=np.float32)
        c_frames = np.asarray(arrays[f"cloth_{idx}_frames"], dtype=np.float32)
        c_faces = np.asarray(arrays[f"cloth_{idx}_faces"], dtype=np.int64)
        c_pin_orig = np.asarray(arrays[f"cloth_{idx}_pin_mask"], dtype=bool)
        c_inv_world = np.asarray(arrays[f"cloth_{idx}_inv_world"], dtype=np.float32)

        if c_frames.shape[0] != num_frames:
            raise ValueError(f"cloth_{idx}_frames T={c_frames.shape[0]} != {num_frames}")

        stiffness, axes = parse_compliant_pin(item)
        san = sanitize_garment(c_rest, c_faces, item)
        sim_frames_init = np.ascontiguousarray(c_frames[:, san.orig_to_sim, :], dtype=np.float32)
        sim_pin_mask = c_pin_orig[san.orig_to_sim].copy()
        valid_map = san.sim_to_orig >= 0
        pinned_mapped = valid_map & c_pin_orig
        if np.any(pinned_mapped):
            sim_pin_mask[san.sim_to_orig[pinned_mapped]] = True

        m_verts = len(san.vertices)
        prepared_cloths.append(
            _PreparedCloth(
                index=idx,
                name=str(item.get("name", f"cloth_{idx}")),
                output_pc2=output_pc2,
                density=float(item.get("density", 0.2)),
                stretch_scale=float(item.get("stretch_scale", 1.0)),
                bending_ke=float(item.get("bending_ke", 1e-3)),
                sanitize=san,
                orig_frames=c_frames,
                sim_frames_init=sim_frames_init,
                sim_pin_mask=sim_pin_mask,
                inv_world=c_inv_world,
                vert_slice=slice(cloth_cursor, cloth_cursor + m_verts),
                pin_release_frame=_parse_pin_release_frame(item.get("pin_release_frame"), num_frames),
                material_u=arrays.get(f"cloth_{idx}_u"),
                pin_stiffness=stiffness,
                pin_axes=axes,
            )
        )
        cloth_cursor += m_verts

    soft_input_hashes: dict[int, str] = {}
    soft_outputs_validated: list[tuple[int, dict[str, Any], str]] = []
    for j, item in enumerate(soft_cfgs):
        idx = int(item.get("index", j))
        output_pc2 = _validate_output_pc2_name(
            item.get("output_pc2", f"soft_{idx}_body.pc2"),
            outbox_dir,
            seen_pc2_names,
        )
        soft_outputs_validated.append((idx, item, output_pc2))
        tgt_ref = int(item.get("target_frames_ref", idx))
        tgt_frames_key = (
            f"soft_{idx}_target_frames"
            if f"soft_{idx}_target_frames" in arrays
            else f"soft_{tgt_ref}_target_frames"
        )
        if idx < 0 or idx in soft_input_hashes:
            raise ValueError(f"Invalid or duplicate soft cage index {idx}")
        # Only active vertices participate in skinning. Full and sparse jobs must share one baseline.
        active_weights = np.asarray(arrays[f"soft_{idx}_target_weights"], dtype=np.float32)
        active = active_weights > 0
        soft_input_hashes[idx] = _array_sha256(
            np.asarray(arrays[f"soft_{idx}_cage_rest"], dtype=np.float32),
            np.asarray(arrays[f"soft_{idx}_cage_faces"], dtype=np.int64),
            np.asarray(arrays[f"soft_{idx}_pin_mask"], dtype=bool),
            np.asarray(arrays[tgt_frames_key], dtype=np.float32)[0, active],
            active_weights[active],
            body_frames[0],
            body_faces,
            np.array([float(item.get("min_normal_offset", 0.0035))], dtype=np.float64),
        )

    mesh_cache_path = (
        Path(checkpoint_dir) / f"{job_id}_mesh_cache.npz"
        if checkpoint_dir is not None and job_id is not None and soft_cfgs
        else None
    )
    fixed = bool((config.get("solver") or {}).get("fixed_baseline", False))
    cache_id = job_id
    if fixed and soft_cfgs:
        cache_id = baseline.geometry_key(prepared_cloths, soft_input_hashes)
        if frozen:
            frozen.require(f"{cache_id}.mesh.npz")
        root = frozen.root if frozen else baseline.baseline_root(checkpoint_dir, outbox_dir)
        mesh_cache_path = root / f"{cache_id}.mesh.npz"
    cached_tets = (
        _load_cached_soft_tets(mesh_cache_path, cache_id, soft_input_hashes)
        if mesh_cache_path is not None and cache_id is not None
        else None
    )
    if fixed and mesh_cache_path and mesh_cache_path.exists() and cached_tets is None:
        raise ValueError(f"Invalid fixed mesh baseline {mesh_cache_path}. Restore the original file before retrying.")

    prepared_softs: list[_PreparedSoft] = []
    tet_cursor = 0
    for k, (idx, item, output_pc2) in enumerate(soft_outputs_validated):
        _check_cancelled(cancel_flag)
        cage_rest = np.asarray(arrays[f"soft_{idx}_cage_rest"], dtype=np.float32)
        cage_faces = np.asarray(arrays[f"soft_{idx}_cage_faces"], dtype=np.int64)
        cage_pin_mask = np.asarray(arrays[f"soft_{idx}_pin_mask"], dtype=bool)
        tgt_ref = int(item.get("target_frames_ref", idx))
        tgt_frames_key = (
            f"soft_{idx}_target_frames"
            if f"soft_{idx}_target_frames" in arrays
            else f"soft_{tgt_ref}_target_frames"
        )
        tgt_inv_key = (
            f"soft_{idx}_target_inv_world"
            if f"soft_{idx}_target_inv_world" in arrays
            else f"soft_{tgt_ref}_target_inv_world"
        )
        tgt_frames = np.asarray(arrays[tgt_frames_key], dtype=np.float32)
        tgt_weights = np.asarray(arrays[f"soft_{idx}_target_weights"], dtype=np.float32)
        tgt_inv_world = np.asarray(arrays[tgt_inv_key], dtype=np.float32)

        if tgt_frames.shape[0] != num_frames:
            raise ValueError(f"soft_{idx}_target_frames T={tgt_frames.shape[0]} != {num_frames}")

        min_normal_offset = float(item.get("min_normal_offset", 0.0035))
        if cached_tets is not None and idx in cached_tets:
            tet_res = cached_tets[idx]
        else:
            tet_res = build_soft_body_tets(
                cage_rest,
                cage_faces,
                cage_pin_mask,
                body_frames[0],
                body_faces,
                tgt_frames[0],
                tgt_weights > 0.0,
                min_normal_offset=min_normal_offset,
            )
        n_tet_v = len(tet_res.vertices)
        young_modulus = float(item.get("young_modulus", 6000.0))
        density = float(item.get("density", 950.0))
        tissue_cfg = parse_tissue_config(item)
        tissue_res = (
            None
            if tissue_cfg.is_uniform
            else compute_tissue_field(
                tet_res.vertices,
                tet_res.tets,
                tet_res.pin_mask,
                base_young_pa=young_modulus,
                base_density=density,
                config=tissue_cfg,
            )
        )
        prepared_softs.append(
            _PreparedSoft(
                index=idx,
                cage_name=str(item.get("cage_name", f"soft_{idx}")),
                target_body_name=str(item.get("target_body_name", f"soft_{idx}_body")),
                output_pc2=output_pc2,
                young_modulus=young_modulus,
                density=density,
                min_normal_offset=min_normal_offset,
                tet_result=tet_res,
                target_frames=tgt_frames,
                target_weights=tgt_weights,
                target_inv_world=tgt_inv_world,
                vert_slice=slice(tet_cursor, tet_cursor + n_tet_v),
                gravity_scale=gravity_scales[k],
                tissue_config=tissue_cfg,
                tissue_field=tissue_res,
            )
        )
        tet_cursor += n_tet_v

    if mesh_cache_path is not None and cache_id is not None and prepared_softs:
        if cached_tets is None:
            _save_cached_soft_tets(mesh_cache_path, cache_id, soft_input_hashes, prepared_softs, strict=fixed)
        if fixed:
            meta, _ = load_job_npz(mesh_cache_path)
            if meta.get("content_digest") != baseline.geometry_digest([], prepared_softs):
                raise ValueError(f"Fixed baseline content mismatch: {mesh_cache_path}")
            if frozen:
                frozen.record(mesh_cache_path.name)

    return prepared_cloths, prepared_softs, cloth_cursor, tet_cursor


def _build_tissue_ckpt_meta(softs: list[_PreparedSoft]) -> dict[str, Any]:
    """Return checkpoint metadata fingerprint for non-UNIFORM tissue fields (empty for UNIFORM)."""
    non_uniform = [
        {
            "index": int(s.index),
            "config": s.tissue_config.to_metadata_dict(),
            "scale_sha256": _array_sha256(s.tissue_field.tet_stiffness_scale),
            "density_sha256": _array_sha256(s.tissue_field.tet_density),
        }
        for s in softs
        if getattr(s, "tissue_field", None) is not None and s.tissue_field.preset != "UNIFORM"
    ]
    if not non_uniform:
        return {}
    return {"tissue_fields": non_uniform, "lame_shift": True}


def _build_hybrid_bundle_torch(
    cloths: list[_PreparedCloth],
    softs: list[_PreparedSoft],
    nc: int,
    nt: int,
    device: Any,
    released: frozenset[int] | None = None,
):
    """Assemble ``HybridModelBundle`` on ``device`` from prepared cloth and soft meshes.

    ``released`` optionally lists cloth list positions whose kinematic pins are dropped
    (all-False pin mask); ``None`` / empty keeps every prepared cloth pin (v0.4.1 behavior).
    """
    import torch
    from .hybrid_model import HybridModelBundle

    if cloths:
        cloth_rest_np = np.concatenate([c.sanitize.vertices for c in cloths], axis=0)
        cloth_pos0_np = np.concatenate([c.sim_frames_init[0] for c in cloths], axis=0)
        cloth_faces_parts = []
        cloth_density_parts = []
        cloth_stretch_parts = []
        cloth_bend_parts = []
        for c in cloths:
            nf = len(c.sanitize.faces)
            cloth_faces_parts.append(c.sanitize.faces.astype(np.int64) + c.vert_slice.start)
            cloth_density_parts.append(np.full(nf, c.density, dtype=np.float32))
            cloth_stretch_parts.append(np.full(nf, c.stretch_scale, dtype=np.float32))
            cloth_bend_parts.append(np.full(nf, c.bending_ke, dtype=np.float32))
        cloth_faces_np = np.concatenate(cloth_faces_parts, axis=0)
        cloth_density_np = np.concatenate(cloth_density_parts, axis=0)
        cloth_stretch_np = np.concatenate(cloth_stretch_parts, axis=0)
        cloth_bend_np = np.concatenate(cloth_bend_parts, axis=0)
        cloth_pin_np = np.concatenate(
            [
                np.zeros_like(c.sim_pin_mask) if c.pin_stiffness or (released and pos in released) else c.sim_pin_mask
                for pos, c in enumerate(cloths)
            ],
            axis=0,
        )
    else:
        cloth_rest_np = np.empty((0, 3), dtype=np.float32)
        cloth_pos0_np = np.empty((0, 3), dtype=np.float32)
        cloth_faces_np = np.empty((0, 3), dtype=np.int64)
        cloth_density_np = None
        cloth_stretch_np = None
        cloth_bend_np = None
        cloth_pin_np = np.empty(0, dtype=bool)

    base_young = softs[0].young_modulus if softs else 6000.0
    if softs:
        tet_rest_np = np.concatenate([s.tet_result.vertices for s in softs], axis=0)
        tets_parts = []
        tet_density_parts = []
        tet_scale_parts = []
        for s in softs:
            ntets = len(s.tet_result.tets)
            tets_parts.append(s.tet_result.tets.astype(np.int64) + s.vert_slice.start)
            cage_scale = s.young_modulus / max(base_young, 1e-6)
            tf = getattr(s, "tissue_field", None)
            if tf is None:
                tcfg = getattr(s, "tissue_config", None)
                if tcfg is not None and not tcfg.is_uniform:
                    tf = compute_tissue_field(
                        s.tet_result.vertices,
                        s.tet_result.tets,
                        s.tet_result.pin_mask,
                        base_young_pa=s.young_modulus,
                        base_density=s.density,
                        config=tcfg,
                    )
            if tf is not None and tf.preset != "UNIFORM":
                tet_density_parts.append(np.ascontiguousarray(tf.tet_density, dtype=np.float32))
                tet_scale_parts.append(
                    np.ascontiguousarray(
                        tf.tet_stiffness_scale.astype(np.float64) * cage_scale,
                        dtype=np.float32,
                    )
                )
            else:
                tet_density_parts.append(np.full(ntets, s.density, dtype=np.float32))
                tet_scale_parts.append(np.full(ntets, cage_scale, dtype=np.float32))
        tets_np = np.concatenate(tets_parts, axis=0)
        tet_density_np = np.concatenate(tet_density_parts, axis=0)
        tet_scale_np = np.concatenate(tet_scale_parts, axis=0)
        tet_pin_np = np.concatenate([s.tet_result.pin_mask for s in softs], axis=0)
    else:
        tet_rest_np = np.empty((0, 3), dtype=np.float32)
        tets_np = np.empty((0, 4), dtype=np.int64)
        tet_density_np = None
        tet_scale_np = None
        tet_pin_np = np.empty(0, dtype=bool)

    pin_mask_np = np.concatenate((cloth_pin_np, tet_pin_np), axis=0)

    def _t(arr, dtype=torch.float32):
        return None if arr is None else torch.as_tensor(np.ascontiguousarray(arr), dtype=dtype, device=device)

    bundle = HybridModelBundle(
        cloth_rest=_t(cloth_rest_np, torch.float32),
        cloth_faces=_t(cloth_faces_np, torch.long),
        tet_rest=_t(tet_rest_np, torch.float32),
        tets=_t(tets_np, torch.long),
        cloth_positions=_t(cloth_pos0_np, torch.float32),
        tet_positions=_t(tet_rest_np, torch.float32),
        cloth_density=_t(cloth_density_np, torch.float32),
        cloth_stretch_scale=_t(cloth_stretch_np, torch.float32),
        cloth_bending_ke=_t(cloth_bend_np, torch.float32),
        tet_density=_t(tet_density_np, torch.float32),
        tet_stiffness_scale=_t(tet_scale_np, torch.float32),
        tet_cage_ids=_t(np.concatenate([np.full(len(s.tet_result.vertices), s.index, dtype=np.int64)
                                        for s in softs]), torch.long) if softs else None,
        pin_mask=_t(pin_mask_np, torch.bool),
    )
    return bundle, base_young


def _build_cloth_pin_trajs(
    cloths: list[_PreparedCloth],
    num_frames: int,
    device: Any,
    released: frozenset[int] | None = None,
) -> list[Any]:
    """Per-cloth pinned-vertex target trajectories ``(T, P, 3)`` (empty ``(T, 0, 3)`` if free/released)."""
    import torch

    trajs: list[torch.Tensor] = []
    for c_pos, c in enumerate(cloths):
        if not c.pin_stiffness and np.any(c.sim_pin_mask) and not (released and c_pos in released):
            pts = c.sim_frames_init[:, c.sim_pin_mask, :]
            trajs.append(torch.as_tensor(np.ascontiguousarray(pts), dtype=torch.float32, device=device))
        else:
            trajs.append(torch.empty((num_frames, 0, 3), dtype=torch.float32, device=device))
    return trajs


def _normalize_soft_external_accel(
    arrays: dict[str, np.ndarray],
    num_frames: int,
    num_softs: int,
) -> np.ndarray | None:
    """Load and validate optional ``soft_external_accel`` from ``job.npz``.

    Contract (NeDO world space, float32, units m/s^2):
    - Omitted (key absent): returns ``None`` (backward-compatible fast path).
    - Shape ``(num_frames, 3)``: broadcast to all ``num_softs`` soft regions.
    - Shape ``(num_frames, num_softs, 3)``: independent acceleration per soft region
      (axis 1 matches ``config["softs"]`` order).

    Returns a contiguous ``float32`` array of shape ``(num_frames, num_softs, 3)``
    when present, or ``None`` when omitted.
    """
    if "soft_external_accel" not in arrays:
        return None
    raw = np.ascontiguousarray(arrays["soft_external_accel"], dtype=np.float32)
    if not np.all(np.isfinite(raw)):
        raise ValueError("soft_external_accel contains non-finite (NaN/Inf) values")
    if raw.ndim == 2:
        if raw.shape != (num_frames, 3):
            raise ValueError(
                f"soft_external_accel 2-D shape must be ({num_frames}, 3), got {raw.shape}"
            )
        return np.ascontiguousarray(
            np.repeat(raw[:, None, :], num_softs, axis=1),
            dtype=np.float32,
        )
    if raw.ndim == 3:
        if raw.shape != (num_frames, num_softs, 3):
            raise ValueError(
                f"soft_external_accel 3-D shape must be ({num_frames}, {num_softs}, 3), got {raw.shape}"
            )
        return raw
    raise ValueError(
        f"soft_external_accel must have shape ({num_frames}, 3) or "
        f"({num_frames}, {num_softs}, 3), got {raw.shape}"
    )


def _build_soft_free_masks(
    softs: list[_PreparedSoft],
    nc: int,
    n_total: int,
    perm: Any,
    pinned: Any,
) -> list[tuple[int, Any]]:
    """Build per-soft boolean masks over post-Morton vertices ``[0..n_total)``.

    Under ``reorder_hybrid(bundle)``, ``new_vert[i] == old_vert[perm[i]]`` while
    cloth stays strictly in ``[0..nc)`` and tets in ``[nc..n_total)``. Each
    returned ``(soft_pos, free_mask_s)`` selects ONLY free (``~pinned``) vertices
    belonging to ``softs[soft_pos]`` and NEVER cloth or pinned vertices.
    """
    import torch

    device = perm.device
    not_pinned = ~pinned.to(device=device, dtype=torch.bool)
    masks: list[tuple[int, torch.Tensor]] = []
    for soft_pos, s in enumerate(softs):
        orig_mask = torch.zeros(n_total, dtype=torch.bool, device=device)
        orig_mask[nc + s.vert_slice.start : nc + s.vert_slice.stop] = True
        reordered_mask = orig_mask[perm]
        if nc > 0:
            reordered_mask[:nc] = False
        free_mask_s = reordered_mask & not_pinned
        if bool(free_mask_s.any()):
            masks.append((soft_pos, free_mask_s))
    return masks


def _enable_soft_gravity(solver, softs, nc, perm):
    if all(s.gravity_scale == 1.0 for s in softs):
        return
    import torch
    from .soft_gravity import SoftGravityCompensationEnergy

    model = solver.model
    compensation = model.vertex_mass.new_zeros(len(perm))
    for s in softs:
        compensation[nc + s.vert_slice.start : nc + s.vert_slice.stop] = 1.0 - s.gravity_scale
    compensation = compensation[perm]
    ids = torch.nonzero((compensation != 0.0) & ~model.pinned).flatten()
    if len(ids):
        force = compensation[ids] * model.vertex_mass[ids] * model.config.gravity
        solver.energy = SoftGravityCompensationEnergy(
            solver.energy, ids, force, {s.index: s.gravity_scale for s in softs}
        )
        solver.iteration_graph = None


def _build_soft_damping_masks(
    softs: list[_PreparedSoft],
    nc: int,
    n_total: int,
    perm: Any,
    pinned: Any,
) -> list[tuple[Any, Any]]:
    """Build per-soft ``(free_mask_s, pin_mask_s)`` boolean masks over post-Morton vertices.

    Used for ribcage-relative viscoelastic velocity damping on soft-body tetrahedral
    vertices ONLY (cloth ``[0..nc)`` stays completely untouched and airy).
    """
    import torch

    device = perm.device
    pin_bool = pinned.to(device=device, dtype=torch.bool)
    not_pinned = ~pin_bool
    masks: list[tuple[torch.Tensor, torch.Tensor]] = []
    for s in softs:
        orig_mask = torch.zeros(n_total, dtype=torch.bool, device=device)
        orig_mask[nc + s.vert_slice.start : nc + s.vert_slice.stop] = True
        reordered_mask = orig_mask[perm]
        if nc > 0:
            reordered_mask[:nc] = False
        free_mask_s = reordered_mask & not_pinned
        pin_mask_s = reordered_mask & pin_bool
        if bool(free_mask_s.any()):
            masks.append((free_mask_s, pin_mask_s))
    return masks


def _apply_soft_viscoelastic_damping(
    state: Any,
    soft_damp_masks: list[tuple[Any, Any]],
    damping_rate: float,
    elapsed_dt: float,
    solver: Any | None = None,
) -> None:
    """Apply ribcage-relative exponential velocity damping strictly to free soft-body tets.

    For each soft region ``(free_m, pin_m)``, damps ``(v_free - v_pin_mean)`` by
    ``exp(-damping_rate * elapsed_dt)``. On moving characters, rigid ribcage motion
    ``v_pin_mean`` is preserved with zero artificial air-drag lag; on static holds,
    residual elastic oscillation decays smoothly without affecting cloth vertices.
    """
    if damping_rate <= 0.0 or elapsed_dt <= 0.0 or not soft_damp_masks:
        return
    decay = math.exp(-float(damping_rate) * float(elapsed_dt))
    vel = state.velocity
    for free_m, pin_m in soft_damp_masks:
        if bool(pin_m.any()):
            v_ref = vel[pin_m].mean(dim=0, keepdim=True)
            vel[free_m] = v_ref + (vel[free_m] - v_ref) * decay
        else:
            vel[free_m].mul_(decay)
    prev_vel = getattr(state, "previous_velocity", None)
    if prev_vel is not None:
        for free_m, pin_m in soft_damp_masks:
            if bool(pin_m.any()):
                pv_ref = prev_vel[pin_m].mean(dim=0, keepdim=True)
                prev_vel[free_m] = pv_ref + (prev_vel[free_m] - pv_ref) * decay
            else:
                prev_vel[free_m].mul_(decay)
    if solver is not None and getattr(solver, "iteration_graph", None) is not None:
        solver.iteration_graph.resident = None


@dataclass(frozen=True)
class _NormalizationSelection:
    requested: str | None  # None means the manifest-verified job omitted the setting.
    effective: str

    def metadata(self) -> dict[str, Any]:
        return {
            "normalization_mode_requested": self.requested,
            "normalization_mode": self.effective,
        }


def _select_normalization_mode(solver_cfg, *, cpu_host: bool, cage_count: int,
                               experimental_modes: bool = False) -> _NormalizationSelection:
    """Resolve once, without rewriting the signed job or changing legacy defaults."""
    requested = solver_cfg.get("normalization_mode")
    if "normalization_mode" in solver_cfg and (
        not isinstance(requested, str) or requested not in ("dual_domain", "per_cage", "unified")
    ):
        raise ValueError(
            "normalization_mode must be 'dual_domain', 'per_cage' or 'unified', "
            f"got {requested!r}"
        )
    mode = "dual_domain" if requested is None else requested
    if not cpu_host or mode == "per_cage" or (experimental_modes and requested is not None):
        return _NormalizationSelection(requested, mode)
    if mode == "dual_domain" and cage_count <= 1:
        # Preserve the previously qualified CPU/native implementation for this
        # equivalent partition. Report the alias without rewriting the job.
        return _NormalizationSelection(requested, "per_cage")
    raise ValueError("CPU comparison requires per_cage (or dual_domain with at most one cage)")


def _require_native_normalization(resident_backend, mode: str) -> None:
    if resident_backend is None or mode == "per_cage":
        return
    supported = getattr(resident_backend, "supported_normalization_modes", ())
    if not isinstance(supported, (tuple, list, set, frozenset)) or mode not in supported:
        raise ValueError(f"Native AMD backend has not advertised normalization_mode={mode!r}")


def _cpu_normalization_slots(solver, mode: str) -> dict[str, Any]:
    """Attest the network's built groups, not an assumed shape inferred from settings."""
    info = solver.domain_info
    order = list(solver.domain_order)
    sizes = [int(indices.numel()) for indices, _, _ in solver.optimizer.domains]
    hybrid_dual = mode == "dual_domain" and info.is_hybrid
    expected = (list(info.per_cage_order) if mode == "per_cage"
                else ["cloth", "tet"] if hybrid_dual else ["unified"])
    if (order != expected or len(sizes) != len(order) or not sizes or any(n <= 0 for n in sizes)
            or sum(sizes) != info.num_total_verts
            or (hybrid_dual and sizes != [info.num_cloth_verts, info.num_tet_verts])):
        raise RuntimeError(f"CPU host built incompatible optimizer domains for normalization_mode={mode!r}")
    return {"optimizer_domain_order": order, "optimizer_domain_sizes": sizes}


def _check_native_normalization_receipt(receipt, mode: str, slot_metadata: dict[str, Any]) -> None:
    """An experimental mode cannot publish a result without its mode-matched device receipt."""
    if not isinstance(receipt, dict):
        raise ValueError("Native AMD backend did not produce a result receipt")
    if mode == "per_cage" and "normalization_mode" not in receipt:
        return  # Preserve the published per-cage receipt contract.
    if receipt.get("normalization_mode") != mode:
        raise ValueError(f"Native AMD receipt did not attest normalization_mode={mode!r}")
    if mode != "per_cage":
        for field in ("optimizer_domain_order", "optimizer_domain_sizes"):
            claimed = receipt.get(field)
            if (not isinstance(claimed, list) or not claimed
                    or claimed != slot_metadata.get(field)
                    or (field == "optimizer_domain_sizes" and any(type(v) is not int for v in claimed))):
                raise ValueError(f"Native AMD receipt does not match solved {field}")


def _solver_budget(cfg):
    draft = bool(cfg.get("draft_mode", False))
    substeps = max(int(cfg.get("substeps", 5)), 1)
    iterations = int(cfg.get("iterations", 30))
    if draft:
        substeps, iterations = min(substeps, 3), min(iterations, 24)
    return substeps, iterations, draft


def _run_mock_solve(
    config: dict[str, Any],
    body_frames: np.ndarray,
    cloths: list[_PreparedCloth],
    softs: list[_PreparedSoft],
    nc: int,
    nt: int,
    outbox_dir: Path,
    job_id: str,
    cancel_flag: Path | None,
    soft_external_accel: np.ndarray | None = None,
    *,
    body_faces: np.ndarray,
    frozen: baseline.PortableBaseline | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Deterministic pure-CPU elastic-sag + harmonic cloth wave solve exercising the full pipeline."""
    num_frames = int(config["num_frames"])
    fps = max(float(config.get("fps", 30.0)), 1.0)
    solver_cfg = config.get("solver") or {}
    substeps, iterations, draft = _solver_budget(solver_cfg)
    if draft and iterations < 18:
        raise ValueError(f"Draft solve requires iterations >= 18 (got {iterations})")
    dt = 1.0 / (fps * substeps)
    pre_roll_seconds = float(solver_cfg.get("pre_roll_seconds", 0.6))
    soft_damping = max(0.0, float(solver_cfg.get("soft_damping", 0.0)))
    n_total = nc + nt
    from .cloth_controls import ClothControls
    from .dynamic_pins import prepare_pin_motion, rigid_attachment_mask

    cloth_controls = (ClothControls(config, cloths) if config.get("cross_stitches")
                      or solver_cfg.get("post_release_friction") is not None else None)
    pin_motion = None
    if any(rigid_attachment_mask(config, softs)):
        pin_motion = prepare_pin_motion(config, softs, body_frames, body_faces, outbox_dir, None,
                                        check_cancel=lambda: _check_cancelled(cancel_flag))

    # Exercise real HybridModelBundle + per-domain Morton + HybridModelBuilder whenever CPU torch is installed.
    perm_np: np.ndarray | None = None
    inv_perm_np: np.ndarray | None = None
    torch_verified = False
    model_stats: dict[str, Any] = {}
    cloth_faces_merged = None
    tet_bfaces_merged = None
    release_schedule = _pin_release_schedule(cloths)
    hard_release_schedule = _pin_release_schedule(cloths, hard_only=True)
    released_now = _released_cloths_at(release_schedule, 0)
    reorder_hybrid_fn = None
    if frozen:
        mesh_digest = baseline.geometry_digest(cloths, softs)
        compliant_cloths = {pos for pos, c in enumerate(cloths) if c.pin_stiffness > 0.0}

    try:
        import torch
        from .hybrid_model import HybridModelBuilder, Material, PhysicsConfig, TetMaterial, reorder_hybrid
        from .hybrid_solver import count_domain_intersections

        reorder_hybrid_fn = reorder_hybrid
        bundle, base_young = _build_hybrid_bundle_torch(
            cloths, softs, nc, nt, torch.device("cpu"), released=released_now or None
        )
        perm, inv_perm = reorder_hybrid(bundle)
        if frozen:
            frozen.check_order(mesh_digest, released_now, perm, inv_perm, bundle.pin_slot_perm,
                               compliant_cloths=compliant_cloths)
        perm_np = perm.cpu().numpy()
        inv_perm_np = inv_perm.cpu().numpy()

        global_friction = float(solver_cfg.get("global_friction", 0.6))
        global_poisson = float(solver_cfg.get("global_poisson", 0.42))
        phys_cfg = PhysicsConfig(
            dt=dt,
            body_contact_radius=float(solver_cfg.get("body_contact_radius", 0.002)),
            cloth_contact_radius=float(solver_cfg.get("cloth_contact_radius", 0.0015)),
        )
        model, domain_info = HybridModelBuilder(bundle).build_with_info(
            cloth_material=Material(friction=global_friction),
            tet_material=TetMaterial(
                young_modulus=base_young,
                poisson_ratio=global_poisson,
                friction=global_friction,
            ),
            config=phys_cfg,
            global_friction=global_friction,
            short_tet_contact_filter=solver_cfg.get("short_tet_contact_filter", False),
        )
        torch_verified = True
        ncf = domain_info.num_cloth_faces
        cloth_faces_merged = model.faces[:ncf].cpu().numpy()
        tet_bfaces_merged = model.faces[ncf:].cpu().numpy()
        model_stats = {
            "num_total_verts": domain_info.num_total_verts,
            "num_cloth_verts": domain_info.num_cloth_verts,
            "num_tet_verts": domain_info.num_tet_verts,
            "num_cloth_faces": domain_info.num_cloth_faces,
            "num_tet_boundary_faces": domain_info.num_tet_boundary_faces,
            "num_graph_edges": int(len(model.graph_edges)) if model.graph_edges is not None else 0,
        }
    except ImportError:
        count_domain_intersections = None  # type: ignore[assignment]

    # Precompute per-cloth mobility weights (0 at pinned vertices, smoothly increasing with distance).
    cloth_weights: list[np.ndarray] = []
    for c in cloths:
        rest_v = c.sanitize.vertices.astype(np.float64)
        if len(rest_v) == 0:
            w = np.empty(0, dtype=np.float64)
        elif not c.pin_stiffness and np.any(c.sim_pin_mask):
            pin_pts = rest_v[c.sim_pin_mask]
            # Chunked nearest-pin Euclidean distance.
            d_min = np.full(len(rest_v), np.inf, dtype=np.float64)
            for p in pin_pts:
                d = np.linalg.norm(rest_v - p[None, :], axis=1)
                d_min = np.minimum(d_min, d)
            max_d = max(float(d_min.max()), 1e-6)
            w = np.clip(d_min / max_d, 0.0, 1.0)
            w[c.sim_pin_mask] = 0.0
        else:
            y_range = float(rest_v[:, 1].max() - rest_v[:, 1].min())
            if y_range > 1e-5:
                w = 0.5 + 0.5 * np.clip((rest_v[:, 1].max() - rest_v[:, 1]) / y_range, 0.0, 1.0)
            else:
                w = np.ones(len(rest_v), dtype=np.float64)
        cloth_weights.append(w.astype(np.float64))

    # Precompute per-soft rest positions and free-vertex mobility weights.
    soft_precomp: list[tuple[np.ndarray, np.ndarray]] = []
    for s in softs:
        tr = s.tet_result
        verts = tr.vertices.astype(np.float64)
        if np.any(tr.pin_mask):
            d_min = np.full(len(verts), np.inf, dtype=np.float64)
            for p in verts[tr.pin_mask]:
                d = np.linalg.norm(verts - p[None, :], axis=1)
                d_min = np.minimum(d_min, d)
            max_d = max(float(d_min.max()), 1e-6)
            w = np.clip(d_min / max_d, 0.0, 1.0)
            w[tr.pin_mask] = 0.0
        else:
            w = np.ones(len(verts), dtype=np.float64)
        soft_precomp.append((verts, w))

    out_frames = np.empty((num_frames, n_total, 3), dtype=np.float32)
    soft_accel_disp = [np.zeros(3, dtype=np.float64) for _ in softs]
    soft_accel_vel = [np.zeros(3, dtype=np.float64) for _ in softs]
    # Staged pin release: last two held frames per scheduled cloth and free-fall launch state.
    held_history: dict[int, list[np.ndarray]] = {pos: [] for pos in release_schedule}
    free_fall_state: dict[int, tuple[np.ndarray, np.ndarray, int]] = {}
    gravity_y = -9.81

    for f in range(num_frames):
        _check_cancelled(cancel_flag)
        if release_schedule:
            released_target = _released_cloths_at(release_schedule, f)
            if released_target != released_now:
                hard_changed = (released_target ^ released_now).intersection(hard_release_schedule)
                released_now = released_target
                if reorder_hybrid_fn is not None and hard_changed:
                    # Re-assemble the bundle with the released cloth pins dropped and refresh the permutation.
                    new_bundle, _ = _build_hybrid_bundle_torch(
                        cloths, softs, nc, nt, torch.device("cpu"), released=released_now or None
                    )
                    new_perm, new_inv_perm = reorder_hybrid_fn(new_bundle)
                    if frozen:
                        frozen.check_order(mesh_digest, released_now, new_perm, new_inv_perm,
                                           new_bundle.pin_slot_perm, compliant_cloths=compliant_cloths)
                    perm_np = new_perm.cpu().numpy()
                    inv_perm_np = new_inv_perm.cpu().numpy()
        t_sec = f / fps
        frame_pos = np.empty((n_total, 3), dtype=np.float32)
        apply_rest_motion = (f > 0) or (pre_roll_seconds > 0.0)

        # Cloth deterministic harmonic wave + gentle gravity drape.
        for c_pos, (c, w) in enumerate(zip(cloths, cloth_weights)):
            if c_pos in released_now:
                # Released cloth: pure free-fall under gravity from its last held state.
                launch = free_fall_state.get(c_pos)
                if launch is None:
                    hist = held_history[c_pos]
                    if hist:
                        x0 = hist[-1]
                        v0 = (hist[-1] - hist[-2]) * fps if len(hist) >= 2 else np.zeros_like(x0)
                        f0 = f - 1
                    else:
                        x0 = c.sim_frames_init[0].astype(np.float64)
                        v0 = np.zeros_like(x0)
                        f0 = 0
                    launch = (x0, v0, f0)
                    free_fall_state[c_pos] = launch
                x0, v0, f0 = launch
                tau = (f - f0) / fps
                pos_free = x0 + v0 * tau
                pos_free[:, 1] += 0.5 * gravity_y * tau * tau
                frame_pos[c.vert_slice] = pos_free.astype(np.float32)
                continue
            base = c.sim_frames_init[f].astype(np.float64)
            if not apply_rest_motion:
                frame_pos[c.vert_slice] = base.astype(np.float32)
                if c_pos in held_history:
                    held_history[c_pos] = (held_history[c_pos] + [base.copy()])[-2:]
                continue
            rest_v = c.sanitize.vertices.astype(np.float64)
            stiff_factor = 1.0 / math.sqrt(max(c.stretch_scale, 0.1))
            phase = 2.0 * math.pi * (1.25 * t_sec) + 6.0 * rest_v[:, 0]
            disp = np.zeros_like(base)
            # Gravity drape (-Y in NeDO) + smooth harmonic wave along Z/X.
            disp[:, 1] = -0.006 * stiff_factor * (w**1.5)
            disp[:, 2] = 0.008 * stiff_factor * w * np.sin(phase)
            disp[:, 0] = 0.003 * stiff_factor * w * np.cos(phase)
            if c.pin_stiffness:
                # Implicit spring response around the preview displacement,
                # with unit effective mass in this procedural solve.
                disp[c.sim_pin_mask] /= 1.0 + c.pin_stiffness * dt**2 * np.asarray(c.pin_axes)
            held_pos = base + disp
            frame_pos[c.vert_slice] = held_pos.astype(np.float32)
            if c_pos in held_history:
                held_history[c_pos] = (held_history[c_pos] + [held_pos.copy()])[-2:]

        # Soft-body deterministic rigid tracking + elastic gravity sag + damped bounce
        # + optional soft_external_accel spring-mass response on free vertices only.
        for soft_pos, (s, (rest_v, w)) in enumerate(zip(softs, soft_precomp)):
            tr = s.tet_result
            track = pin_motion.rigid_tracks.get(soft_pos) if pin_motion is not None else None
            if track is not None:
                rigid_pos = track.transform(rest_v, f)
                pin_t = rigid_pos[tr.pin_mask]
            elif np.any(tr.pin_mask):
                pin_t = evaluate_attachment_targets(
                    body_frames[f],
                    tr.attachment_body_ids,
                    tr.attachment_barycentric,
                    tr.attachment_offsets,
                ).astype(np.float64)
                rot, c_src, c_dst = _kabsch_rigid(rest_v[tr.pin_mask], pin_t)
                rigid_pos = (rest_v - c_src[None, :]) @ rot.T + c_dst[None, :]
            else:
                rigid_pos = rest_v.copy()
                pin_t = None

            compliance = min(max(6000.0 / max(s.young_modulus, 500.0), 0.25), 2.5)
            pos_t = rigid_pos.copy()
            if apply_rest_motion:
                sag_y = -0.005 * compliance * w
                damp_k = 0.4 + 0.35 * soft_damping
                osc_y = 0.003 * compliance * w * math.sin(2.0 * math.pi * 2.0 * t_sec) * math.exp(-damp_k * t_sec)
                pos_t[:, 1] += s.gravity_scale * (sag_y + osc_y)

            if soft_external_accel is not None and f > 0:
                a_ext = soft_external_accel[f, soft_pos].astype(np.float64)
                k_spring = 400.0 / compliance
                c_damp = max(14.0, 6.0 + 1.4 * soft_damping)
                denom = 1.0 + c_damp * dt + k_spring * (dt * dt)
                vel_s = soft_accel_vel[soft_pos]
                disp_s = soft_accel_disp[soft_pos]
                for _ in range(substeps):
                    vel_s = (vel_s + dt * (a_ext - k_spring * disp_s)) / denom
                    disp_s = disp_s + dt * vel_s
                soft_accel_vel[soft_pos] = vel_s
                soft_accel_disp[soft_pos] = disp_s
                pos_t += w[:, None] * disp_s[None, :]

            if pin_t is not None:
                pos_t[tr.pin_mask] = pin_t
            frame_pos[nc + s.vert_slice.start : nc + s.vert_slice.stop] = pos_t.astype(np.float32)

        if cloth_controls is not None and config.get("cross_stitches"):
            fixed = np.concatenate([c.sim_pin_mask if not c.pin_stiffness and pos not in released_now
                                    else np.zeros_like(c.sim_pin_mask) for pos, c in enumerate(cloths)])
            cloth_controls.preview_cross_stitches(frame_pos[:nc], fixed, f, dt)
            for pos in release_schedule.keys() - released_now:
                held_history[pos][-1] = frame_pos[cloths[pos].vert_slice].astype(np.float64)

        # Round-trip through Morton permutation when torch verified to prove perm/inv_perm fidelity.
        if perm_np is not None and inv_perm_np is not None:
            permuted = frame_pos[perm_np]
            frame_pos = permuted[inv_perm_np]

        out_frames[f] = frame_pos
        frac = 0.15 + 0.72 * ((f + 1) / max(num_frames, 1))
        _write_status(
            outbox_dir,
            job_id,
            "solving",
            progress=frac,
            message=f"Mock-solved frame {f + 1}/{num_frames}",
            frame=f + 1,
            total_frames=num_frames,
        )

    intersections = {"cloth_tet_intersections": 0, "cloth_cloth_intersections": 0}
    if torch_verified and count_domain_intersections is not None and perm_np is not None:
        last_permuted = out_frames[-1][perm_np]
        ct, cc = count_domain_intersections(last_permuted, cloth_faces_merged, tet_bfaces_merged)
        intersections = {
            "cloth_tet_intersections": int(ct),
            "cloth_cloth_intersections": int(cc),
        }

    metrics = {
        "mode": "mock_solve",
        "torch_verified": torch_verified,
        "normalization_mode": str(solver_cfg.get("normalization_mode", "dual_domain")),
        "has_soft_external_accel": bool(soft_external_accel is not None),
        "model": model_stats,
        "final_intersections": intersections,
        "soft_gravity_scales": {str(s.index): s.gravity_scale for s in softs},
    }
    if draft:
        metrics.update(draft_mode=True, substeps=substeps, iterations=iterations, dt=dt)
    if cloth_controls is not None:
        metrics.update(cloth_controls.stitch_metrics())
        if cloth_controls.post_release_friction is not None:
            frame = cloth_controls.post_release_frame
            metrics.update(post_release_frame=frame,
                           post_release_friction_applied=frame is not None and frame < num_frames)
    if release_schedule:
        metrics["pin_release_frames"] = {cloths[pos].name: int(f_rel) for pos, f_rel in release_schedule.items()}
    tissue_summary = {
        str(s.index): s.tissue_field.summary_dict()
        for s in softs
        if getattr(s, "tissue_field", None) is not None and s.tissue_field.preset != "UNIFORM"
    }
    if tissue_summary:
        metrics["tissue_fields"] = tissue_summary
    return out_frames, metrics


def _run_neural_solve(
    config: dict[str, Any],
    body_frames_np: np.ndarray,
    body_faces_np: np.ndarray,
    cloths: list[_PreparedCloth],
    softs: list[_PreparedSoft],
    nc: int,
    nt: int,
    weights_path: Path,
    checkpoint_dir: Path | None,
    outbox_dir: Path,
    job_id: str,
    cancel_flag: Path | None,
    soft_external_accel: np.ndarray | None = None,
    run_info: dict[str, Any] | None = None,
    pause_after: int | None = None,
    frozen: baseline.PortableBaseline | None = None,
    cpu_checkout: Path | None = None,
    resident_backend: Any | None = None,
    capture_frame_state: bool = False,
    normalization: _NormalizationSelection | None = None,
    native_checkpoint: Any | None = None,
    native_attachment: Any | None = None,
    diagnostics_dir: Path | None = None,
    overlap_stencils=None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Common frame driver. CPU is only for explicitly requested development comparisons."""
    diagnostics_dir = outbox_dir if diagnostics_dir is None else diagnostics_dir
    solver_cfg_dict = config.get("solver") or {}
    if normalization is None:
        normalization = _select_normalization_mode(
            solver_cfg_dict, cpu_host=cpu_checkout is not None, cage_count=len(softs)
        )
        _require_native_normalization(resident_backend, normalization.effective)
    norm_mode = normalization.effective

    import torch
    if cpu_checkout is None:
        from nedo.config import (
            Material, PhysicsConfig, TetMaterial, inference_weights,
            load_checkpoint as load_nedo_weights, resolve_device,
        )
        from nedo.nn.network import LearnedOptimizer
        from nedo.scene import attachment_targets
        from nedo.state import Control
        device = resolve_device()
    else:
        from .cpu_reference import CpuReferenceSolver, CpuRuntime
        from .hybrid_model import Material, PhysicsConfig, TetMaterial
        device = torch.device("cpu")
        runtime = CpuRuntime(cpu_checkout, weights_path)
        Control = runtime.state.Control

        def attachment_targets(body, indices, bary, offsets):
            return torch.from_numpy(evaluate_attachment_targets(
                body.numpy(), indices.numpy(), bary.numpy(), offsets.numpy()))

    from .hybrid_model import HybridModelBuilder, reorder_hybrid
    from .hybrid_solver import HybridSolver, default_hybrid_solver_config, transfer_state_to_new_ordering

    num_frames = int(config["num_frames"])
    pinch_option = solver_cfg_dict.get("soft_pinch_recovery", False)
    if type(pinch_option) is not bool:
        raise ValueError("soft_pinch_recovery must be boolean")
    from .pinch_recovery import PinchRecovery
    component_filter = solver_cfg_dict.get("broadphase_component_filter",False)
    if type(component_filter) is not bool:
        raise ValueError("broadphase_component_filter must be boolean")
    if component_filter and cpu_checkout is None:
        raise ValueError("Component broadphase filter currently requires CPU or AMD OpenCL backend")
    fps = max(float(config.get("fps", 30.0)), 1.0)
    substeps, iterations, draft = _solver_budget(solver_cfg_dict)
    pinch_policy = PinchRecovery(pinch_option, int(config.get("frame_start",0)),num_frames,substeps)
    dt = 1.0 / (fps * substeps)
    pre_roll_seconds = float(solver_cfg_dict.get("pre_roll_seconds", 0.6))
    global_friction = float(solver_cfg_dict.get("global_friction", 0.6))
    global_poisson = float(solver_cfg_dict.get("global_poisson", 0.42))
    closeup_bulk_pa = 0.0
    if "closeup_volume_bulk_pa" in solver_cfg_dict:
        from .cage_volume import parse_closeup_volume_bulk_pa
        closeup_bulk_pa = parse_closeup_volume_bulk_pa(solver_cfg_dict["closeup_volume_bulk_pa"])
    if closeup_bulk_pa:
        from .cage_volume import attach_closeup_volume
        if draft:
            raise ValueError("Close-up volume energy requires the full offline solver budget")
    damping_rate = max(0.0, float(solver_cfg_dict.get("damping_rate", 0.0)))
    soft_damping = max(0.0, float(solver_cfg_dict.get("soft_damping", 0.0)))
    body_contact_radius = float(solver_cfg_dict.get("body_contact_radius", 0.002))
    cloth_contact_radius = float(solver_cfg_dict.get("cloth_contact_radius", 0.0015))

    from .cloth_controls import ClothControls
    from .dynamic_pins import prepare_pin_motion
    from .stability import CageMonitor

    run_info = run_info or {}
    relative = bool(solver_cfg_dict.get("relative_damping", False)) and bool(softs)
    monitor_enabled = bool(solver_cfg_dict.get("cage_diagnostics", False))
    cloth_controls = ClothControls(config, cloths)
    pin_motion = prepare_pin_motion(config, softs, body_frames_np, body_faces_np, diagnostics_dir, device,
                                    check_cancel=lambda: _check_cancelled(cancel_flag))
    release_schedule = _pin_release_schedule(cloths, hard_only=True)
    # frame_index counts completed frames. Build the previous epoch *before* loading its history.
    ckpt_path = frames_ckpt_path = frames_chunks_dir = None
    if checkpoint_dir is not None:
        ckpt_dir = Path(checkpoint_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = ckpt_dir / f"{job_id}_state.pt"
        frames_ckpt_path = ckpt_dir / f"{job_id}_frames.npy"
        frames_chunks_dir = ckpt_dir / f"{job_id}_frames_chunks"
    resume_hint = native_checkpoint.start if native_checkpoint is not None else (_peek_checkpoint_frame_index(ckpt_path) or 0)
    released_now = _released_cloths_at(release_schedule, max(0, resume_hint - 1))

    bundle, base_young = _build_hybrid_bundle_torch(
        cloths, softs, nc, nt, device, released=released_now or None
    )
    perm, inv_perm = reorder_hybrid(bundle)

    phys_cfg = PhysicsConfig(
        dt=dt,
        damping_rate=damping_rate,
        gravity=float(solver_cfg_dict.get("gravity", 9.81)),
        body_contact_radius=body_contact_radius,
        cloth_contact_radius=cloth_contact_radius,
    )
    cloth_mat = Material(friction=global_friction)
    tet_mat = TetMaterial(
        young_modulus=base_young,
        poisson_ratio=global_poisson,
        friction=global_friction,
    )
    model_builder = HybridModelBuilder(bundle)
    eff_tet_self_rings: int | None = None
    eff_query_radius: float | None = None
    amd_broadphase_meta: dict[str, Any] | None = None

    model, domain_info = model_builder.build_with_info(
        cloth_material=cloth_mat,
        tet_material=tet_mat,
        config=phys_cfg,
        filter_rings=2,
        short_tet_contact_filter=solver_cfg_dict.get("short_tet_contact_filter", False),
        global_friction=global_friction,
    )

    if resident_backend is not None:
        from .broadphase_budget import (
            AMD_PAIR_CAPACITY,
            count_broadphase_candidates,
            estimate_amd_broadphase_margin,
        )

        pair_capacity = solver_cfg_dict.get("broadphase_pair_capacity", AMD_PAIR_CAPACITY)
        if type(pair_capacity) is not int or not AMD_PAIR_CAPACITY <= pair_capacity <= 2_097_152:
            raise ValueError("broadphase_pair_capacity must be an integer from 524288 to 2097152")
        dat_gamma = 0.85
        explicit_amd_r = solver_cfg_dict.get("amd_query_radius")
        if explicit_amd_r is not None:
            cand_r0 = float(explicit_amd_r)
            if not math.isfinite(cand_r0) or cand_r0 <= 0.0:
                raise ValueError(f"Invalid amd_query_radius: {explicit_amd_r!r}")
            eff_query_radius = cand_r0
        else:
            cand_r0 = 0.02

        bp_margin = estimate_amd_broadphase_margin(cand_r0, dat_gamma, cloth_contact_radius)
        bp_report = count_broadphase_candidates(
            bundle.initial_positions,
            model.faces,
            model.edges,
            model.vertex_triangle_filter,
            model.edge_edge_filter,
            bp_margin,
            domain_info=domain_info, capacity=pair_capacity, target=pair_capacity*4//5, component_filter=component_filter,
        )

        # Policy A (collision-preserving): expand strictly same-cage tet surface filter rings
        # (leaves 100% of cloth-cloth, cloth-cage, inter-cage pairs & 20mm DAT envelope untouched).
        if not bp_report.fits_target and domain_info.num_tet_boundary_edges > 0:
            for cand_rings in (4, 6):
                cand_model, cand_info = model_builder.build_with_info(
                    cloth_material=cloth_mat,
                    tet_material=tet_mat,
                    config=phys_cfg,
                    filter_rings=2,
                    short_tet_contact_filter=solver_cfg_dict.get("short_tet_contact_filter", False),
                    tet_self_filter_rings=cand_rings,
                    global_friction=global_friction,
                )
                cand_bp = count_broadphase_candidates(
                    bundle.initial_positions,
                    cand_model.faces,
                    cand_model.edges,
                    cand_model.vertex_triangle_filter,
                    cand_model.edge_edge_filter,
                    bp_margin,
                    domain_info=cand_info, capacity=pair_capacity, target=pair_capacity*4//5, component_filter=component_filter,
                )
                model, domain_info, bp_report = cand_model, cand_info, cand_bp
                eff_tet_self_rings = cand_rings
                if bp_report.fits_target:
                    break

        # Policy B (fallback ONLY if still exceeding 80% target after Policy A and radius not pinned):
        if not bp_report.fits_target and explicit_amd_r is None:
            for cand_r in (0.014, 0.012, 0.010):
                m_try = estimate_amd_broadphase_margin(cand_r, dat_gamma, cloth_contact_radius)
                cand_bp = count_broadphase_candidates(
                    bundle.initial_positions,
                    model.faces,
                    model.edges,
                    model.vertex_triangle_filter,
                    model.edge_edge_filter,
                    m_try,
                    domain_info=domain_info, capacity=pair_capacity, target=pair_capacity*4//5, component_filter=component_filter,
                )
                bp_report = cand_bp
                eff_query_radius = cand_r
                if bp_report.fits_target:
                    break

        if not bp_report.fits_capacity:
            raise ValueError(
                f"{bp_report.format_diagnostic()} — exceeds locked {pair_capacity:,} pair capacity. "
                "Rebuild soft cages with Cage Voxel Size >= 0.010 m (recommended) or reduce cloth triangles."
            )

        amd_broadphase_meta = {
            **bp_report.to_dict(),
            "tet_self_filter_rings": eff_tet_self_rings,
            "query_radius": float(eff_query_radius if eff_query_radius is not None else cand_r0),
        }

    # Pre-DAT fail-fast checks: zero rest cloth<->tet / cloth<->cloth intersections and zero body penetration.
    ncf = domain_info.num_cloth_faces
    audited_faces = cloth_controls.initial_contact_faces(bundle.initial_positions,model.faces[:ncf],inv_perm)
    guard = None
    overlap_opts = {}
    if overlap_stencils is not None and len(overlap_stencils):
        from .initial_overlap import OverlapDAT, as_numpy, solver_face_ids
        if resume_hint or (resident_backend is not None and not getattr(resident_backend,"supports_animation_overlap",False)):
            raise ValueError("Cannot resume or run native backend without validated initial overlap support")
        guarded = as_numpy(inv_perm)[overlap_stencils]
        overlap_opts["allowed_initial_face_pairs"] = solver_face_ids(guarded,as_numpy(model.faces[:ncf]))
    initial_clearance = validate_initial_gpu_geometry(
        bundle.initial_positions,
        audited_faces,
        model.faces[ncf:],
        domain_info.num_cloth_verts,
        body_frames_np[0],
        body_faces_np,
        body_contact_radius=body_contact_radius,
        cloth_contact_radius=cloth_contact_radius,
        **({"certify_separation":True} if overlap_opts else {}), **overlap_opts,
    )

    if cpu_checkout is None:
        weights = inference_weights(load_nedo_weights(Path(weights_path).resolve()))
        network = LearnedOptimizer(**weights["config"]["network"]).to(device).eval()
        network.load_state_dict(weights["network"])

    body_frames_t = torch.as_tensor(np.ascontiguousarray(body_frames_np), dtype=torch.float32, device=device)
    body_faces_t = torch.as_tensor(np.ascontiguousarray(body_faces_np), dtype=torch.long, device=device)

    def new_solver():
        if cpu_checkout is not None:
            cfg_overrides: dict[str, Any] = {
                "iterations": iterations,
                "allow_draft": draft,
                "cuda_graph": False,
                "reuse_contacts": False,
            }
            if resident_backend is not None and eff_query_radius is not None:
                cfg_overrides["query_radius"] = float(eff_query_radius)
            cfg = default_hybrid_solver_config(**cfg_overrides)
            created = CpuReferenceSolver(
                runtime, model, body_faces_t, config=cfg, resident_backend=resident_backend,
                normalization_mode=norm_mode,
            )
            if resident_backend is not None:
                created.broadphase_pair_capacity = pair_capacity
            created.broadphase_component_filter = component_filter
            if component_filter:
                created.detector.enable_component_filter()
            if created.normalization_mode != norm_mode:
                raise RuntimeError(f"CPU host silently changed normalization_mode={norm_mode!r}")
            if closeup_bulk_pa:
                attach_closeup_volume(created, closeup_bulk_pa)
            return created
        if component_filter:
            raise ValueError("Component broadphase filter currently requires CPU or AMD OpenCL backend")
        # Pin updates must pass through the predictor and DAT.
        created = HybridSolver(model, network, body_faces_t,
                            config=default_hybrid_solver_config(iterations=iterations, allow_draft=draft,
                                 **({"cuda_graph":False,"reuse_contacts":False} if overlap_opts or pinch_option or closeup_bulk_pa else {})),
                            prescribe_pins=False, normalization_mode=norm_mode, domain_info=domain_info)
        if closeup_bulk_pa:
            attach_closeup_volume(created, closeup_bulk_pa)
        return created

    solver = new_solver()
    slot_metadata = _cpu_normalization_slots(solver, norm_mode) if cpu_checkout is not None else {}
    compliant_cloths = {pos for pos, c in enumerate(cloths) if c.pin_stiffness > 0.0}
    native_attachment_targets = None
    if native_attachment is not None:
        load_upstream = CpuRuntime._source(cpu_checkout)
        attachment_filter = load_upstream("collision.topology").stitch_contact_filter_keys
        attachment_target = load_upstream("scene").attachment_targets

    def bind_epoch(positions=None, frame=0):
        nonlocal native_attachment_targets, guard
        if relative:
            solver.enable_relative_damping(softs, nc, perm, soft_damping)
        _enable_soft_gravity(solver, softs, nc, perm)
        cloth_controls.bind(solver, inv_perm, positions=positions, frame=frame)
        # Strict and omitted fields are identical. The narrow moving-body
        # witness is only possible for a disconnected collider.
        if pinch_option or len(getattr(getattr(solver,"body_query",None),"components",()))>1:
            solver._pinch_policy = pinch_policy
            if not getattr(solver.config,"cuda_graph",False) or pinch_option:
                solver.iteration_graph = None
            else:
                # Graph-captured inference may not execute the per-substep
                # Python witness. Multi-body jobs with strict semantics use
                # eager steps as opt-in jobs do.
                from dataclasses import replace as _replace_config
                solver.config = _replace_config(solver.config,cuda_graph=False,reuse_contacts=False)
        if overlap_opts:
            previous = None if guard is None else guard.active.copy()
            guard = OverlapDAT(solver.dat,model,as_numpy(inv_perm)[overlap_stencils],bundle.initial_positions)
            if previous is not None:
                guard.active[:] = previous
            solver._initial_overlap_guard = guard
            if resident_backend is None:
                solver.dat = guard
            else:
                solver.narrow_pairs = False
        if native_attachment is not None:
            native_attachment_targets = native_attachment.bind(
                solver, inv_perm, stitch_filter_keys=attachment_filter, attachment_targets=attachment_target,
            )
        if frozen:
            frozen.check_order(run_info["mesh_sha256"], released_now, perm, inv_perm, bundle.pin_slot_perm,
                               compliant_cloths=compliant_cloths)

    bind_epoch(positions=bundle.initial_positions if resume_hint == 0 else None, frame=max(0, resume_hint - 1))
    # Pre-upload cloth pin trajectories and soft attachment descriptors to GPU.
    cloth_pin_trajs = _build_cloth_pin_trajs(cloths, num_frames, device, released_now)

    soft_attachments: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None] = []
    for s in softs:
        tr = s.tet_result
        if len(tr.attachment_body_ids) > 0:
            soft_attachments.append(
                (
                    torch.as_tensor(np.ascontiguousarray(tr.attachment_body_ids), dtype=torch.long, device=device),
                    torch.as_tensor(np.ascontiguousarray(tr.attachment_barycentric), dtype=torch.float32, device=device),
                    torch.as_tensor(np.ascontiguousarray(tr.attachment_offsets), dtype=torch.float32, device=device),
                )
            )
        else:
            soft_attachments.append(None)

    def _pin_targets_at(frame_idx_prev: int, frame_idx_next: int, alpha: float, body_t: torch.Tensor):
        if not solver.has_pins:
            return None
        parts: list[torch.Tensor] = []
        for traj in cloth_pin_trajs:
            if traj.shape[1] > 0:
                if alpha <= 0.0:
                    parts.append(traj[frame_idx_prev])
                elif alpha >= 1.0:
                    parts.append(traj[frame_idx_next])
                else:
                    parts.append(torch.lerp(traj[frame_idx_prev], traj[frame_idx_next], alpha))
        for soft_pos, att in enumerate(soft_attachments):
            if att is not None:
                att_ids, att_bary, att_off = att
                target = pin_motion.targets(soft_pos, frame_idx_next, alpha) if pin_motion is not None else None
                parts.append(target if target is not None else attachment_targets(body_t, att_ids, att_bary, att_off))
        if not parts:
            return None
        raw_pins = torch.cat(parts, dim=0)
        return bundle.reorder_pin_targets(raw_pins)

    n_total = nc + nt
    out_frames = np.zeros((num_frames, n_total, 3), dtype=np.float32)

    soft_accel_np: np.ndarray | None = None
    soft_accel_t: torch.Tensor | None = None
    soft_accel_frame_nonzero: np.ndarray | None = None
    soft_free_masks: list[tuple[int, torch.Tensor]] = []
    if soft_external_accel is not None and len(softs) > 0:
        soft_accel_np = np.ascontiguousarray(soft_external_accel, dtype=np.float32)
        soft_accel_frame_nonzero = np.any(soft_accel_np != 0.0, axis=(1, 2))
        if bool(np.any(soft_accel_frame_nonzero)):
            soft_accel_t = torch.as_tensor(soft_accel_np, dtype=torch.float32, device=device)
            soft_free_masks = _build_soft_free_masks(softs, nc, n_total, perm, model.pinned)

    soft_damp_masks: list[tuple[torch.Tensor, torch.Tensor]] = (
        _build_soft_damping_masks(softs, nc, n_total, perm, model.pinned)
        if soft_damping > 0.0 and len(softs) > 0 and not relative
        else []
    )

    perm_sha256 = _array_sha256(perm.detach().cpu().numpy())
    tets_sha256 = _array_sha256(model.tets.detach().cpu().numpy()) if model.tets is not None else ""
    experimental_mode = cpu_checkout is not None and norm_mode != "per_cage"
    expected_ckpt_meta = {
        "job_id": job_id,
        "normalization_mode": norm_mode,
        **({**normalization.metadata(), **slot_metadata} if experimental_mode else {}),
        "num_cloth_verts": domain_info.num_cloth_verts,
        "num_tet_verts": domain_info.num_tet_verts,
        "perm_sha256": perm_sha256,
        "tets_sha256": tets_sha256,
        "run_signature": baseline.signature(run_info),
        "cages": [[s.index, s.cage_name] for s in softs],
        "released_cloths": sorted(released_now),
        "release_schedule": sorted([k, v] for k, v in release_schedule.items()),
        **cloth_controls.metadata,
    }
    if soft_accel_np is not None:
        expected_ckpt_meta["soft_accel_sha256"] = _array_sha256(soft_accel_np)
    if damping_rate > 0.0:
        expected_ckpt_meta["damping_rate"] = round(damping_rate, 6)
    if soft_damping > 0.0:
        expected_ckpt_meta["soft_damping"] = round(soft_damping, 6)
    if eff_tet_self_rings is not None:
        expected_ckpt_meta["tet_self_filter_rings"] = int(eff_tet_self_rings)
    if eff_query_radius is not None:
        expected_ckpt_meta["amd_query_radius"] = round(float(eff_query_radius), 6)
    expected_ckpt_meta.update(_build_tissue_ckpt_meta(softs))

    state = None
    start_frame = 0
    last_ckpt_frame = 0
    frames_chunks: list[dict[str, Any]] = []
    pre_roll_done = False
    pre_roll_stats: dict[str, Any] = {"pre_roll_steps": 0, "pre_roll_seconds": 0.0}
    monitor = CageMonitor(config, softs, nc, device, diagnostics_dir,
                          expected_ckpt_meta["run_signature"], dt) if monitor_enabled else None
    monitor_data = None
    diagnostics_log: list[dict[str, Any]] = []
    state_reports: list[str] = []
    if capture_frame_state:
        from .lab_frame_state import save as save_frame_state
        if resume_hint and native_checkpoint is None:
            raise ValueError("Frame-state capture requires a single continuous run")

    if native_checkpoint is not None:
        native_checkpoint.bind(
            run_info, substeps=substeps, iterations=iterations, slots={**normalization.metadata(), **slot_metadata},
            pre_roll_steps=int(round(max(0., pre_roll_seconds) / dt)),
        )
        if resume_hint:
            boundary = native_checkpoint.boundary(solver, expected_ckpt_meta, perm)
            loaded = native_checkpoint.restore(solver, boundary, perm, diagnostics_dir)
            state, saved_meta, state_reports = loaded.state, loaded.driver, loaded.reports
            cloth_controls.validate_ground_positions(state.positions, label="resumes")
            start_frame = resume_hint
            cloth_controls.restore(saved_meta, start_frame, substeps)
            if monitor:
                monitor_data = saved_meta["monitor"]
            diagnostics_log = saved_meta["diagnostics"]
            pre_roll_stats = saved_meta["pre_roll"]
            pre_roll_done = saved_meta["pre_roll_done"]
            out_frames[:start_frame] = loaded.frames

    if ckpt_path is not None and ckpt_path.is_file():
        try:
            loaded_ckpt = solver.load_checkpoint(
                ckpt_path,
                expected_metadata=expected_ckpt_meta,
                validate=True,
            )
            resume_frame = int(loaded_ckpt["frame_index"])
            if not (0 <= resume_frame <= num_frames):
                raise ValueError(
                    f"Checkpoint frame_index out of range: frame_index={resume_frame}, "
                    f"num_frames={num_frames}"
                )
            if resume_frame != resume_hint:
                raise ValueError("Checkpoint frames or event epoch mismatch")
            saved_meta = loaded_ckpt["metadata"]
            if "frames_format" not in saved_meta:
                saved_frames = np.load(frames_ckpt_path, allow_pickle=False)
                if saved_frames.shape != out_frames.shape:
                    raise ValueError(
                        f"Checkpoint frames shape/index mismatch: shape={saved_frames.shape}, "
                        f"expected={out_frames.shape}, frame_index={resume_frame}"
                    )
                if (not np.isfinite(saved_frames[:resume_frame]).all()
                        or saved_meta.get("frames_sha256") != baseline.array_digest(saved_frames[:resume_frame])):
                    raise ValueError("Checkpoint frames or event epoch mismatch")
                out_frames[:resume_frame] = saved_frames[:resume_frame]
                frames_chunks = []
                last_ckpt_frame = 0
            elif saved_meta["frames_format"] == _FRAMES_FORMAT_CHUNKED_V1:
                assert frames_chunks_dir is not None
                frames_chunks = _load_chunked_frames(
                    frames_chunks_dir, saved_meta, out_frames, resume_frame
                )
                last_ckpt_frame = resume_frame
            else:
                raise ValueError(f"Unsupported checkpoint frames_format: {saved_meta['frames_format']!r}")
            state = loaded_ckpt["state"]
            if resume_frame > 0:
                restored_np = state.positions[inv_perm].detach().cpu().numpy()
                if not np.allclose(restored_np, out_frames[resume_frame - 1], rtol=0.0, atol=1e-6):
                    raise ValueError("Checkpoint state.positions does not match saved_frames")
                cloth_controls.validate_ground_positions(state.positions, label="resumes")
            start_frame = resume_frame
            cloth_controls.restore(saved_meta, resume_frame, substeps)
            if monitor:
                monitor_data = saved_meta["monitor"]
            diagnostics_log = saved_meta["diagnostics"]
            pre_roll_stats = saved_meta["pre_roll"]
            pre_roll_done = bool(loaded_ckpt["pre_roll_done"])
        except Exception as exc:
            raise ValueError(f"Incompatible checkpoint for {job_id}. Keep it and use a separate "
                             f"checkpoint directory for a fresh solve: {exc}") from exc

    if state is None:
        state = solver.make_initial_state(bundle.initial_positions)
    if monitor:
        monitor.start(state, monitor_data)
    if pause_after is not None and start_frame >= pause_after and start_frame < num_frames:
        raise _JobPaused(
            f"Checkpoint already at frame {start_frame} (>= pause_after={pause_after}). "
            "Resume without --pause-after."
        )

    # Pre-roll settle (P0-7) before frame 0 output (cancellable via progress_cb).
    if not pre_roll_done and pre_roll_seconds > 0.0:
        _check_cancelled(cancel_flag)
        _write_status(
            outbox_dir,
            job_id,
            "solving",
            progress=0.16,
            message=f"Running pre-roll settle ({pre_roll_seconds:.2f}s)...",
            frame=0,
            total_frames=num_frames,
        )

        def _pre_roll_progress(done_steps: int, total_steps: int) -> None:
            _check_cancelled(cancel_flag)
            frac = 0.16 + 0.04 * (done_steps / max(total_steps, 1))
            _write_status(
                outbox_dir,
                job_id,
                "solving",
                progress=frac,
                message=f"Pre-roll settle {done_steps}/{total_steps}",
                frame=0,
                total_frames=num_frames,
            )

        pin0 = _pin_targets_at(0, 0, 0.0, body_frames_t[0])
        pre_roll_kwargs: dict[str, Any] = {
            "pre_roll_seconds": pre_roll_seconds,
            "pin_targets": pin0,
            "progress_cb": _pre_roll_progress,
        }
        if soft_damping > 0.0 and soft_damp_masks:
            pre_roll_kwargs["chunk_steps"] = min(4, max(1, substeps // 2))
            pre_roll_kwargs["chunk_hook"] = lambda st, n_st: _apply_soft_viscoelastic_damping(
                st, soft_damp_masks, soft_damping, float(n_st) * dt, solver
            )
        if monitor:
            # Preserve the original damping cadence even while observing every substep.
            chunk = pre_roll_kwargs.get("chunk_steps", 1)
            total = round(pre_roll_seconds / dt)

            def observe_settle(st, n_st):
                if soft_damp_masks and (st.frame % chunk == 0 or st.frame == total):
                    _apply_soft_viscoelastic_damping(
                        st, soft_damp_masks, soft_damping, (st.frame % chunk or chunk) * dt, solver)
                monitor.observe(solver, st, inv_perm, body_frames_t[0], pin0, 0, st.frame, "pre_roll")

            pre_roll_kwargs.update(chunk_steps=1, chunk_hook=observe_settle)
        pre_roll_stats = solver.pre_roll(
            state,
            body_frames_t[0],
            **pre_roll_kwargs,
        )
        pre_roll_done = True

    diag_stride = max(1, num_frames // 10)
    ckpt_stride = 10

    with torch.no_grad():
        for f in range(start_frame, num_frames):
            _check_cancelled(cancel_flag)
            if release_schedule:
                released_target = _released_cloths_at(release_schedule, f)
                if released_target != released_now:
                    # Staged pin release: re-assemble bundle/model/solver with the released cloth's
                    # pin mask all-False (other cloths + soft attachments stay pinned) and carry
                    # (positions, velocity) across the new Morton permutation.
                    released_now = released_target
                    old_inv_perm = inv_perm
                    old_solver = solver
                    bundle, _ = _build_hybrid_bundle_torch(
                        cloths, softs, nc, nt, device, released=released_now or None
                    )
                    perm, inv_perm = reorder_hybrid(bundle)
                    model, domain_info = HybridModelBuilder(bundle).build_with_info(
                        cloth_material=cloth_mat,
                        tet_material=tet_mat,
                        config=phys_cfg,
                        filter_rings=2,
                        short_tet_contact_filter=solver_cfg_dict.get("short_tet_contact_filter", False),
                        tet_self_filter_rings=eff_tet_self_rings,
                        global_friction=global_friction,
                    )
                    solver = new_solver()
                    if cpu_checkout is not None and _cpu_normalization_slots(solver, norm_mode) != slot_metadata:
                        raise RuntimeError("Optimizer scale-slot layout changed during pin release")
                    state = transfer_state_to_new_ordering(solver, state, old_inv_perm, perm,
                                                           old_solver=old_solver)
                    del old_solver
                    bind_epoch(positions=state.positions, frame=f)
                    if monitor:
                        monitor.start(state)
                    cloth_pin_trajs = _build_cloth_pin_trajs(cloths, num_frames, device, released_now)
                    if soft_accel_t is not None:
                        soft_free_masks = _build_soft_free_masks(softs, nc, n_total, perm, model.pinned)
                    if soft_damping > 0.0 and len(softs) > 0 and not relative:
                        soft_damp_masks = _build_soft_damping_masks(softs, nc, n_total, perm, model.pinned)
                    expected_ckpt_meta = {
                        **expected_ckpt_meta,
                        "perm_sha256": _array_sha256(perm.detach().cpu().numpy()),
                        "tets_sha256": (
                            _array_sha256(model.tets.detach().cpu().numpy()) if model.tets is not None else ""
                        ),
                        "released_cloths": sorted(released_now),
                    }
            terms: dict[str, float] = {}
            is_diag = (f == 0) or (f == num_frames - 1) or (f % diag_stride == 0)

            if f > 0:
                pinch_policy.set_step(f,0)
                controls = []
                prev_body = body_frames_t[f - 1]
                for s_idx in range(1, substeps + 1):
                    alpha = s_idx / float(substeps)
                    next_body = body_frames_t[f] if s_idx == substeps else torch.lerp(
                        body_frames_t[f - 1], body_frames_t[f], alpha
                    )
                    pins = _pin_targets_at(f - 1, f, alpha, next_body)
                    attachment = (native_attachment_targets.targets(next_body)
                                  if native_attachment_targets is not None else None)
                    controls.append(Control(prev_body, next_body, pins, attachment))
                    prev_body = next_body
                active_kicks: list[tuple[torch.Tensor, torch.Tensor]] = []
                if (
                    soft_accel_t is not None
                    and soft_accel_np is not None
                    and soft_accel_frame_nonzero is not None
                    and bool(soft_accel_frame_nonzero[f])
                    and soft_free_masks
                ):
                    for soft_pos, free_mask_s in soft_free_masks:
                        if bool(np.any(soft_accel_np[f, soft_pos] != 0.0)):
                            active_kicks.append((free_mask_s, soft_accel_t[f, soft_pos] * dt))

                if active_kicks or cloth_controls.active or monitor_enabled or pinch_option:
                    for s_idx, ctrl in enumerate(controls):
                        if pinch_policy is not None:
                            pinch_policy.set_step(f,s_idx+1)
                        if cloth_controls.active:
                            cloth_controls.before_step(state, f, (s_idx + 1) / len(controls))
                        for free_mask_s, dv in active_kicks:
                            state.velocity[free_mask_s] += dv
                        if solver.iteration_graph is not None:
                            solver.iteration_graph.resident = None
                        terms = solver.step_many(
                            state,
                            [ctrl],
                            compute_last_energy=(is_diag and s_idx == substeps - 1),
                        )
                        if soft_damping > 0.0 and soft_damp_masks:
                            # Sampling alone must not change the two damping chunks of the legacy path.
                            mid = max(1, len(controls) // 2)
                            steps = (1 if active_kicks else mid if s_idx + 1 == mid
                                     else len(controls) - mid if s_idx + 1 == len(controls) else 0)
                            if steps:
                                _apply_soft_viscoelastic_damping(
                                    state, soft_damp_masks, soft_damping, dt * steps, solver
                                )
                        if cloth_controls.active:
                            cloth_controls.after_step(state)
                        if monitor:
                            monitor.observe(solver, state, inv_perm, ctrl.body_next, ctrl.pin_targets,
                                            f, s_idx + 1)
                elif soft_damping > 0.0 and soft_damp_masks:
                    # Half-frame viscoelastic damping chunks: smooth sub-frame decay
                    # with only 2 CUDA-Graph launches per animation frame.
                    mid = max(1, len(controls) // 2)
                    chunks = [controls[:mid], controls[mid:]] if mid < len(controls) else [controls]
                    for c_idx, chunk_ctrls in enumerate(chunks):
                        terms = solver.step_many(
                            state,
                            chunk_ctrls,
                            compute_last_energy=(is_diag and c_idx == len(chunks) - 1),
                        )
                        _apply_soft_viscoelastic_damping(
                            state, soft_damp_masks, soft_damping, len(chunk_ctrls) * dt, solver
                        )
                else:
                    terms = solver.step_many(state, controls, compute_last_energy=is_diag)

            if f == 0 and monitor:
                monitor.observe(solver, state, inv_perm, body_frames_t[0],
                                _pin_targets_at(0, 0, 0.0, body_frames_t[0]), 0, 0)
            out_frames[f] = state.positions[inv_perm].detach().cpu().numpy()
            if not np.isfinite(out_frames[f]).all():
                raise FloatingPointError(f"Non-finite positions in animation frame {f}. No caches published.")
            if capture_frame_state:
                state_reports.append(save_frame_state(diagnostics_dir, state, perm, f + 1))

            if is_diag:
                diag_row = solver.diagnostics(
                    state,
                    body_frames_t[f],
                    check_intersections=(f == num_frames - 1 or f == 0),
                    terms=terms if terms else None,
                )
                diag_row["anim_frame"] = int(f)
                diagnostics_log.append(diag_row)

            if native_checkpoint is not None and f + 1 == pause_after:
                native_checkpoint.pause(
                    solver, state, native_checkpoint.boundary(solver, expected_ckpt_meta, perm),
                    perm, out_frames, {**cloth_controls.checkpoint(), "diagnostics": diagnostics_log,
                                       "pre_roll": pre_roll_stats, "pre_roll_done": pre_roll_done,
                                       "monitor": monitor.data if monitor else None},
                    f + 1, diagnostics_dir, state_reports,
                )
                raise _JobPaused(f"Native checkpoint saved after {f+1} completed frames.")

            if ckpt_path is not None and frames_chunks_dir is not None and (
                (f + 1) % ckpt_stride == 0 or (f + 1) == num_frames or (f + 1) == pause_after
            ):
                chunk_entry = _save_frames_chunk(
                    frames_chunks_dir, out_frames, last_ckpt_frame, f + 1
                )
                frames_chunks.append(chunk_entry)
                last_ckpt_frame = f + 1
                solver.save_checkpoint(
                    ckpt_path,
                    state,
                    frame_index=f + 1,
                    pre_roll_done=pre_roll_done,
                    metadata={**expected_ckpt_meta, **cloth_controls.checkpoint(),
                              "frames_format": _FRAMES_FORMAT_CHUNKED_V1,
                              "frames_shape": [int(dim) for dim in out_frames.shape],
                              "frames_chunks": [dict(c) for c in frames_chunks],
                              "diagnostics": diagnostics_log, "pre_roll": pre_roll_stats,
                              "monitor": monitor.data if monitor else None},
                )
                if f + 1 == pause_after and f + 1 < num_frames:
                    if monitor:
                        monitor.write()
                    raise _JobPaused(f"Checkpoint saved after {f+1} frames. Resume without --pause-after.")

            frac = 0.20 + 0.68 * ((f + 1) / max(num_frames, 1))
            _write_status(
                outbox_dir,
                job_id,
                "solving",
                progress=frac,
                message=f"Solved frame {f + 1}/{num_frames}",
                frame=f + 1,
                total_frames=num_frames,
            )

    if monitor:
        monitor.write()
    if native_checkpoint is not None:
        native_checkpoint.finish_boundary = native_checkpoint.boundary(solver, expected_ckpt_meta, perm)
    added_vt, added_ee = getattr(domain_info, "short_tet_added_counts", (0, 0))
    metrics = {
        "mode": "gpu_nedo" if cpu_checkout is None else "cpu_nedo_experimental",
        "cage_penetration_seconds": monitor.data["duration_s"] if monitor else {},
        **cloth_controls.metrics(),
        "short_tet_contact_filter": bool(solver_cfg_dict.get("short_tet_contact_filter", False)),
        "short_tet_excluded_vt": int(added_vt),
        "short_tet_excluded_ee": int(added_ee),
        **normalization.metadata(),
        **slot_metadata,
        "has_soft_external_accel": bool(soft_external_accel is not None),
        "dt": dt,
        "substeps": substeps,
        "iterations": iterations,
        "soft_gravity_scales": {str(s.index): s.gravity_scale for s in softs},
        "initial_clearance": initial_clearance,
        "pre_roll": pre_roll_stats,
        "model": {
            "num_total_verts": domain_info.num_total_verts,
            "num_cloth_verts": domain_info.num_cloth_verts,
            "num_tet_verts": domain_info.num_tet_verts,
            "num_cloth_faces": domain_info.num_cloth_faces,
            "num_tet_boundary_faces": domain_info.num_tet_boundary_faces,
            "num_graph_edges": int(len(model.graph_edges)) if model.graph_edges is not None else 0,
        },
        "diagnostics": diagnostics_log,
        "final_diagnostics": diagnostics_log[-1] if diagnostics_log else {},
    }
    if native_attachment is not None:
        metrics.update(native_attachment.source.metrics())
    if capture_frame_state:
        if len(state_reports) != num_frames:
            raise RuntimeError("Incomplete capture of solver frame states")
        metrics["lab_frame_states"] = state_reports
    if draft:
        metrics["draft_mode"] = True
    if all_releases := _pin_release_schedule(cloths):
        metrics["pin_release_frames"] = {cloths[pos].name: f_rel for pos, f_rel in all_releases.items()}
    tissue_summary = {
        str(s.index): s.tissue_field.summary_dict()
        for s in softs
        if getattr(s, "tissue_field", None) is not None and s.tissue_field.preset != "UNIFORM"
    }
    if guard is not None:
        metrics["initial_overlap"] = {"initial":len(guard.active), "retired":int((~guard.active).sum()),
                                      "policy":"proposal-local, exact six-vertex stencil"}
    if tissue_summary:
        metrics["tissue_fields"] = tissue_summary
    if amd_broadphase_meta is not None:
        metrics["amd_broadphase"] = amd_broadphase_meta
    if pinch_option:
        metrics["pinch_recovery_receipt"] = pinch_policy.receipt()
    if closeup_bulk_pa:
        metrics["closeup_volume"] = solver._closeup_volume_energy.receipt()
    return out_frames, metrics


def run_job_dir(
    inbox_job_dir: str | Path,
    outbox_job_dir: str | Path,
    weights_path: str | Path | None = None,
    mock_solve: bool = False,
    checkpoint_dir: str | Path | None = None,
    cancel_flag_path: str | Path | None = None,
    pause_after: int | None = None,
    *,
    experimental_cpu_checkout: Path | None = None,
    resident_backend: Any | None = None,
    execution_receipt: Any | None = None,
    capture_frame_state: bool = False,
    experimental_normalization_modes: bool = False,
    native_checkpoint: Any | None = None,
    experimental_native_stitch_attachments: bool = False,
) -> dict[str, Any]:
    """Execute one complete NeDO job from ``inbox_job_dir`` to ``outbox_job_dir``.

    Performs:
    1. Manifest SHA-256 verification and ``allow_pickle=False`` NPZ loading.
    2. Cloth sanitization and soft-body tetrahedralization + barycentric skinning.
    3. GPU ``HybridSolver`` by default. Development callers can explicitly opt into
       trained CPU inference with ``experimental_cpu_checkout`` or use the deterministic
       test stub with ``mock_solve=True``. Neither is an automatic fallback.
        The trusted caller may opt into unqualified normalization modes via
        experimental_normalization_modes=True. An explicit job setting is
        required; the job cannot grant itself this capability.
    A trusted native CLI may supply a separate hash-pinned frame-boundary
    session. The legacy periodic CPU/CUDA checkpoint format is not accepted for
    a native device and a pause never exports a cache.

    4. Exact ``sim_to_orig`` restoration, barycentric skinning onto target bodies,
       ``nedo_to_bl`` + ``world_to_local_frames`` conversion, PC2 writing, ``metrics.json``,
       ``manifest.json``, and finally ``done.flag`` (two-phase commit per P1-9).
    """
    t_start = time.monotonic()
    raw_inbox_dir = Path(inbox_job_dir).absolute()
    raw_outbox_dir = Path(outbox_job_dir).absolute()
    if experimental_native_stitch_attachments is True and os.name=="nt" and any(
        not p.drive or p.drive.startswith(chr(92)*2) for p in (raw_inbox_dir,raw_outbox_dir)
    ):
        raise ValueError("Special stitch needs local inbox/outbox drives")
    inbox_dir = raw_inbox_dir.resolve()
    outbox_dir = raw_outbox_dir.resolve()
    if experimental_native_stitch_attachments is True and (
        raw_inbox_dir != inbox_dir or outbox_dir==inbox_dir or inbox_dir in outbox_dir.parents
        or outbox_dir in inbox_dir.parents
    ):
        raise ValueError("Special stitch needs a canonical inbox and a separate local outbox")
    outbox_dir.mkdir(parents=True, exist_ok=True)
    cancel_flag = Path(cancel_flag_path) if cancel_flag_path is not None else (inbox_dir / "cancel.flag")
    job_id = inbox_dir.name
    if (outbox_dir / "done.flag").exists():
        raise FileExistsError("Result already published. Choose a fresh outbox for this run.")
    if mock_solve and experimental_cpu_checkout is not None:
        raise ValueError("A CPU reference solve cannot be combined with mock_solve")
    if resident_backend is not None and (experimental_cpu_checkout is None or execution_receipt is None):
        raise ValueError("An explicit native backend requires its verified CPU host and receipt")
    if execution_receipt is not None and resident_backend is None:
        raise ValueError("A native execution receipt must come from an explicit native backend")
    if native_checkpoint is not None and (resident_backend is None or mock_solve or checkpoint_dir is not None):
        raise ValueError("Native checkpoints require an explicit native device and no legacy checkpoint directory")
    if resident_backend is not None and checkpoint_dir is not None:
        raise ValueError("The native device does not accept legacy checkpoints")
    if not isinstance(experimental_normalization_modes, bool) or (
        experimental_normalization_modes and (mock_solve or experimental_cpu_checkout is None)
    ):
        raise ValueError("experimental_normalization_modes is only an explicit CPU-host development option")
    if not isinstance(experimental_native_stitch_attachments, bool) or (
        experimental_native_stitch_attachments and
        (mock_solve or experimental_cpu_checkout is None or checkpoint_dir is not None or native_checkpoint is not None)
    ):
        raise ValueError("Special stitch attachments require explicit CPU-host opt-in without any checkpoint")

    try:
        _check_cancelled(cancel_flag)
        from .native_attachment_input import load_verified_special_job, parse_native_attachment
        verified_input_sha = None
        if experimental_native_stitch_attachments:
            manifest, config, arrays, verified_input_sha = load_verified_special_job(raw_inbox_dir)
            job_id = validate_safe_job_id(str(manifest["job_id"]))
            _write_status(outbox_dir, job_id, "queued", progress=0.02, message="Verified sealed special stitch input")
        else:
            manifest = verify_manifest(inbox_dir)
            job_id = validate_safe_job_id(str(manifest["job_id"]))
            _write_status(outbox_dir, job_id, "queued", progress=0.02, message="Manifest verified; loading job.npz")
            config, arrays = load_job_npz(inbox_dir / "job.npz")

        validate_sparse_targets(config, arrays)
        k = config.get("preroll_frames",0)
        has_overlap = bool(len(arrays.get("ignored_self_pairs",())))
        cfg_solver = config.get("solver") or {}
        if "closeup_volume_bulk_pa" in cfg_solver:
            from .cage_volume import parse_closeup_volume_bulk_pa
            closeup_bulk_pa = parse_closeup_volume_bulk_pa(cfg_solver["closeup_volume_bulk_pa"])
            if closeup_bulk_pa and (mock_solve or
                    (resident_backend is not None and not getattr(resident_backend, "supports_closeup_volume_bulk", False))):
                raise ValueError("Close-up volume energy requires a validated physical backend")
        pinch_enabled = cfg_solver.get("soft_pinch_recovery",False)
        if type(pinch_enabled) is not bool:
            raise ValueError("soft_pinch_recovery must be boolean")
        if resident_backend is not None and k and not getattr(resident_backend,"supports_animation_preroll",False):
            raise ValueError("AMD OpenCL cache receipts do not support animation preroll frames")
        if has_overlap and (mock_solve or (resident_backend is not None and not getattr(resident_backend,"supports_animation_overlap",False))):
            raise ValueError("initial overlap exceptions require validated exact DAT (CPU/CUDA or certified OpenCL, not mock)")
        if pinch_enabled and (mock_solve or (resident_backend is not None and not getattr(resident_backend,"supports_soft_pinch_recovery",False))):
            raise ValueError("soft pinch recovery requires validated geometric solver support")
        # Retirement/recovery ledgers must survive checkpoint restart; this
        # opt-in path deliberately rejects checkpointing until serialized.
        if (has_overlap or pinch_enabled) and (checkpoint_dir is not None or pause_after is not None or native_checkpoint is not None) or (k and native_checkpoint is not None):
            raise ValueError("Checkpoint/resume unsupported with animation preroll, active overlap or pinch recovery")
        attachment_input = parse_native_attachment(config, arrays, allow=experimental_native_stitch_attachments)
        cfg_job_id = config.get("job_id")
        if cfg_job_id is not None and str(cfg_job_id) != job_id:
            raise ValueError(f"job.npz config job_id {cfg_job_id!r} != manifest job_id {job_id!r}")

        num_frames = int(config["num_frames"])
        if num_frames <= 0:
            raise ValueError(f"config num_frames must be positive, got {num_frames}")
        if pause_after is not None and (mock_solve or (checkpoint_dir is None and native_checkpoint is None)
                                        or not 0 < pause_after < num_frames):
            raise ValueError("--pause-after requires a real solve, a checkpoint target and a cut before the last frame")
        if native_checkpoint is not None:
            from .manifest import sha256_file

            if (job_id != inbox_dir.name or sha256_file(inbox_dir / "manifest.json") !=
                    native_checkpoint.identity["input_manifest_sha256"]):
                raise ValueError("Native checkpoint input manifest changed during startup")
            native_checkpoint.prepare(
                job_id=job_id, num_frames=num_frames, pause_after=pause_after,
                fixed_baseline=bool((config.get("solver") or {}).get("fixed_baseline")),
            )

        # Pauses and rejected resumes leave no diagnostic sidecars in the
        # shared outbox. A successful final resume promotes the same reports
        # as a continuous run only after the live receipt has been verified.
        native_pause = native_checkpoint is not None and native_checkpoint.target is not None
        diagnostics_dir = outbox_dir
        if native_checkpoint is not None:
            diagnostics_dir = native_checkpoint.scratch / "checkpoint-diagnostics"
            diagnostics_dir.mkdir(parents=True, exist_ok=False)

        _check_cancelled(cancel_flag)
        _write_status(
            outbox_dir,
            job_id,
            "meshing",
            progress=0.06,
            message="Sanitizing cloth meshes and tetrahedralizing soft cages",
            frame=0,
            total_frames=num_frames,
        )

        ckpt_dir_path = None if checkpoint_dir is None else Path(checkpoint_dir)
        frozen = None
        if (config.get("solver") or {}).get("fixed_baseline"):
            src = None
            if "fixed_baseline_sha256" in config:
                src = inbox_dir / "fixed_baseline.zip"
                if src.name not in {f["name"] for f in manifest["files"]} or not isinstance(config["fixed_baseline_sha256"], str):
                    raise ValueError("Missing or incompatible fixed baseline bundle")
            frozen_root = (native_checkpoint.scratch / "baseline" if native_checkpoint is not None
                           else baseline.baseline_root(ckpt_dir_path, outbox_dir))
            frozen = baseline.PortableBaseline(frozen_root, diagnostics_dir, src,
                                               expected_sha256=config.get("fixed_baseline_sha256"))
            if native_checkpoint is not None:
                native_checkpoint.seed_baseline(frozen)
        cloths, softs, nc, nt = _prepare_job_meshes(
            config,
            arrays,
            outbox_dir,
            cancel_flag,
            checkpoint_dir=ckpt_dir_path,
            job_id=job_id,
            frozen=frozen,
        )
        if nc == 0 and nt == 0:
            raise ValueError("Job contains neither cloth meshes nor soft-body cages")
        overlap_stencils = None
        if config.get("initial_overlap_exemption"):
            from .initial_overlap import bind_triangles
            overlap_stencils = bind_triangles(config, arrays, cloths)
        native_attachment = attachment_input.prepare(cloths) if attachment_input is not None else None

        body_frames = np.asarray(arrays["body_frames"], dtype=np.float32)
        body_faces = np.asarray(arrays["body_faces"], dtype=np.int64)
        soft_external_accel = _normalize_soft_external_accel(arrays, num_frames, len(softs))
        run_info = baseline.run_identity(config, inbox_dir / "job.npz",
                                         None if mock_solve else weights_path,
                                         baseline.geometry_digest(cloths, softs),
                                         **({"input_sha256": verified_input_sha}
                                            if verified_input_sha is not None else {}))
        run_info["mode"] = ("amd_opencl_native" if resident_backend is not None else
                            "mock" if mock_solve else "cpu_nedo_experimental"
                            if experimental_cpu_checkout is not None else "gpu_nedo")
        normalization = None
        if not mock_solve:
            normalization = _select_normalization_mode(
                config.get("solver") or {}, cpu_host=experimental_cpu_checkout is not None,
                cage_count=len(softs), experimental_modes=experimental_normalization_modes,
            )
            _require_native_normalization(resident_backend, normalization.effective)
            if experimental_cpu_checkout is not None and normalization.effective != "per_cage":
                # Keep the established checkpoint/run-identity schema unchanged.
                run_info.update(normalization.metadata())
        if attachment_input is not None:
            run_info.update(attachment_input.metrics())
        if not native_pause:
            _atomic_write_json(diagnostics_dir / "run_identity.json", run_info)

        _check_cancelled(cancel_flag)
        _write_status(
            outbox_dir,
            job_id,
            "solving",
            progress=0.15,
            message="Starting simulation",
            frame=0,
            total_frames=num_frames,
        )

        if mock_solve:
            sim_frames, solve_metrics = _run_mock_solve(
                config,
                body_frames,
                cloths,
                softs,
                nc,
                nt,
                outbox_dir,
                job_id,
                cancel_flag,
                soft_external_accel=soft_external_accel,
                body_faces=body_faces,
                frozen=frozen,
            )
        else:
            if weights_path is None:
                raise ValueError("weights_path is required when mock_solve=False")
            sim_frames, solve_metrics = _run_neural_solve(
                config,
                body_frames,
                body_faces,
                cloths,
                softs,
                nc,
                nt,
                Path(weights_path),
                None if checkpoint_dir is None else Path(checkpoint_dir),
                outbox_dir,
                job_id,
                cancel_flag,
                soft_external_accel=soft_external_accel,
                run_info=run_info,
                pause_after=pause_after,
                frozen=frozen,
                cpu_checkout=experimental_cpu_checkout,
                resident_backend=resident_backend,
                capture_frame_state=capture_frame_state,
                normalization=normalization,
                **({"native_checkpoint": native_checkpoint} if native_checkpoint is not None else {}),
                **({"native_attachment": native_attachment} if native_attachment is not None else {}),
                **({"overlap_stencils":overlap_stencils} if overlap_stencils is not None and len(overlap_stencils) else {}),
                **({"diagnostics_dir": diagnostics_dir} if native_checkpoint is not None else {}),
            )

        native_receipt = None
        if execution_receipt is not None:
            _check_cancelled(cancel_flag)
            # Refuse unproven device results before writing any PC2 cache,
            # including old per-cage mode and new attachment jobs.
            native_receipt = execution_receipt()
            _check_native_normalization_receipt(native_receipt, normalization.effective, solve_metrics)

        _check_cancelled(cancel_flag)
        _write_status(
            outbox_dir,
            job_id,
            "exporting",
            progress=0.90,
            message="Converting to Blender object-local coordinates and writing PC2 caches",
            frame=num_frames,
            total_frames=num_frames,
        )

        output_filenames: list[str] = []
        reports = ["run_identity.json", *solve_metrics.get("lab_frame_states", [])]
        if frozen and frozen.files:
            reports.append("fixed_baseline.zip")
        if not mock_solve and run_info["solver"].get("cage_diagnostics"):
            reports.append("cage_diagnostics.json")
        from .dynamic_pins import rigid_attachment_mask

        pin_report = (any(rigid_attachment_mask(config, softs))
                      or (not mock_solve and run_info["solver"].get("pin_mode", "off") != "off"))
        if pin_report and (diagnostics_dir / "dynamic_pins.json").is_file():
            reports.append("dynamic_pins.json")

        if native_checkpoint is not None:
            if native_pause:
                raise RuntimeError("A native pause cannot publish solver diagnostics")
            if solve_metrics.get("lab_frame_states"):
                (outbox_dir / "frame_states").mkdir(exist_ok=False)
            for name in reports:
                _check_cancelled(cancel_flag)
                # Worker scratch and the shared outbox may be on different
                # volumes. Copy only this job's reports, never overwrite any.
                with (diagnostics_dir / name).open("rb") as src, (outbox_dir / name).open("xb") as dst:
                    while chunk := src.read(1 << 20):
                        _check_cancelled(cancel_flag)
                        dst.write(chunk)
                    dst.flush()
                    os.fsync(dst.fileno())

        # Export cloth_{k}.pc2 in Blender object-local coordinates via sim_to_orig + nedo_to_bl + inv_world.
        for c in cloths:
            sim_cloth_k = sim_frames[:, c.vert_slice, :]
            orig_nedo_k = restore_orig_cloth_frames(
                sim_cloth_k,
                c.sanitize.sim_to_orig,
                fallback_orig_frames=c.orig_frames,
            )
            local_bl_k = nedo_world_to_bl_local_frames(orig_nedo_k, c.inv_world)
            write_pc2(outbox_dir / c.output_pc2, local_bl_k, start_frame=0.0, sample_rate=1.0)
            output_filenames.append(c.output_pc2)

        # Export soft_{j}_body.pc2: when >=3 soft cages share the exact same target_body_name
        # (e.g. Bust L/R + Glutes L/R + Thighs L/R = 6 cages on one 29K body), composite all weighted
        # soft displacements into ONE combined soft_{first}_body.pc2 (cuts 1.25 GB outbox -> ~200 MB!).
        by_target: dict[str, list[_PreparedSoft]] = {}
        for s in softs:
            by_target.setdefault(s.target_body_name, []).append(s)

        combined_soft_targets: dict[str, list[int]] = {}
        for _tname, group in by_target.items():
            if len(group) >= 3 or bool(config.get("combine_shared_soft_pc2", False)):
                first_s = group[0]
                out_target_nedo = first_s.target_frames.copy()
                # Composite weighted soft displacements cleanly across non-overlapping/blended regions
                disp_accum = np.zeros_like(out_target_nedo, dtype=np.float32)
                w_accum = np.zeros(out_target_nedo.shape[1], dtype=np.float32)
                for s in group:
                    tet_slice = slice(nc + s.vert_slice.start, nc + s.vert_slice.stop)
                    tet_frames_j = sim_frames[:, tet_slice, :]
                    vg_mask = s.target_weights > 0.0
                    if np.any(vg_mask):
                        skinned = _skin_target(s, tet_frames_j, arrays)
                        w_sub = np.clip(s.target_weights[vg_mask], 0.0, 1.0).astype(np.float32)
                        delta = (skinned - first_s.target_frames[:, vg_mask, :]) * w_sub[None, :, None]
                        disp_accum[:, vg_mask, :] += delta
                        w_accum[vg_mask] += w_sub
                overlap = w_accum > 1.0
                if np.any(overlap):
                    disp_accum[:, overlap, :] /= w_accum[None, overlap, None]
                out_target_nedo = out_target_nedo + disp_accum
                local_bl_comb = nedo_world_to_bl_local_frames(out_target_nedo, first_s.target_inv_world)
                write_pc2(outbox_dir / first_s.output_pc2, local_bl_comb, start_frame=0.0, sample_rate=1.0)
                output_filenames.append(first_s.output_pc2)
                combined_soft_targets[str(first_s.index)] = [int(s.index) for s in group]
            else:
                for s in group:
                    tet_slice = slice(nc + s.vert_slice.start, nc + s.vert_slice.stop)
                    tet_frames_j = sim_frames[:, tet_slice, :]
                    out_target_nedo = s.target_frames.copy()
                    vg_mask = s.target_weights > 0.0
                    if np.any(vg_mask):
                        skinned = _skin_target(s, tet_frames_j, arrays)
                        out_target_nedo[:, vg_mask, :] = skinned
                    local_bl_j = nedo_world_to_bl_local_frames(out_target_nedo, s.target_inv_world)
                    write_pc2(outbox_dir / s.output_pc2, local_bl_j, start_frame=0.0, sample_rate=1.0)
                    output_filenames.append(s.output_pc2)

        elapsed = round(time.monotonic() - t_start, 3)
        metrics: dict[str, Any] = {
            "schema_version": 1,
            "job_id": job_id,
            "num_frames": num_frames,
            "fps": float(config.get("fps", 30.0)),
            "elapsed_seconds": elapsed,
            "outputs": list(output_filenames),
            "reports": reports,
            "combined_soft_targets": combined_soft_targets,
            "cloth_sanitizer": [
                {
                    "index": c.index,
                    "name": c.name,
                    "sim_verts": int(len(c.sanitize.vertices)),
                    "orig_verts": int(len(c.sanitize.sim_to_orig)),
                    "dropped_degenerate_faces": c.sanitize.dropped_degenerate_faces,
                    "non_manifold_edges": c.sanitize.non_manifold_edges,
                    "duplicate_verts_welded": c.sanitize.duplicate_verts_welded,
                    "warnings": list(c.sanitize.warnings),
                }
                for c in cloths
            ],
            "soft_tet_quality": [
                {
                    "index": s.index,
                    "cage_name": s.cage_name,
                    "num_tet_verts": int(len(s.tet_result.vertices)),
                    "num_pins": int(s.tet_result.pin_mask.sum()),
                    "num_skinned_verts": int(len(s.tet_result.skin_tets)),
                    "quality_stats": dict(s.tet_result.quality_stats),
                }
                for s in softs
            ],
            **solve_metrics,
        }
        if "frame_start" in config:
            metrics["frame_start"] = int(config["frame_start"])
        if config.get("preroll_frames", 0):
            metrics["preroll_frames"] = config["preroll_frames"]
            metrics["job_meta"] = config["job_meta"]
        if "sparse_targets" in config:
            metrics["sparse_targets"] = config["sparse_targets"]
        _atomic_write_json(outbox_dir / "metrics.json", metrics)
        output_filenames.append("metrics.json")
        output_filenames.extend(reports)

        if execution_receipt is not None:
            _check_cancelled(cancel_flag)
            _atomic_write_json(outbox_dir / "amd_opencl_receipt.json", native_receipt)
            output_filenames.append("amd_opencl_receipt.json")
        _check_cancelled(cancel_flag)

        # Two-phase commit (P1-9): write manifest.json strictly BEFORE done.flag.
        write_manifest(outbox_dir, output_filenames, job_id=job_id, version=1)
        _write_status(
            outbox_dir,
            job_id,
            "done",
            progress=1.0,
            message=f"Completed ({elapsed:.2f}s)",
            frame=num_frames,
            total_frames=num_frames,
            stage="done" if resident_backend is not None else None,
        )

        done_flag = outbox_dir / "done.flag"
        if native_checkpoint is not None:
            tmp_marker = outbox_dir / f".done.{os.getpid()}.{time.time_ns()}.tmp"
            try:
                with tmp_marker.open("x", encoding="utf-8") as handle:
                    handle.write(f"{job_id}\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                _check_cancelled(cancel_flag)
                os.replace(tmp_marker, done_flag)
            finally:
                tmp_marker.unlink(missing_ok=True)
        else:
            with open(done_flag, "w", encoding="utf-8") as handle:
                handle.write(f"{job_id}\n")
                handle.flush()
                os.fsync(handle.fileno())

        # Remove transient resume checkpoints only AFTER done.flag is safely committed.
        _cleanup_job_checkpoints(ckpt_dir_path, job_id)

        return {
            "job_id": job_id,
            "state": "done",
            "outbox_dir": str(outbox_dir),
            "outputs": output_filenames,
            "metrics": metrics,
        }

    except _JobPaused as exc:
        if native_checkpoint is not None:
            checkpoint = native_checkpoint.pause_result
            if checkpoint is None:
                raise RuntimeError("Native pause has no committed checkpoint") from exc
            _atomic_write_json(outbox_dir / "status.json", {
                "job_id": job_id, "state": "paused", "stage": "paused",
                "frame": checkpoint["completed_frames"], "total_frames": num_frames,
                "progress": round(checkpoint["completed_frames"] / num_frames, 4),
                "message": str(exc), "updated_at": round(time.time(), 3), "checkpoint": checkpoint,
            }, strict=True)
            return {"job_id": job_id, "state": "paused", "outbox_dir": str(outbox_dir),
                    "checkpoint": checkpoint}
        _write_status(outbox_dir, job_id, "paused", progress=pause_after / num_frames, message=str(exc))
        return {"job_id": job_id, "state": "paused", "outbox_dir": str(outbox_dir)}

    except _JobCancelled as exc:
        _write_status(
            outbox_dir,
            job_id,
            "cancelled",
            progress=0.0,
            message=str(exc),
        )
        return {
            "job_id": job_id,
            "state": "cancelled",
            "outbox_dir": str(outbox_dir),
        }

    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        _write_status(
            outbox_dir,
            job_id,
            "failed",
            progress=0.0,
            message=err_msg,
            error=err_msg,
            **({"pinch_recovery_receipt":exc.pinch_recovery_receipt} if hasattr(exc,"pinch_recovery_receipt") else {}),
        )
        raise


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m nedo_hybrid.runner",
        description="Run a single NeDO hybrid physics job directory.",
    )
    parser.add_argument("--inbox-dir", type=Path, required=True, help="Input job directory with job.npz and manifest.json.")
    parser.add_argument("--outbox-dir", type=Path, required=True, help="Output job directory for PC2 caches and manifest.json.")
    parser.add_argument("--weights", type=Path, default=None, help="Path to NeDO LearnedOptimizer checkpoint (.pt).")
    parser.add_argument("--checkpoint-dir", type=Path, default=None, help="Optional directory for periodic Drive resume checkpoints.")
    parser.add_argument("--cancel-flag", type=Path, default=None, help="Optional cancel.flag path (defaults to <inbox-dir>/cancel.flag).")
    parser.add_argument("--mock-solve", action="store_true", help="Run pure-CPU deterministic mock solve without GPU/weights.")
    parser.add_argument("--pause-after", type=int, help="Checkpoint and stop after N frames without publishing partial PC2s.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        res = run_job_dir(
            inbox_job_dir=args.inbox_dir,
            outbox_job_dir=args.outbox_dir,
            weights_path=args.weights,
            mock_solve=args.mock_solve,
            checkpoint_dir=args.checkpoint_dir,
            pause_after=args.pause_after,
            cancel_flag_path=args.cancel_flag,
        )
        print(json.dumps({"job_id": res["job_id"], "state": res["state"], "outputs": res.get("outputs", [])}), flush=True)
        return 0
    except Exception as exc:
        print(f"[runner] ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
