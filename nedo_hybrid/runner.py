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
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import warnings
from typing import Any

import numpy as np

from .coords import nedo_world_to_bl_local_frames
from .manifest import load_job_npz, save_job_npz, validate_safe_job_id, verify_manifest, write_manifest
from .pc2 import write_pc2
from .sanitizer import (
    SanitizeResult,
    check_cloth_body_clearance,
    restore_orig_cloth_frames,
    sanitize_cloth_mesh,
)
from .tet_builder import (
    TetBuildResult,
    apply_barycentric_skinning,
    build_soft_body_tets,
    evaluate_attachment_targets,
)

_SAFE_PC2_BASENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}\.pc2$")


class _JobCancelled(Exception):
    """Internal signal raised when ``cancel.flag`` is detected."""


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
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
    if not _SAFE_PC2_BASENAME_RE.match(raw_name):
        raise ValueError(
            f"Unsafe output_pc2 filename {raw_name!r}: must be a single safe basename ending in '.pc2'"
        )
    if raw_name in seen:
        raise ValueError(f"Duplicate output_pc2 filename in job config: {raw_name!r}")

    resolved_outbox = outbox_dir.resolve()
    target = (resolved_outbox / raw_name).resolve()
    if target.parent != resolved_outbox:
        raise ValueError(f"output_pc2 escapes outbox directory: {raw_name!r}")

    seen.add(raw_name)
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
    }
    try:
        save_job_npz(mesh_cache_path, arrs, meta)
    except OSError as exc:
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

    init_ct, init_cc = count_domain_intersections(pos_np, cf_np, tf_np)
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


def _prepare_job_meshes(
    config: dict[str, Any],
    arrays: dict[str, np.ndarray],
    outbox_dir: Path,
    cancel_flag: Path | None,
    *,
    checkpoint_dir: Path | None = None,
    job_id: str | None = None,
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

        san = sanitize_cloth_mesh(c_rest, c_faces, on_non_manifold="split")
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
            )
        )
        cloth_cursor += m_verts

    soft_items = list(config.get("softs") or [])
    soft_input_hashes: dict[int, str] = {}
    soft_outputs_validated: list[tuple[int, dict[str, Any], str]] = []
    for j, item in enumerate(soft_items):
        idx = int(item.get("index", j))
        output_pc2 = _validate_output_pc2_name(
            item.get("output_pc2", f"soft_{idx}_body.pc2"),
            outbox_dir,
            seen_pc2_names,
        )
        soft_outputs_validated.append((idx, item, output_pc2))
        soft_input_hashes[idx] = _array_sha256(
            np.asarray(arrays[f"soft_{idx}_cage_rest"], dtype=np.float32),
            np.asarray(arrays[f"soft_{idx}_cage_faces"], dtype=np.int64),
            np.asarray(arrays[f"soft_{idx}_pin_mask"], dtype=bool),
            np.asarray(arrays[f"soft_{idx}_target_frames"], dtype=np.float32)[0],
            np.asarray(arrays[f"soft_{idx}_target_weights"], dtype=np.float32),
            body_frames[0],
            body_faces,
            np.array([float(item.get("min_normal_offset", 0.0035))], dtype=np.float64),
        )

    mesh_cache_path = (
        Path(checkpoint_dir) / f"{job_id}_mesh_cache.npz"
        if checkpoint_dir is not None and job_id is not None and soft_items
        else None
    )
    cached_tets = (
        _load_cached_soft_tets(mesh_cache_path, job_id, soft_input_hashes)
        if mesh_cache_path is not None and job_id is not None
        else None
    )

    prepared_softs: list[_PreparedSoft] = []
    tet_cursor = 0
    for idx, item, output_pc2 in soft_outputs_validated:
        _check_cancelled(cancel_flag)
        cage_rest = np.asarray(arrays[f"soft_{idx}_cage_rest"], dtype=np.float32)
        cage_faces = np.asarray(arrays[f"soft_{idx}_cage_faces"], dtype=np.int64)
        cage_pin_mask = np.asarray(arrays[f"soft_{idx}_pin_mask"], dtype=bool)
        tgt_frames = np.asarray(arrays[f"soft_{idx}_target_frames"], dtype=np.float32)
        tgt_weights = np.asarray(arrays[f"soft_{idx}_target_weights"], dtype=np.float32)
        tgt_inv_world = np.asarray(arrays[f"soft_{idx}_target_inv_world"], dtype=np.float32)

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
        prepared_softs.append(
            _PreparedSoft(
                index=idx,
                cage_name=str(item.get("cage_name", f"soft_{idx}")),
                target_body_name=str(item.get("target_body_name", f"soft_{idx}_body")),
                output_pc2=output_pc2,
                young_modulus=float(item.get("young_modulus", 6000.0)),
                density=float(item.get("density", 950.0)),
                min_normal_offset=min_normal_offset,
                tet_result=tet_res,
                target_frames=tgt_frames,
                target_weights=tgt_weights,
                target_inv_world=tgt_inv_world,
                vert_slice=slice(tet_cursor, tet_cursor + n_tet_v),
            )
        )
        tet_cursor += n_tet_v

    if mesh_cache_path is not None and job_id is not None and cached_tets is None and prepared_softs:
        _save_cached_soft_tets(mesh_cache_path, job_id, soft_input_hashes, prepared_softs)

    return prepared_cloths, prepared_softs, cloth_cursor, tet_cursor


def _build_hybrid_bundle_torch(
    cloths: list[_PreparedCloth],
    softs: list[_PreparedSoft],
    nc: int,
    nt: int,
    device: Any,
):
    """Assemble ``HybridModelBundle`` on ``device`` from prepared cloth and soft meshes."""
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
        cloth_pin_np = np.concatenate([c.sim_pin_mask for c in cloths], axis=0)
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
            tet_density_parts.append(np.full(ntets, s.density, dtype=np.float32))
            tet_scale_parts.append(np.full(ntets, s.young_modulus / max(base_young, 1e-6), dtype=np.float32))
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
        pin_mask=_t(pin_mask_np, torch.bool),
    )
    return bundle, base_young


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
) -> tuple[np.ndarray, dict[str, Any]]:
    """Deterministic pure-CPU elastic-sag + harmonic cloth wave solve exercising the full pipeline."""
    num_frames = int(config["num_frames"])
    fps = max(float(config.get("fps", 30.0)), 1.0)
    solver_cfg = config.get("solver") or {}
    substeps = max(int(solver_cfg.get("substeps", 5)), 1)
    dt = 1.0 / (fps * substeps)
    pre_roll_seconds = float(solver_cfg.get("pre_roll_seconds", 0.6))
    soft_damping = max(0.0, float(solver_cfg.get("soft_damping", 0.0)))
    n_total = nc + nt

    # Exercise real HybridModelBundle + per-domain Morton + HybridModelBuilder whenever CPU torch is installed.
    perm_np: np.ndarray | None = None
    inv_perm_np: np.ndarray | None = None
    torch_verified = False
    model_stats: dict[str, Any] = {}
    cloth_faces_merged = None
    tet_bfaces_merged = None

    try:
        import torch
        from .hybrid_model import HybridModelBuilder, Material, PhysicsConfig, TetMaterial, reorder_hybrid
        from .hybrid_solver import count_domain_intersections

        bundle, base_young = _build_hybrid_bundle_torch(cloths, softs, nc, nt, torch.device("cpu"))
        perm, inv_perm = reorder_hybrid(bundle)
        perm_np = perm.cpu().numpy()
        inv_perm_np = inv_perm.cpu().numpy()

        global_friction = float(solver_cfg.get("global_friction", 0.6))
        global_poisson = float(solver_cfg.get("global_poisson", 0.42))
        phys_cfg = PhysicsConfig(
            dt=1.0 / (fps * max(int(solver_cfg.get("substeps", 5)), 1)),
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
        elif np.any(c.sim_pin_mask):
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

    # Precompute per-soft rest pin targets and free-vertex mobility weights.
    soft_precomp: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for s in softs:
        tr = s.tet_result
        verts = tr.vertices.astype(np.float64)
        if np.any(tr.pin_mask):
            pin_ref = evaluate_attachment_targets(
                body_frames[0],
                tr.attachment_body_ids,
                tr.attachment_barycentric,
                tr.attachment_offsets,
            ).astype(np.float64)
            d_min = np.full(len(verts), np.inf, dtype=np.float64)
            for p in verts[tr.pin_mask]:
                d = np.linalg.norm(verts - p[None, :], axis=1)
                d_min = np.minimum(d_min, d)
            max_d = max(float(d_min.max()), 1e-6)
            w = np.clip(d_min / max_d, 0.0, 1.0)
            w[tr.pin_mask] = 0.0
        else:
            pin_ref = np.empty((0, 3), dtype=np.float64)
            w = np.ones(len(verts), dtype=np.float64)
        soft_precomp.append((verts, pin_ref, w))

    out_frames = np.empty((num_frames, n_total, 3), dtype=np.float32)
    soft_accel_disp = [np.zeros(3, dtype=np.float64) for _ in softs]
    soft_accel_vel = [np.zeros(3, dtype=np.float64) for _ in softs]

    for f in range(num_frames):
        _check_cancelled(cancel_flag)
        t_sec = f / fps
        frame_pos = np.empty((n_total, 3), dtype=np.float32)
        apply_rest_motion = (f > 0) or (pre_roll_seconds > 0.0)

        # Cloth deterministic harmonic wave + gentle gravity drape.
        for c, w in zip(cloths, cloth_weights):
            base = c.sim_frames_init[f].astype(np.float64)
            if not apply_rest_motion:
                frame_pos[c.vert_slice] = base.astype(np.float32)
                continue
            rest_v = c.sanitize.vertices.astype(np.float64)
            stiff_factor = 1.0 / math.sqrt(max(c.stretch_scale, 0.1))
            phase = 2.0 * math.pi * (1.25 * t_sec) + 6.0 * rest_v[:, 0]
            disp = np.zeros_like(base)
            # Gravity drape (-Y in NeDO) + smooth harmonic wave along Z/X.
            disp[:, 1] = -0.006 * stiff_factor * (w**1.5)
            disp[:, 2] = 0.008 * stiff_factor * w * np.sin(phase)
            disp[:, 0] = 0.003 * stiff_factor * w * np.cos(phase)
            frame_pos[c.vert_slice] = (base + disp).astype(np.float32)

        # Soft-body deterministic rigid tracking + elastic gravity sag + damped bounce
        # + optional soft_external_accel spring-mass response on free vertices only.
        for soft_pos, (s, (rest_v, pin_ref, w)) in enumerate(zip(softs, soft_precomp)):
            tr = s.tet_result
            if np.any(tr.pin_mask):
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
                pos_t[:, 1] += sag_y + osc_y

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
    }
    return out_frames, metrics


def _run_gpu_solve(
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
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run real GPU NeDO coupled simulation using ``HybridModelBuilder`` + ``HybridSolver``."""
    import torch
    from nedo.config import (
        Material,
        PhysicsConfig,
        TetMaterial,
        inference_weights,
        load_checkpoint as load_nedo_weights,
        resolve_device,
    )
    from nedo.nn.network import LearnedOptimizer
    from nedo.scene import attachment_targets
    from nedo.state import Control

    from .hybrid_model import HybridModelBuilder, reorder_hybrid
    from .hybrid_solver import HybridSolver, default_hybrid_solver_config

    device = resolve_device()
    solver_cfg_dict = config.get("solver") or {}
    num_frames = int(config["num_frames"])
    fps = max(float(config.get("fps", 30.0)), 1.0)
    substeps = max(int(solver_cfg_dict.get("substeps", 5)), 1)
    dt = 1.0 / (fps * substeps)
    pre_roll_seconds = float(solver_cfg_dict.get("pre_roll_seconds", 0.6))
    iterations = int(solver_cfg_dict.get("iterations", 30))
    norm_mode = str(solver_cfg_dict.get("normalization_mode", "dual_domain"))
    global_friction = float(solver_cfg_dict.get("global_friction", 0.6))
    global_poisson = float(solver_cfg_dict.get("global_poisson", 0.42))
    damping_rate = max(0.0, float(solver_cfg_dict.get("damping_rate", 0.0)))
    soft_damping = max(0.0, float(solver_cfg_dict.get("soft_damping", 0.0)))
    body_contact_radius = float(solver_cfg_dict.get("body_contact_radius", 0.002))
    cloth_contact_radius = float(solver_cfg_dict.get("cloth_contact_radius", 0.0015))

    bundle, base_young = _build_hybrid_bundle_torch(cloths, softs, nc, nt, device)
    perm, inv_perm = reorder_hybrid(bundle)

    phys_cfg = PhysicsConfig(
        dt=dt,
        damping_rate=damping_rate,
        body_contact_radius=body_contact_radius,
        cloth_contact_radius=cloth_contact_radius,
    )
    cloth_mat = Material(friction=global_friction)
    tet_mat = TetMaterial(
        young_modulus=base_young,
        poisson_ratio=global_poisson,
        friction=global_friction,
    )
    model, domain_info = HybridModelBuilder(bundle).build_with_info(
        cloth_material=cloth_mat,
        tet_material=tet_mat,
        config=phys_cfg,
        filter_rings=2,
        global_friction=global_friction,
    )

    # Pre-DAT fail-fast checks: zero rest cloth<->tet / cloth<->cloth intersections and zero body penetration.
    ncf = domain_info.num_cloth_faces
    initial_clearance = validate_initial_gpu_geometry(
        bundle.initial_positions,
        model.faces[:ncf],
        model.faces[ncf:],
        domain_info.num_cloth_verts,
        body_frames_np[0],
        body_faces_np,
        body_contact_radius=body_contact_radius,
        cloth_contact_radius=cloth_contact_radius,
    )

    weights = inference_weights(load_nedo_weights(Path(weights_path).resolve()))
    network = LearnedOptimizer(**weights["config"]["network"]).to(device).eval()
    network.load_state_dict(weights["network"])

    body_frames_t = torch.as_tensor(np.ascontiguousarray(body_frames_np), dtype=torch.float32, device=device)
    body_faces_t = torch.as_tensor(np.ascontiguousarray(body_faces_np), dtype=torch.long, device=device)

    solver_cfg = default_hybrid_solver_config(iterations=iterations)
    # Keep prescribe_pins=False so pin updates pass through predict/constrain + DAT instead of teleporting (P0-2).
    solver = HybridSolver(
        model,
        network,
        body_faces_t,
        config=solver_cfg,
        prescribe_pins=False,
        normalization_mode=norm_mode,
        domain_info=domain_info,
    )

    # Pre-upload cloth pin trajectories and soft attachment descriptors to GPU.
    cloth_pin_trajs: list[torch.Tensor] = []
    for c in cloths:
        if np.any(c.sim_pin_mask):
            pts = c.sim_frames_init[:, c.sim_pin_mask, :]
            cloth_pin_trajs.append(torch.as_tensor(np.ascontiguousarray(pts), dtype=torch.float32, device=device))
        else:
            cloth_pin_trajs.append(torch.empty((num_frames, 0, 3), dtype=torch.float32, device=device))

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
        for att in soft_attachments:
            if att is not None:
                att_ids, att_bary, att_off = att
                parts.append(attachment_targets(body_t, att_ids, att_bary, att_off))
        if not parts:
            return None
        raw_pins = torch.cat(parts, dim=0)
        return bundle.reorder_pin_targets(raw_pins)

    n_total = nc + nt
    out_frames = np.empty((num_frames, n_total, 3), dtype=np.float32)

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
        if soft_damping > 0.0 and len(softs) > 0
        else []
    )

    ckpt_path = None
    frames_ckpt_path = None
    if checkpoint_dir is not None:
        ckpt_dir = Path(checkpoint_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = ckpt_dir / f"{job_id}_state.pt"
        frames_ckpt_path = ckpt_dir / f"{job_id}_frames.npy"

    perm_sha256 = _array_sha256(perm.detach().cpu().numpy())
    tets_sha256 = _array_sha256(model.tets.detach().cpu().numpy()) if model.tets is not None else ""
    expected_ckpt_meta = {
        "job_id": job_id,
        "normalization_mode": norm_mode,
        "num_cloth_verts": domain_info.num_cloth_verts,
        "num_tet_verts": domain_info.num_tet_verts,
        "perm_sha256": perm_sha256,
        "tets_sha256": tets_sha256,
    }
    if soft_accel_np is not None:
        expected_ckpt_meta["soft_accel_sha256"] = _array_sha256(soft_accel_np)
    if damping_rate > 0.0:
        expected_ckpt_meta["damping_rate"] = round(damping_rate, 6)
    if soft_damping > 0.0:
        expected_ckpt_meta["soft_damping"] = round(soft_damping, 6)

    state = None
    start_frame = 0
    pre_roll_done = False
    pre_roll_stats: dict[str, Any] = {"pre_roll_steps": 0, "pre_roll_seconds": 0.0}

    if ckpt_path is not None and ckpt_path.is_file() and frames_ckpt_path is not None and frames_ckpt_path.is_file():
        try:
            loaded_ckpt = solver.load_checkpoint(
                ckpt_path,
                expected_metadata=expected_ckpt_meta,
                validate=True,
            )
            saved_frames = np.load(frames_ckpt_path, allow_pickle=False)
            resume_frame = int(loaded_ckpt["frame_index"])
            if saved_frames.shape != out_frames.shape or not (0 <= resume_frame <= num_frames):
                raise ValueError(
                    f"Checkpoint frames shape/index mismatch: shape={saved_frames.shape}, "
                    f"expected={out_frames.shape}, frame_index={resume_frame}"
                )
            state = loaded_ckpt["state"]
            start_frame = resume_frame
            pre_roll_done = bool(loaded_ckpt["pre_roll_done"])
            out_frames[:start_frame] = saved_frames[:start_frame]
        except Exception as exc:
            warnings.warn(
                f"Discarding incompatible or corrupt checkpoint for job {job_id}: {exc}",
                stacklevel=2,
            )
            state = None
            start_frame = 0
            pre_roll_done = False

    if state is None:
        state = solver.make_initial_state(bundle.initial_positions)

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
        pre_roll_stats = solver.pre_roll(
            state,
            body_frames_t[0],
            **pre_roll_kwargs,
        )
        pre_roll_done = True

    diag_stride = max(1, num_frames // 10)
    ckpt_stride = 10
    diagnostics_log: list[dict[str, Any]] = []

    with torch.no_grad():
        for f in range(start_frame, num_frames):
            _check_cancelled(cancel_flag)
            terms: dict[str, float] = {}
            is_diag = (f == 0) or (f == num_frames - 1) or (f % diag_stride == 0)

            if f > 0:
                controls = []
                prev_body = body_frames_t[f - 1]
                for s_idx in range(1, substeps + 1):
                    alpha = s_idx / float(substeps)
                    next_body = body_frames_t[f] if s_idx == substeps else torch.lerp(
                        body_frames_t[f - 1], body_frames_t[f], alpha
                    )
                    pins = _pin_targets_at(f - 1, f, alpha, next_body)
                    controls.append(Control(prev_body, next_body, pins, None))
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

                if active_kicks:
                    for s_idx, ctrl in enumerate(controls):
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
                            _apply_soft_viscoelastic_damping(
                                state, soft_damp_masks, soft_damping, dt, solver
                            )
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

            out_frames[f] = state.positions[inv_perm].detach().cpu().numpy()

            if is_diag:
                diag_row = solver.diagnostics(
                    state,
                    body_frames_t[f],
                    check_intersections=(f == num_frames - 1 or f == 0),
                    terms=terms if terms else None,
                )
                diag_row["anim_frame"] = int(f)
                diagnostics_log.append(diag_row)

            if ckpt_path is not None and frames_ckpt_path is not None and (
                (f + 1) % ckpt_stride == 0 or (f + 1) == num_frames
            ):
                _atomic_save_npy(frames_ckpt_path, out_frames)
                solver.save_checkpoint(
                    ckpt_path,
                    state,
                    frame_index=f + 1,
                    pre_roll_done=pre_roll_done,
                    metadata=expected_ckpt_meta,
                )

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

    metrics = {
        "mode": "gpu_nedo",
        "normalization_mode": norm_mode,
        "has_soft_external_accel": bool(soft_external_accel is not None),
        "dt": dt,
        "substeps": substeps,
        "iterations": iterations,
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
    return out_frames, metrics


def run_job_dir(
    inbox_job_dir: str | Path,
    outbox_job_dir: str | Path,
    weights_path: str | Path | None = None,
    mock_solve: bool = False,
    checkpoint_dir: str | Path | None = None,
    cancel_flag_path: str | Path | None = None,
) -> dict[str, Any]:
    """Execute one complete NeDO job from ``inbox_job_dir`` to ``outbox_job_dir``.

    Performs:
    1. Manifest SHA-256 verification and ``allow_pickle=False`` NPZ loading.
    2. Cloth sanitization and soft-body tetrahedralization + barycentric skinning.
    3. Either deterministic CPU mock solve (``mock_solve=True``) or GPU ``HybridSolver``.
    4. Exact ``sim_to_orig`` restoration, barycentric skinning onto target bodies,
       ``nedo_to_bl`` + ``world_to_local_frames`` conversion, PC2 writing, ``metrics.json``,
       ``manifest.json``, and finally ``done.flag`` (two-phase commit per P1-9).
    """
    t_start = time.monotonic()
    inbox_dir = Path(inbox_job_dir).resolve()
    outbox_dir = Path(outbox_job_dir).resolve()
    outbox_dir.mkdir(parents=True, exist_ok=True)
    cancel_flag = Path(cancel_flag_path) if cancel_flag_path is not None else (inbox_dir / "cancel.flag")
    job_id = inbox_dir.name

    try:
        _check_cancelled(cancel_flag)
        manifest = verify_manifest(inbox_dir)
        job_id = validate_safe_job_id(str(manifest["job_id"]))
        _write_status(outbox_dir, job_id, "queued", progress=0.02, message="Manifest verified; loading job.npz")

        config, arrays = load_job_npz(inbox_dir / "job.npz")
        cfg_job_id = config.get("job_id")
        if cfg_job_id is not None and str(cfg_job_id) != job_id:
            raise ValueError(f"job.npz config job_id {cfg_job_id!r} != manifest job_id {job_id!r}")

        num_frames = int(config["num_frames"])
        if num_frames <= 0:
            raise ValueError(f"config num_frames must be positive, got {num_frames}")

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
        cloths, softs, nc, nt = _prepare_job_meshes(
            config,
            arrays,
            outbox_dir,
            cancel_flag,
            checkpoint_dir=ckpt_dir_path,
            job_id=job_id,
        )
        if nc == 0 and nt == 0:
            raise ValueError("Job contains neither cloth meshes nor soft-body cages")

        body_frames = np.asarray(arrays["body_frames"], dtype=np.float32)
        body_faces = np.asarray(arrays["body_faces"], dtype=np.int64)
        soft_external_accel = _normalize_soft_external_accel(arrays, num_frames, len(softs))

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
            )
        else:
            if weights_path is None:
                raise ValueError("weights_path is required when mock_solve=False")
            sim_frames, solve_metrics = _run_gpu_solve(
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
            )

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

        # Export soft_{j}_body.pc2: full target vertex count, skinned inside vgroup, exact original outside.
        for s in softs:
            tet_slice = slice(nc + s.vert_slice.start, nc + s.vert_slice.stop)
            tet_frames_j = sim_frames[:, tet_slice, :]
            out_target_nedo = s.target_frames.copy()
            vg_mask = s.target_weights > 0.0
            if np.any(vg_mask):
                skinned = apply_barycentric_skinning(
                    tet_frames_j,
                    s.tet_result.skin_tets,
                    s.tet_result.skin_weights,
                )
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
        _atomic_write_json(outbox_dir / "metrics.json", metrics)
        output_filenames.append("metrics.json")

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
        )

        done_flag = outbox_dir / "done.flag"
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
            cancel_flag_path=args.cancel_flag,
        )
        print(json.dumps({"job_id": res["job_id"], "state": res["state"], "outputs": res.get("outputs", [])}), flush=True)
        return 0
    except Exception as exc:
        print(f"[runner] ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
