# SPDX-License-Identifier: Apache-2.0
"""Blender side of sparse target transfer. Full animations never enter job.npz."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
import uuid

import numpy as np

from .exporter import _extract_vgroup_weights, nedo_to_bl, sha256_file, verify_manifest, write_manifest


def baseline_root() -> Path:
    # Independent of the current .blend, sync folder, and user-selectable result cache.
    root = os.getenv("LOCALAPPDATA") or os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache"
    return (Path(root) / "NeDO" / "baselines").resolve()


def _digest(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def _mesh_digest(obj) -> str:
    """Fingerprint the source vertex order and indexed topology, not the current pose."""
    mesh = obj.data
    h = hashlib.sha256()
    for seq, attr, width, dtype in (
        (mesh.vertices, "co", 3, "<f4"),
        (mesh.edges, "vertices", 2, "<i4"),
        (mesh.loops, "vertex_index", 1, "<i4"),
        (mesh.polygons, "loop_total", 1, "<i4"),
    ):
        buf = np.empty(len(seq) * width, dtype=dtype)
        seq.foreach_get(attr, buf)
        h.update(len(seq).to_bytes(8, "little"))
        h.update(buf)
    return h.hexdigest()


class SparseExport:
    """Stage full object-local coordinates one frame at a time on the exporting machine."""

    def __init__(self, job_id, sync_root, frame_start, frame_end):
        root = baseline_root()
        if root.is_relative_to(sync_root):
            raise ValueError(f"Local baseline directory {root} is inside sync. Use full transfer.")
        root.mkdir(parents=True, exist_ok=True)
        self.final = root / job_id
        self.tmp = tempfile.TemporaryDirectory(dir=root, prefix=".writing-")
        self.stage = Path(self.tmp.name)
        self.meta = {
            "version": 1, "job_id": job_id, "input_coordinates": "NEDO_WORLD",
            "coordinates": "BLENDER_OBJECT_LOCAL",
            "frame_start": frame_start, "frame_end": frame_end, "targets": {},
        }
        self.indices = {}

    def add_target(self, ref, obj, slots, softs, arrays):
        mask = np.zeros(len(obj.data.vertices), dtype=bool)
        for j in slots:
            mask |= arrays[f"soft_{j}_target_weights"] > 0
        ids = np.flatnonzero(mask).astype("<i4")
        self.indices[ref] = arrays[f"soft_{ref}_target_indices"] = ids
        ids.tofile(self.stage / f"{ref}.indices")
        regions = []
        for j in slots:
            key = f"soft_{j}_target_weights"
            arrays[key] = arrays[key][ids]
            softs[j]["num_target_vertices"] = len(ids)
            softs[j]["output_pc2"] = f"soft_{j}_body.sparse.pc2"
            regions.append({
                "group": softs[j]["target_vgroup"], "weights_sha256": _digest(arrays[key]),
            })
        self.meta["targets"][str(ref)] = {
            "name": obj.name, "slots": slots, "regions": regions,
            "full_count": len(mask), "active_count": len(ids),
            "mesh_sha256": _mesh_digest(obj), "indices_sha256": _digest(ids),
        }
        return len(ids)

    def append(self, ref, world, inv):
        # Use the exact float32 -> float64 -> float32 conversion of the full PC2 writer.
        pts = nedo_to_bl(world).astype(np.float64)
        m = inv.astype(np.float64)
        local = (np.einsum("ij,nj->ni", m[:3, :3], pts) + m[:3, 3]).astype("<f4")
        if not np.isfinite(local).all():
            raise ValueError("Non-finite sparse baseline coordinates")
        with (self.stage / f"{ref}.local").open("ab") as f:
            f.write(local)
        return world[self.indices[ref]]

    def finish(self, arrays, cloths):
        self.meta["cloths"] = [c["name"] for c in cloths]
        for ref, target in self.meta["targets"].items():
            baseline = self.stage / f"{ref}.local"
            t = self.meta["frame_end"] - self.meta["frame_start"] + 1
            if baseline.stat().st_size != t * target["full_count"] * 12:
                raise ValueError("Incomplete sparse target baseline")
            target["baseline_sha256"] = sha256_file(baseline)
            for key in ("frames", "inv_world"):
                target[key + "_sha256"] = _digest(arrays[f"soft_{ref}_target_{key}"])
        (self.stage / "targets.json").write_text(
            json.dumps(self.meta, ensure_ascii=False), encoding="utf-8"
        )
        os.replace(self.stage, self.final)
        return self.meta

    def close(self):
        self.tmp.cleanup()


def _check_target(root, ref, target, settings):
    slots = target["slots"]
    obj = settings.soft_items[slots[0]].target_body_obj
    if (obj is None or obj.type != "MESH" or obj.name != target["name"]
            or len(obj.data.vertices) != target["full_count"]
            or _mesh_digest(obj) != target["mesh_sha256"]):
        raise ValueError(f"Target object or vertex order changed: {target['name']}")
    index_file = root / f"{ref}.indices"
    if index_file.stat().st_size != 4 * target["active_count"]:
        raise ValueError("Sparse index mismatch")
    ids = np.fromfile(index_file, dtype="<i4")
    if (_digest(ids) != target["indices_sha256"]
            or ids[0] < 0 or ids[-1] >= target["full_count"] or np.any(ids[1:] <= ids[:-1])):
        raise ValueError("Sparse index mismatch")
    union = np.zeros(target["full_count"], dtype=bool)
    for j, region in zip(slots, target["regions"], strict=True):
        item = settings.soft_items[j]
        if item.target_body_obj != obj or item.target_vgroup != region["group"]:
            raise ValueError(f"Soft target assignment changed at slot {j}")
        weights = _extract_vgroup_weights(obj, item.target_vgroup)
        union |= weights > 0
        if _digest(weights[ids]) != region["weights_sha256"]:
            raise ValueError(f"Soft target weights changed at slot {j}")
    if not np.array_equal(np.flatnonzero(union), ids):
        raise ValueError("Sparse target union changed")
    baseline = root / f"{ref}.local"
    if sha256_file(baseline) != target["baseline_sha256"]:
        raise ValueError("Sparse animation baseline digest mismatch")
    return ids, baseline


def _expand_pc2(src, dst, baseline, ids, full_count, count):
    from .importer import PC2_HEADER_STRUCT, PC2_MAGIC, read_pc2_header

    header = read_pc2_header(src)
    if (header["num_points"] != len(ids) or header["num_samples"] != count
            or header["start_frame"] != 0 or header["sample_rate"] != 1):
        raise ValueError(f"Unexpected compact PC2 dimensions or timing: {src.name}")
    if baseline.stat().st_size != count * full_count * 12:
        raise ValueError("Incomplete sparse animation baseline")
    with src.open("rb") as compact, baseline.open("rb") as base, dst.open("xb") as out:
        compact.seek(PC2_HEADER_STRUCT.size)
        out.write(PC2_HEADER_STRUCT.pack(PC2_MAGIC, 1, full_count, 0, 1, count))
        for _ in range(count):
            frame = np.fromfile(base, "<f4", full_count * 3).reshape(full_count, 3)
            frame[ids] = np.fromfile(compact, "<f4", len(ids) * 3).reshape(len(ids), 3)
            if not np.isfinite(frame).all():
                raise ValueError(f"Non-finite coordinates in {src.name}")
            out.write(frame)
    return read_pc2_header(dst)


def expand_verified(stage, cache_root, manifest, settings):
    """Validate before switching. The remote manifest and the previous live cache stay intact."""
    from .importer import RESULT_REPORTS, read_pc2

    job_id = manifest["job_id"]
    root = baseline_root() / job_id
    names = {f["name"] for f in manifest["files"]}
    if "metrics.json" not in names:
        raise ValueError("Sparse result missing metrics. Update the worker or use full transfer.")
    metrics = json.loads((stage / "metrics.json").read_text(encoding="utf-8"))
    meta = metrics.get("sparse_targets")
    if (not isinstance(meta, dict) or meta.get("version") != 1
            or meta.get("coordinates") != "BLENDER_OBJECT_LOCAL"):
        raise ValueError("Unsupported sparse result. Update the worker or use full transfer.")

    checked = {}
    try:
        local = json.loads((root / "targets.json").read_text(encoding="utf-8"))
        if (meta != local or meta["job_id"] != job_id or metrics["job_id"] != job_id
                or metrics["frame_start"] != meta["frame_start"]
                or metrics["num_frames"] != meta["frame_end"] - meta["frame_start"] + 1):
            raise ValueError("Sparse metadata does not match the exported job")
        if meta["cloths"] != [c.obj.name if c.obj else None for c in settings.cloth_items]:
            raise ValueError("Cloth target list changed")
        slots = sorted(j for t in meta["targets"].values() for j in t["slots"])
        if slots != list(range(len(settings.soft_items))):
            raise ValueError("Soft target list changed")
        for ref, target in meta["targets"].items():
            if ref != str(target["slots"][0]):
                raise ValueError("Invalid target reference")
            checked[ref] = _check_target(root, ref, target, settings)
    except (OSError, ValueError, IndexError, KeyError, TypeError) as exc:
        raise ValueError(
            f"Sparse import aborted: {exc}. Restore the original project and baseline at {root}, "
            "or turn off sparse transfer and resubmit the full job."
        ) from exc

    # These are the two pre-existing output modes. Only combined caches are preweighted.
    # The runner supports both the automatic >=3 rule and combine_shared_soft_pc2.
    all_groups = {ref: t["slots"] for ref, t in meta["targets"].items()}
    automatic = {ref: slots for ref, slots in all_groups.items() if len(slots) >= 3}
    combined = metrics.get("combined_soft_targets")
    if combined not in (automatic, all_groups):
        raise ValueError("Sparse result blending mode changed")
    cloths = [f"cloth_{i}.pc2" for i in range(len(meta["cloths"]))]
    outputs = {
        f"soft_{j}_body.sparse.pc2": ref
        for ref, t in meta["targets"].items()
        for j in (t["slots"][:1] if ref in combined else t["slots"])
    }
    if {n for n in names if n.lower().endswith(".pc2")} != set(outputs).union(cloths):
        raise ValueError("Sparse result PC2 list does not match the exported targets")

    expanded = Path(tempfile.mkdtemp(prefix=".expanded-", dir=stage))
    headers = {}
    for k, name in enumerate(cloths):
        header, _ = read_pc2(stage / name)
        if (header["num_points"] != len(settings.cloth_items[k].obj.data.vertices)
                or header["num_samples"] != metrics["num_frames"]):
            raise ValueError(f"Unexpected cloth dimensions: {name}")
        headers[name] = header
        os.replace(stage / name, expanded / name)
    for name, ref in outputs.items():
        dest = name.removesuffix(".sparse.pc2") + ".pc2"
        ids, baseline = checked[ref]
        headers[dest] = _expand_pc2(
            stage / name, expanded / dest, baseline, ids,
            meta["targets"][ref]["full_count"], metrics["num_frames"],
        )

    # Publish a separate immutable local generation. Existing Blender modifiers keep
    # reading the old generation until all files and scene bindings have validated.
    metrics["expanded_from_sparse"] = metrics.pop("sparse_targets")
    metrics["outputs"] = list(headers)
    (expanded / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False), encoding="utf-8")
    reports = sorted(names.intersection(RESULT_REPORTS))
    for name in reports:
        os.replace(stage / name, expanded / name)
    files = [*headers, "metrics.json", *reports]
    write_manifest(expanded, files, job_id)
    local_manifest = verify_manifest(expanded)
    destination = cache_root / job_id / uuid.uuid4().hex
    destination.parent.mkdir(parents=True, exist_ok=True)
    os.replace(expanded, destination)
    return local_manifest, destination, {n: destination / n for n in files}, headers
