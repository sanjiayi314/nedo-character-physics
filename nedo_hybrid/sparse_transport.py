# SPDX-License-Identifier: Apache-2.0
"""Validate compact target buffers before meshing. No solver parameters live here."""

from __future__ import annotations

import hashlib
import re

import numpy as np


def _digest(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()


def validate_sparse_targets(config: dict, arrays: dict[str, np.ndarray]) -> None:
    if "sparse_targets" not in config:
        if any(k.endswith("_target_indices") for k in arrays):
            raise ValueError("Compact targets require sparse_targets metadata")
        return

    meta = config["sparse_targets"]
    count = int(config["num_frames"])
    if (meta["version"] != 1 or meta["coordinates"] != "BLENDER_OBJECT_LOCAL"
            or meta["input_coordinates"] != "NEDO_WORLD"
            or meta["job_id"] != config["job_id"]
            or meta["frame_start"] != config["frame_start"]
            or meta["frame_end"] != config["frame_end"]
            or meta["frame_end"] - meta["frame_start"] + 1 != count):
        raise ValueError("Unsupported sparse target format or mismatched job/frame range")

    groups: dict[str, list[int]] = {}
    for j, item in enumerate(config["softs"]):
        if item["index"] != j or item["output_pc2"] != f"soft_{j}_body.sparse.pc2":
            raise ValueError(f"Invalid sparse target slot/output at soft_{j}")
        groups.setdefault(item["target_body_name"], []).append(j)
    if not groups or set(meta["targets"]) != {str(g[0]) for g in groups.values()}:
        raise ValueError("Sparse targets do not match the soft-body groups")

    for name, slots in groups.items():
        ref = slots[0]
        target = meta["targets"][str(ref)]
        n = target["active_count"]
        full = target["full_count"]
        if (target["name"] != name or target["slots"] != slots
                or not 0 < n <= full or len(target["regions"]) != len(slots)):
            raise ValueError(f"Invalid sparse target description for {name}")
        for key in ("mesh_sha256", "baseline_sha256", "indices_sha256", "inv_world_sha256"):
            if not re.fullmatch("[0-9a-f]{64}", target[key]):
                raise ValueError(f"Invalid {key} for {name}")

        ids = arrays[f"soft_{ref}_target_indices"]
        if (ids.dtype != np.dtype("<i4") or ids.shape != (n,)
                or ids[0] < 0 or ids[-1] >= full or np.any(ids[1:] <= ids[:-1])
                or _digest(ids) != target["indices_sha256"]):
            raise ValueError(f"Invalid sparse target indices for {name}")
        for key, shape in (("frames", (count, n, 3)), ("inv_world", (count, 4, 4))):
            data = arrays[f"soft_{ref}_target_{key}"]
            if (data.dtype != np.dtype("<f4") or data.shape != shape
                    or not np.isfinite(data).all() or _digest(data) != target[key + "_sha256"]):
                raise ValueError(f"Invalid sparse target {key} for {name}")

        covered = np.zeros(n, dtype=bool)
        for j, region in zip(slots, target["regions"]):
            item = config["softs"][j]
            if (item.get("target_frames_ref", j) != ref
                    or item["num_target_vertices"] != n
                    or item["target_vgroup"] != region["group"]
                    or (j != ref and any(f"soft_{j}_target_{key}" in arrays
                                        for key in ("indices", "frames", "inv_world")))):
                raise ValueError(f"Mismatched sparse target reference at soft_{j}")
            weights = arrays[f"soft_{j}_target_weights"]
            if (weights.dtype != np.dtype("<f4") or weights.shape != (n,)
                    or not np.isfinite(weights).all() or np.any(weights < 0)
                    or np.any(weights > 1) or not np.any(weights > 0)
                    or _digest(weights) != region["weights_sha256"]):
                raise ValueError(f"Invalid sparse target weights at soft_{j}")
            covered |= weights > 0
        if not covered.all():
            raise ValueError(f"Sparse target indices include unweighted vertices for {name}")
