"""Immutable geometry for controlled reruns, separate from resumable solver state."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import zipfile
import numpy as np

from .manifest import load_job_npz, save_job_npz, sha256_file
from .safe_npz import BoundedZipPayloads

_MAX_BASELINE_TOTAL_BYTES = 512_000_000
# Allow normal container and DEFLATE overhead in addition to the payload limit.
_MAX_BASELINE_ARCHIVE_BYTES = _MAX_BASELINE_TOTAL_BYTES + 16 * 1024 * 1024
_BASELINE_NAME = re.compile(r"[a-f0-9]{64}\.(?:mesh|order)\.npz")


def signature(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def array_digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str((a.dtype.str, a.shape)).encode("ascii"))
        if a.size:
            h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def geometry_key(cloths, soft_hashes):
    # Material, release timing, optimizer and job id intentionally are not mesh inputs.
    return signature({"format": 1, "soft": list(soft_hashes.items()),
                      "cloth": [(c.index, array_digest(c.sanitize.vertices, c.sanitize.faces,
                                                       c.sim_pin_mask, c.sanitize.sim_to_orig))
                                for c in cloths]})


def geometry_digest(cloths, softs):
    return geometry_key(cloths, {s.index: array_digest(
        s.tet_result.vertices, s.tet_result.tets, s.tet_result.pin_mask,
        s.tet_result.boundary_faces, s.tet_result.attachment_body_ids,
        s.tet_result.attachment_barycentric, s.tet_result.attachment_offsets,
        s.tet_result.skin_tets, s.tet_result.skin_weights) for s in softs})


def implementation_digest():
    root = Path(__file__).parent
    return signature({p.name: sha256_file(p) for p in sorted(root.glob("*.py"))})


def baseline_root(checkpoint_dir, outbox_dir):
    return (Path(checkpoint_dir) if checkpoint_dir else Path(outbox_dir).parent.parent) / "baselines"


def pin_ordering(root, mesh_digest, released, perm, inv_perm, pin_slot_perm):
    """Each release epoch has its own compact pin ordering. Never replace an incompatible one."""
    arrays = {k: v.detach().cpu().numpy() for k, v in
              (("perm", perm), ("inv_perm", inv_perm), ("pin_slots", pin_slot_perm)) if v is not None}
    key = signature([mesh_digest, sorted(released)])
    file = root / f"{key}.order.npz"
    if file.is_file():
        meta, old = load_job_npz(file)
        if (meta.get("mesh") != mesh_digest or set(arrays) != set(old)
                or any(not np.array_equal(a, old[k]) for k, a in arrays.items())):
            raise ValueError(f"Ordering differs from fixed baseline {file}. Use a separate baseline directory.")
    else:
        save_job_npz(file, arrays, {"mesh": mesh_digest, "released": sorted(released)})
    return key


def run_identity(config, inbox_path, weights_path, mesh_digest, *, input_sha256=None):
    """The optional digest must identify the caller's verified immutable input snapshot."""
    if input_sha256 is not None and (not isinstance(input_sha256,str)
        or re.fullmatch(r"[0-9a-f]{64}",input_sha256) is None):
        raise ValueError("Verified input_sha256 must contain exactly 64 lowercase hex digits")
    return {
        "mesh_sha256": mesh_digest,
        "input_sha256": sha256_file(inbox_path) if input_sha256 is None else input_sha256,
        "weights_sha256": sha256_file(weights_path) if weights_path else None,
        "implementation_sha256": implementation_digest(),
        "configuration_sha256": signature(config),
        "solver": config.get("solver", {}),
    }


def _publish_new_cache_file(tmp_path, destination):
    """Atomically publish complete bytes; never replace another importer's file."""
    if os.name == "nt":
        # Unlike POSIX rename(), Windows rename refuses an existing destination.
        os.rename(tmp_path, destination)
    else:
        os.link(tmp_path, destination)


class PortableBaseline:
    """Carry only this job's frozen mesh and release permutations across ephemeral GPU workers."""
    def __init__(self, root, outbox, source=None, *, expected_sha256=None):
        self.root = Path(root)
        self.source = source
        self.files = {}
        self.destination = Path(outbox) / "fixed_baseline.zip"
        self.source_names = set()
        if source is not None:
            try:
                self._archive = BoundedZipPayloads(
                    source, name_ok=_BASELINE_NAME.fullmatch, max_members=1024,
                    max_compressed_bytes=_MAX_BASELINE_ARCHIVE_BYTES,
                    max_uncompressed_bytes=_MAX_BASELINE_TOTAL_BYTES)
            except (ValueError, zipfile.BadZipFile) as exc:
                raise ValueError(f"Invalid fixed baseline archive: {exc}") from exc
            if expected_sha256 is not None and self._archive.sha256 != expected_sha256:
                raise ValueError("Missing or incompatible fixed baseline bundle")
            self.root /= self._archive.sha256
            self.source_names = self._archive.names

    def require(self, name):
        if self.source is None:
            return
        if name not in self.source_names:
            raise ValueError(f"Fixed baseline does not match the requested geometry: {name}")
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / name
        if path.is_file():
            if sha256_file(path) != self._archive.stream(name):
                raise ValueError(f"Imported baseline mismatch: {name}")
            return
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(dir=self.root, delete=False) as tmp:
                tmp_path = Path(tmp.name)
                digest = self._archive.stream(name, tmp)
            try:
                _publish_new_cache_file(tmp_path, path)
            except FileExistsError:
                if sha256_file(path) != digest:
                    raise ValueError(f"Imported baseline mismatch: {name}")
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

    def record(self, name):
        self.files[name] = self.root / name
        # Refresh after every release. A failure in the next step must not lose the mesh.
        self.destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=self.destination.parent, delete=False) as tmp:
            with zipfile.ZipFile(tmp, "w") as zf:
                for arcname, path in self.files.items():
                    zf.write(path, arcname)
        os.replace(tmp.name, self.destination)

    def check_order(self, digest, released, perm, inv_perm, pin_slots, *, compliant_cloths=()):
        # Compliant cloths have no hard pins in any epoch. Use the same key as
        # an equivalent release, in the legacy job-order cloth numbering.
        released = set(released).union(compliant_cloths)
        name = signature([digest, sorted(released)]) + ".order.npz"
        if name in self.source_names:
            self.require(name)
        pin_ordering(self.root, digest, released, perm, inv_perm, pin_slots)
        self.record(name)
