"""Immutable geometry for controlled reruns, separate from resumable solver state."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import zipfile
import zlib
import numpy as np

from .manifest import load_job_npz, save_job_npz, sha256_file

_MAX_BASELINE_TOTAL_BYTES = 512_000_000
_BASELINE_READ_CHUNK_BYTES = 64 * 1024
_ALLOWED_ZIP_COMPRESS_TYPES = (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)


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


class PortableBaseline:
    """Carry only this job's frozen mesh and release permutations across ephemeral GPU workers."""
    def __init__(self, root, outbox, source=None):
        self.root = Path(root)
        self.source = source
        self.files = {}
        self.destination = Path(outbox) / "fixed_baseline.zip"
        self.source_names = set()
        self._source_sizes = {}
        self._extracted_sizes = {}
        if source is not None:
            # Isolate imported files from automatically generated caches.
            self.root /= sha256_file(source)
            try:
                with zipfile.ZipFile(source) as archive:
                    info = archive.infolist()
                    if (not info or len(info) > 1024
                            or any(m.file_size < 0 for m in info)
                            or sum(m.file_size for m in info) > _MAX_BASELINE_TOTAL_BYTES
                            or any(
                                (m.flag_bits & 1)
                                or m.compress_type not in _ALLOWED_ZIP_COMPRESS_TYPES
                                or not re.fullmatch(r"[a-f0-9]{64}\.(mesh|order)\.npz", m.filename)
                                for m in info
                            )):
                        raise ValueError("Invalid fixed baseline archive")
                    self.source_names = set(archive.namelist())
                    if len(info) != len(self.source_names):
                        raise ValueError("Duplicate baseline payload")
                    self._source_sizes = {m.filename: int(m.file_size) for m in info}
            except zipfile.BadZipFile as exc:
                raise ValueError("Invalid fixed baseline archive") from exc

    def require(self, name):
        if self.source is None:
            return
        if name not in self.source_names:
            raise ValueError(f"Fixed baseline does not match the requested geometry: {name}")
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / name
        other_bytes = sum(size for k, size in self._extracted_sizes.items() if k != name)
        remaining_total = _MAX_BASELINE_TOTAL_BYTES - other_bytes
        if remaining_total < 0:
            raise ValueError("Fixed baseline decompressed total exceeds allowed limit")

        tmp_path = None
        try:
            with zipfile.ZipFile(self.source) as archive:
                info = archive.getinfo(name)
                if (info.flag_bits & 1) or info.compress_type not in _ALLOWED_ZIP_COMPRESS_TYPES:
                    raise ValueError("Invalid fixed baseline archive")
                declared_size = int(info.file_size)
                expected_size = self._source_sizes[name]
                if declared_size < 0 or declared_size > expected_size:
                    raise ValueError(f"Baseline member size mismatch: {name}")
                member_limit = min(declared_size, remaining_total)

                digest = hashlib.sha256()
                member_bytes = 0
                with archive.open(info, "r") as stream:
                    if path.is_file():
                        while True:
                            remaining = member_limit - member_bytes
                            chunk = stream.read(min(_BASELINE_READ_CHUNK_BYTES, remaining + 1))
                            if not chunk:
                                break
                            member_bytes += len(chunk)
                            if member_bytes > member_limit:
                                raise ValueError(
                                    f"Baseline payload exceeds allowed decompressed size: {name}"
                                )
                            digest.update(chunk)
                    else:
                        with tempfile.NamedTemporaryFile(dir=self.root, delete=False) as tmp:
                            tmp_path = Path(tmp.name)
                            while True:
                                remaining = member_limit - member_bytes
                                chunk = stream.read(min(_BASELINE_READ_CHUNK_BYTES, remaining + 1))
                                if not chunk:
                                    break
                                member_bytes += len(chunk)
                                if member_bytes > member_limit:
                                    raise ValueError(
                                        f"Baseline payload exceeds allowed decompressed size: {name}"
                                    )
                                digest.update(chunk)
                                tmp.write(chunk)
        except (zipfile.BadZipFile, zlib.error, EOFError) as exc:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
            raise ValueError(f"Invalid fixed baseline payload: {name}") from exc
        except BaseException:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
            raise

        self._extracted_sizes[name] = member_bytes
        if tmp_path is None:
            if sha256_file(path) != digest.hexdigest():
                raise ValueError(f"Imported baseline mismatch: {name}")
            return
        os.replace(tmp_path, path)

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
