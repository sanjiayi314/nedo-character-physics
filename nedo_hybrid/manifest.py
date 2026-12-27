"""SHA-256 manifest verification and pickle-free job ``.npz`` I/O.

Implements the two-phase Drive/Folder sync integrity contract:
- ``manifest.json`` records exact byte size and SHA-256 for every payload file,
  rejecting path traversal, absolute paths, and symlink escapes.
- ``job.npz`` encodes ``config`` as a 1-D UTF-8 ``uint8`` array ``config_json``
  and loads strictly with ``np.load(..., allow_pickle=False)`` after zip-bomb
  size inspection.
"""

from __future__ import annotations

import ast
import hashlib
import hmac
import io
import json
import math
import os
import re
import struct
import tempfile
import zipfile
import zlib
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import numpy as np

MANIFEST_FILENAME: str = "manifest.json"
CONFIG_JSON_KEY: str = "config_json"
_HASH_CHUNK_BYTES: int = 1024 * 1024
_MAX_NPY_HEADER_BYTES: int = 4096
_ALLOWED_ZIP_COMPRESS_TYPES: tuple[int, ...] = (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
_NPY_HEADER_SPEC: dict[tuple[int, int], tuple[str, str]] = {
    (1, 0): ("<H", "latin1"),
    (2, 0): ("<I", "latin1"),
    (3, 0): ("<I", "utf-8"),
}
_NPY_HEADER_KEYS: frozenset[str] = frozenset({"descr", "fortran_order", "shape"})
_SAFE_JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def validate_safe_job_id(job_id: str) -> str:
    """Validate that ``job_id`` is a safe single path component without traversal."""
    if not isinstance(job_id, str) or not job_id:
        raise ValueError("job_id must be a non-empty string")
    if job_id in {".", ".."} or not _SAFE_JOB_ID_RE.match(job_id):
        raise ValueError(f"Unsafe job_id {job_id!r}: only [A-Za-z0-9._-] allowed")
    return job_id


def _validate_relative_filename(name: str) -> PurePosixPath:
    """Validate that a manifest filename is strictly relative with no traversal."""
    if not isinstance(name, str) or not name or "\x00" in name:
        raise ValueError(f"Invalid manifest filename: {name!r}")
    if "\\" in name:
        raise ValueError(f"Backslashes not permitted in manifest filename: {name!r}")
    if name.startswith("/") or name.startswith("~"):
        raise ValueError(f"Absolute or home path not permitted in manifest: {name!r}")

    win_path = PureWindowsPath(name)
    if win_path.is_absolute() or win_path.drive or win_path.root:
        raise ValueError(f"Absolute or drive-qualified path not permitted: {name!r}")

    posix = PurePosixPath(name)
    if posix.is_absolute() or not posix.parts:
        raise ValueError(f"Invalid relative path in manifest: {name!r}")

    for part in posix.parts:
        if part in {"", ".", ".."} or ":" in part:
            raise ValueError(f"Unsafe path component {part!r} in manifest filename {name!r}")

    return posix


def _resolve_contained(base_dir: Path, rel: PurePosixPath) -> Path:
    base_resolved = base_dir.resolve()
    target = (base_resolved / Path(*rel.parts)).resolve()
    if not target.is_relative_to(base_resolved) or target == base_resolved:
        raise ValueError(f"Path escapes manifest directory: {rel.as_posix()!r}")
    return target


def sha256_file(path: str | os.PathLike[str]) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file by streaming chunks."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"File not found for SHA-256: {file_path}")
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(
    dir_path: str | os.PathLike[str],
    filenames: list[str],
    job_id: str,
    version: int = 1,
) -> Path:
    """Write ``manifest.json`` inside ``dir_path`` with byte sizes and SHA-256 digests."""
    base_dir = Path(dir_path)
    if not base_dir.is_dir():
        raise ValueError(f"Manifest directory does not exist: {base_dir}")
    validate_safe_job_id(job_id)
    if not isinstance(version, int) or isinstance(version, bool) or version < 1:
        raise ValueError(f"Manifest version must be an integer >= 1, got {version!r}")

    entries: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw_name in filenames:
        rel = _validate_relative_filename(raw_name)
        norm_name = rel.as_posix()
        if norm_name in seen:
            raise ValueError(f"Duplicate filename in manifest: {norm_name!r}")
        seen.add(norm_name)

        target = _resolve_contained(base_dir, rel)
        if not target.is_file():
            raise ValueError(f"Manifest target file does not exist: {norm_name!r}")

        entries.append(
            {
                "name": norm_name,
                "size": int(target.stat().st_size),
                "sha256": sha256_file(target),
            }
        )

    payload = {
        "job_id": job_id,
        "version": int(version),
        "files": entries,
    }
    manifest_path = base_dir / MANIFEST_FILENAME
    encoded = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")

    fd, tmp_name = tempfile.mkstemp(prefix=".manifest_", suffix=".tmp", dir=base_dir)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, manifest_path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    return manifest_path


def verify_manifest(dir_path: str | os.PathLike[str]) -> dict[str, Any]:
    """Verify ``manifest.json`` schema, safe relative paths, sizes, and SHA-256 digests.

    Raises ``ValueError`` on missing/corrupt manifest, unsafe path, missing file,
    size mismatch, or SHA-256 digest mismatch.
    """
    base_dir = Path(dir_path)
    manifest_path = base_dir / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise ValueError(f"Manifest file not found: {manifest_path}")

    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Failed to parse {manifest_path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError("Manifest JSON root must be an object")

    job_id = data.get("job_id")
    validate_safe_job_id(job_id)

    version = data.get("version")
    if not isinstance(version, int) or isinstance(version, bool) or version < 1:
        raise ValueError(f"Invalid manifest version: {version!r}")

    files = data.get("files")
    if not isinstance(files, list):
        raise ValueError("Manifest 'files' field must be a list")

    seen: set[str] = set()
    for idx, entry in enumerate(files):
        if not isinstance(entry, dict):
            raise ValueError(f"Manifest entry #{idx} must be an object")
        name = entry.get("name")
        expected_size = entry.get("size")
        expected_hash = entry.get("sha256")

        rel = _validate_relative_filename(name)
        norm_name = rel.as_posix()
        if norm_name in seen:
            raise ValueError(f"Duplicate file entry in manifest: {norm_name!r}")
        seen.add(norm_name)

        if not isinstance(expected_size, int) or isinstance(expected_size, bool) or expected_size < 0:
            raise ValueError(f"Invalid byte size for {norm_name!r}: {expected_size!r}")
        if not isinstance(expected_hash, str) or not _SHA256_HEX_RE.match(expected_hash):
            raise ValueError(f"Invalid SHA-256 digest for {norm_name!r}: {expected_hash!r}")

        target = _resolve_contained(base_dir, rel)
        if not target.is_file():
            raise ValueError(f"Manifest file missing: {norm_name!r}")

        actual_size = int(target.stat().st_size)
        if actual_size != expected_size:
            raise ValueError(
                f"Size mismatch for {norm_name!r}: expected {expected_size}, got {actual_size}"
            )

        actual_hash = sha256_file(target)
        if not hmac.compare_digest(actual_hash.lower(), expected_hash.lower()):
            raise ValueError(
                f"SHA-256 mismatch for {norm_name!r}: expected {expected_hash.lower()}, got {actual_hash}"
            )

    return data


def save_job_npz(
    path: str | os.PathLike[str],
    arrays: dict[str, np.ndarray],
    config: dict[str, Any],
) -> Path:
    """Save job arrays + UTF-8 JSON ``config`` to an ``allow_pickle=False`` ``.npz`` file."""
    out_path = Path(path)
    if not isinstance(config, dict):
        raise ValueError("config must be a JSON-serializable dict")
    if CONFIG_JSON_KEY in arrays:
        raise ValueError(f"arrays must not reserve internal key {CONFIG_JSON_KEY!r}")

    cfg_bytes = json.dumps(config, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    cfg_array = np.frombuffer(cfg_bytes, dtype=np.uint8).copy()

    payload: dict[str, np.ndarray] = {CONFIG_JSON_KEY: cfg_array}
    for key, value in arrays.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"Array key must be a non-empty string, got {key!r}")
        arr = np.asarray(value)
        if arr.dtype == object or arr.dtype.hasobject:
            raise ValueError(
                f"Object-dtype array {key!r} is forbidden (allow_pickle=False policy)"
            )
        payload[key] = arr

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".job_", suffix=".tmp", dir=out_path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            np.savez(handle, **payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, out_path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    return out_path


def _read_exact(stream: Any, n: int, label: str) -> bytes:
    """Read exactly ``n`` bytes from ``stream`` or raise ``ValueError`` on EOF."""
    chunks: list[bytes] = []
    remaining = n
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            raise ValueError(f"Truncated {label}: expected {n} bytes, got {n - remaining}")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _read_npy_header(
    stream: Any,
    *,
    max_header_size: int = _MAX_NPY_HEADER_BYTES,
) -> tuple[tuple[int, ...], bool, np.dtype[Any]]:
    """Parse and bound-check an NPY v1.0/v2.0/v3.0 header before array allocation."""
    version = np.lib.format.read_magic(stream)
    spec = _NPY_HEADER_SPEC.get(version)
    if spec is None:
        raise ValueError(f"Unsupported NPY header version: {version!r}")
    length_fmt, encoding = spec
    length_size = struct.calcsize(length_fmt)
    length_bytes = _read_exact(stream, length_size, "NPY header length")
    header_length = int(struct.unpack(length_fmt, length_bytes)[0])
    if header_length > max_header_size:
        raise ValueError(
            f"NPY header length {header_length} exceeds max_header_size={max_header_size}"
        )
    header_bytes = _read_exact(stream, header_length, "NPY header")

    if version == (1, 0):
        return np.lib.format.read_array_header_1_0(
            io.BytesIO(length_bytes + header_bytes),
            max_header_size=max_header_size,
        )
    if version == (2, 0):
        return np.lib.format.read_array_header_2_0(
            io.BytesIO(length_bytes + header_bytes),
            max_header_size=max_header_size,
        )

    # NPY v3.0 uses UTF-8 encoded Python dict literals (e.g. Unicode field names).
    try:
        header_text = header_bytes.decode(encoding)
    except UnicodeDecodeError as exc:
        raise ValueError(f"Invalid UTF-8 in NPY v3.0 header: {exc}") from exc
    if len(header_text) > max_header_size:
        raise ValueError(
            f"NPY header length {len(header_text)} exceeds max_header_size={max_header_size}"
        )
    try:
        header_dict = ast.literal_eval(header_text)
    except (SyntaxError, ValueError, TypeError, RecursionError) as exc:
        raise ValueError(f"Cannot parse NPY v3.0 header: {exc}") from exc
    if not isinstance(header_dict, dict) or set(header_dict.keys()) != _NPY_HEADER_KEYS:
        raise ValueError("NPY v3.0 header does not contain the expected keys")
    shape = header_dict["shape"]
    fortran_order = header_dict["fortran_order"]
    if not isinstance(shape, tuple) or any(type(dim) is not int for dim in shape):
        raise ValueError(f"Invalid NPY v3.0 shape: {shape!r}")
    if not isinstance(fortran_order, bool):
        raise ValueError(f"Invalid NPY v3.0 fortran_order: {fortran_order!r}")
    try:
        dtype = np.lib.format.descr_to_dtype(header_dict["descr"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid NPY v3.0 dtype descriptor: {exc}") from exc
    return shape, fortran_order, dtype


def load_job_npz(
    path: str | os.PathLike[str],
    max_bytes: int = 2_000_000_000,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Load job ``(config, arrays)`` strictly with ``allow_pickle=False`` and size limits."""
    in_path = Path(path)
    if max_bytes <= 0:
        raise ValueError(f"max_bytes must be positive, got {max_bytes}")
    if not in_path.is_file():
        raise FileNotFoundError(f"Job NPZ file not found: {in_path}")

    file_size = int(in_path.stat().st_size)
    if file_size > max_bytes:
        raise ValueError(
            f"Job NPZ size {file_size} bytes exceeds max_bytes={max_bytes}: {in_path}"
        )

    # Pre-screen ZIP entries and NPY headers before np.load allocates any arrays.
    config_member_name = f"{CONFIG_JSON_KEY}.npy"
    try:
        with zipfile.ZipFile(in_path, "r") as zf:
            seen_names: set[str] = set()
            total_uncompressed = 0
            total_declared_nbytes = 0
            has_config_json = False
            for info in zf.infolist():
                _validate_relative_filename(info.filename)
                if not info.filename.endswith(".npy"):
                    raise ValueError(f"Unexpected non-.npy archive member: {info.filename!r}")
                if info.filename in seen_names:
                    raise ValueError(f"Duplicate NPZ archive member: {info.filename!r}")
                seen_names.add(info.filename)
                if info.flag_bits & 1:
                    raise ValueError(f"Encrypted NPZ archive member is forbidden: {info.filename!r}")
                if info.compress_type not in _ALLOWED_ZIP_COMPRESS_TYPES:
                    raise ValueError(
                        f"Unsupported ZIP compression type {info.compress_type} for {info.filename!r}"
                    )
                member_size = int(info.file_size)
                if member_size < 0:
                    raise ValueError(f"Negative ZIP member size for {info.filename!r}")
                total_uncompressed += member_size
                if total_uncompressed > max_bytes:
                    raise ValueError(
                        f"Uncompressed NPZ payload exceeds max_bytes={max_bytes}: {in_path}"
                    )

                with zf.open(info, "r") as stream:
                    shape, _fortran_order, dtype = _read_npy_header(
                        stream,
                        max_header_size=_MAX_NPY_HEADER_BYTES,
                    )
                    header_end = int(stream.tell())

                if dtype == object or dtype.hasobject:
                    raise ValueError(f"Forbidden object-dtype array {info.filename!r} in NPZ")
                if any(type(dim) is not int or dim < 0 for dim in shape):
                    raise ValueError(f"Invalid NPY shape {shape!r} in {info.filename!r}")
                if header_end > member_size:
                    raise ValueError(
                        f"NPY header size {header_end} exceeds member size {member_size} for {info.filename!r}"
                    )
                expected_payload_bytes = math.prod(shape) * int(dtype.itemsize)
                remaining_stream_bytes = member_size - header_end
                if expected_payload_bytes != remaining_stream_bytes:
                    raise ValueError(
                        f"NPY payload size mismatch for {info.filename!r}: "
                        f"header declares {expected_payload_bytes} bytes, "
                        f"archive member has {remaining_stream_bytes} bytes"
                    )

                if info.filename == config_member_name:
                    if dtype != np.uint8 or len(shape) != 1:
                        raise ValueError(
                            f"{CONFIG_JSON_KEY!r} must be a 1-D uint8 array, "
                            f"got dtype={dtype}, shape={shape}"
                        )
                    has_config_json = True

                total_declared_nbytes += expected_payload_bytes
                if total_declared_nbytes > max_bytes:
                    raise ValueError(
                        f"Declared NPZ array payload exceeds max_bytes={max_bytes}: {in_path}"
                    )

            if not has_config_json:
                raise ValueError(f"Job NPZ missing required {CONFIG_JSON_KEY!r} array")
    except (zipfile.BadZipFile, EOFError, OverflowError, zlib.error) as exc:
        raise ValueError(f"Invalid NPZ/ZIP archive {in_path}: {exc}") from exc

    arrays: dict[str, np.ndarray] = {}
    config: dict[str, Any] | None = None
    total_nbytes = 0

    with np.load(in_path, allow_pickle=False, max_header_size=_MAX_NPY_HEADER_BYTES) as data:
        if CONFIG_JSON_KEY not in data.files:
            raise ValueError(f"Job NPZ missing required {CONFIG_JSON_KEY!r} array")

        cfg_arr = np.asarray(data[CONFIG_JSON_KEY])
        if cfg_arr.dtype != np.uint8 or cfg_arr.ndim != 1:
            raise ValueError(
                f"{CONFIG_JSON_KEY!r} must be a 1-D uint8 array, "
                f"got dtype={cfg_arr.dtype}, shape={cfg_arr.shape}"
            )
        total_nbytes += int(cfg_arr.nbytes)
        if total_nbytes > max_bytes:
            raise ValueError(
                f"Loaded NPZ arrays exceed max_bytes={max_bytes}: {in_path}"
            )
        try:
            config = json.loads(cfg_arr.tobytes().decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Corrupt UTF-8 JSON in {CONFIG_JSON_KEY!r}: {exc}") from exc
        if not isinstance(config, dict):
            raise ValueError(f"Decoded {CONFIG_JSON_KEY!r} must be a JSON object")

        for key in data.files:
            if key == CONFIG_JSON_KEY:
                continue
            arr = np.array(data[key], copy=True)
            if arr.dtype == object or arr.dtype.hasobject:
                raise ValueError(f"Forbidden object-dtype array {key!r} in NPZ")
            total_nbytes += int(arr.nbytes)
            if total_nbytes > max_bytes:
                raise ValueError(
                    f"Loaded NPZ arrays exceed max_bytes={max_bytes}: {in_path}"
                )
            arrays[key] = arr

    assert config is not None
    return config, arrays
