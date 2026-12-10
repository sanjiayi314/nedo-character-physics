"""Strict binary Point Cache 2 (.pc2) reader and writer for Blender MESH_CACHE.

PC2 binary specification (little-endian):
    - 12 bytes : magic ``b"POINTCACHE2\\x00"``
    - int32    : ``fileVersion`` (must be 1)
    - int32    : ``numPoints`` (N)
    - float32  : ``startFrame`` (0.0 for Blender frame_start alignment)
    - float32  : ``sampleRate`` (1.0 = one sample per frame)
    - int32    : ``numSamples`` (T)
    - payload  : ``T * N * 3`` little-endian float32 vertex coordinates ``[T, N, 3]``
"""

from __future__ import annotations

import math
import os
import struct
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

PC2_MAGIC: bytes = b"POINTCACHE2\x00"
PC2_HEADER_STRUCT = struct.Struct("<12siiffi")
PC2_HEADER_SIZE: int = PC2_HEADER_STRUCT.size  # 32 bytes
PC2_VERSION: int = 1
_INT32_MAX: int = (1 << 31) - 1


def write_pc2(
    path: str | os.PathLike[str],
    frames_xyz: np.ndarray,
    start_frame: float = 0.0,
    sample_rate: float = 1.0,
) -> Path:
    """Write a ``(T, N, 3)`` vertex trajectory to a standard ``.pc2`` cache file.

    Validates shape, positive frame/point counts, finite coordinates (including
    after float32 conversion), and writes atomically via a temp file rename.
    """
    out_path = Path(path)
    arr = np.asarray(frames_xyz)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"frames_xyz must have shape (T, N, 3), got {arr.shape}")

    num_samples, num_points, _ = arr.shape
    if num_samples <= 0 or num_points <= 0:
        raise ValueError(
            f"frames_xyz must be non-empty along T and N, got shape {arr.shape}"
        )
    if num_samples > _INT32_MAX or num_points > _INT32_MAX:
        raise ValueError(f"PC2 dimensions exceed int32 limit: {arr.shape}")

    start_f = float(start_frame)
    rate_f = float(sample_rate)
    if not (math.isfinite(start_f) and math.isfinite(rate_f)):
        raise ValueError(
            f"start_frame ({start_frame}) and sample_rate ({sample_rate}) must be finite"
        )
    if rate_f <= 0.0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")

    if not np.isfinite(arr).all():
        raise ValueError("frames_xyz contains NaN or Inf values")

    if arr.dtype != np.float32 and float(np.max(np.abs(arr))) > float(np.finfo(np.float32).max):
        raise ValueError("frames_xyz overflowed float32 range during conversion")

    payload = np.ascontiguousarray(arr, dtype="<f4")
    if not np.isfinite(payload).all():
        raise ValueError("frames_xyz overflowed float32 range during conversion")

    header = PC2_HEADER_STRUCT.pack(
        PC2_MAGIC,
        PC2_VERSION,
        int(num_points),
        start_f,
        rate_f,
        int(num_samples),
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".pc2_", suffix=".tmp", dir=out_path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(header)
            handle.write(payload.tobytes(order="C"))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, out_path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    return out_path


def read_pc2(path: str | os.PathLike[str]) -> tuple[dict[str, Any], np.ndarray]:
    """Read and strictly validate a ``.pc2`` cache file.

    Returns ``(header_dict, frames_xyz)`` where ``frames_xyz`` has dtype
    ``float32`` and shape ``(T, N, 3)``. Raises ``ValueError`` on magic,
    version, byte-size, or finiteness violations.
    """
    in_path = Path(path)
    if not in_path.is_file():
        raise FileNotFoundError(f"PC2 file not found: {in_path}")

    file_size = in_path.stat().st_size
    if file_size < PC2_HEADER_SIZE:
        raise ValueError(
            f"PC2 file too small ({file_size} bytes < {PC2_HEADER_SIZE}-byte header): {in_path}"
        )

    with in_path.open("rb") as handle:
        header_bytes = handle.read(PC2_HEADER_SIZE)
        magic, file_version, num_points, start_frame, sample_rate, num_samples = (
            PC2_HEADER_STRUCT.unpack(header_bytes)
        )

        if magic != PC2_MAGIC:
            raise ValueError(f"Invalid PC2 magic {magic!r}; expected {PC2_MAGIC!r}")
        if file_version != PC2_VERSION:
            raise ValueError(f"Unsupported PC2 fileVersion={file_version}; expected {PC2_VERSION}")
        if num_points <= 0 or num_samples <= 0:
            raise ValueError(
                f"Invalid PC2 dimensions: numPoints={num_points}, numSamples={num_samples}"
            )
        if not (math.isfinite(start_frame) and math.isfinite(sample_rate) and sample_rate > 0.0):
            raise ValueError(
                f"Invalid PC2 timing: startFrame={start_frame}, sampleRate={sample_rate}"
            )

        expected_payload_bytes = int(num_samples) * int(num_points) * 3 * 4
        expected_total_bytes = PC2_HEADER_SIZE + expected_payload_bytes
        if file_size != expected_total_bytes:
            raise ValueError(
                f"PC2 byte size mismatch: file has {file_size} bytes, "
                f"header expects {expected_total_bytes} bytes "
                f"(T={num_samples}, N={num_points})"
            )

        raw_payload = handle.read(expected_payload_bytes)
        if len(raw_payload) != expected_payload_bytes:
            raise ValueError(
                f"Truncated PC2 read: got {len(raw_payload)} of {expected_payload_bytes} payload bytes"
            )

    frames = (
        np.frombuffer(raw_payload, dtype="<f4")
        .reshape(num_samples, num_points, 3)
        .astype(np.float32, copy=True)
    )
    if not np.isfinite(frames).all():
        raise ValueError(f"PC2 payload contains NaN or Inf values: {in_path}")

    header_dict: dict[str, Any] = {
        "magic": "POINTCACHE2",
        "file_version": int(file_version),
        "num_points": int(num_points),
        "start_frame": float(start_frame),
        "sample_rate": float(sample_rate),
        "num_samples": int(num_samples),
    }
    return header_dict, frames
