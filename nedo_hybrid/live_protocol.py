# SPDX-License-Identifier: Apache-2.0
"""M2 Live Preview binary SHM protocol, shared PreparedLiveModel, and client.

Pure stdlib + NumPy ONLY (plus sibling pure-NumPy ``coords`` & ``tissue_field``),
importable identically inside Blender's embedded Python 3.13 AND external GPU
worker interpreters (Python 3.11-3.14) with zero ``bpy``, ``torch``, or ``wgpu``
dependencies.

Architecture (aligned with v0.7.0 Astra review Sections 6, 8, 9 & Spike C1):
- Control channel: localhost ephemeral TCP loopback (``127.0.0.1``, ``TCP_NODELAY``)
  using UTF-8 JSONL commands (``INIT``, ``START``, ``POSE``, ``PARAMS``, ``RESET``,
  ``PAUSE``, ``RESUME``, ``STOP``, ``PING``, ``GET_STATS``, ``RELEASE_OUT``).
- Data channel: single ``multiprocessing.shared_memory.SharedMemory`` block with
  ``NDLP`` v1 64-byte aligned headers and double-buffered input/output slots.
  Slot ownership passes exclusively through TCP messages (``POSE`` / ``RELEASE_IN``
  and ``FRAME_READY`` / ``RELEASE_OUT``) — zero pickle, zero spinlocks, zero torn reads.
- Coordinate convention: all internal solver arrays and SHM payloads are in NeDO
  right-handed Y-up meters; Blender Z-up conversions strictly use
  ``nedo_hybrid.coords.bl_to_nedo`` / ``nedo_to_bl`` (``det = +1``).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import hashlib
import ipaddress
import json
import math
from multiprocessing import shared_memory
import os
from pathlib import Path
import secrets
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Mapping, Sequence
import zlib

import numpy as np

from .coords import bl_to_nedo, nedo_to_bl
from .safe_npz import (
    DEFAULT_LIVE_MODEL_MAX_MEMBERS,
    DEFAULT_MAX_META_JSON_BYTES,
    open_safe_npz,
)
from .tissue_field import (
    DEFAULT_CORE_FIRMNESS,
    DEFAULT_SURFACE_SOFTNESS,
    DEFAULT_UP_AXIS,
    DEFAULT_UPPER_SUPPORT,
    TISSUE_PRESET_NAMES,
    TissueConfig,
    TissueFieldResult,
    compute_tissue_field,
    lame_parameters,
)

# ---------------------------------------------------------------------------
# Protocol constants, dt modes, and flags
# ---------------------------------------------------------------------------

PROTOCOL_MAGIC: bytes = b"NDLP"
PROTOCOL_VERSION: int = 1
CONTROL_PROTOCOL_VERSION: int = 1
NUM_SLOTS: int = 2
ALIGN_BYTES: int = 64
MAX_CAPSULES: int = 32
DEFAULT_MAX_CAPSULES: int = 16
MAX_CAGES: int = 32
LIVE_MODEL_SCHEMA_VERSION: int = 1
MAX_JSONL_LINE_BYTES: int = 1024 * 1024
MAX_RECV_BUF_BYTES: int = 2 * 1024 * 1024
MAX_OUTBOUND_QUEUE_BYTES: int = 4 * 1024 * 1024
MAX_LIVE_MODEL_NPZ_BYTES: int = 128 * 1024 * 1024
MAX_DIAG_HISTORY: int = 64
MIN_VERTEX_MASS_KG: float = 1e-12
TOKEN_ENV_VAR: str = "NEDO_LIVE_TOKEN"

DT_MODE_TIMELINE_STEP: str = "TIMELINE_STEP"
DT_MODE_INTERACTIVE_CLOCK: str = "INTERACTIVE_CLOCK"
DT_MODE_RESET_JUMP: str = "RESET_JUMP"

DT_MODE_TO_CODE: dict[str, int] = {
    DT_MODE_TIMELINE_STEP: 0,
    DT_MODE_INTERACTIVE_CLOCK: 1,
    DT_MODE_RESET_JUMP: 2,
}
CODE_TO_DT_MODE: dict[int, str] = {v: k for k, v in DT_MODE_TO_CODE.items()}
VALID_DT_MODES: frozenset[str] = frozenset(DT_MODE_TO_CODE.keys())

OUT_FLAG_NONE: int = 0
OUT_FLAG_INVERSION_RECOVERED: int = 1 << 0
OUT_FLAG_RESET_APPLIED: int = 1 << 1
OUT_FLAG_FALLBACK_MOCK: int = 1 << 2
OUT_FLAG_GRAB_ACTIVE: int = 1 << 3

# Control message vocabularies (JSONL over loopback TCP)
HOST_MESSAGE_TYPES: frozenset[str] = frozenset(
    {
        "INIT",
        "START",
        "POSE",
        "PARAMS",
        "RESET",
        "PAUSE",
        "RESUME",
        "STOP",
        "PING",
        "GET_STATS",
        "RELEASE_OUT",
    }
)
WORKER_MESSAGE_TYPES: frozenset[str] = frozenset(
    {
        "HELLO",
        "INIT_ACK",
        "STATE",
        "FRAME_READY",
        "RELEASE_IN",
        "PARAMS_ACK",
        "RESET_ACK",
        "PONG",
        "STATS",
        "STOP_ACK",
        "WARNING",
        "ERROR",
    }
)

# ---------------------------------------------------------------------------
# Binary SharedMemory header struct formats (strictly 64B-aligned)
# ---------------------------------------------------------------------------

# Global header (64 bytes):
#   magic(4s), version(I), n_cage(I), n_pins(I), max_capsules(I), num_slots(I),
#   in_slot_stride(I), out_slot_stride(I),
#   in_base_offset(Q), out_base_offset(Q), total_bytes(Q), generation(Q)
GLOBAL_HEADER_FMT: str = "<4sIIIIIIIQQQQ"
GLOBAL_HEADER_SIZE: int = 64
assert struct.calcsize(GLOBAL_HEADER_FMT) == GLOBAL_HEADER_SIZE

# Input slot header (128 bytes):
#   seq(Q), frame(q), param_rev(I), dt_mode_code(I), num_capsules(I), flags(I),
#   sim_time(d), dt_frame(d),
#   grab_vertex(i), grab_stiffness(f), grab_radius(f), in_checksum(I),
#   grab_x(f), grab_y(f), grab_z(f), pad0(I),
#   pad1(Q), pad2(Q), pad3(Q), pad4(Q), pad5(Q), pad6(Q)
IN_SLOT_HEADER_FMT: str = "<QqIIIIddiffIfffIQQQQQQ"
IN_SLOT_HEADER_SIZE: int = 128
assert struct.calcsize(IN_SLOT_HEADER_FMT) == IN_SLOT_HEADER_SIZE

# Output slot header (128 bytes):
#   seq(Q), frame(q), param_rev(I), flags(I), inverted_tets(I), substeps_run(I),
#   min_j(f), worker_ms(f), max_disp_m(f), checksum(I),
#   sim_time(d), generation(Q),
#   grad_rms(f), recoveries_total(I),
#   pad0..pad6 (7 * Q)
OUT_SLOT_HEADER_FMT: str = "<QqIIIIfffIdQfIQQQQQQQ"
OUT_SLOT_HEADER_SIZE: int = 128
assert struct.calcsize(OUT_SLOT_HEADER_FMT) == OUT_SLOT_HEADER_SIZE

# Capsule payload layout per entry: [ax, ay, az, bx, by, bz, radius, vx, vy, vz] (10 float32)
CAPSULE_FLOATS: int = 10


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class LivePreviewError(RuntimeError):
    """Base error for M2 Live Preview protocol / worker lifecycle failures."""


class LiveWorkerCrashedError(LivePreviewError):
    """Raised when the external live preview worker exits unexpectedly or drops TCP."""


class LiveProtocolValidationError(LivePreviewError, ValueError):
    """Raised on malformed SHM headers, torn checksums, or invalid control messages."""


# ---------------------------------------------------------------------------
# Asset & script path helpers (zero personal paths)
# ---------------------------------------------------------------------------


def live_assets_dir() -> Path:
    """Return path to vendored Apache-2.0 ``tinyNeDO v2`` live preview assets."""
    return Path(__file__).resolve().parent / "live_assets"


def default_worker_script() -> Path:
    """Return path to ``worker/live_preview_worker.py`` adjacent to ``nedo_hybrid``."""
    return Path(__file__).resolve().parent.parent / "worker" / "live_preview_worker.py"


# ---------------------------------------------------------------------------
# Low-level binary / JSONL / SharedMemory helpers
# ---------------------------------------------------------------------------


def _align_up(n: int, align: int = ALIGN_BYTES) -> int:
    return (int(n) + align - 1) & ~(align - 1)


def open_shared_memory(
    *,
    name: str | None = None,
    create: bool = False,
    size: int = 0,
    track: bool = True,
) -> shared_memory.SharedMemory:
    """Create or attach OS SharedMemory safely across Python 3.11-3.14 on Windows & POSIX."""
    kwargs: dict[str, Any] = {"create": bool(create)}
    if name is not None:
        kwargs["name"] = str(name)
    if create:
        kwargs["size"] = int(size)
    if sys.version_info >= (3, 13):
        kwargs["track"] = bool(track)
    return shared_memory.SharedMemory(**kwargs)


def is_loopback_host(host: str) -> bool:
    """Return True strictly for loopback addresses (``127.x.y.z``, ``::1``, or ``localhost``)."""
    text = str(host or "").strip().lower()
    if not text:
        return False
    if text == "localhost":
        return True
    try:
        return bool(ipaddress.ip_address(text).is_loopback)
    except ValueError:
        return False


def compute_array_checksum(*arrays: np.ndarray) -> int:
    """Full-payload deterministic uint32 CRC32 covering every byte of all active arrays."""
    crc = 0
    for arr in arrays:
        c_arr = np.ascontiguousarray(arr, dtype="<f4")
        crc = zlib.crc32(struct.pack("<I", int(c_arr.size)), crc)
        if c_arr.size > 0:
            crc = zlib.crc32(memoryview(c_arr.ravel()).cast("B"), crc)
    return int(crc & 0xFFFFFFFF)


def _reject_json_constant(token: str) -> Any:
    raise LiveProtocolValidationError(f"Non-standard JSON constant not allowed: {token!r}")


def encode_jsonl(payload: Mapping[str, Any], *, max_bytes: int = MAX_JSONL_LINE_BYTES) -> bytes:
    """Serialize a control message dict to bounded compact UTF-8 JSONL bytes."""
    if not isinstance(payload, Mapping) or "type" not in payload:
        raise LiveProtocolValidationError("Control message must be a mapping containing 'type'")
    try:
        raw = (json.dumps(dict(payload), separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n").encode(
            "utf-8"
        )
    except (TypeError, ValueError) as exc:
        raise LiveProtocolValidationError(f"Invalid control JSON payload: {exc}") from exc
    if len(raw) > int(max_bytes):
        raise LiveProtocolValidationError(f"Control message exceeds max size ({len(raw)} > {max_bytes} bytes)")
    return raw


def decode_jsonl(line: bytes | str, *, max_bytes: int = MAX_JSONL_LINE_BYTES) -> dict[str, Any]:
    """Parse one bounded UTF-8 JSONL line into a validated control message dict."""
    if isinstance(line, (bytes, bytearray, memoryview)):
        if len(line) > int(max_bytes):
            raise LiveProtocolValidationError(f"JSONL control line exceeds max length ({len(line)} > {max_bytes})")
        try:
            text = bytes(line).decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise LiveProtocolValidationError(f"Invalid UTF-8 in JSONL control message: {exc}") from exc
    else:
        text = str(line)
        if len(text.encode("utf-8")) > int(max_bytes):
            raise LiveProtocolValidationError(f"JSONL control line exceeds max length ({max_bytes})")
    text = text.strip()
    if not text:
        raise LiveProtocolValidationError("Empty JSONL control message")
    try:
        obj = json.loads(text, parse_constant=_reject_json_constant)
    except json.JSONDecodeError as exc:
        raise LiveProtocolValidationError(f"Malformed JSONL control message: {exc}") from exc
    if not isinstance(obj, dict) or not isinstance(obj.get("type"), str):
        raise LiveProtocolValidationError(f"Control message must be an object with string 'type': {obj!r}")
    return obj


# ---------------------------------------------------------------------------
# Data structures for SHM I/O & capsule packing
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CapsuleRestDef:
    """Static rest-pose capsule collider definition in NeDO Y-up meters."""

    name: str
    p0: tuple[float, float, float]
    p1: tuple[float, float, float]
    radius: float
    bone_name: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": str(self.name),
            "p0": [float(c) for c in self.p0],
            "p1": [float(c) for c in self.p1],
            "radius": float(self.radius),
            "bone_name": str(self.bone_name),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "CapsuleRestDef":
        p0 = tuple(float(c) for c in raw["p0"])
        p1 = tuple(float(c) for c in raw["p1"])
        if len(p0) != 3 or len(p1) != 3:
            raise ValueError("Capsule endpoints p0 and p1 must have length 3")
        radius = float(raw["radius"])
        if not math.isfinite(radius) or radius <= 0.0:
            raise ValueError(f"Capsule radius must be finite and > 0, got {radius!r}")
        return cls(
            name=str(raw.get("name", "")),
            p0=(p0[0], p0[1], p0[2]),
            p1=(p1[0], p1[1], p1[2]),
            radius=radius,
            bone_name=str(raw.get("bone_name", "")),
        )


def pack_capsules_array(
    capsules: Sequence[Mapping[str, Any] | CapsuleRestDef] | np.ndarray | None,
    max_capsules: int,
    *,
    from_blender_zup: bool = False,
) -> tuple[np.ndarray, int]:
    """Pack dynamic capsules into ``(max_capsules, 10) float32`` in NeDO Y-up meters.

    Each row is ``[ax, ay, az, bx, by, bz, radius, vx, vy, vz]``.
    """
    out = np.zeros((int(max_capsules), CAPSULE_FLOATS), dtype="<f4")
    if capsules is None or max_capsules <= 0:
        return out, 0

    if isinstance(capsules, np.ndarray):
        arr = np.asarray(capsules, dtype=np.float32)
        if arr.size == 0:
            return out, 0
        if arr.ndim != 2 or arr.shape[1] not in (7, 10):
            raise ValueError(f"Capsule array must have shape (K, 7) or (K, 10), got {arr.shape}")
        n = min(arr.shape[0], int(max_capsules))
        a = arr[:n, 0:3]
        b = arr[:n, 3:6]
        r = arr[:n, 6]
        v = arr[:n, 7:10] if arr.shape[1] == 10 else np.zeros((n, 3), dtype=np.float32)
        if from_blender_zup:
            a = bl_to_nedo(a)
            b = bl_to_nedo(b)
            v = bl_to_nedo(v)
        out[:n, 0:3] = a
        out[:n, 3:6] = b
        out[:n, 6] = r
        out[:n, 7:10] = v
        return out, n

    n = min(len(capsules), int(max_capsules))
    for i in range(n):
        c = capsules[i]
        if isinstance(c, CapsuleRestDef):
            a_pt = np.asarray(c.p0, dtype=np.float32)
            b_pt = np.asarray(c.p1, dtype=np.float32)
            rad = float(c.radius)
            vel = np.zeros(3, dtype=np.float32)
        else:
            a_raw = c["p0"] if "p0" in c else c["a"]
            b_raw = c["p1"] if "p1" in c else c["b"]
            a_pt = np.asarray(a_raw, dtype=np.float32).reshape(3)
            b_pt = np.asarray(b_raw, dtype=np.float32).reshape(3)
            rad = float(c["radius"])
            vel = np.asarray(c.get("vel", (0.0, 0.0, 0.0)), dtype=np.float32).reshape(3)
        if from_blender_zup:
            a_pt = bl_to_nedo(a_pt)
            b_pt = bl_to_nedo(b_pt)
            vel = bl_to_nedo(vel)
        out[i, 0:3] = a_pt
        out[i, 3:6] = b_pt
        out[i, 6] = rad
        out[i, 7:10] = vel
    return out, n


@dataclass(frozen=True)
class LivePoseInput:
    """Unpacked input slot read by the worker."""

    seq: int
    frame: int
    param_rev: int
    dt_mode: str
    num_capsules: int
    flags: int
    sim_time: float
    dt_frame: float
    grab_vertex: int
    grab_stiffness: float
    grab_radius: float
    in_checksum: int
    grab_target: tuple[float, float, float]
    pin_targets: np.ndarray  # (n_pins, 3) float32 in NeDO Y-up
    capsules: np.ndarray  # (num_capsules, 10) float32 in NeDO Y-up


@dataclass(frozen=True)
class LiveFrame:
    """Unpacked output slot returned by ``LivePreviewClient.poll_latest_frame()``."""

    seq: int
    frame: int
    param_rev: int
    flags: int
    inverted_tets: int
    substeps_run: int
    min_j: float
    worker_ms: float
    max_disp_m: float
    grad_rms: float
    recoveries_total: int
    checksum: int
    sim_time: float
    generation: int
    cage_positions: np.ndarray  # (n_cage, 3) float32 (NeDO Y-up unless converted)
    kin_cage_positions: np.ndarray  # (n_cage, 3) float32 (NeDO Y-up unless converted)
    in_blender_zup: bool = False

    @property
    def inversion_recovered(self) -> bool:
        return bool(self.flags & OUT_FLAG_INVERSION_RECOVERED)

    @property
    def reset_applied(self) -> bool:
        return bool(self.flags & OUT_FLAG_RESET_APPLIED)

    def cage_positions_bl(self) -> np.ndarray:
        """Return cage vertex positions in Blender right-handed Z-up meters."""
        if self.in_blender_zup:
            return self.cage_positions
        return nedo_to_bl(self.cage_positions)

    def kin_cage_positions_bl(self) -> np.ndarray:
        """Return kinematic reference cage positions in Blender right-handed Z-up meters."""
        if self.in_blender_zup:
            return self.kin_cage_positions
        return nedo_to_bl(self.kin_cage_positions)

    def cage_delta_bl(self) -> np.ndarray:
        """Return elastic deformation delta ``(x_sim - x_kin)`` in Blender Z-up meters."""
        delta = self.cage_positions - self.kin_cage_positions
        return delta if self.in_blender_zup else nedo_to_bl(delta)


# ---------------------------------------------------------------------------
# Deterministic 64B-aligned double-buffered SharedMemory Layout (`NDLP` v1)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LiveShmLayout:
    """Deterministic binary memory layout for double-buffered Host <-> Worker SHM."""

    n_cage: int
    n_pins: int
    max_capsules: int
    num_slots: int
    in_slot_stride: int
    out_slot_stride: int
    in_base_offset: int
    out_base_offset: int
    total_bytes: int
    generation: int = 1

    @property
    def in_caps_rel_offset(self) -> int:
        return _align_up(IN_SLOT_HEADER_SIZE + self.n_pins * 3 * 4, 16)

    @property
    def out_kin_rel_offset(self) -> int:
        return _align_up(OUT_SLOT_HEADER_SIZE + self.n_cage * 3 * 4, 16)

    @classmethod
    def compute(
        cls,
        n_cage: int,
        n_pins: int,
        *,
        max_capsules: int = DEFAULT_MAX_CAPSULES,
        num_slots: int = NUM_SLOTS,
        generation: int = 1,
    ) -> "LiveShmLayout":
        if n_cage <= 0:
            raise ValueError(f"n_cage must be positive, got {n_cage}")
        if n_pins < 0:
            raise ValueError(f"n_pins must be >= 0, got {n_pins}")
        if not (0 <= max_capsules <= MAX_CAPSULES):
            raise ValueError(f"max_capsules must be in [0, {MAX_CAPSULES}], got {max_capsules}")
        if num_slots < 2:
            raise ValueError(f"num_slots must be >= 2 for double buffering, got {num_slots}")

        in_caps_off = _align_up(IN_SLOT_HEADER_SIZE + int(n_pins) * 3 * 4, 16)
        in_slot_stride = _align_up(in_caps_off + int(max_capsules) * CAPSULE_FLOATS * 4, ALIGN_BYTES)

        out_kin_off = _align_up(OUT_SLOT_HEADER_SIZE + int(n_cage) * 3 * 4, 16)
        out_slot_stride = _align_up(out_kin_off + int(n_cage) * 3 * 4, ALIGN_BYTES)

        in_base_offset = GLOBAL_HEADER_SIZE
        out_base_offset = in_base_offset + int(num_slots) * in_slot_stride
        total_bytes = out_base_offset + int(num_slots) * out_slot_stride
        return cls(
            n_cage=int(n_cage),
            n_pins=int(n_pins),
            max_capsules=int(max_capsules),
            num_slots=int(num_slots),
            in_slot_stride=in_slot_stride,
            out_slot_stride=out_slot_stride,
            in_base_offset=in_base_offset,
            out_base_offset=out_base_offset,
            total_bytes=total_bytes,
            generation=int(generation),
        )

    def write_global_header(self, buf: memoryview) -> None:
        struct.pack_into(
            GLOBAL_HEADER_FMT,
            buf,
            0,
            PROTOCOL_MAGIC,
            PROTOCOL_VERSION,
            self.n_cage,
            self.n_pins,
            self.max_capsules,
            self.num_slots,
            self.in_slot_stride,
            self.out_slot_stride,
            self.in_base_offset,
            self.out_base_offset,
            self.total_bytes,
            self.generation,
        )

    @classmethod
    def read_and_validate_global_header(cls, buf: memoryview) -> "LiveShmLayout":
        if len(buf) < GLOBAL_HEADER_SIZE:
            raise LiveProtocolValidationError(f"Shared memory too small for header: {len(buf)} bytes")
        (
            magic,
            version,
            n_cage,
            n_pins,
            max_capsules,
            num_slots,
            in_slot_stride,
            out_slot_stride,
            in_base_offset,
            out_base_offset,
            total_bytes,
            generation,
        ) = struct.unpack_from(GLOBAL_HEADER_FMT, buf, 0)
        if magic != PROTOCOL_MAGIC:
            raise LiveProtocolValidationError(f"Invalid SHM magic: {magic!r}")
        if version != PROTOCOL_VERSION:
            raise LiveProtocolValidationError(f"Unsupported SHM protocol version: {version}")
        expected = cls.compute(
            n_cage,
            n_pins,
            max_capsules=max_capsules,
            num_slots=num_slots,
            generation=generation,
        )
        if (
            in_slot_stride != expected.in_slot_stride
            or out_slot_stride != expected.out_slot_stride
            or in_base_offset != expected.in_base_offset
            or out_base_offset != expected.out_base_offset
            or total_bytes != expected.total_bytes
        ):
            raise LiveProtocolValidationError("SHM layout header mismatch between Host and Worker")
        if len(buf) < total_bytes:
            raise LiveProtocolValidationError(f"SHM buffer truncated: {len(buf)} < {total_bytes}")
        return expected

    def in_slot_offset(self, slot: int) -> int:
        if not (0 <= slot < self.num_slots):
            raise IndexError(f"Invalid input slot index: {slot}")
        return self.in_base_offset + slot * self.in_slot_stride

    def out_slot_offset(self, slot: int) -> int:
        if not (0 <= slot < self.num_slots):
            raise IndexError(f"Invalid output slot index: {slot}")
        return self.out_base_offset + slot * self.out_slot_stride

    def write_input_slot(
        self,
        buf: memoryview,
        slot: int,
        *,
        seq: int,
        frame: int,
        param_rev: int,
        dt_mode: str,
        sim_time: float,
        dt_frame: float,
        pin_targets: np.ndarray,
        capsules: np.ndarray | None = None,
        num_capsules: int = 0,
        grab_vertex: int = -1,
        grab_target: tuple[float, float, float] = (0.0, 0.0, 0.0),
        grab_stiffness: float = 0.0,
        grab_radius: float = 0.085,
        flags: int = 0,
    ) -> int:
        if dt_mode not in DT_MODE_TO_CODE:
            raise ValueError(f"Unknown dt_mode {dt_mode!r}; expected one of {sorted(VALID_DT_MODES)}")
        if not math.isfinite(sim_time):
            raise LiveProtocolValidationError(f"sim_time must be finite, got {sim_time!r}")
        if not math.isfinite(dt_frame) or dt_frame < 0.0:
            raise LiveProtocolValidationError(f"dt_frame must be finite and >= 0, got {dt_frame!r}")
        if not math.isfinite(grab_stiffness) or grab_stiffness < 0.0:
            raise LiveProtocolValidationError(f"grab_stiffness must be finite and >= 0, got {grab_stiffness!r}")
        if not math.isfinite(grab_radius) or grab_radius <= 0.0:
            raise LiveProtocolValidationError(f"grab_radius must be finite and > 0, got {grab_radius!r}")
        if len(grab_target) != 3 or not all(math.isfinite(float(c)) for c in grab_target):
            raise LiveProtocolValidationError(f"grab_target must be finite 3-tuple, got {grab_target!r}")

        n_cap = int(num_capsules)
        if n_cap < 0 or n_cap > self.max_capsules:
            raise LiveProtocolValidationError(
                f"num_capsules {n_cap} out of valid range [0, {self.max_capsules}]"
            )
        if n_cap > 0 and capsules is None:
            raise LiveProtocolValidationError("num_capsules > 0 requires a capsules array")

        base = self.in_slot_offset(slot)
        pins_arr = np.ascontiguousarray(pin_targets, dtype="<f4")
        if pins_arr.shape != (self.n_pins, 3):
            raise ValueError(f"pin_targets shape {pins_arr.shape} != expected ({self.n_pins}, 3)")
        if pins_arr.size > 0 and not np.isfinite(pins_arr).all():
            raise LiveProtocolValidationError("pin_targets contains non-finite values")

        if n_cap > 0:
            assert capsules is not None
            raw_caps = np.ascontiguousarray(capsules, dtype="<f4")
            if raw_caps.ndim != 2 or raw_caps.shape[0] < n_cap or raw_caps.shape[1] != CAPSULE_FLOATS:
                raise ValueError(
                    f"capsules shape {raw_caps.shape} incompatible with ({n_cap}, {CAPSULE_FLOATS})"
                )
            cap_arr = np.ascontiguousarray(raw_caps[:n_cap], dtype="<f4")
            if not np.isfinite(cap_arr).all():
                raise LiveProtocolValidationError("capsules payload contains non-finite values")
            if np.any(cap_arr[:, 6] <= 0.0):
                raise LiveProtocolValidationError("capsule radii must be strictly positive")
        else:
            cap_arr = np.empty((0, CAPSULE_FLOATS), dtype="<f4")

        in_checksum = compute_array_checksum(pins_arr, cap_arr)

        if self.n_pins > 0:
            pin_off = base + IN_SLOT_HEADER_SIZE
            pin_view = np.ndarray((self.n_pins, 3), dtype="<f4", buffer=buf, offset=pin_off)
            pin_view[...] = pins_arr

        if n_cap > 0:
            cap_off = base + self.in_caps_rel_offset
            cap_view = np.ndarray((n_cap, CAPSULE_FLOATS), dtype="<f4", buffer=buf, offset=cap_off)
            cap_view[...] = cap_arr

        struct.pack_into(
            IN_SLOT_HEADER_FMT,
            buf,
            base,
            int(seq),
            int(frame),
            int(param_rev),
            int(DT_MODE_TO_CODE[dt_mode]),
            int(n_cap),
            int(flags),
            float(sim_time),
            float(dt_frame),
            int(grab_vertex),
            float(grab_stiffness),
            float(grab_radius),
            int(in_checksum),
            float(grab_target[0]),
            float(grab_target[1]),
            float(grab_target[2]),
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        )
        return in_checksum

    def read_input_slot(self, buf: memoryview, slot: int) -> LivePoseInput:
        base = self.in_slot_offset(slot)
        (
            seq,
            frame,
            param_rev,
            dt_mode_code,
            num_capsules,
            flags,
            sim_time,
            dt_frame,
            grab_vertex,
            grab_stiffness,
            grab_radius,
            in_checksum,
            gx,
            gy,
            gz,
            _p0,
            _p1,
            _p2,
            _p3,
            _p4,
            _p5,
            _p6,
        ) = struct.unpack_from(IN_SLOT_HEADER_FMT, buf, base)
        dt_mode = CODE_TO_DT_MODE.get(int(dt_mode_code))
        if dt_mode is None:
            raise LiveProtocolValidationError(f"Invalid dt_mode_code in input slot: {dt_mode_code}")
        if int(num_capsules) > self.max_capsules:
            raise LiveProtocolValidationError(
                f"Corrupt input slot {slot}: num_capsules {num_capsules} > max_capsules {self.max_capsules}"
            )
        if not (
            math.isfinite(sim_time)
            and math.isfinite(dt_frame)
            and dt_frame >= 0.0
            and math.isfinite(grab_stiffness)
            and grab_stiffness >= 0.0
            and math.isfinite(grab_radius)
            and grab_radius > 0.0
            and math.isfinite(gx)
            and math.isfinite(gy)
            and math.isfinite(gz)
        ):
            raise LiveProtocolValidationError(f"Input slot {slot} header contains non-finite or out-of-range fields")

        if self.n_pins > 0:
            pin_off = base + IN_SLOT_HEADER_SIZE
            pin_targets = np.ndarray((self.n_pins, 3), dtype="<f4", buffer=buf, offset=pin_off).copy()
        else:
            pin_targets = np.empty((0, 3), dtype="<f4")

        n_cap = int(num_capsules)
        if n_cap > 0:
            cap_off = base + self.in_caps_rel_offset
            capsules = np.ndarray((n_cap, CAPSULE_FLOATS), dtype="<f4", buffer=buf, offset=cap_off).copy()
        else:
            capsules = np.empty((0, CAPSULE_FLOATS), dtype="<f4")

        actual_cs = compute_array_checksum(pin_targets, capsules)
        if actual_cs != int(in_checksum):
            raise LiveProtocolValidationError(
                f"Input slot {slot} checksum mismatch: 0x{actual_cs:08x} != 0x{int(in_checksum):08x}"
            )
        if pin_targets.size > 0 and not np.isfinite(pin_targets).all():
            raise LiveProtocolValidationError(f"Input slot {slot} pin_targets contains non-finite values")
        if n_cap > 0 and (not np.isfinite(capsules).all() or np.any(capsules[:, 6] <= 0.0)):
            raise LiveProtocolValidationError(f"Input slot {slot} capsules contains non-finite or non-positive radius")

        return LivePoseInput(
            seq=int(seq),
            frame=int(frame),
            param_rev=int(param_rev),
            dt_mode=dt_mode,
            num_capsules=n_cap,
            flags=int(flags),
            sim_time=float(sim_time),
            dt_frame=float(dt_frame),
            grab_vertex=int(grab_vertex),
            grab_stiffness=float(grab_stiffness),
            grab_radius=float(grab_radius),
            in_checksum=int(in_checksum),
            grab_target=(float(gx), float(gy), float(gz)),
            pin_targets=pin_targets,
            capsules=capsules,
        )

    def write_output_slot(
        self,
        buf: memoryview,
        slot: int,
        *,
        seq: int,
        frame: int,
        param_rev: int,
        flags: int,
        inverted_tets: int,
        substeps_run: int,
        min_j: float,
        worker_ms: float,
        max_disp_m: float,
        grad_rms: float,
        recoveries_total: int,
        sim_time: float,
        cage_positions: np.ndarray,
        kin_cage_positions: np.ndarray,
    ) -> int:
        base = self.out_slot_offset(slot)
        cage_arr = np.ascontiguousarray(cage_positions, dtype="<f4")
        kin_arr = np.ascontiguousarray(kin_cage_positions, dtype="<f4")
        if cage_arr.shape != (self.n_cage, 3):
            raise ValueError(f"cage_positions shape {cage_arr.shape} != ({self.n_cage}, 3)")
        if kin_arr.shape != (self.n_cage, 3):
            raise ValueError(f"kin_cage_positions shape {kin_arr.shape} != ({self.n_cage}, 3)")
        if not np.isfinite(cage_arr).all() or not np.isfinite(kin_arr).all():
            raise LiveProtocolValidationError("Refusing to write non-finite cage/kinematic output to SHM")
        if not (
            math.isfinite(min_j)
            and math.isfinite(worker_ms)
            and math.isfinite(max_disp_m)
            and math.isfinite(grad_rms)
            and math.isfinite(sim_time)
        ):
            raise LiveProtocolValidationError("Refusing to write non-finite output scalar diagnostics to SHM")

        checksum = compute_array_checksum(cage_arr, kin_arr)

        pos_off = base + OUT_SLOT_HEADER_SIZE
        pos_view = np.ndarray((self.n_cage, 3), dtype="<f4", buffer=buf, offset=pos_off)
        pos_view[...] = cage_arr

        kin_off = base + self.out_kin_rel_offset
        kin_view = np.ndarray((self.n_cage, 3), dtype="<f4", buffer=buf, offset=kin_off)
        kin_view[...] = kin_arr

        struct.pack_into(
            OUT_SLOT_HEADER_FMT,
            buf,
            base,
            int(seq),
            int(frame),
            int(param_rev),
            int(flags),
            int(inverted_tets),
            int(substeps_run),
            float(min_j),
            float(worker_ms),
            float(max_disp_m),
            int(checksum),
            float(sim_time),
            int(self.generation),
            float(grad_rms),
            int(recoveries_total),
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        )
        return checksum

    def read_output_slot(
        self,
        buf: memoryview,
        slot: int,
        *,
        expected_seq: int | None = None,
        as_blender_zup: bool = False,
    ) -> LiveFrame:
        base = self.out_slot_offset(slot)
        (
            seq,
            frame,
            param_rev,
            flags,
            inverted_tets,
            substeps_run,
            min_j,
            worker_ms,
            max_disp_m,
            checksum,
            sim_time,
            generation,
            grad_rms,
            recoveries_total,
            _p0,
            _p1,
            _p2,
            _p3,
            _p4,
            _p5,
            _p6,
        ) = struct.unpack_from(OUT_SLOT_HEADER_FMT, buf, base)
        if int(generation) != self.generation:
            raise LiveProtocolValidationError(
                f"Output slot {slot} generation mismatch: {generation} != {self.generation}"
            )
        if expected_seq is not None and int(seq) != int(expected_seq):
            raise LiveProtocolValidationError(
                f"Output slot {slot} seq mismatch: {seq} != {expected_seq}"
            )
        if not (
            math.isfinite(min_j)
            and math.isfinite(worker_ms)
            and math.isfinite(max_disp_m)
            and math.isfinite(grad_rms)
            and math.isfinite(sim_time)
        ):
            raise LiveProtocolValidationError(f"Output slot {slot} header contains non-finite scalar values")

        pos_off = base + OUT_SLOT_HEADER_SIZE
        cage_positions = np.ndarray((self.n_cage, 3), dtype="<f4", buffer=buf, offset=pos_off).copy()
        kin_off = base + self.out_kin_rel_offset
        kin_cage_positions = np.ndarray((self.n_cage, 3), dtype="<f4", buffer=buf, offset=kin_off).copy()

        actual_cs = compute_array_checksum(cage_positions, kin_cage_positions)
        if actual_cs != int(checksum):
            raise LiveProtocolValidationError(
                f"Output slot {slot} checksum mismatch: 0x{actual_cs:08x} != 0x{int(checksum):08x}"
            )
        if not np.isfinite(cage_positions).all() or not np.isfinite(kin_cage_positions).all():
            raise LiveProtocolValidationError(f"Output slot {slot} payload contains non-finite coordinates")

        if as_blender_zup:
            cage_positions = nedo_to_bl(cage_positions)
            kin_cage_positions = nedo_to_bl(kin_cage_positions)

        return LiveFrame(
            seq=int(seq),
            frame=int(frame),
            param_rev=int(param_rev),
            flags=int(flags),
            inverted_tets=int(inverted_tets),
            substeps_run=int(substeps_run),
            min_j=float(min_j),
            worker_ms=float(worker_ms),
            max_disp_m=float(max_disp_m),
            grad_rms=float(grad_rms),
            recoveries_total=int(recoveries_total),
            checksum=int(checksum),
            sim_time=float(sim_time),
            generation=int(generation),
            cage_positions=cage_positions,
            kin_cage_positions=kin_cage_positions,
            in_blender_zup=bool(as_blender_zup),
        )


# ---------------------------------------------------------------------------
# Pure-NumPy geometry, Kabsch rigid fit & RelativeDamping twist helpers
# ---------------------------------------------------------------------------


def compute_tet_min_j(
    pos_xyz: np.ndarray,
    tets: np.ndarray,
    tet_vol: np.ndarray,
) -> tuple[float, int]:
    """Compute exact FP64 minimum ``J = det(Ds) / (6 * V_rest)`` and inverted tet count."""
    if len(tets) == 0:
        return 1.0, 0
    p = np.asarray(pos_xyz, dtype=np.float64)
    if not np.isfinite(p).all():
        return float("nan"), int(len(tets))
    p0 = p[tets[:, 0]]
    d1 = p[tets[:, 1]] - p0
    d2 = p[tets[:, 2]] - p0
    d3 = p[tets[:, 3]] - p0
    det = np.einsum("ij,ij->i", d1, np.cross(d2, d3))
    j = det / np.maximum(6.0 * np.asarray(tet_vol, dtype=np.float64), 1e-30)
    return float(np.min(j)), int(np.sum(j <= 0.0))


def validate_cage_state(
    pos_xyz: np.ndarray,
    tets: np.ndarray,
    tet_vol: np.ndarray,
    *,
    min_j_floor: float = 0.0,
    max_abs_coord: float = 1.0e4,
) -> tuple[bool, float, int]:
    """Validate finite coordinates and strictly positive FP64 tetrahedral Jacobians."""
    p = np.asarray(pos_xyz, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
        return False, float("nan"), int(len(tets))
    if p.size > 0 and float(np.max(np.abs(p))) > float(max_abs_coord):
        return False, float("nan"), int(len(tets))
    min_j, inv_cnt = compute_tet_min_j(p, tets, tet_vol)
    ok = bool(math.isfinite(min_j) and inv_cnt == 0 and min_j > float(min_j_floor))
    return ok, float(min_j), int(inv_cnt)


def _normalize_anchor_weights(n: int, weights: np.ndarray | None) -> np.ndarray:
    """Validate/normalize non-negative finite anchor weights consistently across Kabsch & twist."""
    if n <= 0:
        return np.empty(0, dtype=np.float64)
    if weights is None:
        return np.full(n, 1.0 / float(n), dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    if len(w) != n or not np.isfinite(w).all() or np.any(w < 0.0):
        raise ValueError("Anchor weights must be finite, non-negative, and match anchor count")
    w_sum = float(np.sum(w))
    if w_sum <= 1e-20:
        return np.full(n, 1.0 / float(n), dtype=np.float64)
    return w / w_sum


def fit_rigid_transform_np(
    rest_pts: np.ndarray,
    target_pts: np.ndarray,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Kabsch weighted rigid fit from ``rest_pts`` to ``target_pts``.

    Returns ``(R, rest_centroid, target_centroid)`` with ``det(R) = +1`` so
    ``x_kin = (x_rest - rest_centroid) @ R.T + target_centroid``.
    Safely degrades to pure translation ``R = I`` whenever either the rest
    or target anchor cloud (or cross-covariance) is degenerate/collinear.
    """
    p = np.asarray(rest_pts, dtype=np.float64)
    q = np.asarray(target_pts, dtype=np.float64)
    n = len(p)
    if n == 0:
        return np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
    if not np.isfinite(p).all() or not np.isfinite(q).all():
        raise LiveProtocolValidationError("fit_rigid_transform_np received non-finite anchor coordinates")
    w = _normalize_anchor_weights(n, weights)

    c_p = np.sum(p * w[:, None], axis=0)
    c_q = np.sum(q * w[:, None], axis=0)
    if n < 3:
        return np.eye(3, dtype=np.float64), c_p, c_q

    dp = p - c_p[None, :]
    dq = q - c_q[None, :]
    # Check rank of BOTH rest and target anchor clouds (collinear/coincident targets -> translation only)
    cov_p = dp.T @ (w[:, None] * dp)
    eig_p = np.linalg.eigvalsh(cov_p)
    if float(eig_p[-1]) <= 1e-12 or float(eig_p[1]) <= 1e-6 * float(eig_p[-1]):
        return np.eye(3, dtype=np.float64), c_p, c_q

    cov_q = dq.T @ (w[:, None] * dq)
    eig_q = np.linalg.eigvalsh(cov_q)
    if float(eig_q[-1]) <= 1e-12 or float(eig_q[1]) <= 1e-6 * float(eig_q[-1]):
        return np.eye(3, dtype=np.float64), c_p, c_q

    h = dp.T @ (w[:, None] * dq)
    u, s, vt = np.linalg.svd(h)
    if float(s[0]) <= 1e-12 or float(s[1]) <= 1e-6 * float(s[0]):
        return np.eye(3, dtype=np.float64), c_p, c_q
    r = vt.T @ u.T
    if float(np.linalg.det(r)) < 0.0:
        vt_fix = vt.copy()
        vt_fix[-1, :] *= -1.0
        r = vt_fix.T @ u.T
    return r, c_p, c_q


def _weighted_twist_np(
    points: np.ndarray,
    velocities: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Pure-NumPy port of ``nedo_hybrid.relative_damping._weighted_twist``."""
    n = len(points)
    w = _normalize_anchor_weights(n, weights).reshape(n, 1)
    center = (points * w).sum(axis=0)
    translation = (velocities * w).sum(axis=0)
    r = points - center[None, :]
    cov = r.T @ (w * r)
    scale = float(np.trace(cov))
    inertia = np.diag(np.full(3, scale, dtype=np.float64)) - cov
    det = float(np.linalg.det(inertia))
    well = bool((scale > 1e-12) and (det > (scale**3) * 1e-3))
    moment = (w * np.cross(r, velocities - translation[None, :])).sum(axis=0)
    if well:
        omega = np.linalg.solve(inertia, moment)
        return center, translation, omega, True
    reg_inertia = inertia + (1e-4 * scale) * np.eye(3, dtype=np.float64)
    reg_det = float(np.linalg.det(reg_inertia))
    solvable = bool((scale > 1e-12) and (reg_det > (scale**3) * 1e-9))
    if solvable:
        omega = np.linalg.solve(reg_inertia, moment)
    else:
        omega = np.zeros(3, dtype=np.float64)
    return center, translation, omega, False


def fit_rigid_velocity_np(
    points: np.ndarray,
    velocities: np.ndarray,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Two-pass robust rigid twist ``v(p) = u + omega x (p - center)`` matching ``relative_damping.py``."""
    pts = np.asarray(points, dtype=np.float64)
    vels = np.asarray(velocities, dtype=np.float64)
    n = len(pts)
    if n == 0:
        z = np.zeros(3, dtype=np.float64)
        return z, z, z, False
    w = _normalize_anchor_weights(n, weights).reshape(n, 1)

    center, u, omega, well = _weighted_twist_np(pts, vels, w)
    if not well or n <= 3:
        return center, u, omega, well

    v_fit = u[None, :] + np.cross(omega[None, :], pts - center[None, :])
    res_sq = np.sum((vels - v_fit) ** 2, axis=1, keepdims=True)
    cutoff = float(np.sum(res_sq * w)) + 1e-10
    robust_w = w * (cutoff / (cutoff + res_sq))
    return _weighted_twist_np(pts, vels, robust_w)


# ---------------------------------------------------------------------------
# Shared PreparedLiveCage / PreparedLiveModel (1 or 2+ batched cages)
# ---------------------------------------------------------------------------


@dataclass
class PreparedLiveCage:
    """Single soft-body tetrahedral cage definition (rest geometry in NeDO Y-up)."""

    name: str
    vertices: np.ndarray  # (V_c, 3) float32 in NeDO Y-up meters
    tets: np.ndarray  # (T_c, 4) int64 positively oriented local vertex indices
    pin_mask: np.ndarray  # (V_c,) bool
    young_modulus_pa: float = 5000.0
    poisson_ratio: float = 0.42
    density: float = 1000.0
    soft_damping: float = 10.0  # 1/s ribcage-relative damping rate
    gravity_scale: float = 1.0  # [0.0, 1.0] matching SoftGravityCompensationEnergy
    tissue_preset: str = "UNIFORM"
    tissue_surface_softness: float = DEFAULT_SURFACE_SOFTNESS
    tissue_core_firmness: float = DEFAULT_CORE_FIRMNESS
    tissue_upper_support: float = DEFAULT_UPPER_SUPPORT
    tissue_up_axis: tuple[float, float, float] = DEFAULT_UP_AXIS
    # Optional precomputed rest kinematics & material arrays
    tet_volume: np.ndarray | None = None
    tet_dm_inv: np.ndarray | None = None
    tet_stiffness_scale: np.ndarray | None = None
    tet_density: np.ndarray | None = None
    boundary_faces: np.ndarray | None = None
    pin_weights: np.ndarray | None = None
    # Optional skin embedding & pin binding metadata (shared with offline Bake!)
    skin_tet_ids: np.ndarray | None = None  # (N_skin_c, 4) int64 local vertex indices
    skin_weights: np.ndarray | None = None  # (N_skin_c, 4) float32
    skin_body_vert_indices: np.ndarray | None = None  # (N_skin_c,) int64
    skin_blend_weights: np.ndarray | None = None  # (N_skin_c,) float32
    attachment_body_ids: np.ndarray | None = None  # (P_c, 3) int64
    attachment_barycentric: np.ndarray | None = None  # (P_c, 3) float32
    attachment_offsets: np.ndarray | None = None  # (P_c, 3) float32

    def tissue_config(self) -> TissueConfig:
        return TissueConfig(
            preset=self.tissue_preset,
            surface_softness=self.tissue_surface_softness,
            core_firmness=self.tissue_core_firmness,
            upper_support=self.tissue_upper_support,
            up_axis=self.tissue_up_axis,
            normalize_volume=True,
        )

    def params_dict(self) -> dict[str, Any]:
        return {
            "name": str(self.name),
            "young_modulus_pa": float(self.young_modulus_pa),
            "poisson_ratio": float(self.poisson_ratio),
            "density": float(self.density),
            "soft_damping": float(self.soft_damping),
            "gravity_scale": float(self.gravity_scale),
            "tissue_preset": str(self.tissue_preset),
            "tissue_surface_softness": float(self.tissue_surface_softness),
            "tissue_core_firmness": float(self.tissue_core_firmness),
            "tissue_upper_support": float(self.tissue_upper_support),
            "tissue_up_axis": [float(c) for c in self.tissue_up_axis],
        }


@dataclass
class PreparedLiveModel:
    """Packed multi-cage tetrahedral soft-body model shared across Preview & Bake."""

    cages: list[PreparedLiveCage]
    rest_positions: np.ndarray  # (N, 3) float32 NeDO Y-up
    tets: np.ndarray  # (T, 4) int64 global vertex indices
    tet_volume: np.ndarray  # (T,) float64
    tet_dm_inv: np.ndarray  # (T, 3, 3) float32
    tet_stiffness_scale: np.ndarray  # (T,) float32
    tet_density: np.ndarray  # (T,) float32
    tet_cage_ids: np.ndarray  # (T,) int32
    vertex_cage_ids: np.ndarray  # (N,) int32
    vertex_mass: np.ndarray  # (N,) float32
    pin_mask: np.ndarray  # (N,) bool
    pin_indices: np.ndarray  # (P,) int64 global vertex indices
    pin_weights: np.ndarray  # (P,) float32
    cage_vert_slices: list[tuple[int, int]]
    cage_tet_slices: list[tuple[int, int]]
    cage_pin_slices: list[tuple[int, int]]
    capsules_rest: list[CapsuleRestDef] = field(default_factory=list)
    physics_dt: float = 1.0 / 120.0
    substeps_per_frame: int = 2
    iterations: int = 10
    max_capsules: int = DEFAULT_MAX_CAPSULES
    lame_shift: bool = True
    topology_hash: str = ""

    @property
    def num_verts(self) -> int:
        return int(self.rest_positions.shape[0])

    @property
    def num_tets(self) -> int:
        return int(self.tets.shape[0])

    @property
    def num_pins(self) -> int:
        return int(self.pin_indices.shape[0])

    @property
    def num_cages(self) -> int:
        return len(self.cages)

    def rest_pin_positions(self) -> np.ndarray:
        """Return rest positions of all pinned vertices ``(P, 3) float32`` in NeDO Y-up."""
        if self.num_pins == 0:
            return np.empty((0, 3), dtype=np.float32)
        return self.rest_positions[self.pin_indices].copy()

    def build_tet_mat(self) -> np.ndarray:
        """Assemble GPU ``tet_mat`` ``(T, 4) float32`` = ``(V_i, s_i * mu_c, s_i * lam_SNH_c, 0)``."""
        t_count = self.num_tets
        tet_mat = np.zeros((t_count, 4), dtype=np.float32)
        tet_mat[:, 0] = self.tet_volume.astype(np.float32)
        for ci, cage in enumerate(self.cages):
            t0, t1 = self.cage_tet_slices[ci]
            mu_c, lam_c = lame_parameters(
                cage.young_modulus_pa,
                cage.poisson_ratio,
                lame_shift=self.lame_shift,
            )
            scales = self.tet_stiffness_scale[t0:t1].astype(np.float64)
            tet_mat[t0:t1, 1] = (scales * mu_c).astype(np.float32)
            tet_mat[t0:t1, 2] = (scales * lam_c).astype(np.float32)
        return tet_mat


def _orient_and_compute_tet_kinematics(
    verts: np.ndarray,
    tets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ensure positive signed volumes and compute exact FP64 ``tet_vol`` and FP32 ``dm_inv``."""
    v = np.asarray(verts, dtype=np.float64)
    t = np.asarray(tets, dtype=np.int64).copy()
    if v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all():
        raise ValueError(f"Cage vertices must be finite (V, 3), got {v.shape}")
    if t.ndim != 2 or t.shape[1] != 4 or len(t) == 0:
        raise ValueError(f"Cage tets must be non-empty (T, 4), got {t.shape}")
    if int(t.min()) < 0 or int(t.max()) >= len(v):
        raise ValueError("Cage tets contain out-of-range vertex indices")

    p0 = v[t[:, 0]]
    dm = np.stack((v[t[:, 1]] - p0, v[t[:, 2]] - p0, v[t[:, 3]] - p0), axis=-1)
    det = np.linalg.det(dm)
    neg = det < 0.0
    if np.any(neg):
        t[neg] = t[neg][:, [0, 2, 1, 3]]
        p0 = v[t[:, 0]]
        dm = np.stack((v[t[:, 1]] - p0, v[t[:, 2]] - p0, v[t[:, 3]] - p0), axis=-1)
        det = np.linalg.det(dm)
    vol = det / 6.0
    if not np.all(np.isfinite(vol)) or np.any(vol <= 1e-18):
        raise ValueError(f"Degenerate/non-positive tetrahedron volume found: min={float(np.min(vol)):.3e}")
    dm_inv = np.linalg.inv(dm).astype(np.float32)
    return t, vol.astype(np.float64), np.ascontiguousarray(dm_inv, dtype=np.float32)


def _assemble_vertex_mass(
    num_verts: int,
    tets: np.ndarray,
    tet_volume: np.ndarray,
    tet_density: np.ndarray,
) -> np.ndarray:
    """Assemble exact real vertex mass from unscaled ``V_i * rho_i / 4`` (decoupled from stiffness)."""
    mass = np.zeros(int(num_verts), dtype=np.float64)
    q = 0.25 * np.asarray(tet_volume, dtype=np.float64) * np.asarray(tet_density, dtype=np.float64)
    np.add.at(mass, tets[:, 0], q)
    np.add.at(mass, tets[:, 1], q)
    np.add.at(mass, tets[:, 2], q)
    np.add.at(mass, tets[:, 3], q)
    # Preserve exact physical mass for tiny valid tetrahedra (e.g. 1 mm -> ~4e-8 kg);
    # clamp only isolated/unreferenced vertices to MIN_VERTEX_MASS_KG (1e-12 kg).
    mass = np.where(mass > 0.0, np.maximum(mass, MIN_VERTEX_MASS_KG), MIN_VERTEX_MASS_KG)
    return np.ascontiguousarray(mass, dtype=np.float32)


def validate_prepared_live_model(model: PreparedLiveModel) -> None:
    """Enforce complete geometry, slice, material, and parity invariants on ``PreparedLiveModel``."""
    if not (1 <= model.num_cages <= MAX_CAGES):
        raise LiveProtocolValidationError(f"num_cages must be in [1, {MAX_CAGES}], got {model.num_cages}")
    if model.lame_shift is not True:
        raise LiveProtocolValidationError("PreparedLiveModel requires lame_shift=True for offline NeDO parity")
    if not math.isfinite(model.physics_dt) or model.physics_dt <= 0.0:
        raise LiveProtocolValidationError(f"Invalid physics_dt: {model.physics_dt!r}")
    if not (1 <= int(model.substeps_per_frame) <= 8):
        raise LiveProtocolValidationError(f"substeps_per_frame must be in [1, 8], got {model.substeps_per_frame}")
    if not (1 <= int(model.iterations) <= 64):
        raise LiveProtocolValidationError(f"iterations must be in [1, 64], got {model.iterations}")
    if not (0 <= int(model.max_capsules) <= MAX_CAPSULES):
        raise LiveProtocolValidationError(f"max_capsules must be in [0, {MAX_CAPSULES}], got {model.max_capsules}")

    n = model.num_verts
    t = model.num_tets
    if n <= 0 or model.rest_positions.shape != (n, 3) or not np.isfinite(model.rest_positions).all():
        raise LiveProtocolValidationError("rest_positions must be non-empty finite (N, 3)")
    if t <= 0 or model.tets.shape != (t, 4):
        raise LiveProtocolValidationError("tets must be non-empty (T, 4)")
    if int(model.tets.min()) < 0 or int(model.tets.max()) >= n:
        raise LiveProtocolValidationError("tets contain out-of-range vertex indices")
    if model.tet_volume.shape != (t,) or not np.isfinite(model.tet_volume).all() or np.any(model.tet_volume <= 0.0):
        raise LiveProtocolValidationError("tet_volume must be finite and strictly positive")
    if model.tet_dm_inv.shape != (t, 3, 3) or not np.isfinite(model.tet_dm_inv).all():
        raise LiveProtocolValidationError("tet_dm_inv must be finite (T, 3, 3)")
    if (
        model.tet_stiffness_scale.shape != (t,)
        or not np.isfinite(model.tet_stiffness_scale).all()
        or np.any(model.tet_stiffness_scale <= 0.0)
    ):
        raise LiveProtocolValidationError("tet_stiffness_scale must be finite and strictly positive")
    if (
        model.tet_density.shape != (t,)
        or not np.isfinite(model.tet_density).all()
        or np.any(model.tet_density <= 0.0)
    ):
        raise LiveProtocolValidationError("tet_density must be finite and strictly positive")
    if (
        model.vertex_mass.shape != (n,)
        or not np.isfinite(model.vertex_mass).all()
        or np.any(model.vertex_mass <= 0.0)
    ):
        raise LiveProtocolValidationError("vertex_mass must be finite and strictly positive")
    if model.pin_mask.shape != (n,):
        raise LiveProtocolValidationError("pin_mask shape mismatch")
    expected_pins = np.flatnonzero(model.pin_mask).astype(np.int64)
    if not np.array_equal(model.pin_indices, expected_pins):
        raise LiveProtocolValidationError("pin_indices does not match pin_mask")
    if model.pin_weights.shape != (len(expected_pins),) or not np.isfinite(model.pin_weights).all() or np.any(model.pin_weights < 0.0):
        raise LiveProtocolValidationError("pin_weights must be finite and non-negative")

    if model.vertex_cage_ids.shape != (n,):
        raise LiveProtocolValidationError(f"vertex_cage_ids shape {model.vertex_cage_ids.shape} != ({n},)")
    if model.tet_cage_ids.shape != (t,):
        raise LiveProtocolValidationError(f"tet_cage_ids shape {model.tet_cage_ids.shape} != ({t},)")

    # Verify contiguous exhaustive cage slices & exact vertex/tet cage_id alignment
    if not (len(model.cage_vert_slices) == len(model.cage_tet_slices) == len(model.cage_pin_slices) == model.num_cages):
        raise LiveProtocolValidationError("Cage slice metadata length mismatch")
    v_cur = t_cur = p_cur = 0
    for ci, cage in enumerate(model.cages):
        v0, v1 = model.cage_vert_slices[ci]
        t0, t1 = model.cage_tet_slices[ci]
        p0, p1 = model.cage_pin_slices[ci]
        if v0 != v_cur or v1 <= v0 or v1 > n:
            raise LiveProtocolValidationError(f"Invalid cage_vert_slices[{ci}]: {(v0, v1)}")
        if t0 != t_cur or t1 <= t0 or t1 > t:
            raise LiveProtocolValidationError(f"Invalid cage_tet_slices[{ci}]: {(t0, t1)}")
        if p0 != p_cur or p1 < p0 or p1 > len(expected_pins):
            raise LiveProtocolValidationError(f"Invalid cage_pin_slices[{ci}]: {(p0, p1)}")
        if not np.all(model.vertex_cage_ids[v0:v1] == ci):
            raise LiveProtocolValidationError(f"vertex_cage_ids mismatch in cage {ci}")
        if not np.all(model.tet_cage_ids[t0:t1] == ci):
            raise LiveProtocolValidationError(f"tet_cage_ids mismatch in cage {ci}")
        local_tets = model.tets[t0:t1]
        if np.any(local_tets < v0) or np.any(local_tets >= v1):
            raise LiveProtocolValidationError(f"Cross-cage tetrahedron vertex reference in cage {ci}")
        expected_cage_pins = np.flatnonzero(model.pin_mask[v0:v1]).astype(np.int64) + v0
        if not np.array_equal(model.pin_indices[p0:p1], expected_cage_pins):
            raise LiveProtocolValidationError(f"Cage {ci} pin slice does not match pin_mask[{v0}:{v1}]")
        # Validate cage material bounds
        lame_parameters(cage.young_modulus_pa, cage.poisson_ratio, lame_shift=True)
        if not math.isfinite(cage.density) or cage.density <= 0.0:
            raise LiveProtocolValidationError(f"Cage {ci} invalid density: {cage.density!r}")
        if not math.isfinite(cage.soft_damping) or cage.soft_damping < 0.0:
            raise LiveProtocolValidationError(f"Cage {ci} invalid soft_damping: {cage.soft_damping!r}")
        if not math.isfinite(cage.gravity_scale) or not (0.0 <= cage.gravity_scale <= 1.0):
            raise LiveProtocolValidationError(f"Cage {ci} invalid gravity_scale: {cage.gravity_scale!r}")
        cage.tissue_config()  # validates preset, sliders, up_axis
        v_cur, t_cur, p_cur = v1, t1, p1
    if v_cur != n or t_cur != t or p_cur != len(expected_pins):
        raise LiveProtocolValidationError("Cage slices do not exhaustively cover model arrays")

    ok_rest, min_j_rest, inv_rest = validate_cage_state(model.rest_positions, model.tets, model.tet_volume)
    if not ok_rest:
        raise LiveProtocolValidationError(
            f"Rest geometry has invalid/inverted tetrahedra (min_j={min_j_rest}, inv={inv_rest})"
        )
    expected_hash = _compute_topology_hash(model.rest_positions, model.tets, model.pin_mask)
    if not model.topology_hash or model.topology_hash != expected_hash:
        raise LiveProtocolValidationError("PreparedLiveModel topology_hash mismatch")


def _compute_topology_hash(
    rest_positions: np.ndarray,
    tets: np.ndarray,
    pin_mask: np.ndarray,
) -> str:
    h = hashlib.sha256()
    for arr in (
        np.ascontiguousarray(rest_positions, dtype="<f4"),
        np.ascontiguousarray(tets, dtype="<i8"),
        np.ascontiguousarray(pin_mask, dtype=np.uint8),
    ):
        h.update(str(arr.shape).encode("ascii"))
        h.update(arr.tobytes())
    return h.hexdigest()


def build_prepared_live_model(
    cages: Sequence[PreparedLiveCage],
    *,
    capsules_rest: Sequence[CapsuleRestDef] = (),
    physics_dt: float = 1.0 / 120.0,
    substeps_per_frame: int = 2,
    iterations: int = 10,
    max_capsules: int = DEFAULT_MAX_CAPSULES,
    from_blender_zup: bool = False,
) -> PreparedLiveModel:
    """Pack 1..32 soft-body cages into one unified GPU-ready ``PreparedLiveModel``.

    When ``from_blender_zup=True``, rest vertices, ``tissue_up_axis``, and rest
    capsule endpoints are converted from Blender Z-up to NeDO Y-up strictly via
    ``nedo_hybrid.coords.bl_to_nedo`` (proper right-handed rotation, ``det = +1``).
    """
    if not cages:
        raise ValueError("build_prepared_live_model requires at least one PreparedLiveCage")
    if len(cages) > MAX_CAGES:
        raise ValueError(f"At most {MAX_CAGES} batched cages supported, got {len(cages)}")
    if not math.isfinite(physics_dt) or physics_dt <= 0.0:
        raise ValueError(f"physics_dt must be finite and > 0, got {physics_dt!r}")
    if not (1 <= int(iterations) <= 30):
        raise ValueError(f"iterations must be in [1, 30], got {iterations!r}")
    if int(substeps_per_frame) < 1:
        raise ValueError(f"substeps_per_frame must be >= 1, got {substeps_per_frame!r}")

    normalized_cages: list[PreparedLiveCage] = []
    pos_parts: list[np.ndarray] = []
    tet_parts: list[np.ndarray] = []
    vol_parts: list[np.ndarray] = []
    dmi_parts: list[np.ndarray] = []
    scale_parts: list[np.ndarray] = []
    dens_parts: list[np.ndarray] = []
    tet_cid_parts: list[np.ndarray] = []
    vert_cid_parts: list[np.ndarray] = []
    pin_mask_parts: list[np.ndarray] = []
    pin_idx_parts: list[np.ndarray] = []
    pin_w_parts: list[np.ndarray] = []
    vert_slices: list[tuple[int, int]] = []
    tet_slices: list[tuple[int, int]] = []
    pin_slices: list[tuple[int, int]] = []

    v_off = 0
    t_off = 0
    p_off = 0

    for ci, raw_cage in enumerate(cages):
        verts = np.ascontiguousarray(raw_cage.vertices, dtype=np.float32)
        up_axis = tuple(float(c) for c in raw_cage.tissue_up_axis)
        if from_blender_zup:
            verts = np.ascontiguousarray(bl_to_nedo(verts), dtype=np.float32)
            up_vec = bl_to_nedo(np.asarray(up_axis, dtype=np.float64))
            up_axis = (float(up_vec[0]), float(up_vec[1]), float(up_vec[2]))

        tets_local, vol_local, dm_inv_local = _orient_and_compute_tet_kinematics(verts, raw_cage.tets)
        pins_local = np.ascontiguousarray(raw_cage.pin_mask, dtype=bool).reshape(-1)
        if len(pins_local) != len(verts):
            raise ValueError(f"Cage {raw_cage.name!r}: pin_mask length {len(pins_local)} != {len(verts)}")

        # Validate material parameters via shared lame_parameters & TissueConfig
        lame_parameters(raw_cage.young_modulus_pa, raw_cage.poisson_ratio, lame_shift=True)
        g_scale = float(raw_cage.gravity_scale)
        if not math.isfinite(g_scale) or not (0.0 <= g_scale <= 1.0):
            raise ValueError(f"Cage {raw_cage.name!r}: gravity_scale must be in [0, 1], got {g_scale!r}")
        soft_damp = float(raw_cage.soft_damping)
        if not math.isfinite(soft_damp) or soft_damp < 0.0:
            raise ValueError(f"Cage {raw_cage.name!r}: soft_damping must be >= 0, got {soft_damp!r}")

        tcfg = TissueConfig(
            preset=raw_cage.tissue_preset,
            surface_softness=raw_cage.tissue_surface_softness,
            core_firmness=raw_cage.tissue_core_firmness,
            upper_support=raw_cage.tissue_upper_support,
            up_axis=up_axis,
            normalize_volume=True,
        )

        if raw_cage.tet_stiffness_scale is not None and raw_cage.tet_density is not None:
            s_arr = np.ascontiguousarray(raw_cage.tet_stiffness_scale, dtype=np.float32)
            rho_arr = np.ascontiguousarray(raw_cage.tet_density, dtype=np.float32)
            if s_arr.shape != (len(tets_local),) or rho_arr.shape != (len(tets_local),):
                raise ValueError(f"Cage {raw_cage.name!r}: precomputed tissue array length mismatch")
        else:
            tf = compute_tissue_field(
                verts,
                tets_local,
                pins_local,
                base_young_pa=raw_cage.young_modulus_pa,
                base_density=raw_cage.density,
                config=tcfg,
            )
            s_arr = tf.tet_stiffness_scale
            rho_arr = tf.tet_density

        local_pin_ids = np.flatnonzero(pins_local).astype(np.int64)
        n_p = len(local_pin_ids)
        if raw_cage.pin_weights is not None and len(raw_cage.pin_weights) == n_p:
            pw = np.ascontiguousarray(raw_cage.pin_weights, dtype=np.float32)
        elif (
            raw_cage.attachment_body_ids is not None
            and len(raw_cage.attachment_body_ids) == n_p
            and n_p > 0
        ):
            _, inv_ids, counts = np.unique(
                raw_cage.attachment_body_ids, axis=0, return_inverse=True, return_counts=True
            )
            pw = (1.0 / counts[inv_ids.reshape(-1)]).astype(np.float32)
        else:
            pw = np.ones(n_p, dtype=np.float32)

        nv = len(verts)
        nt = len(tets_local)

        norm_cage = PreparedLiveCage(
            name=str(raw_cage.name or f"cage_{ci}"),
            vertices=verts,
            tets=tets_local,
            pin_mask=pins_local,
            young_modulus_pa=float(raw_cage.young_modulus_pa),
            poisson_ratio=float(raw_cage.poisson_ratio),
            density=float(raw_cage.density),
            soft_damping=soft_damp,
            gravity_scale=g_scale,
            tissue_preset=tcfg.preset,
            tissue_surface_softness=tcfg.surface_softness,
            tissue_core_firmness=tcfg.core_firmness,
            tissue_upper_support=tcfg.upper_support,
            tissue_up_axis=tcfg.up_axis,
            tet_volume=vol_local,
            tet_dm_inv=dm_inv_local,
            tet_stiffness_scale=s_arr,
            tet_density=rho_arr,
            boundary_faces=(
                None
                if raw_cage.boundary_faces is None
                else np.ascontiguousarray(raw_cage.boundary_faces, dtype=np.int64)
            ),
            pin_weights=pw,
            skin_tet_ids=(
                None
                if raw_cage.skin_tet_ids is None
                else np.ascontiguousarray(raw_cage.skin_tet_ids, dtype=np.int64)
            ),
            skin_weights=(
                None
                if raw_cage.skin_weights is None
                else np.ascontiguousarray(raw_cage.skin_weights, dtype=np.float32)
            ),
            skin_body_vert_indices=(
                None
                if raw_cage.skin_body_vert_indices is None
                else np.ascontiguousarray(raw_cage.skin_body_vert_indices, dtype=np.int64)
            ),
            skin_blend_weights=(
                None
                if raw_cage.skin_blend_weights is None
                else np.ascontiguousarray(raw_cage.skin_blend_weights, dtype=np.float32)
            ),
            attachment_body_ids=(
                None
                if raw_cage.attachment_body_ids is None
                else np.ascontiguousarray(raw_cage.attachment_body_ids, dtype=np.int64)
            ),
            attachment_barycentric=(
                None
                if raw_cage.attachment_barycentric is None
                else np.ascontiguousarray(raw_cage.attachment_barycentric, dtype=np.float32)
            ),
            attachment_offsets=(
                None
                if raw_cage.attachment_offsets is None
                else np.ascontiguousarray(raw_cage.attachment_offsets, dtype=np.float32)
            ),
        )
        normalized_cages.append(norm_cage)

        pos_parts.append(verts)
        tet_parts.append(tets_local + v_off)
        vol_parts.append(vol_local)
        dmi_parts.append(dm_inv_local)
        scale_parts.append(s_arr)
        dens_parts.append(rho_arr)
        tet_cid_parts.append(np.full(nt, ci, dtype=np.int32))
        vert_cid_parts.append(np.full(nv, ci, dtype=np.int32))
        pin_mask_parts.append(pins_local)
        pin_idx_parts.append(local_pin_ids + v_off)
        pin_w_parts.append(pw)

        vert_slices.append((v_off, v_off + nv))
        tet_slices.append((t_off, t_off + nt))
        pin_slices.append((p_off, p_off + n_p))
        v_off += nv
        t_off += nt
        p_off += n_p

    rest_positions = np.ascontiguousarray(np.concatenate(pos_parts, axis=0), dtype=np.float32)
    tets_all = np.ascontiguousarray(np.concatenate(tet_parts, axis=0), dtype=np.int64)
    tet_vol_all = np.ascontiguousarray(np.concatenate(vol_parts, axis=0), dtype=np.float64)
    tet_dmi_all = np.ascontiguousarray(np.concatenate(dmi_parts, axis=0), dtype=np.float32)
    tet_scale_all = np.ascontiguousarray(np.concatenate(scale_parts, axis=0), dtype=np.float32)
    tet_dens_all = np.ascontiguousarray(np.concatenate(dens_parts, axis=0), dtype=np.float32)
    tet_cids = np.ascontiguousarray(np.concatenate(tet_cid_parts, axis=0), dtype=np.int32)
    vert_cids = np.ascontiguousarray(np.concatenate(vert_cid_parts, axis=0), dtype=np.int32)
    pin_mask_all = np.ascontiguousarray(np.concatenate(pin_mask_parts, axis=0), dtype=bool)
    pin_idx_all = (
        np.ascontiguousarray(np.concatenate(pin_idx_parts, axis=0), dtype=np.int64)
        if p_off > 0
        else np.empty(0, dtype=np.int64)
    )
    pin_w_all = (
        np.ascontiguousarray(np.concatenate(pin_w_parts, axis=0), dtype=np.float32)
        if p_off > 0
        else np.empty(0, dtype=np.float32)
    )
    vertex_mass = _assemble_vertex_mass(v_off, tets_all, tet_vol_all, tet_dens_all)

    norm_caps: list[CapsuleRestDef] = []
    for cap in capsules_rest:
        if from_blender_zup:
            p0 = tuple(float(c) for c in bl_to_nedo(np.asarray(cap.p0, dtype=np.float64)))
            p1 = tuple(float(c) for c in bl_to_nedo(np.asarray(cap.p1, dtype=np.float64)))
            norm_caps.append(CapsuleRestDef(cap.name, p0, p1, float(cap.radius), cap.bone_name))
        else:
            norm_caps.append(cap)

    topo_hash = _compute_topology_hash(rest_positions, tets_all, pin_mask_all)
    model = PreparedLiveModel(
        cages=normalized_cages,
        rest_positions=rest_positions,
        tets=tets_all,
        tet_volume=tet_vol_all,
        tet_dm_inv=tet_dmi_all,
        tet_stiffness_scale=tet_scale_all,
        tet_density=tet_dens_all,
        tet_cage_ids=tet_cids,
        vertex_cage_ids=vert_cids,
        vertex_mass=vertex_mass,
        pin_mask=pin_mask_all,
        pin_indices=pin_idx_all,
        pin_weights=pin_w_all,
        cage_vert_slices=vert_slices,
        cage_tet_slices=tet_slices,
        cage_pin_slices=pin_slices,
        capsules_rest=norm_caps,
        physics_dt=float(physics_dt),
        substeps_per_frame=max(1, min(8, int(substeps_per_frame))),
        iterations=max(1, min(64, int(iterations))),
        max_capsules=min(MAX_CAPSULES, max(int(max_capsules), len(norm_caps))),
        lame_shift=True,
        topology_hash=topo_hash,
    )
    validate_prepared_live_model(model)
    return model


def _parse_exact_int_in_range(raw: Any, name: str, lo: int, hi: int) -> int:
    if isinstance(raw, bool):
        raise ValueError(f"{name} must be an integer in [{lo}, {hi}], got {raw!r}")
    if isinstance(raw, (int, np.integer)):
        val = int(raw)
    elif isinstance(raw, (float, np.floating)):
        fval = float(raw)
        if not math.isfinite(fval) or not fval.is_integer():
            raise ValueError(f"{name} must be an exact integer in [{lo}, {hi}], got {raw!r}")
        val = int(fval)
    else:
        raise ValueError(f"{name} must be an integer in [{lo}, {hi}], got {raw!r}")
    if not (lo <= val <= hi):
        raise ValueError(f"{name} must be in [{lo}, {hi}], got {val}")
    return val


def _parse_finite_float(raw: Any, name: str) -> float:
    if isinstance(raw, bool):
        raise ValueError(f"{name} must be a finite number, got {raw!r}")
    try:
        val = float(raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number, got {raw!r}") from exc
    if not math.isfinite(val):
        raise ValueError(f"{name} must be a finite number, got {raw!r}")
    return val


def stage_live_model_materials(
    model: PreparedLiveModel,
    updates: Mapping[str, Any],
    *,
    cage_index: int | None = None,
) -> tuple[np.ndarray, np.ndarray, bool, list[dict[str, Any]], Callable[[], None]]:
    """Validate and stage material/tissue updates WITHOUT mutating ``model`` until ``commit()`` runs.

    Returns ``(cand_tet_mat_f32, cand_vertex_mass_f32, mass_changed, summaries, commit_fn)``.
    GPU solvers can finish all fallible GPU buffer uploads before calling ``commit_fn()``.
    """
    if not isinstance(updates, Mapping):
        raise ValueError("updates must be a mapping")

    per_cage_list = updates.get("cages")
    if per_cage_list is not None:
        if not isinstance(per_cage_list, list):
            raise ValueError("updates['cages'] must be a list of per-cage patch dicts")
        target_pairs: list[tuple[int, Mapping[str, Any]]] = []
        seen_cages: set[int] = set()
        for idx, item in enumerate(per_cage_list):
            if not isinstance(item, Mapping):
                raise ValueError(f"updates['cages'][{idx}] must be a mapping")
            raw_ci = item.get("cage_index", idx)
            ci = _parse_exact_int_in_range(raw_ci, f"updates['cages'][{idx}].cage_index", 0, model.num_cages - 1)
            if ci in seen_cages:
                raise ValueError(f"Duplicate cage_index {ci} in updates['cages']")
            seen_cages.add(ci)
            target_pairs.append((ci, item))
    elif cage_index is not None:
        ci = _parse_exact_int_in_range(cage_index, "cage_index", 0, model.num_cages - 1)
        target_pairs = [(ci, updates)]
    else:
        target_pairs = [(ci, updates) for ci in range(model.num_cages)]

    new_iterations = model.iterations
    if "iterations" in updates and updates["iterations"] is not None:
        new_iterations = _parse_exact_int_in_range(updates["iterations"], "iterations", 1, 64)

    new_substeps = model.substeps_per_frame
    if "substeps_per_frame" in updates and updates["substeps_per_frame"] is not None:
        new_substeps = _parse_exact_int_in_range(updates["substeps_per_frame"], "substeps_per_frame", 1, 8)

    # Stage ALL per-cage candidate updates into temporary dicts/arrays first (atomic commit!)
    cand_scale = model.tet_stiffness_scale.copy()
    cand_density = model.tet_density.copy()
    staged_cages: list[tuple[int, dict[str, Any], TissueFieldResult | None]] = []
    mass_changed = False
    summaries: list[dict[str, Any]] = []

    for ci, patch in target_pairs:
        cage = model.cages[ci]
        e_pa = float(cage.young_modulus_pa)
        nu = float(cage.poisson_ratio)
        damp = float(cage.soft_damping)
        gs = float(cage.gravity_scale)
        rho = float(cage.density)
        preset = str(cage.tissue_preset)
        surf = float(cage.tissue_surface_softness)
        core = float(cage.tissue_core_firmness)
        upper = float(cage.tissue_upper_support)
        up_axis = tuple(float(c) for c in cage.tissue_up_axis)
        tissue_dirty = False

        if "young_modulus_pa" in patch and patch["young_modulus_pa"] is not None:
            e_pa = _parse_finite_float(patch["young_modulus_pa"], "young_modulus_pa")
        elif "young_kpa" in patch and patch["young_kpa"] is not None:
            e_pa = _parse_finite_float(patch["young_kpa"], "young_kpa") * 1000.0

        if "poisson_ratio" in patch and patch["poisson_ratio"] is not None:
            nu = _parse_finite_float(patch["poisson_ratio"], "poisson_ratio")

        # Validate (E, nu) pair together
        lame_parameters(e_pa, nu, lame_shift=model.lame_shift)

        if "soft_damping" in patch and patch["soft_damping"] is not None:
            damp = _parse_finite_float(patch["soft_damping"], "soft_damping")
            if damp < 0.0:
                raise ValueError(f"soft_damping must be finite and >= 0, got {damp!r}")

        if "gravity_scale" in patch and patch["gravity_scale"] is not None:
            gs = _parse_finite_float(patch["gravity_scale"], "gravity_scale")
            if not (0.0 <= gs <= 1.0):
                raise ValueError(f"gravity_scale must be finite in [0, 1], got {gs!r}")

        if "density" in patch and patch["density"] is not None:
            rho = _parse_finite_float(patch["density"], "density")
            if rho <= 0.0:
                raise ValueError(f"density must be finite and > 0, got {rho!r}")
            if abs(rho - float(cage.density)) > 1e-12:
                tissue_dirty = True
                mass_changed = True

        if "tissue_preset" in patch and patch["tissue_preset"] is not None:
            preset = str(patch["tissue_preset"]).strip().upper()
            if preset not in TISSUE_PRESET_NAMES:
                raise ValueError(f"Unknown tissue_preset {preset!r}")
            if preset != cage.tissue_preset:
                tissue_dirty = True
                mass_changed = True

        if "tissue_surface_softness" in patch and patch["tissue_surface_softness"] is not None:
            surf = _parse_finite_float(patch["tissue_surface_softness"], "tissue_surface_softness")
            if not (0.0 <= surf <= 1.0):
                raise ValueError(f"tissue_surface_softness must be finite in [0, 1], got {surf!r}")
            if abs(surf - float(cage.tissue_surface_softness)) > 1e-9:
                tissue_dirty = True

        if "tissue_core_firmness" in patch and patch["tissue_core_firmness"] is not None:
            core = _parse_finite_float(patch["tissue_core_firmness"], "tissue_core_firmness")
            if not (0.0 <= core <= 1.0):
                raise ValueError(f"tissue_core_firmness must be finite in [0, 1], got {core!r}")
            if abs(core - float(cage.tissue_core_firmness)) > 1e-9:
                tissue_dirty = True

        if "tissue_upper_support" in patch and patch["tissue_upper_support"] is not None:
            upper = _parse_finite_float(patch["tissue_upper_support"], "tissue_upper_support")
            if not (0.0 <= upper <= 1.0):
                raise ValueError(f"tissue_upper_support must be finite in [0, 1], got {upper!r}")
            if abs(upper - float(cage.tissue_upper_support)) > 1e-9:
                tissue_dirty = True

        if "tissue_up_axis" in patch and patch["tissue_up_axis"] is not None:
            raw_seq = patch["tissue_up_axis"]
            if not isinstance(raw_seq, (list, tuple, np.ndarray)) or len(raw_seq) != 3:
                raise ValueError("tissue_up_axis must be a finite 3-vector")
            up_axis = (
                _parse_finite_float(raw_seq[0], "tissue_up_axis[0]"),
                _parse_finite_float(raw_seq[1], "tissue_up_axis[1]"),
                _parse_finite_float(raw_seq[2], "tissue_up_axis[2]"),
            )

        tcfg = TissueConfig(
            preset=preset,
            surface_softness=surf,
            core_firmness=core,
            upper_support=upper,
            up_axis=up_axis,
            normalize_volume=True,
        )

        prev_up_axis = tuple(float(c) for c in cage.tissue_up_axis)
        prev_up_norm = math.sqrt(
            prev_up_axis[0] * prev_up_axis[0]
            + prev_up_axis[1] * prev_up_axis[1]
            + prev_up_axis[2] * prev_up_axis[2]
        )
        if prev_up_norm > 1e-12:
            prev_up_axis = (
                prev_up_axis[0] / prev_up_norm,
                prev_up_axis[1] / prev_up_norm,
                prev_up_axis[2] / prev_up_norm,
            )
        if any(abs(a - b) > 1e-9 for a, b in zip(tcfg.up_axis, prev_up_axis)):
            if not (tcfg.is_uniform and str(cage.tissue_preset).strip().upper() == "UNIFORM"):
                tissue_dirty = True

        t0, t1 = model.cage_tet_slices[ci]
        tf_res: TissueFieldResult | None = None
        if tissue_dirty:
            tf_res = compute_tissue_field(
                cage.vertices,
                cage.tets,
                cage.pin_mask,
                base_young_pa=e_pa,
                base_density=rho,
                config=tcfg,
            )
            cand_scale[t0:t1] = tf_res.tet_stiffness_scale
            cand_density[t0:t1] = tf_res.tet_density
            if not np.array_equal(tf_res.tet_density, model.tet_density[t0:t1]):
                mass_changed = True

        new_fields = {
            "young_modulus_pa": e_pa,
            "poisson_ratio": nu,
            "soft_damping": damp,
            "gravity_scale": gs,
            "density": rho,
            "tissue_preset": tcfg.preset,
            "tissue_surface_softness": tcfg.surface_softness,
            "tissue_core_firmness": tcfg.core_firmness,
            "tissue_upper_support": tcfg.upper_support,
            "tissue_up_axis": tcfg.up_axis,
        }
        staged_cages.append((ci, new_fields, tf_res))
        summaries.append(
            {
                "cage_index": ci,
                "name": cage.name,
                "young_modulus_pa": e_pa,
                "poisson_ratio": nu,
                "soft_damping": damp,
                "gravity_scale": gs,
                "density": rho,
                "tissue_preset": tcfg.preset,
                "tissue_summary": tf_res.summary_dict() if tf_res is not None else None,
            }
        )

    # Assemble candidate vertex mass & GPU tet_mat before committing a single attribute
    cand_mass = (
        _assemble_vertex_mass(model.num_verts, model.tets, model.tet_volume, cand_density)
        if mass_changed
        else model.vertex_mass
    )
    cand_tet_mat = np.zeros((model.num_tets, 4), dtype=np.float32)
    cand_tet_mat[:, 0] = model.tet_volume.astype(np.float32)
    staged_map = {ci: fields for ci, fields, _ in staged_cages}
    for ci, cage in enumerate(model.cages):
        t0, t1 = model.cage_tet_slices[ci]
        f = staged_map.get(ci)
        e_eff = f["young_modulus_pa"] if f is not None else cage.young_modulus_pa
        nu_eff = f["poisson_ratio"] if f is not None else cage.poisson_ratio
        mu_c, lam_c = lame_parameters(e_eff, nu_eff, lame_shift=model.lame_shift)
        scales = cand_scale[t0:t1].astype(np.float64)
        cand_tet_mat[t0:t1, 1] = (scales * mu_c).astype(np.float32)
        cand_tet_mat[t0:t1, 2] = (scales * lam_c).astype(np.float32)
    if not np.isfinite(cand_tet_mat).all() or not np.isfinite(cand_mass).all():
        raise ValueError("Candidate material update produced non-finite GPU arrays")

    def _commit() -> None:
        model.iterations = new_iterations
        model.substeps_per_frame = new_substeps
        model.tet_stiffness_scale = cand_scale
        model.tet_density = cand_density
        if mass_changed:
            model.vertex_mass = cand_mass
        for ci_c, new_fields_c, tf_res_c in staged_cages:
            cage_c = model.cages[ci_c]
            for attr, val in new_fields_c.items():
                setattr(cage_c, attr, val)
            if tf_res_c is not None:
                cage_c.tet_stiffness_scale = tf_res_c.tet_stiffness_scale
                cage_c.tet_density = tf_res_c.tet_density

    return cand_tet_mat, cand_mass, mass_changed, summaries, _commit


def recompute_live_model_materials(
    model: PreparedLiveModel,
    updates: Mapping[str, Any],
    *,
    cage_index: int | None = None,
) -> tuple[np.ndarray, np.ndarray, bool, list[dict[str, Any]]]:
    """Transactionally hot-update material & tissue fields on ``model`` and return GPU arrays.

    Validates EVERY field and recomputes ALL candidate tissue/material arrays before
    mutating ``model``. If any validation or computation fails, ``model`` remains
    100% unchanged byte-for-byte.

    Returns ``(tet_mat_f32, vertex_mass_f32, mass_changed, cage_summaries)``.
    """
    cand_tet_mat, cand_mass, mass_changed, summaries, commit_fn = stage_live_model_materials(
        model, updates, cage_index=cage_index
    )
    commit_fn()
    return cand_tet_mat, model.vertex_mass, mass_changed, summaries


def compute_kinematic_cages(
    model: PreparedLiveModel,
    pin_targets: np.ndarray,
    *,
    exact_pins: bool = True,
) -> np.ndarray:
    """Compute per-cage rigid kinematic reference ``(N, 3) float32`` from current ``pin_targets``.

    When ``exact_pins=False``, returns the pure proper rigid Kabsch placement
    (``det(R) = +1``, guaranteed ``J == 1.0`` on every rest-valid tetrahedron)
    without overwriting pinned vertices with potentially non-rigid/inverted targets.
    """
    kin = model.rest_positions.copy()
    if model.num_pins == 0:
        return kin
    pins_arr = np.asarray(pin_targets, dtype=np.float64)
    for ci in range(model.num_cages):
        v0, v1 = model.cage_vert_slices[ci]
        p0, p1 = model.cage_pin_slices[ci]
        if p1 <= p0:
            continue
        p_idx = model.pin_indices[p0:p1]
        rest_p = model.rest_positions[p_idx].astype(np.float64)
        tgt_p = pins_arr[p0:p1]
        w_p = model.pin_weights[p0:p1]
        rot, c_rest, c_tgt = fit_rigid_transform_np(rest_p, tgt_p, w_p)
        rest_c = model.rest_positions[v0:v1].astype(np.float64)
        kin_c = (rest_c - c_rest[None, :]) @ rot.T + c_tgt[None, :]
        kin[v0:v1] = kin_c.astype(np.float32)
        if exact_pins:
            # Keep pinned vertices exact so (x_sim - x_kin) == 0 on chest-wall anchors
            kin[p_idx] = tgt_p.astype(np.float32)
    return kin


# ---------------------------------------------------------------------------
# Zero-pickle NPZ serialization (`save_live_model_npz` / `load_live_model_npz`)
# ---------------------------------------------------------------------------


def save_live_model_npz(path: str | Path, model: PreparedLiveModel) -> Path:
    """Serialize ``PreparedLiveModel`` to a zero-pickle ``.npz`` archive."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "schema_version": LIVE_MODEL_SCHEMA_VERSION,
        "physics_dt": float(model.physics_dt),
        "substeps_per_frame": int(model.substeps_per_frame),
        "iterations": int(model.iterations),
        "max_capsules": int(model.max_capsules),
        "lame_shift": bool(model.lame_shift),
        "topology_hash": str(model.topology_hash),
        "cage_vert_slices": [[int(a), int(b)] for a, b in model.cage_vert_slices],
        "cage_tet_slices": [[int(a), int(b)] for a, b in model.cage_tet_slices],
        "cage_pin_slices": [[int(a), int(b)] for a, b in model.cage_pin_slices],
        "cages": [c.params_dict() for c in model.cages],
        "capsules_rest": [c.to_dict() for c in model.capsules_rest],
    }
    arrs: dict[str, np.ndarray] = {
        "meta_json": np.frombuffer(json.dumps(meta, separators=(",", ":")).encode("utf-8"), dtype=np.uint8),
        "rest_positions": np.ascontiguousarray(model.rest_positions, dtype=np.float32),
        "tets": np.ascontiguousarray(model.tets, dtype=np.int64),
        "tet_volume": np.ascontiguousarray(model.tet_volume, dtype=np.float64),
        "tet_dm_inv": np.ascontiguousarray(model.tet_dm_inv, dtype=np.float32),
        "tet_stiffness_scale": np.ascontiguousarray(model.tet_stiffness_scale, dtype=np.float32),
        "tet_density": np.ascontiguousarray(model.tet_density, dtype=np.float32),
        "tet_cage_ids": np.ascontiguousarray(model.tet_cage_ids, dtype=np.int32),
        "vertex_cage_ids": np.ascontiguousarray(model.vertex_cage_ids, dtype=np.int32),
        "vertex_mass": np.ascontiguousarray(model.vertex_mass, dtype=np.float32),
        "pin_mask": np.ascontiguousarray(model.pin_mask, dtype=bool),
        "pin_indices": np.ascontiguousarray(model.pin_indices, dtype=np.int64),
        "pin_weights": np.ascontiguousarray(model.pin_weights, dtype=np.float32),
    }
    optional_fields = (
        ("boundary_faces", np.int64),
        ("skin_tet_ids", np.int64),
        ("skin_weights", np.float32),
        ("skin_body_vert_indices", np.int64),
        ("skin_blend_weights", np.float32),
        ("attachment_body_ids", np.int64),
        ("attachment_barycentric", np.float32),
        ("attachment_offsets", np.float32),
    )
    for ci, cage in enumerate(model.cages):
        for fname, dtype in optional_fields:
            val = getattr(cage, fname, None)
            if val is not None:
                arrs[f"cage_{ci}_{fname}"] = np.ascontiguousarray(val, dtype=dtype)

    tmp_path = out_path.with_name(f".{out_path.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp.npz")
    try:
        with open(tmp_path, "wb") as fh:
            np.savez(fh, **arrs)
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return out_path


def _load_live_arrays_before_copy(npz: Any, meta: dict[str, Any]):
    """Validate resource-bearing shapes/slices before any coercion or cage copy.
    Canonical writer dtypes or safely widening same-kind alternatives only.
    This bounds the loader's own array allocation estimate; it is not a process
    memory/RSS guarantee for subsequent model/solver validation.
    """
    cages = meta.get("cages")
    if not isinstance(cages, list) or not 1 <= len(cages) <= MAX_CAGES or not all(isinstance(c, dict) for c in cages):
        raise LiveProtocolValidationError("Live model cages must be 1..32 object records")
    raw: dict[str, np.ndarray] = {}
    target_types: dict[str, np.dtype] = {}
    specs = {
        "rest_positions": (np.float32, 2, (3,)), "tets": (np.int64, 2, (4,)),
        "tet_volume": (np.float64, 1, ()), "tet_dm_inv": (np.float32, 3, (3,3)),
        "tet_stiffness_scale": (np.float32, 1, ()), "tet_density": (np.float32, 1, ()),
        "tet_cage_ids": (np.int32, 1, ()), "vertex_cage_ids": (np.int32, 1, ()),
        "vertex_mass": (np.float32, 1, ()), "pin_mask": (np.bool_, 1, ()),
        "pin_indices": (np.int64, 1, ()), "pin_weights": (np.float32, 1, ()),
    }
    def read(name, dtype, rank=None, tail=()):
        a = npz[name]  # raw bounded NPY allocation; no coercion
        want = np.dtype(dtype)
        if a.dtype.kind != want.kind or not np.can_cast(a.dtype, want, casting="safe"):
            raise LiveProtocolValidationError(f"Invalid {name} dtype {a.dtype}; expected {want} or safe same-kind widening")
        if rank is not None and (a.ndim != rank or (tail and a.shape[-len(tail):] != tail)):
            raise LiveProtocolValidationError(f"Invalid {name} shape {a.shape}")
        raw[name], target_types[name] = a, want
    for name, (dtype, rank, tail) in specs.items():
        read(name, dtype, rank, tail)
    n, t, p = len(raw["rest_positions"]), len(raw["tets"]), len(raw["pin_indices"])
    if n <= 0 or t <= 0 or p > n:
        raise LiveProtocolValidationError("Invalid live geometry counts")
    for name in ("vertex_cage_ids", "vertex_mass", "pin_mask"):
        if len(raw[name]) != n: raise LiveProtocolValidationError(f"{name} shape/count mismatch")
    for name in ("tet_volume", "tet_dm_inv", "tet_stiffness_scale", "tet_density", "tet_cage_ids"):
        if len(raw[name]) != t: raise LiveProtocolValidationError(f"{name} shape/count mismatch")
    if len(raw["pin_weights"]) != p:
        raise LiveProtocolValidationError("pin_weights count mismatch")
    def slices(key, count, nonempty):
        rows = meta.get(key)
        if not isinstance(rows, list) or len(rows) != len(cages):
            raise LiveProtocolValidationError(f"{key} count mismatch")
        out, cur = [], 0
        for j, row in enumerate(rows):
            if not isinstance(row, (list, tuple)) or len(row) != 2 or any(type(k) is not int for k in row):
                raise LiveProtocolValidationError(f"Invalid {key}[{j}] type")
            a, b = row
            if a != cur or b < a or (nonempty and b == a) or b > count:
                raise LiveProtocolValidationError(f"{key}[{j}] must be contiguous, bounded and non-overlapping")
            out.append((a,b)); cur = b
        if cur != count:
            raise LiveProtocolValidationError(f"{key} not exhaustive")
        return out
    vert = slices("cage_vert_slices", n, True)
    tet = slices("cage_tet_slices", t, True)
    pin = slices("cage_pin_slices", p, False)
    # The exact postconstruction validator remains authoritative. These checks
    # also prevent repeated slicing or invalid expensive dtype conversion.
    optionals = {"boundary_faces":np.int64, "skin_tet_ids":np.int64, "skin_weights":np.float32,
                 "skin_body_vert_indices":np.int64, "skin_blend_weights":np.float32,
                 "attachment_body_ids":np.int64, "attachment_barycentric":np.float32,
                 "attachment_offsets":np.float32}
    for i in range(len(cages)):
        for name, dtype in optionals.items():
            key = f"cage_{i}_{name}"
            if key in npz:
                read(key, dtype)
    # Raw NPY allocation held until validated. Converted non-contiguous or
    # noncanonical arrays, exactly one exhaustive copy of each base cage
    # field, optional fields, and the transient tet subtraction are budgeted.
    raw_bytes = sum(a.nbytes for a in raw.values())
    dest = {k: int(a.size) * target_types[k].itemsize for k,a in raw.items()}
    conversion = sum(dest[k] for k,a in raw.items() if a.dtype != target_types[k] or not a.flags.c_contiguous)
    copy_keys = ("rest_positions","tets","pin_mask","tet_volume","tet_dm_inv","tet_stiffness_scale","tet_density","pin_weights")
    copies = sum(dest[k] for k in copy_keys)
    # optional arrays are already owned by this reader (no gratuitous copy).
    scratch_tets = max((b-a for a,b in tet), default=0)*4*np.dtype(np.int64).itemsize
    estimated_peak = raw_bytes + conversion + copies + scratch_tets
    if estimated_peak > 3 * MAX_LIVE_MODEL_NPZ_BYTES:
        raise LiveProtocolValidationError(f"Live model pre-copy allocation budget exceeded: {estimated_peak} bytes")
    arrays = {k:np.ascontiguousarray(a, dtype=target_types[k]) for k,a in raw.items()}
    return arrays, vert, tet, pin, cages


def load_live_model_npz(path: str | Path) -> PreparedLiveModel:
    """Load and strictly validate ``PreparedLiveModel`` with ``allow_pickle=False``."""
    in_path = Path(path)
    st = in_path.stat()
    if st.st_size <= 0 or st.st_size > MAX_LIVE_MODEL_NPZ_BYTES:
        raise LiveProtocolValidationError(
            f"Live model NPZ size {st.st_size} outside valid bounds (0, {MAX_LIVE_MODEL_NPZ_BYTES}]"
        )
    try:
        with open_safe_npz(
            in_path,
            max_compressed_bytes=MAX_LIVE_MODEL_NPZ_BYTES,
            max_uncompressed_bytes=MAX_LIVE_MODEL_NPZ_BYTES,
            max_members=DEFAULT_LIVE_MODEL_MAX_MEMBERS,
            max_member_bytes={"meta_json": DEFAULT_MAX_META_JSON_BYTES},
        ) as npz:
            if "meta_json" not in npz:
                raise LiveProtocolValidationError("Live model NPZ missing required 'meta_json' array")
            meta_arr = np.asarray(npz["meta_json"])
            if meta_arr.dtype != np.uint8 or meta_arr.ndim != 1:
                raise LiveProtocolValidationError(
                    f"Live model 'meta_json' must be a 1-D uint8 array, "
                    f"got dtype={meta_arr.dtype}, shape={meta_arr.shape}"
                )
            meta = json.loads(meta_arr.tobytes().decode("utf-8"))
            if not isinstance(meta, dict):
                raise LiveProtocolValidationError("Live model metadata must be a JSON object")
            if type(meta.get("schema_version")) is not int or meta.get("schema_version") != LIVE_MODEL_SCHEMA_VERSION:
                raise LiveProtocolValidationError(
                    f"Unsupported live model schema_version: {meta.get('schema_version')!r}"
                )
            if meta.get("lame_shift") is not True:
                raise LiveProtocolValidationError(
                    f"PreparedLiveModel requires boolean lame_shift=True, got {meta.get('lame_shift')!r}"
                )
            stored_hash = meta.get("topology_hash")
            if not isinstance(stored_hash, str) or len(stored_hash) != 64:
                raise LiveProtocolValidationError("Live model missing valid SHA-256 topology_hash")

            arrays, vert_slices, tet_slices, pin_slices, cages_meta = _load_live_arrays_before_copy(npz, meta)
            rest_positions = arrays["rest_positions"]
            tets = arrays["tets"]
            tet_volume = arrays["tet_volume"]
            tet_dm_inv = arrays["tet_dm_inv"]
            tet_stiffness_scale = arrays["tet_stiffness_scale"]
            tet_density = arrays["tet_density"]
            tet_cage_ids = arrays["tet_cage_ids"]
            vertex_cage_ids = arrays["vertex_cage_ids"]
            vertex_mass = arrays["vertex_mass"]
            pin_mask = arrays["pin_mask"]
            pin_indices = arrays["pin_indices"]
            pin_weights = arrays["pin_weights"]

            cages: list[PreparedLiveCage] = []
            for ci, c_meta in enumerate(cages_meta):
                v0, v1 = vert_slices[ci]
                t0, t1 = tet_slices[ci]
                p0, p1 = pin_slices[ci]
                if not (0 <= v0 < v1 <= len(rest_positions)) or not (0 <= t0 < t1 <= len(tets)):
                    raise LiveProtocolValidationError(f"Out-of-range slices for cage {ci}")
                if not (0 <= p0 <= p1 <= len(pin_weights)):
                    raise LiveProtocolValidationError(f"Out-of-range pin slice for cage {ci}")
                up_seq = tuple(float(c) for c in c_meta.get("tissue_up_axis", DEFAULT_UP_AXIS))
                if len(up_seq) != 3:
                    raise LiveProtocolValidationError(f"Cage {ci} tissue_up_axis must have length 3")
                opt_loaded: dict[str, np.ndarray | None] = {}
                for fname in (
                    "boundary_faces",
                    "skin_tet_ids",
                    "skin_weights",
                    "skin_body_vert_indices",
                    "skin_blend_weights",
                    "attachment_body_ids",
                    "attachment_barycentric",
                    "attachment_offsets",
                ):
                    key = f"cage_{ci}_{fname}"
                    opt_loaded[fname] = arrays.get(key)

                cages.append(
                    PreparedLiveCage(
                        name=str(c_meta.get("name", f"cage_{ci}")),
                        vertices=rest_positions[v0:v1].copy(),
                        tets=(tets[t0:t1] - v0).copy(),
                        pin_mask=pin_mask[v0:v1].copy(),
                        young_modulus_pa=float(c_meta["young_modulus_pa"]),
                        poisson_ratio=float(c_meta["poisson_ratio"]),
                        density=float(c_meta["density"]),
                        soft_damping=float(c_meta["soft_damping"]),
                        gravity_scale=float(c_meta.get("gravity_scale", 1.0)),
                        tissue_preset=str(c_meta.get("tissue_preset", "UNIFORM")),
                        tissue_surface_softness=float(
                            c_meta.get("tissue_surface_softness", DEFAULT_SURFACE_SOFTNESS)
                        ),
                        tissue_core_firmness=float(c_meta.get("tissue_core_firmness", DEFAULT_CORE_FIRMNESS)),
                        tissue_upper_support=float(c_meta.get("tissue_upper_support", DEFAULT_UPPER_SUPPORT)),
                        tissue_up_axis=(up_seq[0], up_seq[1], up_seq[2]),
                        tet_volume=tet_volume[t0:t1].copy(),
                        tet_dm_inv=tet_dm_inv[t0:t1].copy(),
                        tet_stiffness_scale=tet_stiffness_scale[t0:t1].copy(),
                        tet_density=tet_density[t0:t1].copy(),
                        pin_weights=pin_weights[p0:p1].copy(),
                        **opt_loaded,
                    )
                )

            capsules_rest = [CapsuleRestDef.from_dict(c) for c in meta.get("capsules_rest", [])]
            model = PreparedLiveModel(
                cages=cages,
                rest_positions=rest_positions,
                tets=tets,
                tet_volume=tet_volume,
                tet_dm_inv=tet_dm_inv,
                tet_stiffness_scale=tet_stiffness_scale,
                tet_density=tet_density,
                tet_cage_ids=tet_cage_ids,
                vertex_cage_ids=vertex_cage_ids,
                vertex_mass=vertex_mass,
                pin_mask=pin_mask,
                pin_indices=pin_indices,
                pin_weights=pin_weights,
                cage_vert_slices=vert_slices,
                cage_tet_slices=tet_slices,
                cage_pin_slices=pin_slices,
                capsules_rest=capsules_rest,
                physics_dt=float(meta.get("physics_dt", 1.0 / 120.0)),
                substeps_per_frame=int(meta.get("substeps_per_frame", 2)),
                iterations=int(meta.get("iterations", 10)),
                max_capsules=int(meta.get("max_capsules", DEFAULT_MAX_CAPSULES)),
                lame_shift=True,
                topology_hash=stored_hash,
            )
            validate_prepared_live_model(model)
            return model
    except LiveProtocolValidationError:
        raise
    except (ValueError, KeyError, TypeError, OSError, OverflowError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LiveProtocolValidationError(f"Invalid live model NPZ {in_path}: {exc}") from exc


# ---------------------------------------------------------------------------
# Subprocess environment isolation & worker env probe
# ---------------------------------------------------------------------------


def build_isolated_worker_env(*, isolated: bool = True) -> dict[str, str]:
    """Build subprocess env stripped of Blender's Python overrides."""
    env = os.environ.copy()
    if isolated:
        for key in (
            "PYTHONHOME",
            "PYTHONPATH",
            "PYTHONSTARTUP",
            "BLENDER_SYSTEM_SCRIPTS",
            "BLENDER_USER_SCRIPTS",
            "BLENDER_SYSTEM_DATAFILES",
            "BLENDER_USER_DATAFILES",
        ):
            env.pop(key, None)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    return env


def probe_worker_env(
    worker_python: str | Path | None = None,
    *,
    worker_script: str | Path | None = None,
    backend: str = "auto",
    timeout_s: float = 15.0,
    isolated_env: bool = True,
) -> dict[str, Any]:
    """Run ``worker/live_preview_worker.py --check-env`` and parse structured JSON."""
    py_exe = str(worker_python or sys.executable)
    script = str(worker_script or default_worker_script())
    try:
        proc = subprocess.run(
            [py_exe, "-B", script, "--check-env", "--backend", str(backend)],
            capture_output=True,
            text=True,
            timeout=float(timeout_s),
            env=build_isolated_worker_env(isolated=isolated_env),
        )
    except Exception as exc:
        return {
            "ok": False,
            "backend": str(backend),
            "adapter": "",
            "features": [],
            "reason": f"Failed to execute worker probe: {exc}",
        }
    out = (proc.stdout or "").strip()
    for line in reversed(out.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                pass
    return {
        "ok": False,
        "backend": str(backend),
        "adapter": "",
        "features": [],
        "reason": f"Worker probe returned exit {proc.returncode}: {(proc.stderr or out).strip()[:400]}",
    }


# ---------------------------------------------------------------------------
# Non-blocking Host Client (`LivePreviewClient`)
# ---------------------------------------------------------------------------


class LivePreviewClient:
    """Host-side non-blocking IPC client managing the resident GPU preview worker.

    Safe to call from Blender's main-thread ``wm.modal_timer``: ``send_pose()`` and
    ``poll_latest_frame()`` never block on GPU execution and guarantee full OS SHM
    unlink + subprocess cleanup on ``stop()``, errors, or unexpected worker crashes.
    """

    def __init__(
        self,
        model: PreparedLiveModel,
        *,
        worker_python: str | Path | None = None,
        worker_script: str | Path | None = None,
        backend: str = "auto",
        model_dir: str | Path | None = None,
        startup_timeout_s: float = 25.0,
        isolated_env: bool = True,
    ) -> None:
        self.model = model
        self.worker_python = str(worker_python or sys.executable)
        self.worker_script = str(worker_script or default_worker_script())
        self.backend = str(backend)
        self.startup_timeout_s = float(startup_timeout_s)
        self.isolated_env = bool(isolated_env)

        self._external_model_dir = Path(model_dir) if model_dir is not None else None
        self._owned_temp_dir: Path | None = None
        self._model_npz_path: Path | None = None

        self._server_sock: socket.socket | None = None
        self._sock: socket.socket | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._stderr_thread: threading.Thread | None = None
        self._stderr_lines: deque[str] = deque(maxlen=MAX_DIAG_HISTORY)
        self._shm: shared_memory.SharedMemory | None = None
        self._layout: LiveShmLayout | None = None
        self._token: str = ""

        self._in_slot_owner: list[int | None] = [None, None]
        self._next_in_slot: int = 0
        self._seq: int = 0
        self._min_valid_seq: int = 0
        self._reset_epoch: int = 0
        self._param_rev: int = 0
        self._issued_param_rev: int = 0
        self._committed_param_rev: int = 0
        self._pending_params: dict[int, int] = {}
        self._req_id: int = 0
        self._recv_buf = bytearray()
        self._send_buf = bytearray()
        self._pending_ready: list[dict[str, Any]] = []
        self._control_events: deque[dict[str, Any]] = deque(maxlen=MAX_DIAG_HISTORY)

        self.started: bool = False
        self.crashed: bool = False
        self.last_error: str = ""
        self.cleanup_errors: list[str] = []
        self.warnings: deque[str] = deque(maxlen=MAX_DIAG_HISTORY)
        self.init_info: dict[str, Any] = {}
        self.worker_hello: dict[str, Any] = {}
        self.shm_name: str = ""

    @property
    def layout(self) -> LiveShmLayout:
        if self._layout is None:
            raise LivePreviewError("LivePreviewClient has not been started")
        return self._layout

    def __enter__(self) -> "LivePreviewClient":
        self.start()
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.stop()

    def _next_req_id(self) -> int:
        self._req_id += 1
        return self._req_id

    def _start_stderr_drain(self, proc: subprocess.Popen[bytes]) -> None:
        pipe = proc.stderr
        if pipe is None:
            return

        def _drain() -> None:
            try:
                while True:
                    line = pipe.readline()
                    if not line:
                        break
                    txt = line.decode("utf-8", errors="replace").rstrip()
                    if txt:
                        self._stderr_lines.append(txt)
            except Exception:
                pass

        t = threading.Thread(target=_drain, name="nedo-live-stderr", daemon=True)
        t.start()
        self._stderr_thread = t

    def _abort_and_raise(self, exc: Exception, *, crashed: bool = True) -> None:
        if crashed:
            self.crashed = True
        self.last_error = str(exc)
        try:
            self.stop(graceful=False)
        except Exception as stop_exc:
            self.cleanup_errors.append(str(stop_exc))
        raise exc

    def _flush_send_buf(self, *, blocking_timeout_s: float = 0.0) -> None:
        if self._sock is None or not self._send_buf:
            return
        deadline = time.perf_counter() + float(blocking_timeout_s) if blocking_timeout_s > 0.0 else 0.0
        while self._send_buf:
            try:
                sent = self._sock.send(self._send_buf)
            except BlockingIOError:
                if blocking_timeout_s > 0.0 and time.perf_counter() < deadline:
                    time.sleep(0.0005)
                    continue
                break
            except (BrokenPipeError, ConnectionResetError, OSError) as exc:
                self._abort_and_raise(LiveWorkerCrashedError(f"Worker control send failed: {exc}"))
            if sent <= 0:
                self._abort_and_raise(LiveWorkerCrashedError("Worker control socket closed during send"))
            del self._send_buf[:sent]

    def _send_json(self, payload: Mapping[str, Any], *, blocking_timeout_s: float = 0.0) -> None:
        if self._sock is None:
            raise LivePreviewError("Worker control socket is not connected")
        raw = encode_jsonl(payload)
        if len(self._send_buf) + len(raw) > MAX_OUTBOUND_QUEUE_BYTES:
            self._abort_and_raise(
                LiveWorkerCrashedError("Worker control outbound queue overflow (backpressure stall)")
            )
        self._send_buf.extend(raw)
        self._flush_send_buf(blocking_timeout_s=blocking_timeout_s)

    def _extract_buffered_messages(self, *, max_msgs: int = 128) -> list[dict[str, Any]]:
        msgs: list[dict[str, Any]] = []
        while len(msgs) < max_msgs:
            nl = self._recv_buf.find(b"\n")
            if nl < 0:
                if len(self._recv_buf) > MAX_JSONL_LINE_BYTES:
                    self._abort_and_raise(
                        LiveProtocolValidationError(
                            f"Unterminated JSONL line exceeds {MAX_JSONL_LINE_BYTES} bytes"
                        )
                    )
                break
            if nl > MAX_JSONL_LINE_BYTES:
                self._abort_and_raise(
                    LiveProtocolValidationError(f"JSONL line exceeds {MAX_JSONL_LINE_BYTES} bytes")
                )
            raw_line = bytes(self._recv_buf[:nl])
            del self._recv_buf[: nl + 1]
            if not raw_line.strip():
                continue
            try:
                msgs.append(decode_jsonl(raw_line))
            except LiveProtocolValidationError as exc:
                self._abort_and_raise(exc)
        return msgs

    def _recv_lines_blocking(self, *, sock: socket.socket, deadline: float) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        while not out:
            rem = deadline - time.perf_counter()
            if rem <= 0.0:
                raise TimeoutError("Timed out waiting for worker control response")
            sock.settimeout(min(rem, 0.25))
            try:
                chunk = sock.recv(65536)
            except socket.timeout:
                if self._proc is not None and self._proc.poll() is not None:
                    self.crashed = True
                    self.last_error = self._format_worker_exit("Worker exited while waiting for reply")
                    raise LiveWorkerCrashedError(self.last_error)
                continue
            except (ConnectionResetError, BrokenPipeError, OSError) as exc:
                self.crashed = True
                self.last_error = f"Worker TCP closed: {exc}"
                raise LiveWorkerCrashedError(self.last_error) from exc
            if not chunk:
                self.crashed = True
                self.last_error = self._format_worker_exit("Worker closed TCP connection")
                raise LiveWorkerCrashedError(self.last_error)
            if len(self._recv_buf) + len(chunk) > MAX_RECV_BUF_BYTES:
                raise LiveProtocolValidationError("Worker handshake receive buffer overflow")
            self._recv_buf.extend(chunk)
            out.extend(self._extract_buffered_messages())
        return out

    def _format_worker_exit(self, prefix: str) -> str:
        rc = self._proc.poll() if self._proc is not None else None
        if self._stderr_thread is not None and rc is not None:
            self._stderr_thread.join(timeout=0.1)
        stderr_txt = " | ".join(list(self._stderr_lines)[-6:])
        if stderr_txt:
            return f"{prefix} (rc={rc}): {stderr_txt[-500:]}"
        return f"{prefix} (rc={rc})"

    def _drain_nonblocking(self, *, max_chunks: int = 16) -> None:
        if self._sock is None:
            return
        self._flush_send_buf(blocking_timeout_s=0.0)
        saw_would_block = False
        for _ in range(max_chunks):
            try:
                chunk = self._sock.recv(65536)
            except BlockingIOError:
                saw_would_block = True
                break
            except (ConnectionResetError, BrokenPipeError, OSError) as exc:
                self._abort_and_raise(
                    LiveWorkerCrashedError(self._format_worker_exit(f"Worker socket error: {exc}"))
                )
            if not chunk:
                self._abort_and_raise(
                    LiveWorkerCrashedError(self._format_worker_exit("Worker disconnected unexpectedly"))
                )
            if len(self._recv_buf) + len(chunk) > MAX_RECV_BUF_BYTES:
                self._abort_and_raise(
                    LiveProtocolValidationError("Worker receive buffer exceeded safety limit")
                )
            self._recv_buf.extend(chunk)
            if len(chunk) < 65536:
                break

        for msg in self._extract_buffered_messages():
            self._dispatch_incoming(msg)
        if saw_would_block and self._proc is not None and self._proc.poll() is not None:
            self._abort_and_raise(
                LiveWorkerCrashedError(self._format_worker_exit("Worker process exited unexpectedly"))
            )

    @staticmethod
    def _recv_hello_candidate(sock: socket.socket, *, deadline: float) -> list[dict[str, Any]]:
        """Read unauthenticated candidate HELLO into a socket-local buffer (never aborts listener)."""
        cand_buf = bytearray()
        msgs: list[dict[str, Any]] = []
        while not msgs:
            rem = deadline - time.perf_counter()
            if rem <= 0.0:
                raise TimeoutError("Candidate HELLO timed out")
            sock.settimeout(min(rem, 0.25))
            chunk = sock.recv(65536)
            if not chunk:
                raise LiveProtocolValidationError("Candidate closed TCP before HELLO")
            if len(cand_buf) + len(chunk) > MAX_RECV_BUF_BYTES:
                raise LiveProtocolValidationError("Candidate receive buffer overflow")
            cand_buf.extend(chunk)
            while True:
                nl = cand_buf.find(b"\n")
                if nl < 0:
                    if len(cand_buf) > MAX_JSONL_LINE_BYTES:
                        raise LiveProtocolValidationError("Candidate HELLO line exceeds max size")
                    break
                if nl > MAX_JSONL_LINE_BYTES:
                    raise LiveProtocolValidationError("Candidate HELLO line exceeds max size")
                raw_line = bytes(cand_buf[:nl])
                del cand_buf[: nl + 1]
                if not raw_line.strip():
                    continue
                msgs.append(decode_jsonl(raw_line))
                if len(msgs) > 1:
                    raise LiveProtocolValidationError("Candidate sent unexpected pipelined messages before auth")
        if cand_buf:
            raise LiveProtocolValidationError("Candidate sent trailing bytes after HELLO")
        return msgs

    def _release_in_slot(self, slot: Any, rel_seq: Any) -> None:
        if type(slot) is not int or not (0 <= slot < len(self._in_slot_owner)):
            return
        owner = self._in_slot_owner[slot]
        if owner is None:
            return
        if type(rel_seq) is not int or rel_seq != owner:
            return
        self._in_slot_owner[slot] = None

    def _dispatch_incoming(self, msg: dict[str, Any]) -> None:
        mtype = msg.get("type")
        if mtype == "RELEASE_IN":
            self._release_in_slot(msg.get("in_slot"), msg.get("seq"))
            return
        if mtype == "FRAME_READY":
            rel_in = msg.get("released_in_slot")
            if rel_in is not None:
                self._release_in_slot(rel_in, msg.get("released_in_seq", msg.get("seq")))
            f_seq = int(msg.get("seq", 0))
            f_epoch = int(msg.get("reset_epoch", self._reset_epoch))
            if f_seq <= self._min_valid_seq or f_epoch < self._reset_epoch:
                # Immediately discard stale pre-reset frame and release its output slot
                self._send_json(
                    {
                        "type": "RELEASE_OUT",
                        "out_slot": int(msg["out_slot"]),
                        "seq": f_seq,
                        "generation": self._layout.generation if self._layout is not None else 0,
                    }
                )
                return
            self._pending_ready.append(msg)
            return
        if mtype == "PARAMS_ACK":
            ack_req = msg.get("req_id")
            ack_ok = msg.get("ok")
            if type(ack_ok) is not bool:
                self._abort_and_raise(
                    LiveProtocolValidationError(f"Worker PARAMS_ACK requires boolean 'ok', got {ack_ok!r}")
                )
            if type(ack_req) is not int or ack_req not in self._pending_params:
                self._abort_and_raise(
                    LiveProtocolValidationError(
                        f"Unsolicited or duplicate worker PARAMS_ACK for req_id={ack_req!r}"
                    )
                )
            expected_rev = self._pending_params[ack_req]
            if ack_ok is True:
                raw_rev = msg.get("param_rev")
                if type(raw_rev) is not int or raw_rev != expected_rev:
                    self._abort_and_raise(
                        LiveProtocolValidationError(
                            f"Worker PARAMS_ACK param_rev mismatch: got {raw_rev!r}, expected {expected_rev!r}"
                        )
                    )
                self._pending_params.pop(ack_req, None)
                self._committed_param_rev = max(self._committed_param_rev, raw_rev)
                self._param_rev = self._committed_param_rev
                if type(msg.get("substeps_per_frame")) is int:
                    self.model.substeps_per_frame = int(msg["substeps_per_frame"])
                if type(msg.get("iterations")) is int:
                    self.model.iterations = int(msg["iterations"])
            else:
                self._pending_params.pop(ack_req, None)
                # Roll back optimistic revision for BOTH async (wait_ack=False) and sync rejections
                self._param_rev = self._committed_param_rev
                if not self._pending_params:
                    self._issued_param_rev = self._committed_param_rev
                reason = str(msg.get("reason", "PARAMS rejected"))
                self.warnings.append(f"PARAMS rejected: {reason}")
            self._control_events.append(msg)
            return
        if mtype == "WARNING":
            self.warnings.append(str(msg.get("reason", "")))
            self._control_events.append(msg)
            return
        if mtype == "ERROR":
            reason = str(msg.get("reason", "Unknown worker error"))
            self.last_error = reason
            if msg.get("req_id") is None:
                self._abort_and_raise(LivePreviewError(f"Fatal worker error: {reason}"))
            self._control_events.append(msg)
            return
        self._control_events.append(msg)

    def _wait_for_control(
        self,
        expected_type: str,
        *,
        req_id: int | None = None,
        timeout_s: float,
    ) -> dict[str, Any]:
        deadline = time.perf_counter() + float(timeout_s)
        while True:
            self._drain_nonblocking()
            self._flush_send_buf(blocking_timeout_s=0.005)
            # Search bounded deque for correlated response
            found: dict[str, Any] | None = None
            kept: deque[dict[str, Any]] = deque(maxlen=MAX_DIAG_HISTORY)
            while self._control_events:
                ev = self._control_events.popleft()
                if found is None and ev.get("type") == expected_type:
                    if req_id is None or ev.get("req_id") == req_id:
                        found = ev
                        continue
                if found is None and ev.get("type") == "ERROR":
                    if ev.get("req_id") is None:
                        self._abort_and_raise(LivePreviewError(f"Fatal worker error: {ev.get('reason')}"))
                    if req_id is None or ev.get("req_id") == req_id:
                        self._abort_and_raise(LivePreviewError(f"Worker error: {ev.get('reason')}"))
                kept.append(ev)
            self._control_events = kept
            if found is not None:
                return found
            if self._proc is not None and self._proc.poll() is not None:
                self._abort_and_raise(
                    LiveWorkerCrashedError(
                        self._format_worker_exit(f"Worker crashed waiting for {expected_type}")
                    )
                )
            if time.perf_counter() >= deadline:
                raise TimeoutError(f"Timed out waiting for worker {expected_type} (req_id={req_id})")
            time.sleep(0.001)

    def start(self) -> dict[str, Any]:
        """Spawn the worker subprocess, create SHM, complete authenticated INIT+START handshake."""
        if self.started:
            return dict(self.init_info)
        # Reset per-session counters cleanly for reconnects
        self._in_slot_owner = [None, None]
        self._next_in_slot = 0
        self._seq = 0
        self._min_valid_seq = 0
        self._reset_epoch = 0
        self._param_rev = 0
        self._issued_param_rev = 0
        self._committed_param_rev = 0
        self._pending_params.clear()
        self._req_id = 0
        self._recv_buf.clear()
        self._send_buf.clear()
        self._pending_ready.clear()
        self._control_events.clear()
        self._stderr_lines.clear()
        self.cleanup_errors.clear()
        self.warnings.clear()
        self.crashed = False
        self.last_error = ""

        try:
            session_tag = secrets.token_hex(8)
            if self._external_model_dir is not None:
                work_dir = self._external_model_dir
                work_dir.mkdir(parents=True, exist_ok=True)
            else:
                self._owned_temp_dir = Path(tempfile.mkdtemp(prefix="nedo_live_"))
                work_dir = self._owned_temp_dir
            self._model_npz_path = save_live_model_npz(
                work_dir / f"live_model_{os.getpid()}_{session_tag}.npz",
                self.model,
            )

            generation = secrets.randbits(48) | 1
            self._layout = LiveShmLayout.compute(
                self.model.num_verts,
                self.model.num_pins,
                max_capsules=self.model.max_capsules,
                num_slots=NUM_SLOTS,
                generation=generation,
            )
            self._shm = open_shared_memory(create=True, size=self._layout.total_bytes, track=True)
            self.shm_name = self._shm.name
            self._layout.write_global_header(self._shm.buf)

            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind(("127.0.0.1", 0))
            srv.listen(16)
            port = int(srv.getsockname()[1])
            self._server_sock = srv
            self._token = secrets.token_hex(24)

            # Pass auth token via protected environment variable, NOT CLI argv!
            child_env = build_isolated_worker_env(isolated=self.isolated_env)
            child_env[TOKEN_ENV_VAR] = self._token

            cmd = [
                self.worker_python,
                "-B",
                self.worker_script,
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--shm-name",
                self.shm_name,
                "--backend",
                self.backend,
            ]
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                env=child_env,
                creationflags=creationflags,
            )
            self._start_stderr_drain(self._proc)

            # Authenticate incoming loopback connection BEFORE closing listener socket;
            # malformed/unauthorized candidates close ONLY cand_sock without aborting startup!
            deadline = time.perf_counter() + self.startup_timeout_s
            authed_sock: socket.socket | None = None
            hello_payload: dict[str, Any] = {}
            while authed_sock is None:
                rem = deadline - time.perf_counter()
                if rem <= 0.0:
                    raise TimeoutError("Timed out waiting for authenticated live preview worker")
                if self._proc.poll() is not None:
                    raise LiveWorkerCrashedError(
                        self._format_worker_exit("Worker exited before TCP handshake")
                    )
                srv.settimeout(min(rem, 0.2))
                try:
                    cand_sock, _addr = srv.accept()
                except socket.timeout:
                    continue
                try:
                    cand_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    hello_msgs = self._recv_hello_candidate(
                        cand_sock,
                        deadline=min(deadline, time.perf_counter() + 2.0),
                    )
                except Exception:
                    try:
                        cand_sock.close()
                    except Exception:
                        pass
                    continue
                hello = hello_msgs[0]
                tok_got = hello.get("token")
                proto_ver = hello.get("protocol_version")
                if (
                    hello.get("type") != "HELLO"
                    or len(hello_msgs) != 1
                    or type(proto_ver) is not int
                    or proto_ver != CONTROL_PROTOCOL_VERSION
                    or not isinstance(tok_got, str)
                    or not tok_got.isascii()
                    or not secrets.compare_digest(tok_got, self._token)
                ):
                    try:
                        cand_sock.close()
                    except Exception:
                        pass
                    continue
                # Strip secret token before storing hello metadata
                hello_payload = {k: v for k, v in hello.items() if k != "token"}
                authed_sock = cand_sock

            self._sock = authed_sock
            srv.close()
            self._server_sock = None
            self.worker_hello = hello_payload

            # Send INIT with strict session identity & verify INIT_ACK strictly AFTER INIT
            init_req = self._next_req_id()
            self._send_json(
                {
                    "type": "INIT",
                    "req_id": init_req,
                    "protocol_version": CONTROL_PROTOCOL_VERSION,
                    "model_npz_path": str(self._model_npz_path),
                    "shm_name": self.shm_name,
                    "backend": self.backend,
                    "generation": self._layout.generation,
                    "topology_hash": self.model.topology_hash,
                },
                blocking_timeout_s=5.0,
            )
            init_ack: dict[str, Any] | None = None
            while init_ack is None:
                for m in self._recv_lines_blocking(sock=self._sock, deadline=deadline):
                    if m.get("type") == "INIT_ACK":
                        init_ack = m
                        break
                    elif m.get("type") == "ERROR":
                        raise LivePreviewError(f"Worker INIT failed: {m.get('reason')}")
            if (
                type(init_ack.get("req_id")) is not int
                or init_ack["req_id"] != init_req
                or init_ack.get("ok") is not True
            ):
                raise LiveProtocolValidationError(f"Invalid worker INIT_ACK: {init_ack}")
            if (
                type(init_ack.get("generation")) is not int
                or init_ack.get("generation") != self._layout.generation
                or not isinstance(init_ack.get("topology_hash"), str)
                or init_ack.get("topology_hash") != self.model.topology_hash
                or type(init_ack.get("n_cage")) is not int
                or init_ack.get("n_cage") != self.model.num_verts
                or type(init_ack.get("n_pins")) is not int
                or init_ack.get("n_pins") != self.model.num_pins
                or type(init_ack.get("num_cages")) is not int
                or init_ack.get("num_cages") != self.model.num_cages
            ):
                raise LiveProtocolValidationError(f"Worker INIT_ACK identity mismatch: {init_ack}")
            self.init_info = init_ack

            # Send START
            start_req = self._next_req_id()
            self._send_json({"type": "START", "req_id": start_req}, blocking_timeout_s=5.0)
            state_msg: dict[str, Any] | None = None
            while state_msg is None:
                for m in self._recv_lines_blocking(sock=self._sock, deadline=deadline):
                    if (
                        m.get("type") == "STATE"
                        and m.get("state") == "RUNNING"
                        and type(m.get("req_id")) is int
                        and m["req_id"] == start_req
                    ):
                        state_msg = m
                        break
                    elif m.get("type") == "ERROR":
                        raise LivePreviewError(f"Worker START failed: {m.get('reason')}")

            # Switch to non-blocking mode for main-thread viewport polling!
            self._sock.setblocking(False)
            self.started = True
            self.crashed = False
            return dict(self.init_info)
        except Exception:
            self.stop(graceful=False)
            raise

    def is_alive(self) -> bool:
        """Return True if worker process is alive and TCP socket has not errored."""
        if not self.started or self.crashed or self._proc is None:
            return False
        if self._proc.poll() is not None:
            self.crashed = True
            self.last_error = self._format_worker_exit("Worker process exited unexpectedly")
            try:
                self.stop(graceful=False)
            except Exception as stop_exc:
                self.cleanup_errors.append(str(stop_exc))
            return False
        return True

    def send_pose(
        self,
        pin_targets: np.ndarray,
        *,
        frame_index: int = 0,
        sim_time: float = 0.0,
        dt_frame: float | None = None,
        dt_mode: str = DT_MODE_TIMELINE_STEP,
        capsules: Sequence[Mapping[str, Any] | CapsuleRestDef] | np.ndarray | None = None,
        grab_vertex: int = -1,
        grab_target: tuple[float, float, float] | np.ndarray | None = None,
        grab_stiffness: float = 0.0,
        grab_radius: float = 0.085,
        from_blender_zup: bool = False,
        flags: int = 0,
    ) -> int | None:
        """Non-blocking pose submission. Returns ``seq`` or ``None`` if both input slots are busy."""
        if not self.started or self._shm is None or self._layout is None:
            raise LivePreviewError("LivePreviewClient is not running")
        self._drain_nonblocking()

        slot: int | None = None
        for offset in range(NUM_SLOTS):
            cand = (self._next_in_slot + offset) % NUM_SLOTS
            if self._in_slot_owner[cand] is None:
                slot = cand
                self._next_in_slot = (cand + 1) % NUM_SLOTS
                break
        if slot is None:
            return None

        pins = np.asarray(pin_targets, dtype=np.float32)
        if from_blender_zup and pins.size > 0:
            pins = bl_to_nedo(pins)

        caps_arr, n_caps = pack_capsules_array(
            capsules,
            self._layout.max_capsules,
            from_blender_zup=from_blender_zup,
        )

        if grab_target is not None:
            g_arr = np.asarray(grab_target, dtype=np.float32).reshape(3)
            if from_blender_zup:
                g_arr = bl_to_nedo(g_arr)
            g_xyz = (float(g_arr[0]), float(g_arr[1]), float(g_arr[2]))
        else:
            g_xyz = (0.0, 0.0, 0.0)

        # dt_frame == 0.0 explicitly signals omitted duration -> worker uses committed substeps_per_frame * dt
        eff_dt = float(dt_frame) if dt_frame is not None else 0.0
        next_seq = self._seq + 1
        self._layout.write_input_slot(
            self._shm.buf,
            slot,
            seq=next_seq,
            frame=int(frame_index),
            param_rev=self._committed_param_rev,
            dt_mode=dt_mode,
            sim_time=float(sim_time),
            dt_frame=eff_dt,
            pin_targets=pins,
            capsules=caps_arr,
            num_capsules=n_caps,
            grab_vertex=int(grab_vertex),
            grab_target=g_xyz,
            grab_stiffness=float(grab_stiffness),
            grab_radius=float(grab_radius),
            flags=int(flags),
        )
        self._send_json(
            {
                "type": "POSE",
                "in_slot": slot,
                "seq": next_seq,
                "reset_epoch": self._reset_epoch,
            }
        )
        self._seq = next_seq
        self._in_slot_owner[slot] = next_seq
        return next_seq

    def poll_latest_frame(self, *, as_blender_zup: bool = False) -> LiveFrame | None:
        """Strictly non-blocking poll returning the newest completed ``LiveFrame`` or ``None``."""
        if not self.started or self._shm is None or self._layout is None:
            return None
        self._drain_nonblocking()
        if not self._pending_ready:
            return None

        # Drop stale intermediate frames (release their output slots with seq correlation)
        while len(self._pending_ready) > 1:
            stale = self._pending_ready.pop(0)
            self._send_json(
                {
                    "type": "RELEASE_OUT",
                    "out_slot": int(stale["out_slot"]),
                    "seq": int(stale["seq"]),
                    "generation": self._layout.generation,
                }
            )

        newest = self._pending_ready.pop(0)
        out_slot = int(newest["out_slot"])
        expected_seq = int(newest["seq"])
        try:
            frame = self._layout.read_output_slot(
                self._shm.buf,
                out_slot,
                expected_seq=expected_seq,
                as_blender_zup=as_blender_zup,
            )
        except LiveProtocolValidationError as exc:
            self._abort_and_raise(exc)
            raise  # unreachable
        self._send_json(
            {
                "type": "RELEASE_OUT",
                "out_slot": out_slot,
                "seq": expected_seq,
                "generation": self._layout.generation,
            }
        )
        return frame

    def wait_for_frame(
        self,
        *,
        min_seq: int | None = None,
        timeout_s: float = 5.0,
        as_blender_zup: bool = False,
    ) -> LiveFrame:
        """Convenience blocking wait (intended for tests/offline scripting, NOT Blender timer)."""
        deadline = time.perf_counter() + float(timeout_s)
        while True:
            frame = self.poll_latest_frame(as_blender_zup=as_blender_zup)
            if frame is not None and (min_seq is None or frame.seq >= min_seq):
                return frame
            if not self.is_alive():
                raise LiveWorkerCrashedError(self.last_error or "Worker exited while waiting for frame")
            if time.perf_counter() >= deadline:
                raise TimeoutError(f"Timed out waiting for frame (min_seq={min_seq})")
            time.sleep(0.0005)

    def update_params(
        self,
        params: Mapping[str, Any],
        *,
        cage_index: int | None = None,
        wait_ack: bool = False,
        timeout_s: float = 2.0,
    ) -> int:
        """Transactionally hot-update physics / tissue parameters without recreating GPUDevice."""
        if not self.started:
            raise LivePreviewError("LivePreviewClient is not running")
        if not isinstance(params, Mapping):
            raise ValueError("params must be a mapping")
        validated_ci: int | None = None
        if cage_index is not None:
            validated_ci = _parse_exact_int_in_range(cage_index, "cage_index", 0, self.model.num_cages - 1)
        req_id = self._req_id + 1
        next_rev = max(self._committed_param_rev, self._issued_param_rev) + 1
        msg: dict[str, Any] = {
            "type": "PARAMS",
            "req_id": req_id,
            "param_rev": next_rev,
            "params": dict(params),
        }
        if validated_ci is not None:
            msg["cage_index"] = validated_ci
        self._send_json(msg)
        self._req_id = req_id
        self._issued_param_rev = next_rev
        self._pending_params[req_id] = next_rev
        if wait_ack:
            ack = self._wait_for_control("PARAMS_ACK", req_id=req_id, timeout_s=timeout_s)
            if ack.get("ok") is not True:
                self._param_rev = self._committed_param_rev
                if not self._pending_params:
                    self._issued_param_rev = self._committed_param_rev
                raise ValueError(f"PARAMS update rejected: {ack.get('reason', 'invalid params')}")
            return int(ack.get("param_rev", next_rev))
        return next_rev

    def reset(
        self,
        *,
        pin_targets: np.ndarray | None = None,
        from_blender_zup: bool = False,
        wait_ack: bool = False,
        timeout_s: float = 2.0,
    ) -> bool:
        """Reset worker simulation state cleanly & establish a barrier discarding pre-reset frames."""
        if not self.started:
            raise LivePreviewError("LivePreviewClient is not running")
        req_id = self._req_id + 1
        next_epoch = self._reset_epoch + 1
        msg: dict[str, Any] = {"type": "RESET", "req_id": req_id, "reset_epoch": next_epoch}
        if pin_targets is not None:
            pins = np.asarray(pin_targets, dtype=np.float32)
            if self.model.num_pins == 0:
                if pins.size != 0:
                    raise LiveProtocolValidationError(
                        f"reset pin_targets must be empty for 0-pin model, got shape {pins.shape}"
                    )
                pins = np.empty((0, 3), dtype=np.float32)
            elif pins.shape != (self.model.num_pins, 3):
                raise LiveProtocolValidationError(
                    f"reset pin_targets shape {pins.shape} != ({self.model.num_pins}, 3)"
                )
            if from_blender_zup and pins.size > 0:
                pins = bl_to_nedo(pins)
            if pins.size > 0 and not np.isfinite(pins).all():
                raise LiveProtocolValidationError("reset pin_targets contains non-finite values")
            msg["pin_targets"] = pins.tolist()
        # Validate, encode, and enqueue RESET BEFORE advancing barrier/epoch or releasing stale outputs!
        self._send_json(msg)
        self._req_id = req_id
        self._reset_epoch = next_epoch
        self._min_valid_seq = self._seq

        # Release any already-queued pre-reset output frames AFTER RESET is queued on TCP FIFO
        while self._pending_ready:
            stale = self._pending_ready.pop(0)
            self._send_json(
                {
                    "type": "RELEASE_OUT",
                    "out_slot": int(stale["out_slot"]),
                    "seq": int(stale["seq"]),
                    "generation": self._layout.generation if self._layout is not None else 0,
                }
            )
        if wait_ack:
            ack = self._wait_for_control("RESET_ACK", req_id=req_id, timeout_s=timeout_s)
            # Drain any straggler frames emitted before worker processed RESET
            self._drain_nonblocking()
            return bool(ack.get("ok", False))
        return True

    def pause(self, *, wait_ack: bool = False, timeout_s: float = 2.0) -> None:
        if not self.started:
            return
        req_id = self._next_req_id()
        self._send_json({"type": "PAUSE", "req_id": req_id})
        if wait_ack:
            self._wait_for_control("STATE", req_id=req_id, timeout_s=timeout_s)

    def resume(self, *, wait_ack: bool = False, timeout_s: float = 2.0) -> None:
        if not self.started:
            return
        req_id = self._next_req_id()
        self._send_json({"type": "RESUME", "req_id": req_id})
        if wait_ack:
            self._wait_for_control("STATE", req_id=req_id, timeout_s=timeout_s)

    def ping(self, *, timeout_s: float = 2.0) -> dict[str, Any]:
        if not self.started:
            raise LivePreviewError("LivePreviewClient is not running")
        req_id = self._next_req_id()
        t0 = time.perf_counter()
        self._send_json({"type": "PING", "req_id": req_id, "ts": t0})
        pong = self._wait_for_control("PONG", req_id=req_id, timeout_s=timeout_s)
        pong["rtt_ms"] = round((time.perf_counter() - t0) * 1000.0, 4)
        return pong

    def get_stats(self, *, timeout_s: float = 2.0) -> dict[str, Any]:
        if not self.started:
            raise LivePreviewError("LivePreviewClient is not running")
        req_id = self._next_req_id()
        self._send_json({"type": "GET_STATS", "req_id": req_id})
        return self._wait_for_control("STATS", req_id=req_id, timeout_s=timeout_s)

    def stop(self, *, timeout_s: float = 3.0, graceful: bool = True) -> None:
        """Stop worker, close sockets, unlink OS SHM, and delete owned temp files (idempotent)."""
        if self._sock is not None:
            sock = self._sock
            self._sock = None
            if graceful:
                try:
                    sock.setblocking(True)
                    sock.settimeout(0.5)
                    if self._send_buf:
                        sock.sendall(bytes(self._send_buf))
                        self._send_buf.clear()
                    sock.sendall(encode_jsonl({"type": "STOP"}))
                except Exception as exc:
                    self.cleanup_errors.append(f"stop_send: {exc}")
            try:
                sock.close()
            except Exception as exc:
                self.cleanup_errors.append(f"sock_close: {exc}")

        if self._server_sock is not None:
            srv = self._server_sock
            self._server_sock = None
            try:
                srv.close()
            except Exception as exc:
                self.cleanup_errors.append(f"srv_close: {exc}")

        if self._proc is not None:
            proc = self._proc
            self._proc = None
            try:
                if proc.poll() is None:
                    if graceful:
                        try:
                            proc.wait(timeout=max(0.2, float(timeout_s) * 0.6))
                        except subprocess.TimeoutExpired:
                            proc.terminate()
                            try:
                                proc.wait(timeout=max(0.2, float(timeout_s) * 0.4))
                            except subprocess.TimeoutExpired:
                                proc.kill()
                                proc.wait(timeout=1.0)
                    else:
                        proc.terminate()
                        try:
                            proc.wait(timeout=0.5)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait(timeout=1.0)
            except Exception as exc:
                self.cleanup_errors.append(f"proc_cleanup: {exc}")
                try:
                    proc.kill()
                except Exception:
                    pass
            finally:
                if proc.stderr is not None:
                    try:
                        proc.stderr.close()
                    except Exception:
                        pass
                if self._stderr_thread is not None:
                    self._stderr_thread.join(timeout=0.2)
                    self._stderr_thread = None

        if self._shm is not None:
            shm = self._shm
            self._shm = None
            try:
                shm.close()
            except Exception as exc:
                self.cleanup_errors.append(f"shm_close: {exc}")
            try:
                shm.unlink()
            except FileNotFoundError:
                pass
            except OSError as exc:
                self.cleanup_errors.append(f"shm_unlink: {exc}")

        if self._model_npz_path is not None:
            mp = self._model_npz_path
            self._model_npz_path = None
            if self._owned_temp_dir is None:
                try:
                    if mp.exists():
                        mp.unlink()
                except OSError as exc:
                    self.cleanup_errors.append(f"model_unlink: {exc}")

        if self._owned_temp_dir is not None:
            td = self._owned_temp_dir
            self._owned_temp_dir = None
            try:
                shutil.rmtree(td, ignore_errors=False)
            except FileNotFoundError:
                pass
            except OSError as exc:
                self.cleanup_errors.append(f"tempdir_rm: {exc}")

        self.started = False
        self._pending_ready.clear()
        self._pending_params.clear()
        self._control_events.clear()
        self._recv_buf.clear()
        self._send_buf.clear()
        self._in_slot_owner = [None, None]

    def close(self) -> None:
        self.stop()
