# SPDX-License-Identifier: Apache-2.0
"""M0 Spike C1 mock physics worker & double-buffered shared-memory IPC protocol.

Pure-stdlib + NumPy mock physics worker designed to prove cross-version binary IPC
between Blender 5.4's embedded Python 3.13 and an external Python 3.14 worker without
pickle, Python ABI coupling, spinlocks, or main-thread blocking.

Protocol architecture (aligned with v0.7.0 Astra review Sections 6.4 & 7):
- Control channel: local TCP loopback (127.0.0.1, ephemeral port, TCP_NODELAY) using
  newline-delimited UTF-8 JSONL messages (`HELLO`, `INIT`, `START`, `POSE`, `PARAMS`,
  `RESET`, `PAUSE`, `RELEASE_OUT`, `RELEASE_IN`, `FRAME_READY`, `STOP`, `CRASH_NOW`).
- Data channel: single `multiprocessing.shared_memory.SharedMemory` block with a
  64-byte aligned header, 2 input slots (Host -> Worker), and 2 output slots
  (Worker -> Host). Slot ownership transitions exclusively through TCP messages
  (`POSE` / `RELEASE_IN` and `FRAME_READY` / `RELEASE_OUT`), so OS kernel socket
  syscalls provide strict happens-before memory ordering with zero torn reads and
  zero busy-wait spinlocks.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from multiprocessing import shared_memory
import os
import selectors
import socket
import struct
import sys
import time
from typing import Any

import numpy as np

PROTOCOL_MAGIC = b"NDLP"
PROTOCOL_VERSION = 1
NUM_SLOTS = 2
ALIGN_BYTES = 64

# Global header (64 bytes):
# magic(4s), version(I), n_cage(I), n_pins(I), num_slots(I),
# in_slot_stride(I), out_slot_stride(I), reserved(I),
# in_base_offset(Q), out_base_offset(Q), total_bytes(Q), pad(Q)
GLOBAL_HEADER_FMT = "<4sIIIIIIIQQQQ"
GLOBAL_HEADER_SIZE = 64
assert struct.calcsize(GLOBAL_HEADER_FMT) == GLOBAL_HEADER_SIZE

# Input slot header (64 bytes):
# seq(Q), frame(q), param_rev(I), flags(I),
# sim_time(d), young_kpa(f), damping(f), gravity(f), pad0(I), pad1(Q), pad2(Q)
IN_SLOT_HEADER_FMT = "<QqIIdfffIQQ"
IN_SLOT_HEADER_SIZE = 64
assert struct.calcsize(IN_SLOT_HEADER_FMT) == IN_SLOT_HEADER_SIZE

# Output slot header (64 bytes):
# seq(Q), frame(q), param_rev(I), flags(I),
# min_j(f), worker_ms(f), max_disp_m(f), checksum(f), sim_time(d), pad0(Q), pad1(Q)
OUT_SLOT_HEADER_FMT = "<QqIIffffdQQ"
OUT_SLOT_HEADER_SIZE = 64
assert struct.calcsize(OUT_SLOT_HEADER_FMT) == OUT_SLOT_HEADER_SIZE


def _align_up(n: int, align: int = ALIGN_BYTES) -> int:
    return (n + align - 1) & ~(align - 1)


def open_shared_memory(
    *,
    name: str | None = None,
    create: bool = False,
    size: int = 0,
    track: bool = True,
) -> shared_memory.SharedMemory:
    """Create or attach SharedMemory safely across Python 3.12/3.13/3.14 on Windows & POSIX."""
    kwargs: dict[str, Any] = {"create": create}
    if name is not None:
        kwargs["name"] = name
    if create:
        kwargs["size"] = size
    # Python 3.13+ added `track` (used on POSIX resource_tracker; accepted as no-op on Windows).
    if sys.version_info >= (3, 13):
        kwargs["track"] = track
    return shared_memory.SharedMemory(**kwargs)


def compute_array_checksum(arr: np.ndarray) -> float:
    """Fast deterministic float32 checksum over sampled vertices to catch any torn read."""
    flat = arr.ravel()
    if flat.size == 0:
        return 0.0
    step = max(1, flat.size // 64)
    sample = flat[::step][:64].astype(np.float64)
    return float(np.sum(sample * np.linspace(1.0, 2.0, sample.size)))


@dataclass(frozen=True)
class LivePreviewShmLayout:
    """Deterministic binary memory layout for double-buffered Host <-> Worker SHM."""

    n_cage: int
    n_pins: int
    num_slots: int
    in_slot_stride: int
    out_slot_stride: int
    in_base_offset: int
    out_base_offset: int
    total_bytes: int

    @classmethod
    def compute(cls, n_cage: int, n_pins: int, num_slots: int = NUM_SLOTS) -> "LivePreviewShmLayout":
        if n_cage <= 0:
            raise ValueError(f"n_cage must be positive, got {n_cage}")
        if n_pins <= 0:
            raise ValueError(f"n_pins must be positive, got {n_pins}")
        if num_slots < 2:
            raise ValueError(f"num_slots must be >= 2 for double buffering, got {num_slots}")

        # Input slot payload: pin_targets (n_pins, 3) f32 + rigid_matrix (4, 4) f32
        in_payload_bytes = n_pins * 3 * 4 + 16 * 4
        in_slot_stride = _align_up(IN_SLOT_HEADER_SIZE + in_payload_bytes)

        # Output slot payload: cage_positions (n_cage, 3) f32 + kin_cage_positions (n_cage, 3) f32
        out_payload_bytes = n_cage * 3 * 4 * 2
        out_slot_stride = _align_up(OUT_SLOT_HEADER_SIZE + out_payload_bytes)

        in_base_offset = GLOBAL_HEADER_SIZE
        out_base_offset = in_base_offset + num_slots * in_slot_stride
        total_bytes = out_base_offset + num_slots * out_slot_stride
        return cls(
            n_cage=int(n_cage),
            n_pins=int(n_pins),
            num_slots=int(num_slots),
            in_slot_stride=in_slot_stride,
            out_slot_stride=out_slot_stride,
            in_base_offset=in_base_offset,
            out_base_offset=out_base_offset,
            total_bytes=total_bytes,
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
            self.num_slots,
            self.in_slot_stride,
            self.out_slot_stride,
            0,
            self.in_base_offset,
            self.out_base_offset,
            self.total_bytes,
            0,
        )

    @classmethod
    def read_and_validate_global_header(cls, buf: memoryview) -> "LivePreviewShmLayout":
        if len(buf) < GLOBAL_HEADER_SIZE:
            raise ValueError(f"Shared memory too small for header: {len(buf)} bytes")
        (
            magic,
            version,
            n_cage,
            n_pins,
            num_slots,
            in_slot_stride,
            out_slot_stride,
            _reserved,
            in_base_offset,
            out_base_offset,
            total_bytes,
            _pad,
        ) = struct.unpack_from(GLOBAL_HEADER_FMT, buf, 0)
        if magic != PROTOCOL_MAGIC:
            raise ValueError(f"Invalid SHM magic: {magic!r}")
        if version != PROTOCOL_VERSION:
            raise ValueError(f"Unsupported SHM protocol version: {version}")
        expected = cls.compute(n_cage, n_pins, num_slots)
        if (
            in_slot_stride != expected.in_slot_stride
            or out_slot_stride != expected.out_slot_stride
            or in_base_offset != expected.in_base_offset
            or out_base_offset != expected.out_base_offset
            or total_bytes != expected.total_bytes
        ):
            raise ValueError("SHM layout header mismatch between Host and Worker")
        if len(buf) < total_bytes:
            raise ValueError(f"SHM buffer truncated: {len(buf)} < {total_bytes}")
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
        sim_time: float,
        young_kpa: float,
        damping: float,
        gravity: float,
        pin_targets: np.ndarray,
        rigid_mat: np.ndarray,
        flags: int = 0,
    ) -> None:
        base = self.in_slot_offset(slot)
        struct.pack_into(
            IN_SLOT_HEADER_FMT,
            buf,
            base,
            int(seq),
            int(frame),
            int(param_rev),
            int(flags),
            float(sim_time),
            float(young_kpa),
            float(damping),
            float(gravity),
            0,
            0,
            0,
        )
        pin_off = base + IN_SLOT_HEADER_SIZE
        pin_view = np.ndarray((self.n_pins, 3), dtype="<f4", buffer=buf, offset=pin_off)
        pin_view[...] = np.asarray(pin_targets, dtype="<f4")

        mat_off = pin_off + self.n_pins * 3 * 4
        mat_view = np.ndarray((4, 4), dtype="<f4", buffer=buf, offset=mat_off)
        mat_view[...] = np.asarray(rigid_mat, dtype="<f4")

    def read_input_slot(self, buf: memoryview, slot: int) -> dict[str, Any]:
        base = self.in_slot_offset(slot)
        (
            seq,
            frame,
            param_rev,
            flags,
            sim_time,
            young_kpa,
            damping,
            gravity,
            _p0,
            _p1,
            _p2,
        ) = struct.unpack_from(IN_SLOT_HEADER_FMT, buf, base)
        pin_off = base + IN_SLOT_HEADER_SIZE
        pin_targets = np.ndarray((self.n_pins, 3), dtype="<f4", buffer=buf, offset=pin_off).copy()
        mat_off = pin_off + self.n_pins * 3 * 4
        rigid_mat = np.ndarray((4, 4), dtype="<f4", buffer=buf, offset=mat_off).copy()
        return {
            "seq": int(seq),
            "frame": int(frame),
            "param_rev": int(param_rev),
            "flags": int(flags),
            "sim_time": float(sim_time),
            "young_kpa": float(young_kpa),
            "damping": float(damping),
            "gravity": float(gravity),
            "pin_targets": pin_targets,
            "rigid_mat": rigid_mat,
        }

    def write_output_slot(
        self,
        buf: memoryview,
        slot: int,
        *,
        seq: int,
        frame: int,
        param_rev: int,
        min_j: float,
        worker_ms: float,
        max_disp_m: float,
        sim_time: float,
        cage_positions: np.ndarray,
        kin_cage_positions: np.ndarray,
        flags: int = 0,
    ) -> float:
        base = self.out_slot_offset(slot)
        cage_arr = np.ascontiguousarray(cage_positions, dtype="<f4")
        kin_arr = np.ascontiguousarray(kin_cage_positions, dtype="<f4")
        checksum = compute_array_checksum(cage_arr)

        pos_off = base + OUT_SLOT_HEADER_SIZE
        pos_view = np.ndarray((self.n_cage, 3), dtype="<f4", buffer=buf, offset=pos_off)
        pos_view[...] = cage_arr

        kin_off = pos_off + self.n_cage * 3 * 4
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
            float(min_j),
            float(worker_ms),
            float(max_disp_m),
            float(checksum),
            float(sim_time),
            0,
            0,
        )
        return checksum

    def read_output_slot(self, buf: memoryview, slot: int) -> dict[str, Any]:
        base = self.out_slot_offset(slot)
        (
            seq,
            frame,
            param_rev,
            flags,
            min_j,
            worker_ms,
            max_disp_m,
            checksum,
            sim_time,
            _p0,
            _p1,
        ) = struct.unpack_from(OUT_SLOT_HEADER_FMT, buf, base)
        pos_off = base + OUT_SLOT_HEADER_SIZE
        cage_positions = np.ndarray((self.n_cage, 3), dtype="<f4", buffer=buf, offset=pos_off).copy()
        kin_off = pos_off + self.n_cage * 3 * 4
        kin_cage_positions = np.ndarray((self.n_cage, 3), dtype="<f4", buffer=buf, offset=kin_off).copy()
        return {
            "seq": int(seq),
            "frame": int(frame),
            "param_rev": int(param_rev),
            "flags": int(flags),
            "min_j": float(min_j),
            "worker_ms": float(worker_ms),
            "max_disp_m": float(max_disp_m),
            "checksum": float(checksum),
            "sim_time": float(sim_time),
            "cage_positions": cage_positions,
            "kin_cage_positions": kin_cage_positions,
        }


class MockSoftBodySolver:
    """Fast pure-NumPy damped harmonic oscillator stand-in for a soft-body tet cage.

    Produces physically plausible, non-zero soft-body secondary motion (gravity sag +
    inertial lag driven by animated pin acceleration + kPa/damping response) in NeDO
    Y-up coordinates so Spike C1 validates real non-zero deformation round-trips.
    """

    def __init__(self, n_cage: int, n_pins: int, rest_cage: np.ndarray | None = None) -> None:
        self.n_cage = int(n_cage)
        self.n_pins = int(n_pins)
        if rest_cage is not None:
            self.rest_cage = np.ascontiguousarray(rest_cage, dtype=np.float32)
        else:
            # Deterministic synthetic cage coordinates if INIT omitted explicit rest coords
            rng = np.random.default_rng(7070)
            self.rest_cage = rng.uniform(-0.08, 0.08, size=(self.n_cage, 3)).astype(np.float32)

        # Free-vertex softness weights (pins = 0.0, interior/apex vertices ramp up to 1.0)
        self.free_weight = np.ones((self.n_cage, 1), dtype=np.float32)
        pin_count = min(self.n_pins, self.n_cage)
        self.free_weight[:pin_count] = 0.0
        if self.n_cage > pin_count:
            ramp = np.linspace(0.25, 1.0, self.n_cage - pin_count, dtype=np.float32)[:, None]
            self.free_weight[pin_count:] = ramp

        self.young_kpa = 5.0
        self.damping = 0.35
        self.tissue_preset = "ANATOMICAL_LAYERED"
        self.param_rev = 0

        self.disp = np.zeros((self.n_cage, 3), dtype=np.float32)
        self.vel = np.zeros((self.n_cage, 3), dtype=np.float32)
        self.prev_pin_center: np.ndarray | None = None
        self.prev_pin_vel = np.zeros(3, dtype=np.float32)
        self.prev_sim_time: float | None = None

    def set_params(self, *, young_kpa: float, damping: float, tissue_preset: str, param_rev: int) -> None:
        self.young_kpa = max(0.5, float(young_kpa))
        self.damping = float(np.clip(damping, 0.0, 0.99))
        self.tissue_preset = str(tissue_preset)
        self.param_rev = int(param_rev)

    def reset(self) -> None:
        self.disp.fill(0.0)
        self.vel.fill(0.0)
        self.prev_pin_center = None
        self.prev_pin_vel.fill(0.0)
        self.prev_sim_time = None

    def step(
        self,
        *,
        pin_targets: np.ndarray,
        rigid_mat: np.ndarray,
        sim_time: float,
        gravity: float = -9.81,
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Advance mock soft-body cage one frame in NeDO Y-up space.

        Returns `(cage_sim, cage_kin, min_j, max_disp_m)`.
        """
        rot = rigid_mat[:3, :3]
        trans = rigid_mat[:3, 3]
        cage_kin = (self.rest_cage @ rot.T) + trans[None, :]

        pin_center = np.mean(pin_targets, axis=0)
        if self.prev_sim_time is None or sim_time <= self.prev_sim_time:
            dt = 1.0 / 30.0
            pin_acc = np.zeros(3, dtype=np.float32)
            self.prev_pin_vel.fill(0.0)
        else:
            dt = float(np.clip(sim_time - self.prev_sim_time, 1.0 / 240.0, 1.0 / 15.0))
            assert self.prev_pin_center is not None
            pin_vel = (pin_center - self.prev_pin_center) / dt
            pin_acc = np.clip((pin_vel - self.prev_pin_vel) / dt, -40.0, 40.0)
            self.prev_pin_vel = pin_vel.astype(np.float32)

        self.prev_pin_center = pin_center.astype(np.float32)
        self.prev_sim_time = float(sim_time)

        # Effective spring frequency from kPa + subtle phase modulation by vertex index
        k_stiff = np.float32(180.0 * (self.young_kpa / 5.0))
        damp_rate = np.float32(4.0 + 18.0 * self.damping)
        preset_gain = np.float32(
            1.15 if self.tissue_preset == "NATURAL_SOFT" else (0.85 if self.tissue_preset == "ATHLETIC_FIRM" else 1.0)
        )

        # Gravity along NeDO -Y plus inertial reaction to chest pin acceleration
        ext_acc = np.array([0.0, float(gravity) * 0.25, 0.0], dtype=np.float32) - 0.55 * pin_acc
        # Add subtle deterministic secondary ripple so every frame has measurable dynamic motion
        phase = np.float32(sim_time * 9.0)
        ext_acc[1] += np.float32(1.2 * np.sin(phase))
        ext_acc[2] += np.float32(0.8 * np.cos(phase * 0.7))

        # Semi-implicit Euler substeps (4 substeps for unconditional stability)
        n_sub = 4
        h = np.float32(dt / n_sub)
        decay = np.float32(np.exp(-float(damp_rate) * float(h)))
        for _ in range(n_sub):
            acc = (ext_acc[None, :] * preset_gain - k_stiff * self.disp) * self.free_weight
            self.vel = (self.vel + h * acc) * decay
            self.disp = self.disp + h * self.vel
            # Keep displacement realistic (<= 2.5 cm)
            np.clip(self.disp, -0.025, 0.025, out=self.disp)

        cage_sim = (cage_kin + self.disp).astype(np.float32, copy=False)
        max_disp_m = float(np.max(np.linalg.norm(self.disp, axis=1)))
        min_j = float(max(0.55, 1.0 - max_disp_m * 6.0))
        return cage_sim, cage_kin.astype(np.float32, copy=False), min_j, max_disp_m


class MockPhysicsWorker:
    """Event-driven TCP JSONL + double-buffered SharedMemory worker."""

    def __init__(self, *, host: str, port: int, token: str, shm_name: str, sim_sleep_ms: float = 0.0) -> None:
        self.host = host
        self.port = int(port)
        self.token = token
        self.shm_name = shm_name
        self.sim_sleep_ms = max(0.0, float(sim_sleep_ms))

        self.sock: socket.socket | None = None
        self.shm: shared_memory.SharedMemory | None = None
        self.layout: LivePreviewShmLayout | None = None
        self.solver: MockSoftBodySolver | None = None

        self.state = "IDLE"
        self.out_slot_free = [True, True]
        self.next_out_slot = 0
        self.pending_pose: dict[str, Any] | None = None
        self.recv_buf = bytearray()

    def _send_json(self, payload: dict[str, Any]) -> None:
        assert self.sock is not None
        raw = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        self.sock.sendall(raw)

    def _acquire_free_out_slot(self) -> int | None:
        for offset in range(NUM_SLOTS):
            idx = (self.next_out_slot + offset) % NUM_SLOTS
            if self.out_slot_free[idx]:
                self.next_out_slot = (idx + 1) % NUM_SLOTS
                return idx
        return None

    def _process_pose(self, pose_data: dict[str, Any], released_in_slot: int) -> None:
        assert self.shm is not None and self.layout is not None and self.solver is not None
        out_slot = self._acquire_free_out_slot()
        if out_slot is None:
            # Both output slots are currently held/unread by host: hold newest pose until
            # host sends RELEASE_OUT (overwrite older uncomputed pose, never spinlock).
            self.pending_pose = pose_data
            self._send_json({"type": "RELEASE_IN", "in_slot": released_in_slot})
            return

        t0 = time.perf_counter()
        if self.sim_sleep_ms > 0.0:
            time.sleep(self.sim_sleep_ms / 1000.0)
        cage_sim, cage_kin, min_j, max_disp_m = self.solver.step(
            pin_targets=pose_data["pin_targets"],
            rigid_mat=pose_data["rigid_mat"],
            sim_time=pose_data["sim_time"],
            gravity=pose_data["gravity"],
        )
        worker_ms = (time.perf_counter() - t0) * 1000.0

        checksum = self.layout.write_output_slot(
            self.shm.buf,
            out_slot,
            seq=pose_data["seq"],
            frame=pose_data["frame"],
            param_rev=self.solver.param_rev,
            min_j=min_j,
            worker_ms=worker_ms,
            max_disp_m=max_disp_m,
            sim_time=pose_data["sim_time"],
            cage_positions=cage_sim,
            kin_cage_positions=cage_kin,
        )
        self.out_slot_free[out_slot] = False
        msg: dict[str, Any] = {
            "type": "FRAME_READY",
            "seq": pose_data["seq"],
            "frame": pose_data["frame"],
            "out_slot": out_slot,
            "param_rev": self.solver.param_rev,
            "worker_ms": round(worker_ms, 4),
            "min_j": round(min_j, 5),
            "max_disp_m": round(max_disp_m, 6),
            "checksum": checksum,
        }
        if released_in_slot >= 0:
            msg["released_in_slot"] = released_in_slot
        self._send_json(msg)

    def _handle_message(self, msg: dict[str, Any]) -> bool:
        mtype = msg.get("type")
        if mtype == "INIT":
            self.shm = open_shared_memory(name=self.shm_name, create=False, track=False)
            self.layout = LivePreviewShmLayout.read_and_validate_global_header(self.shm.buf)
            self.solver = MockSoftBodySolver(self.layout.n_cage, self.layout.n_pins)
            self.solver.set_params(
                young_kpa=float(msg.get("young_kpa", 5.0)),
                damping=float(msg.get("damping", 0.35)),
                tissue_preset=str(msg.get("tissue_preset", "ANATOMICAL_LAYERED")),
                param_rev=int(msg.get("param_rev", 0)),
            )
            self.state = "READY"
            self._send_json(
                {
                    "type": "INIT_ACK",
                    "ok": True,
                    "n_cage": self.layout.n_cage,
                    "n_pins": self.layout.n_pins,
                    "shm_bytes": self.layout.total_bytes,
                }
            )
            return True

        if mtype == "START":
            self.state = "RUNNING"
            self._send_json({"type": "STATE", "state": self.state})
            return True

        if mtype == "PAUSE":
            self.state = "PAUSED"
            self._send_json({"type": "STATE", "state": self.state})
            return True

        if mtype == "RESET":
            if self.solver is not None:
                self.solver.reset()
            self.pending_pose = None
            self._send_json({"type": "RESET_ACK", "ok": True})
            return True

        if mtype == "PARAMS":
            if self.solver is not None:
                self.solver.set_params(
                    young_kpa=float(msg.get("young_kpa", self.solver.young_kpa)),
                    damping=float(msg.get("damping", self.solver.damping)),
                    tissue_preset=str(msg.get("tissue_preset", self.solver.tissue_preset)),
                    param_rev=int(msg.get("param_rev", self.solver.param_rev + 1)),
                )
            self._send_json(
                {
                    "type": "PARAMS_ACK",
                    "param_rev": self.solver.param_rev if self.solver is not None else 0,
                }
            )
            return True

        if mtype == "POSE":
            assert self.shm is not None and self.layout is not None and self.solver is not None
            in_slot = int(msg["in_slot"])
            expected_seq = int(msg["seq"])
            pose_data = self.layout.read_input_slot(self.shm.buf, in_slot)
            if pose_data["seq"] != expected_seq:
                self._send_json(
                    {
                        "type": "ERROR",
                        "reason": f"Input slot {in_slot} seq mismatch: {pose_data['seq']} != {expected_seq}",
                    }
                )
                return False
            if self.state == "RUNNING":
                self._process_pose(pose_data, released_in_slot=in_slot)
            else:
                self._send_json({"type": "RELEASE_IN", "in_slot": in_slot})
            return True

        if mtype == "RELEASE_OUT":
            out_slot = int(msg["out_slot"])
            if 0 <= out_slot < NUM_SLOTS:
                self.out_slot_free[out_slot] = True
            if self.pending_pose is not None and self.state == "RUNNING":
                pending = self.pending_pose
                self.pending_pose = None
                self._process_pose(pending, released_in_slot=-1)
            return True

        if mtype == "CRASH_NOW":
            # Deliberate abrupt process crash for Spike C1 crash-recovery safety verification.
            os._exit(137)

        if mtype == "STOP":
            self.state = "STOPPING"
            self._send_json({"type": "STOP_ACK", "ok": True})
            return False

        self._send_json({"type": "ERROR", "reason": f"Unknown command: {mtype!r}"})
        return True

    def run(self) -> int:
        sel = selectors.DefaultSelector()
        try:
            sock = socket.create_connection((self.host, self.port), timeout=10.0)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.sock = sock
            self._send_json(
                {
                    "type": "HELLO",
                    "token": self.token,
                    "pid": os.getpid(),
                    "python_version": sys.version.split()[0],
                    "python_major_minor": f"{sys.version_info.major}.{sys.version_info.minor}",
                    "executable": sys.executable,
                    "numpy_version": np.__version__,
                }
            )
            sock.setblocking(False)
            sel.register(sock, selectors.EVENT_READ)

            running = True
            while running:
                events = sel.select(timeout=1.0)
                if not events:
                    continue
                try:
                    chunk = sock.recv(65536)
                except BlockingIOError:
                    continue
                except (ConnectionResetError, BrokenPipeError, OSError):
                    break
                if not chunk:
                    break
                self.recv_buf.extend(chunk)
                while True:
                    nl = self.recv_buf.find(b"\n")
                    if nl < 0:
                        break
                    line = bytes(self.recv_buf[:nl]).decode("utf-8").strip()
                    del self.recv_buf[: nl + 1]
                    if not line:
                        continue
                    msg = json.loads(line)
                    if not self._handle_message(msg):
                        running = False
                        break
            return 0
        finally:
            try:
                sel.close()
            except Exception:
                pass
            if self.shm is not None:
                try:
                    self.shm.close()
                except Exception:
                    pass
                self.shm = None
            if self.sock is not None:
                try:
                    self.sock.close()
                except Exception:
                    pass
                self.sock = None


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Spike C1 mock physics worker.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--token", required=True)
    parser.add_argument("--shm-name", required=True)
    parser.add_argument("--sim-sleep-ms", type=float, default=0.0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    worker = MockPhysicsWorker(
        host=args.host,
        port=args.port,
        token=args.token,
        shm_name=args.shm_name,
        sim_sleep_ms=args.sim_sleep_ms,
    )
    return worker.run()


if __name__ == "__main__":
    raise SystemExit(main())
