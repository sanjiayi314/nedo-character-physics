# SPDX-License-Identifier: Apache-2.0
"""Boundary adapters and resident dispatches for two known CPU energy wrappers.

Only host-provided ordered CPU snapshots cross the substep boundary. Arithmetic
inside the native solve stays on its existing in-order queue. No device is loaded
or selected by importing this module, and it does not run the CPU gradient.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np


_I4 = np.dtype("<i4")
_I8 = np.dtype("<i8")
_F4 = np.dtype("<f4")
_BOOL = np.dtype("bool")
_SOURCE_SHA256 = "7660dde8f37200af8c375f88175c1b2bc82309c561894aec065f49c0c32a34d0"
GRAVITY_KERNEL = "force_cage_gravity221"
COMPLIANT_PIN_KERNEL = "force_compliant_pins221"


def source_bytes() -> bytes:
    raw = Path(__file__).with_name("force_amendments_221.cl").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != _SOURCE_SHA256:
        raise ValueError("Changed native compliant-pin/gravity source")
    return raw


def _cpu(value, name) -> np.ndarray:
    if isinstance(value, np.ndarray):
        return value
    device = getattr(value, "device", None)
    if getattr(device, "type", None) != "cpu" or not callable(getattr(value, "detach", None)):
        raise ValueError(f"{name} requires an explicit CPU array")
    return value.detach().numpy()


def _typed(a, dtype, shape, name, *, finite=False) -> np.ndarray:
    if (not isinstance(a, np.ndarray) or a.dtype != dtype or a.shape != shape
            or (finite and not np.isfinite(a).all())):
        raise ValueError(f"Invalid typed CPU {name}; expected {dtype} {shape}")
    return a


def _readonly(a, dtype=None) -> np.ndarray:
    out = np.array(a, dtype=dtype, copy=True, order="C")
    out.flags.writeable = False
    return out


def _validated_indices(a, lo, hi, label, *, host=False) -> np.ndarray:
    allowed = (_I4, _I8) if host else (_I4,)
    if (not isinstance(a, np.ndarray) or a.ndim != 1 or a.dtype not in allowed
            or (a.size and (a.min() < lo or a.max() >= hi or np.unique(a).size != a.size))):
        raise ValueError(f"{label} requires disjoint {lo}..{hi - 1} model IDs")
    return a


@dataclass(frozen=True)
class ForceAmendmentSpec:
    n: int
    nc: int
    hard_pinned: np.ndarray
    gravity_ids: np.ndarray
    gravity_force_y: np.ndarray
    pin_ids: np.ndarray

    @classmethod
    def from_wrappers(cls, n, nc, pinned, *, soft_gravity=None, compliant_pins=None):
        """Preserve the real ordered CPU wrapper arrays; never infer from settings.

        The caller is responsible for recognizing the exact wrapper types/order.
        The gravity force is already formed by the CPU setup's two FP32
        multiplies from cage multiplier, vertex mass, and gravity. The spring
        target/weight fields are *not* static; their next boundary snapshot must
        come from the real wrapper after its before-step updates.
        """
        cls._mesh_size(n, nc)
        pin_mask = _typed(_cpu(pinned, "hard pin mask"), _BOOL, (n,), "hard pin mask")
        gi, gy, pi = np.empty(0, dtype=_I4), np.empty(0, dtype=_F4), np.empty(0, dtype=_I4)
        if soft_gravity is not None:
            gi = _validated_indices(_cpu(soft_gravity.free_indices, "cage gravity IDs"),
                                    nc, n, "cage gravity", host=True)
            gy = _typed(_cpu(soft_gravity.comp_force_y, "cage gravity force"),
                        _F4, (gi.size,), "cage gravity force", finite=True)
        if compliant_pins is not None:
            pi = _validated_indices(_cpu(compliant_pins.indices, "compliant pin IDs"),
                                    0, nc, "compliant pins", host=True)
        # Range/uniqueness is checked in the incoming int64 representation before
        # its i32 device encoding. Preserve unsorted original-to-Morton row order.
        return cls(n, nc, _readonly(pin_mask), _readonly(gi, _I4), _readonly(gy),
                   _readonly(pi, _I4)).validate()

    @staticmethod
    def _mesh_size(n, nc):
        if type(n) is not int or type(nc) is not int or not (0 < n <= 32768 and 0 <= nc <= n):
            raise ValueError("Force amendment geometry outside native model limits")

    def validate(self):
        self._mesh_size(self.n, self.nc)
        pins = _typed(self.hard_pinned, _BOOL, (self.n,), "hard pin mask")
        gi = _validated_indices(self.gravity_ids, self.nc, self.n, "cage gravity")
        pi = _validated_indices(self.pin_ids, 0, self.nc, "compliant pins")
        _typed(self.gravity_force_y, _F4, (gi.size,), "cage gravity force", finite=True)
        if np.any(pins[gi]) or np.any(pins[pi]):
            raise ValueError("Force amendment cannot address a hard pin")
        return self


@dataclass(frozen=True)
class PinAmendmentBoundary:
    targets: np.ndarray
    axis_weights: np.ndarray

    @classmethod
    def from_wrapper(cls, wrapper):
        if wrapper is None:
            return None
        # Indices are epoch data. Targets and all three axis weights may
        # change each substep due to CPU source lerp/release. Read actual bytes,
        # including zeros; do not reconstruct either at device precision.
        ids = _cpu(wrapper.indices, "compliant pin IDs")
        if ids.ndim != 1 or ids.dtype not in (_I4, _I8):
            raise ValueError("Invalid CPU compliant pin row table")
        return cls(_readonly(_cpu(wrapper.targets, "compliant pin targets")),
                   _readonly(_cpu(wrapper.weights, "compliant pin axis weights"))).validate(ids.size)

    def validate(self, count):
        _typed(self.targets, _F4, (count, 3), "compliant pin targets", finite=True)
        w = _typed(self.axis_weights, _F4, (count, 3), "compliant pin axis weights", finite=True)
        if np.any(w < 0):
            raise ValueError("Compliant pin axis stiffness must be nonnegative")
        return self


class NativeForceAmendments:
    """Bound static arrays and staged dynamic inputs, no same-iteration reads.

    With the native force's shared fault word, the caller clears it in its
    existing begin and checks it at the existing output boundary. The own-word
    mode is for isolated probes; call check before labeling results.
    """

    def __init__(self, arena, scalar, spec: ForceAmendmentSpec, *, tag="force/amend/", fault=None):
        self.ar = arena
        self.s = spec.validate()
        self.ng, self.np = int(spec.gravity_ids.size), int(spec.pin_ids.size)
        self._started = False
        self._poisoned = False
        self._own_fault = fault is None and bool(self.ng or self.np)
        self.fault = fault
        if not (self.ng or self.np):
            return

        names = tuple(name for n, name in ((self.ng, GRAVITY_KERNEL), (self.np, COMPLIANT_PIN_KERNEL)) if n)
        self.ar.compile(source_bytes(), names)
        if self._own_fault:
            self.fault = arena.reserve(tag + "fault", 4)
            arena.write(self.fault, bytes(4))

        def upload(name, a):
            b = arena.reserve(tag + name, a.nbytes)
            arena.write(b, a.tobytes())
            return b

        if self.ng:
            self.gravity_ids = upload("gravity_ids", spec.gravity_ids)
            self.gravity_y = upload("compensation_y", spec.gravity_force_y)
        if self.np:
            self.pin_ids = upload("compliant_ids", spec.pin_ids)
            self.targets = arena.reserve(tag + "compliant_targets", self.np * 3 * _F4.itemsize)
            self.weights = arena.reserve(tag + "compliant_axis_weights", self.np * 3 * _F4.itemsize)

    def begin(self, pin_boundary: PinAmendmentBoundary | None = None):
        self._started = False
        if self._poisoned:
            raise RuntimeError("Discard failed native force amendment epoch")
        if pin_boundary is not None:
            if not isinstance(pin_boundary, PinAmendmentBoundary):
                raise ValueError("Expected checked native pin boundary")
            fs = pin_boundary.validate(self.np)
            if self.np:
                self.ar.write(self.targets, fs.targets.tobytes())
                self.ar.write(self.weights, fs.axis_weights.tobytes())
        elif self.np:
            raise ValueError("Missing native compliant-pin boundary")
        self._started = True

    def _require_boundary(self):
        if not self._started or self._poisoned:
            raise RuntimeError("Force amendments require a valid substep boundary")

    def gravity(self, gradient):
        if self.ng:
            self._require_boundary()
            self.ar.dispatch(GRAVITY_KERNEL, self.ng, self.gravity_ids, self.gravity_y,
                             gradient, self.fault)

    def compliant(self, positions, gradient):
        if self.np:
            self._require_boundary()
            self.ar.dispatch(COMPLIANT_PIN_KERNEL, self.np, self.pin_ids, self.targets,
                             self.weights, positions, gradient, self.fault)

    def check(self):
        self._started = False
        if self._own_fault and int.from_bytes(self.ar.read(self.fault), "little"):
            self._poisoned = True
            raise FloatingPointError("Nonfinite native compliant-pin or cage-gravity gradient")
