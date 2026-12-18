# SPDX-License-Identifier: Apache-2.0
"""Private NeDO stitch/attachment force stage for a trusted OpenCL caller.

No OpenCL binding import or selection: the caller owns an already verified
in-order Arena. Ordinary disjoint endpoint seams retain the old dispatch.
For a general layout, use the specified Warp CPU ascending work-item order.
This does not predict an unspecified order of upstream parallel atomics.
"""
from __future__ import annotations

import ctypes as C
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import struct

import numpy as np

I = np.dtype("<i4")
F = np.dtype("<f4")
U = np.dtype("<u4")
MAX_VERTICES = 32768
MAX_WRITES = 1 << 20
KERNEL_SOURCE_SHA256 = "88dc7a71d4c17804fc601141e2ae770aee70810cca351a744763d2b035016403"
LEGACY_KERNEL = "stitch_grad_disjoint"
ORDERED_KERNEL = "stitch_grad_csr"


def kernel_source():
    p = Path(__file__).with_name("ordered_stitch.cl")
    raw = p.read_bytes()
    if hashlib.sha256(raw).hexdigest() != KERNEL_SOURCE_SHA256:
        raise ValueError("Unqualified OpenCL stitch source")
    return raw


def _indices(x, n, tail, label):
    a = np.asarray(x)
    if a.ndim != 1 + len(tail) or a.shape[1:] != tail or a.dtype.kind not in "iu":
        raise ValueError("Expected integral " + label)
    if a.size and (int(a.min()) < 0 or int(a.max()) >= n):
        raise ValueError("Out of range " + label)
    return np.ascontiguousarray(a, dtype=I)


def _pack(a, dtype):
    # Back from a bytes object: no caller can re-enable WRITEABLE on the plan.
    a = np.ascontiguousarray(a, dtype=dtype)
    return np.frombuffer(a.tobytes(), dtype=dtype).reshape(a.shape)


def _digest(n, arrays):
    h = hashlib.sha256(struct.pack("<I", n))
    for a in arrays:
        h.update(struct.pack("<II",a.ndim,a.size))
        h.update(struct.pack("<" + "I"*a.ndim,*a.shape))
        h.update(a.tobytes())
    return h.hexdigest()


def _legacy(rows, ratios, ids):
    return (not len(ids) and np.array_equal(rows[:,1], rows[:,2])
            and bool(np.all(ratios.view(U) == 0)) and np.unique(rows[:,:2]).size == 2*len(rows))


@dataclass(frozen=True)
class StitchPlan:
    n: int
    rows: np.ndarray
    ratios: np.ndarray
    attachment_ids: np.ndarray
    owners: np.ndarray
    offsets: np.ndarray
    slots: np.ndarray
    kind: str
    epoch_sha256: str
    shared_writer_vertices: int
    max_thread_writers: int

    def metrics(self):
        return {"stitch_backend_layout": self.kind, "stitch_rows": len(self.rows),
                "stitch_attachment_rows": len(self.attachment_ids), "stitch_owners": len(self.owners),
                "stitch_shared_writer_vertices": self.shared_writer_vertices,
                "stitch_layout_sha256": self.epoch_sha256}


def _writer_stats(slots, offsets):
    if len(offsets) == 1:
        return 0, 0
    row = slots >> 2
    mark = np.empty(len(slots),dtype=bool)
    mark[0] = True
    mark[1:] = row[:-1] != row[1:]
    mark[offsets[:-1]] = True
    n = np.add.reduceat(mark.astype(I),offsets[:-1])
    return int(np.count_nonzero(n > 1)), int(n.max())


def build_plan(n, rows, ratios, attachment_ids=None, *, allow_ordered=False):
    """Return frozen topology in existing model vertex and upstream row order.

    Accept raw int64 before narrowing; finite float32 ratios are not clamped.
    A trusted caller must opt in for attachment, nonzero ratio, repeated writer
    or general edge topology. Empty/no-op and existing fast path stay available.
    The new gather changes no pin mask, collision exclusions or active seam list.
    """
    if type(n) is not int or not 0 < n <= MAX_VERTICES or type(allow_ordered) is not bool:
        raise ValueError("Invalid stitch domain or trusted opt-in")
    raw_rows = np.asarray(rows)
    raw_ids = np.asarray(attachment_ids) if attachment_ids is not None else np.empty(0,dtype=I)
    if raw_rows.ndim and raw_ids.ndim and 3 * len(raw_rows) + len(raw_ids) > MAX_WRITES:
        raise ValueError("Stitch GPU slot budget exceeded")
    rows = _indices(raw_rows,n,(3,),"stitch indices (R,3)")
    ids = _indices(raw_ids,n,(),"attachment IDs (A,)")
    r = np.asarray(ratios)
    if r.shape != (len(rows),) or r.dtype != F or not np.isfinite(r).all():
        raise ValueError("Expected finite float32 stitch ratios (R,)")
    legacy = _legacy(rows,r,ids)
    if not legacy and not allow_ordered:
        raise ValueError("Ordered general stitch/attachments require explicit trusted opt-in")
    kind = "empty" if not len(rows) and not len(ids) else "legacy_disjoint" if legacy else "ordered_csr"
    # Encode position in the actual public Warp loop: row0: i,j,k,att; then
    # row1: i,j,k,att etc. Encode before stable owner sort, not after it.
    by_row = np.full((max(len(rows),len(ids)),4), -1,dtype=I)
    by_row[:len(rows),:3] = rows
    by_row[:len(ids),3] = ids
    flat = by_row.reshape(-1)
    slot = np.flatnonzero(flat >= 0)
    rank = slot[np.argsort(flat[slot],kind="stable")]
    owners, counts = np.unique(flat[rank],return_counts=True)
    offsets = np.r_[0,np.cumsum(counts,dtype=np.int64)]
    arrays = tuple(_pack(a,d) for a,d in zip((rows,r,ids,owners,offsets,rank),(I,F,I,I,I,I),strict=True))
    shared, writers = _writer_stats(arrays[-1],arrays[-2])
    return StitchPlan(n,*arrays,kind,_digest(n,arrays),shared,writers)


def _verify_plan(p):
    if type(p) is not StitchPlan or type(p.n) is not int or not 0 < p.n <= MAX_VERTICES:
        raise ValueError("Invalid compiled stitch plan")
    arrays = p.rows,p.ratios,p.attachment_ids,p.owners,p.offsets,p.slots
    if any(type(a) is not np.ndarray or a.dtype != dtype or a.flags.writeable or not a.flags.c_contiguous
           for a,dtype in zip(arrays,(I,F,I,I,I,I),strict=True)):
        raise ValueError("Use a frozen typed stitch plan")
    rows,r,ids,owners,off,slots = arrays
    if (rows.ndim != 2 or rows.shape[1] != 3 or ids.ndim != 1 or r.shape != (len(rows),)
        or owners.ndim != 1 or off.shape != (len(owners)+1,) or slots.shape != (3*len(rows)+len(ids),)
        or len(slots)>MAX_WRITES or not np.isfinite(r).all()):
        raise ValueError("Invalid stitch shape or capacity")
    for a in (rows,ids,owners):
        if a.size and (int(a.min()) < 0 or int(a.max()) >= p.n):
            raise ValueError("Invalid vertex in frozen stitch plan")
    if (off[0] != 0 or off[-1] != len(slots) or np.any(np.diff(off)<=0)
        or np.any(np.diff(owners)<=0) or np.any(slots<0)):
        raise ValueError("Invalid stitch CSR offsets/owners/encoding")
    if len(slots):
        membership = np.repeat(owners,np.diff(off))
        source_row, sub = slots >> 2, slots & 3
        which = sub != 3
        if np.any(source_row[which] >= len(rows)) or np.any(source_row[~which] >= len(ids)):
            raise ValueError("Incompatible stitch encoded row")
        if (np.any(membership[which] != rows[source_row[which],sub[which]])
            or np.any(membership[~which] != ids[source_row[~which]])
            or np.any((membership[:-1]==membership[1:]) & (np.diff(slots)<=0))):
            raise ValueError("Stitch writing order or ownership violated")
    kind = "empty" if not len(slots) else "legacy_disjoint" if _legacy(rows,r,ids) else "ordered_csr"
    if (p.kind!=kind or p.epoch_sha256!=_digest(p.n,arrays)
        or (p.shared_writer_vertices,p.max_thread_writers)!=_writer_stats(slots,off)):
        raise ValueError("Stitch plan identity changed")


def _ks(raw):
    try:
        k = float(raw)
    except (TypeError,ValueError,OverflowError) as trouble:
        raise ValueError("Invalid scalar stitch stiffness") from trouble
    if isinstance(raw,(bool,np.bool_)) or not (0 <= k <= float(np.finfo(F).max)) or not math.isfinite(k):
        raise ValueError("Stitch stiffness must be finite nonnegative FP32-representable")
    return k


class StitchStage:
    """Only one upload for dynamic attachment targets at each substep boundary.

    Only position and existing gradient enter the timed resident dispatch.
    They may not alias. A failed/missing begin invalidates prior target data;
    discard the epoch on exception exactly as for other native force stages.
    """
    def __init__(self, arena, scalar, plan, *, stiffness, attachment_stiffness, prefix="stitch/"):
        _verify_plan(plan)
        self.ks = _ks(stiffness)
        self.ka = _ks(attachment_stiffness)
        self.arena = arena
        self.scalar = scalar
        self.plan = plan
        self.prefix = prefix
        self._ready = not len(plan.attachment_ids)
        self.target_uploads = 0
        if plan.kind == "empty":
            return
        name = LEGACY_KERNEL if plan.kind == "legacy_disjoint" else ORDERED_KERNEL
        arena.compile(kernel_source(),(name,))
        self.rows = self._constant("rows",plan.rows)
        self.ratios = self._constant("ratios",plan.ratios)
        if plan.kind == "ordered_csr":
            self.ids = self._constant("ids",plan.attachment_ids)
            self.targets = arena.reserve(prefix+"targets",max(4,12*len(plan.attachment_ids)))
            if not len(plan.attachment_ids):
                arena.write(self.targets,bytes(4))
            self.owners = self._constant("owners",plan.owners)
            self.offsets = self._constant("offsets",plan.offsets)
            self.slots = self._constant("slots",plan.slots)

    def _constant(self,k,arr):
        raw = arr.tobytes() or bytes(4)
        buf = self.arena.reserve(self.prefix+k,len(raw))
        self.arena.write(buf,raw)
        return buf

    def begin(self, attachment_targets=None):
        self._ready = False
        n = len(self.plan.attachment_ids)
        if attachment_targets is None:
            if n:
                raise ValueError("An active StitchEnergy attachment needs current body targets every substep")
        else:
            a = np.asarray(attachment_targets)
            if a.shape != (n,3) or a.dtype != F or not np.isfinite(a).all():
                raise ValueError("Expected finite float32 current stitch attachment targets (A,3)")
            if n:
                self.arena.write(self.targets,np.ascontiguousarray(a).tobytes())
                self.target_uploads += 1
        self._ready = True

    def end(self):
        # Optional explicit epoch boundary fence: repeated calls inside the
        # same resident loop are valid, but a subsequent substep must begin.
        self._ready = not len(self.plan.attachment_ids)

    def dispatch(self,position,gradient):
        p = self.plan
        if not self._ready:
            raise RuntimeError("StitchForce boundary targets have not been prepared")
        if p.kind=="empty":
            return gradient
        if position is gradient or position.size != 12*p.n or gradient.size != 12*p.n:
            raise ValueError("Distinct typed xyz position and additive gradient buffers required")
        f = self.scalar(C.c_float,self.ks)
        if p.kind=="legacy_disjoint":
            n = len(p.rows)
            self.arena.dispatch(LEGACY_KERNEL,n,position,gradient,self.rows,self.ratios,self.scalar(C.c_int32,n),f)
        else:
            n = len(p.owners)
            self.arena.dispatch(ORDERED_KERNEL,n,position,gradient,self.rows,self.ratios,self.ids,self.targets,
                                self.owners,self.offsets,self.slots,self.scalar(C.c_int32,n),
                                f,self.scalar(C.c_float,self.ka))
        return gradient
