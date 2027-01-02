# SPDX-License-Identifier: Apache-2.0
"""Host-only plan for a persistent in-order broad-phase catalog in one Arena.

No ICD, Warp or CUDA import. The consumer supplies the existing Arena and
Scalar from its owner thread. All flight queues and memory stay with that Arena.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import ctypes as C
import hashlib
import math
from pathlib import Path
import re
import struct
import sys
from types import MappingProxyType

import numpy as np


LEGACY_PAIR_CAPACITY = 524288
MAX_PAIR_CAPACITY = 2097152
MAX_STAGE_BYTES = 512 << 20
I32_MAX = (1 << 31) - 1
UNZIP_LANES = 8192
KERNEL_NAMES = ("bp_gate", "bp_bounds", "bp_count_rows", "bp_prefix_guard", "bp_scatter", "bp_unzip_checked",
                "bp_csr_zero_deg", "bp_csr_count_deg", "bp_csr_prefix", "bp_csr_scatter", "bp_csr_sort",
                "bp_component_bounds", "bp_count_rows_component")
_CORE_SHA = "42424ce7b77aa2f4b3146f510bfda8a7388c8dbbb6d95bab5ce7cfeec313080d"
_UNZIP_SHA = "494b9258a2ceca812320f6becaead0e14df2835f2091320f13c272f12fe40704"
HERE = Path(__file__).resolve().parent
I32, U32 = np.dtype("<i4"), np.dtype("<u4")
_STATIC = ("faces", "edges", "surface", "excluded_vt", "excluded_ee")
_PUBLIC = ("reference", "face_boxes", "edge_boxes", "vt_pairs", "ee_pairs",
           "v_ids", "f_ids", "e_a", "e_b", "counts", "fault",
           "vt_csr_off", "vt_csr_slots", "ee_csr_off", "ee_csr_slots")


_COMP_STATIC=("component_offsets","component_members","vertex_group","face_group","edge_group",
              "face_tile_group","edge_tile_group")

def source_bytes() -> bytes:
    """Exact previously verified five-kernel source followed by checked unzip."""
    data = []
    for name, want in (("ordered_broadphase.cl", _CORE_SHA), ("resident_catalog_unzip.cl", _UNZIP_SHA)):
        raw = (HERE / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != want:
            raise ValueError(f"Unqualified broad-phase kernel source: {name}")
        data.append(raw)
    return b"\n".join(data)


def _tile(n: int) -> int:
    return (n + 31) // 32


def _in_bounds_int(value, name: str, low: int, high: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    v = int(value)
    if not low <= v <= high:
        raise ValueError(f"{name}: {v} is outside [{low}, {high}]")
    return v


def _layout(n, nf, ne, ns, cv, ce) -> dict[str, int]:
    ft, et = _tile(nf), _tile(ne)
    slots = dict(
        faces=nf * 3, edges=ne * 2, surface=ns, excluded_vt=ns * ft, excluded_ee=ne * et,
        reference=n * 3, face_boxes=nf * 6, edge_boxes=ne * 6, face_tiles=ft * 6, edge_tiles=et * 6,
        mask_vt=ns * ft, mask_ee=ne * et, row_vt=ns, row_ee=ne, offset_vt=ns + 1, offset_ee=ne + 1,
        vt_pairs=cv * 2, ee_pairs=ce * 2, v_ids=cv, f_ids=cv, e_a=ce, e_b=ce,
        vt_csr_deg=n, ee_csr_deg=n, vt_csr_off=n + 1, ee_csr_off=n + 1,
        vt_csr_slots=cv * 4, ee_csr_slots=ce * 4,
        init_request=1, gate=1, candidate_counts=2, counts=2, fault=3,
    )
    # OpenCL disallows zero-byte cl_mem. A dummy word is never dereferenced by
    # a primitive when the corresponding logical shape is empty.
    return {name: 4 * max(1, words) for name, words in slots.items()}


def _shape_budget(n, nf, ne, ns, cv, ce, budget) -> dict[str, int]:
    if not (0 <= ns <= n and 0 <= nf <= I32_MAX and 0 <= ne < I32_MAX):
        raise ValueError("Broad-phase dimensions or launch IDs exceed int32")
    if ns * nf > I32_MAX or ne * (ne - 1) // 2 > I32_MAX:
        raise ValueError("Theoretical broad-phase prefix exceeds signed int32")
    want = _layout(n, nf, ne, ns, cv, ce)
    if sum(want.values()) > budget:
        raise ValueError(f"Broad-phase needs {sum(want.values())} B; budget is {budget} B")
    return want


def _arr(value, name: str, shape, dt):
    if (not isinstance(value, np.ndarray) or value.dtype.str != dt.str
            or value.shape != shape or not value.flags.c_contiguous):
        raise ValueError(f"{name} needs C-packed {dt.str}{shape}")
    return value


def _rows(value, name, arity):
    if not isinstance(value, np.ndarray) or value.ndim != 2:
        raise ValueError(f"{name} needs a packed rank-2 array")
    return _arr(value, name, (len(value), arity), I32)


def _surface(value):
    if not isinstance(value, np.ndarray) or value.ndim != 1:
        raise ValueError("surface needs a packed rank-1 array")
    return _arr(value, "surface", (len(value),), I32)


def _freeze(a):
    # Byte-backed view: immutable even when another caller keeps the input array.
    return np.frombuffer(a.tobytes(order="C"), dtype=a.dtype).reshape(a.shape)


def _validate_indices(a, name, n):
    if a.size and (int(a.min()) < 0 or int(a.max()) >= n):
        raise ValueError(f"{name} references an out-of-range vertex")


def _validate_mask(a, name, rows, cols):
    a = _arr(a, name, (rows, _tile(cols)), U32)
    if cols % 32 and rows and np.any(a[:, -1] & np.uint32(0xffffffff ^ ((1 << (cols % 32)) - 1))):
        raise ValueError(f"{name} sets bits outside logical primitive count")
    return a


def _keys(keys, name, rows, cols):
    if not isinstance(keys, np.ndarray) or keys.ndim != 1 or keys.dtype.kind not in "iu":
        raise ValueError(f"{name} needs sorted int keys")
    if len(keys) and (not rows or not cols or int(keys[0]) < 0 or int(keys[-1]) >= rows * cols
                      or np.any(keys[:-1] >= keys[1:])):
        raise ValueError(f"{name} keys must be strictly ordered, unique and in range")
    if not len(keys):
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    # The end check is before narrowing or division. The packed bound is <2^63.
    return np.divmod(keys.astype(np.int64, copy=False), cols)


def _pack(rows, cols, r, j):
    out = np.zeros((rows, _tile(cols)), dtype=U32)
    if len(j):
        np.bitwise_or.at(out, (r, j // 32), np.left_shift(np.uint32(1), (j % 32).astype(U32)))
    return out


def _component_tables(n,faces,edges):
    """Stable connected groups; IDs never determine whether contact is enabled."""
    parent=np.arange(n,dtype=np.int64)
    size=np.ones(n,dtype=np.int64)
    def root(a):
        while a!=parent[a]:
            parent[a]=parent[parent[a]]
            a=int(parent[a])
        return a
    def join(a,b):
        a,b=root(int(a)),root(int(b))
        if a==b:return
        if size[a]<size[b]:a,b=b,a
        parent[b]=a
        size[a]+=size[b]
    for a,b in edges: join(a,b)
    # Include all face adjacency even if an edge list is incomplete.
    for a,b,c in faces: join(a,b);join(a,c)
    _,groups=np.unique(np.fromiter((root(i) for i in range(n)),dtype=np.int64,count=n),return_inverse=True)
    groups=groups.astype(I32)
    nf=groups[faces[:,0]]; ne=groups[edges[:,0]]
    def tile_groups(ids):
        if not len(ids):return np.empty(0,dtype=I32)
        starts=np.arange(0,len(ids),32,dtype=np.int64)
        a=np.minimum.reduceat(ids,starts);b=np.maximum.reduceat(ids,starts)
        return np.where(a==b,a,-1).astype(I32)
    offsets=np.r_[0,np.cumsum(np.bincount(groups))].astype(I32)
    members=np.argsort(groups,kind="stable").astype(I32)
    return MappingProxyType({name:_freeze(a) for name,a in zip(_COMP_STATIC,
        (offsets,members,groups,nf,ne,tile_groups(nf),tile_groups(ne)),strict=True)})


@dataclass(frozen=True, slots=True)
class BroadSpec:
    """One collision epoch in global solver IDs and old original filter order."""

    nverts: int
    faces: np.ndarray
    edges: np.ndarray
    surface: np.ndarray
    excluded_vt: np.ndarray
    excluded_ee: np.ndarray
    margin: float
    vt_capacity: int = LEGACY_PAIR_CAPACITY
    ee_capacity: int = LEGACY_PAIR_CAPACITY
    memory_budget: int = MAX_STAGE_BYTES
    component_filter: bool = False
    _components: object = field(init=False,repr=False,compare=False,default=None)

    def __post_init__(self):
        if sys.byteorder != "little":
            raise ValueError("Broad-phase device ABI is little endian")
        n = _in_bounds_int(self.nverts, "nverts", 1, I32_MAX)
        cv = _in_bounds_int(self.vt_capacity, "vt_capacity", 0, MAX_PAIR_CAPACITY)
        ce = _in_bounds_int(self.ee_capacity, "ee_capacity", 0, MAX_PAIR_CAPACITY)
        budget = _in_bounds_int(self.memory_budget, "memory_budget", 1, MAX_STAGE_BYTES)
        face, edge, vs = _rows(self.faces, "faces", 3), _rows(self.edges, "edges", 2), _surface(self.surface)
        ns, nf, ne = len(vs), len(face), len(edge)
        _shape_budget(n, nf, ne, ns, cv, ce, budget)
        for a, label in ((face, "faces"), (edge, "edges"), (vs, "surface")):
            _validate_indices(a, label, n)
        if len(vs) > 1 and np.any(vs[:-1] >= vs[1:]):
            raise ValueError("surface IDs must be strictly increasing")
        vmask = _validate_mask(self.excluded_vt, "excluded_vt", ns, nf)
        emask = _validate_mask(self.excluded_ee, "excluded_ee", ne, ne)
        if isinstance(self.margin, (bool, np.bool_)) or not isinstance(self.margin, (int, float, np.integer, np.floating)):
            raise ValueError("margin must be the original positive FP32 broad threshold")
        m = float(self.margin)
        if not math.isfinite(m) or not 0.0 < m <= float(np.finfo(np.float32).max):
            raise ValueError("margin must be a positive finite FP32 value")
        m = struct.unpack("<f", struct.pack("<f", m))[0]
        if m == 0.0:
            raise ValueError("FP32 margin underflowed")
        if type(self.component_filter) is not bool:
            raise ValueError("component_filter must be boolean")
        if self.component_filter:
            # Bound worst-case topology tables before building them.
            aux_max=4*(3*n+2+nf+ne+_tile(nf)+_tile(ne)+6*n+ns+ne+8)
            if sum(_layout(n,nf,ne,ns,cv,ce).values())+aux_max>budget:
                raise ValueError("Component hierarchy exceeds bounded broad-phase memory")
            object.__setattr__(self,"_components",_component_tables(n,face,edge))
        for name, value in zip(_STATIC, (face, edge, vs, vmask, emask), strict=True):
            object.__setattr__(self, name, _freeze(value))
        for name, value in (("nverts", n), ("vt_capacity", cv), ("ee_capacity", ce), ("memory_budget", budget), ("margin", m)):
            object.__setattr__(self, name, value)

    @property
    def nfaces(self): return len(self.faces)

    @property
    def nedges(self): return len(self.edges)

    @property
    def nsurface(self): return len(self.surface)

    @property
    def buffer_sizes(self):
        result=_layout(self.nverts,self.nfaces,self.nedges,self.nsurface,self.vt_capacity,self.ee_capacity)
        if self.component_filter:
            comp=self._components
            result.update({name:max(4,arr.nbytes) for name,arr in comp.items()})
            result.update(component_boxes=24*self.component_count,
                          rejected_vt=max(4,4*self.nsurface),rejected_ee=max(4,4*self.nedges))
        return MappingProxyType(result)

    @property
    def component_count(self):
        return len(self._components["component_offsets"])-1 if self.component_filter else 0

    @property
    def device_bytes(self): return sum(self.buffer_sizes.values())

    @classmethod
    def from_keys(cls, nverts, faces, edges, surface, vt_keys, ee_keys, margin, *,
                  vt_capacity=LEGACY_PAIR_CAPACITY, ee_capacity=LEGACY_PAIR_CAPACITY, memory_budget=MAX_STAGE_BYTES, component_filter=False):
        """Original flat keys: global vertex*F+face / edge*E+edge.

        Non-surface VT rows and non-upper EE directions are valid upstream
        encodings but not enumerable rows of this catalog. They are ignored,
        not mirrored into an excluded upper pair. The packed tables are frozen
        after exact remapping; topology and candidate order are never sorted here.
        """
        n = _in_bounds_int(nverts, "nverts", 1, I32_MAX)
        cv = _in_bounds_int(vt_capacity, "vt_capacity", 0, MAX_PAIR_CAPACITY)
        ce = _in_bounds_int(ee_capacity, "ee_capacity", 0, MAX_PAIR_CAPACITY)
        bd = _in_bounds_int(memory_budget, "memory_budget", 1, MAX_STAGE_BYTES)
        faces, edges, surface = _rows(faces, "faces", 3), _rows(edges, "edges", 2), _surface(surface)
        ns, nf, ne = len(surface), len(faces), len(edges)
        _shape_budget(n, nf, ne, ns, cv, ce, bd)
        _validate_indices(surface, "surface", n)
        if len(surface) > 1 and np.any(surface[:-1] >= surface[1:]):
            raise ValueError("surface IDs must be strictly increasing")
        v, f = _keys(vt_keys, "vt", n, nf)
        e, k = _keys(ee_keys, "ee", ne, ne)
        if ns:
            r = np.searchsorted(surface, v)
            ok = (r < ns) & (surface[np.minimum(r, ns - 1)] == v)
            r, f = r[ok], f[ok]
        else:
            r, f = v[:0], f[:0]
        keep = e < k
        return cls(n, faces, edges, surface, _pack(ns, nf, r, f), _pack(ne, ne, e[keep], k[keep]),
                   margin, cv, ce, bd, component_filter)


@dataclass(frozen=True, slots=True)
class BroadStatus:
    flags: int
    peak_vt: int
    peak_ee: int


class BroadFault(RuntimeError):
    """Faulted epoch/substep must not publish output; restart with a fresh Arena."""

    def __init__(self, status: BroadStatus):
        self.status = status
        super().__init__(f"Broad-phase sticky fault={status.flags:#x}, peak VT/EE={status.peak_vt}/{status.peak_ee}")


class BroadStage:
    """Ordered queues, persistent catalogs. Construct/rebind only at boundaries."""

    def __init__(self, arena, spec: BroadSpec, *, scalar, prefix="broad"):
        if not isinstance(spec, BroadSpec) or not callable(scalar):
            raise TypeError("BroadSpec and Arena's Scalar factory required")
        if not isinstance(prefix, str) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_-]{0,47}", prefix):
            raise ValueError("Invalid isolated broad-phase buffer prefix")
        self.arena, self._scalar, self._spec = arena, scalar, spec
        self._capacity = dict(spec.buffer_sizes)
        self._buffers = {}
        self._primed, self._trusted = False, False
        self._boundary_exclusion_keys=((),())
        self._must_reseed=False
        self._at_boundary()
        if not all(name in arena.kernels for name in KERNEL_NAMES):
            raise ValueError("Compile source_bytes()/KERNEL_NAMES once into the same Arena")
        if max(spec.vt_capacity, spec.ee_capacity) > LEGACY_PAIR_CAPACITY:
            # This opt-in must be qualified against the owning physical device.
            # All consumer allocations (including gradient scratch) subsequently
            # respect the tightened aggregate and per-allocation Arena limits.
            arena.qualify_expanded_capacity()
        if spec.device_bytes > arena.limit - arena.used:
            raise ValueError("Broad-phase exceeds remaining Arena budget; no reservation attempted")
        if any(prefix + "." + name in arena.buffers for name in self._capacity):
            raise ValueError("A broad-phase buffer prefix is already reserved in this Arena")
        for name, nbytes in self._capacity.items():
            self._buffers[name] = arena.reserve(prefix + "." + name, nbytes)
        self._bind_static(spec)
        self._write("init_request", struct.pack("<i", 1))
        self._write("fault", bytes(12))  # The only host zero of the sticky word.
        self._invalidate_counts()
        self._trusted = True

    def __getattr__(self, name):
        if name in _PUBLIC:
            return self._buffers[name]
        raise AttributeError(name)

    @property
    def spec(self): return self._spec

    @property
    def device_bytes(self): return sum(self._capacity.values())

    @property
    def vt_capacity(self): return self._spec.vt_capacity

    @property
    def ee_capacity(self): return self._spec.ee_capacity

    def _at_boundary(self):
        if self.arena.inside:
            raise RuntimeError("Broad-phase allocation, rebinding or readback requires a boundary")

    def _inside(self):
        if not self.arena.inside or not self._trusted:
            raise RuntimeError("Broad-phase dispatch requires a trusted epoch inside Arena.resident()")

    def _write(self, name, data):
        b = self._buffers[name]
        spare = b.size - len(data)
        if spare < 0:
            raise ValueError("Reserved broad-phase buffer too small")
        self.arena.write(b, data if spare == 0 else data + bytes(spare))

    def _bind_static(self, spec):
        for name in _STATIC:
            self._write(name, getattr(spec, name).tobytes(order="C"))
        if spec.component_filter:
            for name,arr in spec._components.items():
                self._write(name,arr.tobytes(order="C"))

    def set_boundary_exclusions(self, vt_keys, ee_keys):
        """Temporary certified zero-force stencil exclusions for one substep.

        The caller must prove the primitives are immobile and force-free for
        the entire substep. Empty input restores the immutable original mask.
        A catalogue from before any mask change is never published or reused.
        """
        self._at_boundary()
        v=np.asarray(vt_keys,dtype="<i8").reshape(-1)
        e=np.asarray(ee_keys,dtype="<i8").reshape(-1)
        keys=(tuple(map(int,v)),tuple(map(int,e)))
        if keys==self._boundary_exclusion_keys:
            return self._boundary_exclusion_added if hasattr(self,"_boundary_exclusion_added") else (0,0)
        s=self._spec
        vr,vf=_keys(v,"vt",s.nverts,s.nfaces)
        er,ef=_keys(e,"ee",s.nedges,s.nedges)
        rr=np.searchsorted(s.surface,vr)
        if len(rr) and (not s.nsurface or np.any(rr>=s.nsurface) or
                        np.any(s.surface[rr]!=vr)):
            raise ValueError("Temporary VT exclusion does not identify a surface row")
        if np.any(er>=ef):
            raise ValueError("Temporary EE exclusion does not use upper canonical IDs")
        vt=_pack(s.nsurface,s.nfaces,rr,vf)
        ee=_pack(s.nedges,s.nedges,er,ef)
        # Additional bits, not requests already covered by topology exclusions.
        added=(int(np.count_nonzero((s.excluded_vt[rr,vf//32]&
                     (np.uint32(1)<<(vf%32).astype(U32)))==0)),
               int(np.count_nonzero((s.excluded_ee[er,ef//32]&
                     (np.uint32(1)<<(ef%32).astype(U32)))==0)))
        self.check_boundary()
        self._trusted=False
        self._write("excluded_vt",(vt|s.excluded_vt).tobytes())
        self._write("excluded_ee",(ee|s.excluded_ee).tobytes())
        self._invalidate_counts()
        self._boundary_exclusion_keys=keys
        self._boundary_exclusion_added=added
        self._must_reseed=True
        self._trusted=True
        return added

    def _invalidate_counts(self):
        self._write("gate", bytes(4))
        self._write("candidate_counts", bytes(8))
        self._write("counts", bytes(8))

    def _external(self, b, nbytes, label):
        if (getattr(b, "size", None) != nbytes or self.arena.buffers.get(getattr(b, "name", None)) is not b
                or any(b is o or b.handle == o.handle for o in self._buffers.values())):
            raise ValueError(f"{label} must be the right byte size, unaliased, in this Arena")

    def _queue(self, x, request):
        b = self._buffers
        s = self._spec
        i, f = lambda v: self._scalar(C.c_int32, v), lambda v: self._scalar(C.c_float, v)
        n, nf, ne, ns = s.nverts, s.nfaces, s.nedges, s.nsurface
        cv, ce = s.vt_capacity, s.ee_capacity
        rows, tiles, unzip = max(1, ns, ne), max(n, nf, ne), max(1, min(UNZIP_LANES, max(cv, ce)))
        # If any runtime enqueue fails after the first command, only a new
        # epoch/Arena is safe; never relabel provisional buffers as accepted.
        self._trusted = False
        try:
            d = self.arena.dispatch
            d("bp_gate", 1, request, b["fault"], b["gate"])
            d("bp_bounds", tiles, x, i(n), b["faces"], i(nf), b["edges"], i(ne), b["gate"],
              b["reference"], b["face_boxes"], b["edge_boxes"], b["face_tiles"], b["edge_tiles"], b["fault"])
            count_args=(rows, b["reference"], i(n), f(s.margin), b["surface"], i(ns), i(nf), i(ne),
              b["face_boxes"], b["edge_boxes"], b["face_tiles"], b["edge_tiles"], b["excluded_vt"], b["excluded_ee"],
              b["mask_vt"], b["mask_ee"], b["row_vt"], b["row_ee"], b["gate"], b["fault"])
            if s.component_filter:
                d("bp_component_bounds",s.component_count,b["reference"],i(n),b["component_offsets"],
                  b["component_members"],i(s.component_count),b["gate"],b["component_boxes"],b["fault"])
                d("bp_count_rows_component",*count_args,b["vertex_group"],b["face_group"],b["edge_group"],
                  b["face_tile_group"],b["edge_tile_group"],b["component_boxes"],b["rejected_vt"],b["rejected_ee"])
            else:
                d("bp_count_rows",*count_args)
            d("bp_prefix_guard", 1, b["row_vt"], i(ns), b["row_ee"], i(ne), b["offset_vt"], b["offset_ee"],
              i(cv), i(ce), b["gate"], b["candidate_counts"], b["fault"])
            d("bp_scatter", rows, b["surface"], i(ns), i(nf), i(ne), b["mask_vt"], b["mask_ee"],
              b["offset_vt"], b["offset_ee"], i(cv), i(ce), b["vt_pairs"], b["ee_pairs"], b["gate"], b["fault"])
            d("bp_unzip_checked", unzip, b["gate"], b["candidate_counts"], b["fault"], i(cv), i(ce),
              b["vt_pairs"], b["ee_pairs"], b["v_ids"], b["f_ids"], b["e_a"], b["e_b"], b["counts"])
            d("bp_csr_zero_deg", n, b["gate"], b["fault"], i(n), b["vt_csr_deg"], b["ee_csr_deg"])
            d("bp_csr_count_deg", unzip, b["gate"], b["fault"], b["counts"], i(n), i(nf), i(ne),
              b["faces"], b["edges"], b["v_ids"], b["f_ids"], b["e_a"], b["e_b"],
              b["vt_csr_deg"], b["ee_csr_deg"])
            d("bp_csr_prefix", 2, b["gate"], b["fault"], i(n),
              b["vt_csr_deg"], b["ee_csr_deg"], b["vt_csr_off"], b["ee_csr_off"])
            d("bp_csr_scatter", unzip, b["gate"], b["fault"], b["counts"], i(n), i(nf), i(ne),
              b["faces"], b["edges"], b["v_ids"], b["f_ids"], b["e_a"], b["e_b"],
              b["vt_csr_deg"], b["ee_csr_deg"], b["vt_csr_slots"], b["ee_csr_slots"])
            d("bp_csr_sort", n, b["gate"], b["fault"], i(n),
              b["vt_csr_off"], b["vt_csr_slots"], b["ee_csr_off"], b["ee_csr_slots"])
        except BaseException:
            # Distinct from a device sticky fault, this is a broken enqueue.
            raise
        else:
            self._trusted = True

    def initialize(self, current_xyz):
        """Enqueue the first fresh catalog with a retained one-word request=1."""
        self._inside()
        if self._primed:
            raise RuntimeError("Broad-phase already initialized for this epoch")
        self._external(current_xyz, self._spec.nverts * 12, "current_xyz")
        self._queue(current_xyz, self._buffers["init_request"])
        self._primed = True
        self._must_reseed=False

    def reseed(self, current_xyz):
        """Reset the reference/catalogue for a new solver substep, not the static tables or sticky faults."""
        self._inside()
        if not self._primed:
            raise RuntimeError("Call initialize() before starting another substep")
        self._external(current_xyz, self._spec.nverts * 12, "current_xyz")
        self._queue(current_xyz, self._buffers["init_request"])
        self._must_reseed=False

    def enqueue(self, current_xyz, refresh):
        """No readback, write, allocation, finish, or data-dependent host branch."""
        self._inside()
        if not self._primed or self._must_reseed:
            raise RuntimeError("Call initialize/reseed first for this catalogue")
        self._external(current_xyz, self._spec.nverts * 12, "current_xyz")
        refresh_bytes = getattr(refresh, "size", None)
        if refresh_bytes not in (4, 8):
            raise ValueError("refresh must be one int32 request or NativeDAT's two int32 health flags")
        # bp_gate only reads refresh[0]. NativeDAT also retains its moved flag
        # in word 1; broad-phase does not consume, clear, or copy that word.
        self._external(refresh, refresh_bytes, "refresh")
        if current_xyz.handle == refresh.handle:
            raise ValueError("refresh must not alias the current positions")
        self._queue(current_xyz, refresh)

    def check_boundary_status(self, flags: int, peak_vt: int, peak_ee: int) -> BroadStatus:
        """Validate boundary fault words already read back in a packed status transfer."""
        self._at_boundary()
        if not self._trusted:
            raise RuntimeError("Broad-phase enqueue or rebinding failed; discard the substep")
        status = BroadStatus(int(flags), int(peak_vt), int(peak_ee))
        if status.flags or not (0 <= status.peak_vt <= self.vt_capacity and 0 <= status.peak_ee <= self.ee_capacity):
            raise BroadFault(status)
        return status

    def check_boundary(self) -> BroadStatus:
        """Mandatory after the device substep, before any result/cache is committed."""
        self._at_boundary()
        if not self._trusted:
            raise RuntimeError("Broad-phase enqueue or rebinding failed; discard the substep")
        return self.check_boundary_status(*struct.unpack("<3i", self.arena.read(self._buffers["fault"])))

    def component_rejection_counts(self):
        """Boundary diagnostic, not per-iteration sync or permanent ignored pairs."""
        self._at_boundary()
        if not self._spec.component_filter or not self._primed:
            raise ValueError("No accepted component hierarchy catalogue")
        self.check_boundary()
        return tuple(int(np.frombuffer(self.arena.read(self._buffers[name]),dtype=I32)[:num].sum(dtype=np.int64))
                     for name,num in (("rejected_vt",self._spec.nsurface),("rejected_ee",self._spec.nedges)))

    def rebind(self, spec: BroadSpec):
        """Rebuild epoch tables in the same allocation when geometry limits fit.

        Reject if sticky is already set; never write the fault buffer or reset
        its peaks. Clear published counts, then require initialize() for the new
        epoch. Any failed write makes this stage permanently unusable.
        """
        self._at_boundary()
        if not isinstance(spec, BroadSpec):
            raise TypeError("BroadSpec required")
        if spec.component_filter!=self._spec.component_filter or any(size > self._capacity[name] for name, size in spec.buffer_sizes.items()):
            raise ValueError("New epoch exceeds reserved broad-phase shape; restart in a fresh Arena")
        self.check_boundary()
        self._trusted = False
        self._primed = False
        self._bind_static(spec)
        self._invalidate_counts()
        self._spec = spec
        self._boundary_exclusion_keys=((),())
        self._boundary_exclusion_added=(0,0)
        self._must_reseed=False
        self._trusted = True
