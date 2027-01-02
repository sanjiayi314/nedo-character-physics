"""Private host glue for the strict two-phase OpenCL contact gradient.

This file does not import or initialize OpenCL. The caller owns the arena,
hardware qualification and resident span. Always produce both families before
mutating the shared FP32 gradient, preserving the old all-or-nothing sticky
fault behavior, then reduce VT followed by EE.
"""
from dataclasses import dataclass
from pathlib import Path
import ctypes as C
import hashlib
import math

HERE=Path(__file__).resolve().parent
LEGACY_CAP=524288
CAP=2097152
MIN_PAIR_LANES=256
INITIAL_PAIR_LANES=16384
PAIR_LANE_ALIGN=256
EE_SHA="89604fdee71319ae6846f6400d3b43aa5e18384c74a89f06dde0710f11b2f7d8"
VT_SHA="37663848cc653bc9e33c49efa4ef5524806ab9ed4e94676b225b899c11f19473"
KERNELS=tuple(f"{k}_grad_{s}" for k in ("vt","ee") for s in ("clear","spheres","pair_terms","reduce_ordered","gather_ordered"))


def bounded_pair_lanes(hint, capacity, *, min_lanes=MIN_PAIR_LANES,
                       align=PAIR_LANE_ALIGN, initial_lanes=INITIAL_PAIR_LANES):
    """Compute workgroup-aligned grid-stride dispatch size clamped to [min(min_lanes, capacity), capacity]."""
    cap=int(capacity)
    if cap<=0:
        return 0
    floor=min(int(min_lanes),cap)
    if hint is None:
        raw=min(cap,int(initial_lanes))
    else:
        h=max(0,int(hint))
        raw=h+max(h//4,int(align))
    aligned=((raw+int(align)-1)//int(align))*int(align)
    return max(floor,min(cap,aligned))


def require(ok,why):
    if not ok:
        raise ValueError(why)


def program_source():
    source=[]
    for n,h in (("ee_contact_gradient.cl",EE_SHA),("vt_contact_gradient.cl",VT_SHA)):
        d=(HERE/n).read_bytes()
        require(hashlib.sha256(d).hexdigest()==h,"Unqualified contact kernel source: "+n)
        source.append(d)
    return b"\n".join(source)


@dataclass(frozen=True)
class Inputs:
    position: object
    previous: object
    gradient: object
    counts: object              # [VT_count, EE_count] signed int32, device-live
    fault: object               # shared sticky int32; reset by solver at epoch boundary only
    faces: object | None
    edges: object | None
    vt_vertex: object | None
    vt_face: object | None
    ee_first: object | None
    ee_second: object | None
    vt_csr_off: object | None = None
    vt_csr_slots: object | None = None
    ee_csr_off: object | None = None
    ee_csr_slots: object | None = None


@dataclass(frozen=True)
class _Lane:
    capacity: int
    prim_count: int
    spheres: object
    slots: object
    bits: object
    groups: object


class Stage:
    def __init__(self, arena, scalar_type, *, n, face_count, edge_count, vt_capacity,
                 ee_capacity, prefix="contact", compile_kernels=False):
        for label,x,limit in (("n",n,1<<28),("face_count",face_count,1<<28),
                              ("edge_count",edge_count,1<<28),("vt_capacity",vt_capacity,CAP),
                              ("ee_capacity",ee_capacity,CAP)):
            require(type(x) is int and 0<=x<=limit,f"Invalid {label}")
        require(n>0 and (not vt_capacity or face_count>0) and
                (not ee_capacity or edge_count>0),"Candidate capacity requires primitive topology")
        self.a,self.S,self.n=arena,scalar_type,n
        self.vc,self.ec=vt_capacity,ee_capacity
        self._vt_hint=None
        self._ee_hint=None
        def reserve(label,k,m):
            if not k:
                return None
            r=lambda field,size:arena.reserve(f"{prefix}.{label}.{field}",size)
            return _Lane(k,m,r("spheres",16*m),r("slots",48*k),
                         r("bits",4*((k+31)//32)),r("groups",4*((k+1023)//1024)))
        total=0
        for cap,num in ((vt_capacity,face_count),(ee_capacity,edge_count)):
            if cap: total+=16*num+48*cap+4*((cap+31)//32)+4*((cap+1023)//1024)
        # Keep the historic limit for default jobs. Expanded scratch is capped
        # by both a 224MiB hard bound and the physically-qualified shared
        # Arena budget. This runs before any contact allocation.
        expanded = max(vt_capacity, ee_capacity) > LEGACY_CAP
        if expanded:
            arena.qualify_expanded_capacity()
        limit = (224 if expanded else 96) << 20
        require(total<=limit,"Contact scratch exceeds %dMiB limit"%(limit>>20))
        if expanded:
            require(total<=arena.limit-arena.used,
                    "Expanded contact scratch exceeds shared physical Arena budget")
        self.vt=reserve("vt",vt_capacity,face_count)
        self.ee=reserve("ee",ee_capacity,edge_count)
        if compile_kernels and (self.vt or self.ee):
            self.a.compile(program_source(),KERNELS)

    def set_dispatch_hint(self, vt_hint, ee_hint):
        """Update cached boundary-observed pair count hints for next substep's grid-stride dispatch."""
        self._vt_hint=None if vt_hint is None else max(0,int(vt_hint))
        self._ee_hint=None if ee_hint is None else max(0,int(ee_hint))

    def _pair_lanes(self, kind, capacity):
        hint=self._vt_hint if kind=="vt" else self._ee_hint
        return bounded_pair_lanes(hint, capacity)

    def dispatch(self,x,*,radius,stiffness,friction,epsilon,edge_epsilon):
        """Enqueue all scratch producers, then VT/EE additions to x.gradient.

        Uses supplied positions, previous accepted positions, and catalogue
        handles as-is, geometry must be packed. Does not upload, read, wait,
        reset faults, sort, classify broad-phase, or start a span.
        """
        args=(radius,stiffness,friction,epsilon,edge_epsilon)
        a=tuple(float(C.c_float(v).value) for v in args)
        require(all(map(math.isfinite,a)) and a[0]>0 and a[1]>=0 and a[2]>=0 and a[3]>0 and a[4]>=0,
                "Invalid split-FP32 contact material")
        if a[1]==0.0 or not (self.vt or self.ee):
            return
        need=[]
        def bind(value,sz):
            require(value is not None and int(value.size)>=sz,"Contact device role missing or undersized")
            need.append(value)
        bind(x.position,12*self.n);bind(x.previous,12*self.n);bind(x.gradient,12*self.n)
        bind(x.counts,8);bind(x.fault,4)
        lanes=((self.vt,"vt",x.faces,x.vt_vertex,x.vt_face,12,x.vt_csr_off,x.vt_csr_slots),
               (self.ee,"ee",x.edges,x.ee_first,x.ee_second,8,x.ee_csr_off,x.ee_csr_slots))
        for l,kind,prim,p,q,step,csr_off,csr_slots in lanes:
            if l:
                for b,s in ((prim,step*l.prim_count),(p,4*l.capacity),(q,4*l.capacity),
                            (l.spheres,16*l.prim_count),(l.slots,48*l.capacity),
                            (l.bits,4*((l.capacity+31)//32)),(l.groups,4*((l.capacity+1023)//1024))):
                    bind(b,s)
                require((csr_off is None)==(csr_slots is None),"Partial contact CSR role binding")
                if csr_off is not None:
                    bind(csr_off,4*(self.n+1))
                    bind(csr_slots,16*l.capacity)
        # Positions may coincide at undefined time but this API never allows
        # backing buffer alias with any generated gradient or scratch role.
        names=[b.name for b in need]
        require(len(names)==len(set(names)) or
                (x.position is x.previous and len(names)-1==len(set(names))),
                "Aliased contact input/output roles")
        I=lambda i:self.S(C.c_int32,i)
        F=lambda v:self.S(C.c_float,v)
        counts=x.counts;vc=I(self.vc);ec=I(self.ec);fault=x.fault
        d=self.a.dispatch
        lane_sizes={}
        for l,kind,prim,p,q,_,csr_off,csr_slots in lanes:
            if l:
                pl=self._pair_lanes(kind,l.capacity)
                lane_sizes[kind]=pl
                clear_lanes=max(1,min((l.capacity+31)//32,(pl+31)//32))
                d(kind+"_grad_clear",clear_lanes,counts,vc,ec,l.bits,l.groups,fault)
        for l,kind,prim,p,q,_,csr_off,csr_slots in lanes:
            if not l: continue
            d(kind+"_grad_spheres",l.prim_count,x.position,prim,I(l.prim_count),I(self.n),l.spheres,fault)
            params=tuple(map(F,a if kind=="ee" else a[:4]))
            d(kind+"_grad_pair_terms",lane_sizes[kind],x.position,x.previous,prim,l.spheres,p,q,
              counts,vc,ec,I(l.prim_count),I(self.n),*params,l.slots,l.bits,l.groups,fault)
        # This order matters for both numerical identity and transaction safety.
        for l,kind,prim,p,q,_,csr_off,csr_slots in lanes:
            if not l: continue
            if csr_off is not None:
                d(kind+"_grad_gather_ordered",self.n,csr_off,csr_slots,counts,vc,ec,I(self.n),
                  l.slots,l.bits,fault,x.gradient)
            else:
                d(kind+"_grad_reduce_ordered",1,prim,p,q,counts,vc,ec,l.slots,l.bits,l.groups,fault,x.gradient)

