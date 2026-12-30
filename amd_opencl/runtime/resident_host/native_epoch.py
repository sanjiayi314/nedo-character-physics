"""Private NativeOpenCL closed substep orchestration, one GPU queue, no fallback."""
from dataclasses import dataclass
import ctypes as C
import hashlib
import math
from pathlib import Path
import struct
import sys
import time
import numpy as np

H=Path(__file__).resolve().parent
sys.path[:0]=[str(H),str(H.parent/"broadphase_port")]
from arena import Arena,Scalar
from native_dat import NativeDAT
from native_force import ForceSpec,NativeForce,expected
from native_ground import GroundSpec,GroundStage
from native_optimizer import NativeOptimizer,OptSpec,F,checked

STATUS_IO_CL=b"""
// SPDX-License-Identifier: Apache-2.0
#pragma OPENCL FP_CONTRACT OFF
__kernel void clear_substep_faults(
    __global uint* dat_fault,
    __global uint* force_sticky,
    __global uint* opt_err,
    __global uint* ground_fault,
    int has_ground) {
    if (get_global_id(0) == 0) {
        dat_fault[0] = 0u;
        force_sticky[0] = 0u;
        opt_err[0] = 0u;
        if (has_ground) ground_fault[0] = 0u;
    }
}
__kernel void pack_substep_status(
    __global const uint* dat_fault,
    __global const uint* force_sticky,
    __global const int* broad_fault,
    __global const uint* opt_err,
    __global const int* broad_counts,
    __global const uint* ground_fault,
    int has_ground,
    __global uint* out) {
    if (get_global_id(0) == 0) {
        out[0] = dat_fault[0];
        out[1] = force_sticky[0];
        out[2] = as_uint(broad_fault[0]);
        out[3] = as_uint(broad_fault[1]);
        out[4] = as_uint(broad_fault[2]);
        out[5] = opt_err[0];
        out[6] = as_uint(broad_counts[0]);
        out[7] = as_uint(broad_counts[1]);
        out[8] = has_ground ? ground_fault[0] : 0u;
    }
}
"""
_STATUS_FMT="<IIiiiIiiI"
_OVERLAP_GATHER = b"""
#pragma OPENCL FP_CONTRACT OFF
__kernel void gather_overlap_stencils(__global const float *xyz,
        __global const int *ids, __global float *out) {
    size_t i=get_global_id(0);
    vstore3(vload3(ids[i],xyz),i,out);
}
__kernel void gather_overlap_stencils_slot(__global const float *xyz,
        __global const int *ids, __global float *out, int offset) {
    size_t i=get_global_id(0);
    vstore3(vload3(ids[i],xyz),(size_t)offset+i,out);
}
"""

_STATIC_OVERLAP_PROOF=b"""
#pragma OPENCL FP_CONTRACT OFF
__kernel void static_overlap_vt(__global const float *x,__global const int *faces,
       __global const long *keys,int nf,float radius,__global uint *out) {
    size_t i=get_global_id(0);
    long key=keys[i];
    int v=(int)(key/nf), f=(int)(key%nf);
    int3 abc=vload3(f,faces);
    float3 sep,bary;
    int eligible=vg_pair(vload3(v,x),vload3(abc.x,x),vload3(abc.y,x),
                      vload3(abc.z,x),radius,&sep,&bary);
    // Only exact zero in the same FP32 geometry implementation as force.
    out[i]=(eligible && all(isfinite(sep)) && eg_len(sep)==0.0f &&
            all(isfinite(bary)) && all(bary>=0.0f) && all(bary<=1.0f)) ? 1u : 0u;
}
__kernel void static_overlap_ee(__global const float *x,__global const int *edges,
       __global const long *keys,int ne,float radius,float edge_eps,__global uint *out) {
    size_t i=get_global_id(0);
    long key=keys[i];
    int e=(int)(key/ne), k=(int)(key%ne);
    int2 ab=vload2(e,edges),cd=vload2(k,edges);
    float3 sep;float s,t;
    int eligible=eg_pair(vload3(ab.x,x),vload3(ab.y,x),vload3(cd.x,x),vload3(cd.y,x),
                         radius,edge_eps,&sep,&s,&t);
    out[i]=(eligible && all(isfinite(sep)) && eg_len(sep)==0.0f &&
            isfinite(s)&&isfinite(t)&&s>=0.0f&&s<=1.0f&&t>=0.0f&&t<=1.0f) ? 1u : 0u;
}
"""

@dataclass(frozen=True)
class EpochSpec:
    broad: object
    force: ForceSpec
    optimizer: OptSpec
    dat_radius: float
    dat_gamma: float
    body_count: int
    initial_strategy: str
    iterations: int
    angle: object
    lut: dict
    sqrt: bytes
    ground: GroundSpec | None=None

    def validate(self):
        if (not 0<self.iterations<=512 or self.initial_strategy not in ("adaptive","gravity","inertial")
          or not (0<self.dat_radius<1e4 and 0<self.dat_gamma<1)
          or self.force.n!=self.optimizer.n or self.force.n!=self.broad.nverts
          or not np.array_equal(self.force.faces,self.broad.faces) or not np.array_equal(self.force.edges,self.broad.edges)):
            raise ValueError("Incompatible NativeOpenCL epoch configuration")
        self.force.validate();self.optimizer.validate()
        if self.ground is not None:
            g=self.ground
            if type(g) is not GroundSpec:raise ValueError("Explicit GroundDAT specification required")
            g.validate(self.force.n)
            if (not np.array_equal(g.free,self.optimizer.pins[:g.cloth_count]==0)
                or np.any(self.force.tets<g.cloth_count)
                or g.dt!=self.force.dt or g.gravity!=self.force.gravity
                or g.friction_eps*g.dt!=self.force.epsilon):
                raise ValueError("GroundDAT cloth, pins or physics disagree with the resident epoch")
        return self

@dataclass(frozen=True)
class BoundaryResult:
    position: np.ndarray
    last_gradient: np.ndarray|None
    last_update: np.ndarray|None
    log_scale: np.ndarray|None
    fraction: np.ndarray
    reference: np.ndarray|None
    counts: tuple
    initial_limit: int
    elapsed_s: float

class Epoch:
    def __init__(self,spec:EpochSpec,*,tag="native/",arena=None,adapter=None,overlap_guard=None):
        s=spec.validate();self.s=s;self.tag=tag
        self.owned=arena is None
        a=Arena(max_bytes=384<<20,adapter=adapter) if arena is None else arena
        self.a=a
        self.overlap_guard=overlap_guard
        try:
            from resident_catalog_glue import BroadStage,KERNEL_NAMES,source_bytes
            a.compile(source_bytes(),KERNEL_NAMES)
            self.broad=BroadStage(a,s.broad,scalar=Scalar,prefix=tag.replace("/", "_")+"broad")
            vc,ec=s.broad.vt_capacity,s.broad.ee_capacity
            n=s.force.n
            self.ground=None if s.ground is None else GroundStage(a,Scalar,s.ground,n=n,tag=tag+"ground/")
            self.force=NativeForce(a,Scalar,s.force,s.angle,vc=vc,ec=ec,body_count=s.body_count,tag=tag+"force/",
                                   **({} if self.ground is None else {"ground":self.ground}))
            self.dat=NativeDAT(a,Scalar,n,len(s.force.faces),len(s.force.edges),vc,ec,
                               radius=s.dat_radius,gamma=s.dat_gamma,tag=tag+"dat/",ground=self.ground,
                               **({} if overlap_guard is None else {"overlap":True}))
            self.opt=NativeOptimizer(a,s.optimizer,tables=s.lut,sqrt_bytes=s.sqrt,tag=tag+"opt/")
            self.x,self.inertia,self.target,self.ps0,self.ps1=[a.reserve(tag+k,12*n) for k in
                    ("initial_state","inertia","target","ping","pong")]
            self._packed_io=(hasattr(a,"read_async") and hasattr(self.force,"sticky")
                             and hasattr(self.force,"begin_inputs") and hasattr(self.opt,"err")
                             and hasattr(self.opt,"finish_status")
                             and hasattr(self.broad,"check_boundary_status")
                             and getattr(self.broad.fault,"size",None)==12)
            self._status_pack=None
            if self._packed_io:
                a.compile(STATUS_IO_CL,("clear_substep_faults","pack_substep_status"))
                self._status_pack=a.reserve(tag+"status_pack",struct.calcsize(_STATUS_FMT))
            if overlap_guard is not None:
                pairs=np.asarray(overlap_guard.pairs)
                if (pairs.dtype.kind not in "iu" or pairs.ndim!=3 or pairs.shape[1:]!=(2,3)
                        or not 0<len(pairs)<=256 or np.any(pairs<0) or np.any(pairs>=n)
                        or overlap_guard.nf!=len(s.force.faces) or overlap_guard.ne!=len(s.force.edges)):
                    raise ValueError("Invalid sparse overlap stencils in native solver order")
                self.overlap_index=a.reserve(tag+"overlap_indices",4*pairs.size)
                self.overlap_sample=a.reserve(tag+"overlap_coords",12*pairs.size)
                self.overlap_max_steps=8+s.iterations
                self.overlap_history=a.reserve(tag+"overlap_history",12*pairs.size*self.overlap_max_steps)
                a.write(self.overlap_index,pairs.astype("<i4").tobytes())
                a.compile(_OVERLAP_GATHER,("gather_overlap_stencils","gather_overlap_stencils_slot"))
                self.overlap_shape=(*pairs.shape,3)
                self.overlap_samples=0
                self.overlap_proposals=0
                self.overlap_excluded=[0,0]
                self.overlap_actual_skipped=[0,0]
                self.prefilter_proved=[0,0]
                self.prefilter_added=[0,0]
                self.prefilter_substeps=0
                self.prefilter_proof=None
                if np.any(np.all(s.optimizer.pins[pairs]!=0,axis=(1,2))):
                    from resident_contact_glue import program_source
                    a.compile(program_source()+b"\n"+_STATIC_OVERLAP_PROOF,
                              ("static_overlap_vt","static_overlap_ee"))
                    self.prefilter_proof=tuple(a.reserve(tag+"overlap_static_"+k,4*c)
                                               for k,c in zip(("vt","ee"),self.dat.overlap_cap))

            self.clean=True
            self.receipts=[]
        except BaseException:
            if self.owned:a.close()
            raise
    def _project(self,current,proposed,after,*,initial=False):
        cat=self.broad
        self.dat.step(current,proposed,after,cat.reference,self.force.faces,self.force.edges,
                       cat.counts,cat.vt_pairs,cat.ee_pairs,cat.fault,track=-1,initial=initial)
    def _overlap_coords(self,buffer):
        # Only six vertices per authorized face pair, never a full mesh read
        # for this proof. Explicit synchronization is outside resident spans.
        with self.a.resident():
            self.a.dispatch("gather_overlap_stencils",self.overlap_index.size//4,
                            buffer,self.overlap_index,self.overlap_sample)
        out=np.frombuffer(self.a.read(self.overlap_sample),dtype="<f4").reshape(self.overlap_shape)
        self.overlap_samples+=1
        if not np.isfinite(out).all():
            raise FloatingPointError("Nonfinite OpenCL initial overlap stencil")
        return out.astype(np.float64)

    def _static_overlap_prefilter(self,x,inertia,target):
        guard=self.overlap_guard
        eligible=[]
        if self.prefilter_proof is not None and np.any(guard.active):
            # Current is the exact uploaded float32 boundary, not a pose approximation.
            # Pin displacement must be bitwise zero along both predictors.
            for i,pair in enumerate(guard.pairs):
                ids=pair.ravel()
                if (guard.active[i] and np.all(self.s.optimizer.pins[ids]!=0)
                    and x[ids].tobytes()==inertia[ids].tobytes()==target[ids].tobytes()):
                    eligible.append(i)
        self.prefilter_frozen=None
        approved=([],[])
        if eligible:
            candidate=(sorted({key for i in eligible for key in guard.vtk[i]}),
                       sorted({key for i in eligible for key in guard.eek[i]}))
            self.dat.set_overlap_exclusions(*candidate)
            radius=Scalar(C.c_float,self.s.force.contact_radius)
            with self.a.resident():
                if candidate[0]:
                    self.a.dispatch("static_overlap_vt",len(candidate[0]),self.x,self.force.faces,
                           self.dat.overlap_buffers[0],Scalar(C.c_int32,len(self.s.force.faces)),
                           radius,self.prefilter_proof[0])
                if candidate[1]:
                    self.a.dispatch("static_overlap_ee",len(candidate[1]),self.x,self.force.edges,
                           self.dat.overlap_buffers[1],Scalar(C.c_int32,len(self.s.force.edges)),
                           radius,Scalar(C.c_float,self.s.force.edge_epsilon),self.prefilter_proof[1])
            for k,ids in enumerate(candidate):
                if ids:
                    flag=np.frombuffer(self.a.read(self.prefilter_proof[k]),dtype="<u4")[:len(ids)]
                    if np.any(flag>1):
                        raise RuntimeError("Invalid native zero-force overlap certificate")
                    approved[k].extend(key for key,ok in zip(ids,flag) if ok==1)
        self.last_prefilter_keys=tuple(tuple(keys) for keys in approved)
        added=self.broad.set_boundary_exclusions(*approved)
        if added[0] or added[1]:
            # Invalidates the certificate BEFORE the next force evaluation if
            # an unexpected native writer moved any supposedly static node.
            self.prefilter_frozen=(eligible,x[guard.pairs[eligible]].astype("<f4").tobytes())
        for k in range(2):
            self.prefilter_proved[k]+=len(approved[k])
            self.prefilter_added[k]+=added[k]
        self.prefilter_substeps+=int(bool(added[0] or added[1]))
        # A guard may classify visually/analytically coincident points, but
        # this optimization may only skip actual zero-force rows. No relaxed
        # tolerance, no unrelated or dynamically active edges.

    def _guarded_project(self,current,proposed,after,*,initial=False,old=None):
        guard=self.overlap_guard
        if old is None:old=self._overlap_coords(current)
        proposed_coords=self._overlap_coords(proposed)
        vt,ee=guard.certified_exclusions_coords(old,proposed_coords)
        self.dat.set_overlap_exclusions(vt,ee)
        with self.a.resident():
            self._project(current,proposed,after,initial=initial)
        # This witnesses the actual independently clipped output, not the
        # original proposal. Retirement commits only after all proofs succeed.
        accepted=self._overlap_coords(after)
        if self.prefilter_frozen is not None:
            indices,expected=self.prefilter_frozen
            if accepted[indices].astype("<f4").tobytes()!=expected:
                raise ValueError("Certified static overlap stencil moved during native substep")
        guard.certify_accepted_coords(old,accepted)
        self.overlap_proposals+=1
        self.overlap_excluded[0]+=len(set(vt))
        self.overlap_excluded[1]+=len(set(ee))
        return accepted

    def read_history(self):
        if not self.clean:raise RuntimeError("Discard poisoned epoch before continuing")
        return self.opt.read_history()
    def substep(self,x,inertia,target,hgrad,hupdate,hscale,planes,*,dm=None,body_stiffness=None,
                cloth_stiffness=None,want_reference=False,iterations=None,pin_boundary=None,
                attachment_targets=None,read_history=True):
        if not self.clean:raise RuntimeError("Discard poisoned epoch before continuing")
        self.clean=False
        s=self.s;a=self.a;n=s.force.n
        it=s.iterations if iterations is None else int(iterations)
        if not 0<it<=s.iterations:raise ValueError("Diagnostic iteration count out of range")
        tick=time.perf_counter()
        x=checked(x,(n,3),F,"initial",True)
        target=checked(target,(n,3),F,"target",True)
        g=self.ground
        if g is not None:g.check_start(x)
        inertia=checked(inertia,(n,3),F,"inertia",True)
        for dev,cpu in ((self.x,x),(self.inertia,inertia),(self.target,target)):
            a.write(dev,cpu.tobytes())
        amendments={}
        if pin_boundary is not None:amendments["pin_boundary"]=pin_boundary
        if attachment_targets is not None:amendments["attachment_targets"]=attachment_targets
        if self._packed_io:
            self.force.begin_inputs(planes,changed_metric=dm,**amendments)
            self.dat.begin(clear_fault=False,clear_refresh=False)
            self.opt.begin(hgrad,hupdate,hscale,clear_err=False)
        else:
            self.force.begin(planes,changed_metric=dm,**amendments)
            self.dat.begin()
            self.opt.begin(hgrad,hupdate,hscale)
        limit=8 if s.force.gravity and s.initial_strategy!="inertial" else 1
        pose=float(np.abs(x).max())+float(np.abs(target).max())+1.0
        delta=target.astype("f8")-x.astype("f8")
        if g is not None:
            # The boundary-only reseed shortcut must bound the *clipped*
            # target motion. Across iterations all actual clipping stays on
            # the device; this updates only the host's conservative bound.
            m=g.free & (target[:g.nc,1]<g.level)
            if np.any(m):
                delta[:g.nc,1][m]=g.level-x[:g.nc,1][m].astype("f8")
                pose+=abs(g.level)
        dist=np.linalg.norm(delta,axis=1).max()
        if float(dist)+1e-5*pose < s.dat_radius*.5:limit=1
        cur,after=self.x,self.ps0
        prior_overlap=tuple(self.overlap_excluded) if self.overlap_guard is not None else ()
        retired_steps=0
        retired_start=None
        overlap_verts=self.overlap_index.size//4 if self.overlap_guard is not None else 0
        g_fault=g.fault if g is not None else self.dat.fault
        has_g=Scalar(C.c_int32,int(g is not None))
        if self.overlap_guard is None:
            with a.resident():
                if self._packed_io:
                    a.dispatch("clear_substep_faults",1,self.dat.fault,self.force.sticky,self.opt.err,g_fault,has_g)
                if self.receipts:
                    self.broad.reseed(cur)
                else:
                    self.broad.initialize(cur)
                initial_target=self.dat.prepare_initial_target(self.target)
                for j in range(limit):
                    proposed=initial_target if j==0 else self.dat.choose(initial_target,cur)
                    self._project(cur,proposed,after,initial=True)
                    self.broad.enqueue(after,self.dat.refresh)
                    cur,after=after,self.ps1 if after is self.ps0 else self.ps0
                for _ in range(it):
                    grad=self.force.evaluate(cur,self.inertia,self.x,self.broad,body_stiffness=body_stiffness,
                                             cloth_stiffness=cloth_stiffness)
                    proposal=self.opt.step(grad,cur,self.inertia)
                    self._project(cur,proposal,after)
                    self.opt.accept(after,cur)
                    self.broad.enqueue(after,self.dat.refresh)
                    cur,after=after,cur
                if self._packed_io:
                    a.dispatch("pack_substep_status",1,self.dat.fault,self.force.sticky,self.broad.fault,
                               self.opt.err,self.broad.counts,g_fault,has_g,self._status_pack)
        elif not np.any(self.overlap_guard.active):
            self._static_overlap_prefilter(x,inertia,target)
            self.dat.set_overlap_exclusions([],[])
            retired_start=x[self.overlap_guard.pairs].astype(np.float64)
            with a.resident():
                if self._packed_io:
                    a.dispatch("clear_substep_faults",1,self.dat.fault,self.force.sticky,self.opt.err,g_fault,has_g)
                if self.receipts:
                    self.broad.reseed(cur)
                else:
                    self.broad.initialize(cur)
                initial_target=self.dat.prepare_initial_target(self.target)
                for j in range(limit):
                    proposed=initial_target if j==0 else self.dat.choose(initial_target,cur)
                    self._project(cur,proposed,after,initial=True)
                    a.dispatch("gather_overlap_stencils_slot",overlap_verts,after,self.overlap_index,
                               self.overlap_history,Scalar(C.c_int32,retired_steps*overlap_verts))
                    retired_steps+=1
                    self.broad.enqueue(after,self.dat.refresh)
                    cur,after=after,self.ps1 if after is self.ps0 else self.ps0
                for _ in range(it):
                    grad=self.force.evaluate(cur,self.inertia,self.x,self.broad,body_stiffness=body_stiffness,
                                             cloth_stiffness=cloth_stiffness)
                    proposal=self.opt.step(grad,cur,self.inertia)
                    self._project(cur,proposal,after)
                    a.dispatch("gather_overlap_stencils_slot",overlap_verts,after,self.overlap_index,
                               self.overlap_history,Scalar(C.c_int32,retired_steps*overlap_verts))
                    retired_steps+=1
                    self.opt.accept(after,cur)
                    self.broad.enqueue(after,self.dat.refresh)
                    cur,after=after,cur
                if self._packed_io:
                    a.dispatch("pack_substep_status",1,self.dat.fault,self.force.sticky,self.broad.fault,
                               self.opt.err,self.broad.counts,g_fault,has_g,self._status_pack)
        else:
            self._static_overlap_prefilter(x,inertia,target)
            accepted=None
            with a.resident():
                if self._packed_io:
                    a.dispatch("clear_substep_faults",1,self.dat.fault,self.force.sticky,self.opt.err,g_fault,has_g)
                if self.receipts:
                    self.broad.reseed(cur)
                else:
                    self.broad.initialize(cur)
                initial_target=self.dat.prepare_initial_target(self.target)
            rem_initial=limit
            rem_it=it
            for j in range(limit):
                with a.resident():
                    proposed=initial_target if j==0 else self.dat.choose(initial_target,cur)
                accepted=self._guarded_project(cur,proposed,after,initial=True,old=accepted)
                with a.resident():
                    self.broad.enqueue(after,self.dat.refresh)
                cur,after=after,self.ps1 if after is self.ps0 else self.ps0
                rem_initial=limit-1-j
                if not np.any(self.overlap_guard.active):
                    break
            if np.any(self.overlap_guard.active):
                for k in range(it):
                    with a.resident():
                        grad=self.force.evaluate(cur,self.inertia,self.x,self.broad,body_stiffness=body_stiffness,
                                                 cloth_stiffness=cloth_stiffness)
                        proposal=self.opt.step(grad,cur,self.inertia)
                    accepted=self._guarded_project(cur,proposal,after,old=accepted)
                    with a.resident():
                        self.opt.accept(after,cur)
                        self.broad.enqueue(after,self.dat.refresh)
                    cur,after=after,cur
                    rem_it=it-1-k
                    if not np.any(self.overlap_guard.active):
                        break
            if not np.any(self.overlap_guard.active) and (rem_initial>0 or rem_it>0):
                self.dat.set_overlap_exclusions([],[])
                retired_start=accepted
                with a.resident():
                    for _ in range(rem_initial):
                        proposed=self.dat.choose(initial_target,cur)
                        self._project(cur,proposed,after,initial=True)
                        a.dispatch("gather_overlap_stencils_slot",overlap_verts,after,self.overlap_index,
                                   self.overlap_history,Scalar(C.c_int32,retired_steps*overlap_verts))
                        retired_steps+=1
                        self.broad.enqueue(after,self.dat.refresh)
                        cur,after=after,self.ps1 if after is self.ps0 else self.ps0
                    for _ in range(rem_it):
                        grad=self.force.evaluate(cur,self.inertia,self.x,self.broad,body_stiffness=body_stiffness,
                                                 cloth_stiffness=cloth_stiffness)
                        proposal=self.opt.step(grad,cur,self.inertia)
                        self._project(cur,proposal,after)
                        a.dispatch("gather_overlap_stencils_slot",overlap_verts,after,self.overlap_index,
                                   self.overlap_history,Scalar(C.c_int32,retired_steps*overlap_verts))
                        retired_steps+=1
                        self.opt.accept(after,cur)
                        self.broad.enqueue(after,self.dat.refresh)
                        cur,after=after,cur
                    if self._packed_io:
                        a.dispatch("pack_substep_status",1,self.dat.fault,self.force.sticky,self.broad.fault,
                                   self.opt.err,self.broad.counts,g_fault,has_g,self._status_pack)
            elif self._packed_io:
                with a.resident():
                    a.dispatch("pack_substep_status",1,self.dat.fault,self.force.sticky,self.broad.fault,
                               self.opt.err,self.broad.counts,g_fault,has_g,self._status_pack)
        overlap_hist_raw=None
        if self._packed_io:
            out_req=a.read_async(cur)
            frac_req=a.read_async(self.dat.fraction)
            ref_req=a.read_async(self.broad.reference) if want_reference else None
            hist_reqs=(a.read_async(self.opt.hgrad),a.read_async(self.opt.hupdate),
                       a.read_async(self.opt.hscale)) if read_history else None
            skip_req=a.read_async(self.dat.overlap_skip_count) if self.overlap_guard is not None else None
            overlap_hist_req=a.read_async(self.overlap_history) if retired_steps>0 else None
            dat_f,force_f,bf_flags,bf_vt,bf_ee,opt_err,count_vt,count_ee,ground_f=struct.unpack(
                _STATUS_FMT,a.read(self._status_pack))
            self.dat.check_status(dat_f,ground_f)
            self.force.check_status(force_f)
            self.broad.check_boundary_status(bf_flags,bf_vt,bf_ee)
            self.opt.finish_status(opt_err,read_history=False)
            if hist_reqs is not None:
                last_g=hist_reqs[0].as_array(F,(n,3))
                last_u=hist_reqs[1].as_array(F,(n,3))
                scale=hist_reqs[2].as_array(F,(self.opt.d,3))
                for arr in (last_g,last_u,scale):
                    if not np.isfinite(arr).all():raise FloatingPointError("OpenCL history no longer finite")
            else:
                last_g=last_u=scale=None
            out=out_req.as_array("<f4",(n,3))
            if not np.isfinite(out).all():raise FloatingPointError("Finite positions required")
            fraction=frac_req.as_array("<f4")
            if not (np.isfinite(fraction).all() and np.all((0<=fraction)&(fraction<=1))):
                raise FloatingPointError("Unsupported truncation state")
            counts=(int(count_vt),int(count_ee))
            if not (0<=counts[0]<=s.broad.vt_capacity and 0<=counts[1]<=s.broad.ee_capacity):
                raise FloatingPointError("Invalid packed OpenCL pair counts")
            reference=ref_req.as_array("<f4",(n,3)) if ref_req is not None else None
            if skip_req is not None:
                observed=struct.unpack("<II",skip_req.raw())
                if any(v>r-p for v,r,p in zip(observed,self.overlap_excluded,prior_overlap)):
                    raise RuntimeError("Native overlap filter accounting exceeds approved keys")
                for k,v in enumerate(observed):
                    self.overlap_actual_skipped[k]+=v
            if overlap_hist_req is not None:
                overlap_hist_raw=overlap_hist_req.as_array("<f4")
        else:
            self.dat.check();self.force.check()
            self.broad.check_boundary()
            last_g,last_u,scale=self.opt.finish() if read_history else self.opt.finish(read_history=False)
            out=np.frombuffer(a.read(cur),dtype="<f4").copy().reshape(n,3)
            if not np.isfinite(out).all():raise FloatingPointError("Finite positions required")
            fraction=np.frombuffer(a.read(self.dat.fraction),dtype="<f4").copy()
            if not (np.isfinite(fraction).all() and np.all((0<=fraction)&(fraction<=1))):
                raise FloatingPointError("Unsupported truncation state")
            counts=tuple(int(k) for k in np.frombuffer(a.read(self.broad.counts),dtype="<i4"))
            if len(counts)!=2 or not (0<=counts[0]<=s.broad.vt_capacity and 0<=counts[1]<=s.broad.ee_capacity):
                raise FloatingPointError("Invalid OpenCL pair counts")
            reference=None
            if want_reference:
                reference=np.frombuffer(a.read(self.broad.reference),dtype="<f4").copy().reshape(n,3)
            if self.overlap_guard is not None:
                observed=struct.unpack("<II",a.read(self.dat.overlap_skip_count))
                if any(v>r-p for v,r,p in zip(observed,self.overlap_excluded,prior_overlap)):
                    raise RuntimeError("Native overlap filter accounting exceeds approved keys")
                for k,v in enumerate(observed):
                    self.overlap_actual_skipped[k]+=v
            if retired_steps>0:
                overlap_hist_raw=np.frombuffer(a.read(self.overlap_history),dtype="<f4").copy()
        if retired_steps>0:
            hist=overlap_hist_raw[:retired_steps*overlap_verts*3].reshape((retired_steps,*self.overlap_shape))
            self.overlap_samples+=1
            if not np.isfinite(hist).all():
                raise FloatingPointError("Nonfinite OpenCL initial overlap stencil")
            if self.prefilter_frozen is not None:
                indices,expected=self.prefilter_frozen
                for step_coords in hist:
                    if step_coords[indices].astype("<f4").tobytes()!=expected:
                        raise ValueError("Certified static overlap stencil moved during native substep")
            self.overlap_guard.certify_retired_trajectory(retired_start,hist.astype(np.float64))
            self.overlap_proposals+=retired_steps
        self.receipts.append({"iterations":it,"initial_limit":limit,"counts":counts,
             "seconds":time.perf_counter()-tick})
        self.clean=True
        return BoundaryResult(out,last_g,last_u,scale,fraction,reference,counts,limit,time.perf_counter()-tick)
    def metrics(self):
        overlap=({} if self.overlap_guard is None else {"initial_overlap_native":{
            "sparse_stencil_readbacks":self.overlap_samples,
            "certified_proposals":self.overlap_proposals,
            "dat_exclusion_requests_vt_ee":list(self.overlap_excluded),
            "dat_pairs_actually_skipped_vt_ee":list(self.overlap_actual_skipped),
            "general_overlap_catalogue_unfiltered_for_force":True,
            "static_zero_force_prefilter_proved_vt_ee":list(self.prefilter_proved),
            "static_zero_force_added_exclusion_keys_vt_ee":list(self.prefilter_added),
            "static_zero_force_prefilter_substeps":self.prefilter_substeps,
            "retired":int((~self.overlap_guard.active).sum()),
        }})
        if getattr(self.s.broad,"component_filter",False):
            overlap["component_rejection_counts"]=self.broad.component_rejection_counts()
        return {**overlap,"solved_substeps":len(self.receipts),"iterations":sum(k["iterations"] for k in self.receipts),
                "steps":self.receipts.copy(),"device":self.a.report(),"optimizer_calls":self.opt.calls,
                "optimizer_accepted":self.opt.accepts,"backend":"opencl_rx6650xt", "cpu_fallback":False}
    def close(self):
        if self.owned and not self.a.closed:self.a.close()
    def __enter__(self):return self
    def __exit__(self,t,e,tb):self.close()
