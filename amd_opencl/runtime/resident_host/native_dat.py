"""Resident dynamic-catalogue DAT, non-diagnostic production program source.

Based on the already signed projection operators. Host never reads counts or
fractions inside an iteration. This module refuses changes to the reviewed
diagnostic source before applying the byte-level forward-only transformation.
"""
from pathlib import Path
import ctypes as C
import hashlib
import math
import numpy as np

H=Path(__file__).resolve().parent
PINS={
 "vt_port/vt_dat_active.cl":"85bd06bf4eddce1ef8b9c9a0b6516e00bede13e641d2b92b4871e1d0fa985091",
 "ee_port/ee_dat_active.cl":"9073e4d26ad17d8e58920ea6a84289e4cb450628b7ca7860a74613fbc444c329",
 "dat_pipeline_port/project_boundary.cl":"2531dfdbce2ec31ab5ecfe29413c5cc349df6852cb834de12618e580a4444657",
}
BOUNDARY=r"""
#pragma OPENCL FP_CONTRACT OFF
__kernel void reset_dat_refresh(__global int *refresh) {
   if(get_global_id(0)==0){refresh[0]=0;refresh[1]=0;}
}
__kernel void choose_initial_now(__global const float* target,__global const float* current,
      __global const int* refresh,__global float* proposal) {
   size_t i=get_global_id(0);
   vstore3(refresh[0]?vload3(i,target):vload3(i,current),i,proposal);
}
"""
def one(x,b,a):
    if x.count(b)!=1:raise ValueError("Unknown contracted DAT source around "+b[:70])
    return x.replace(b,a,1)

def locked(name):
    b=(H.parent/name).read_bytes()
    if hashlib.sha256(b).hexdigest()!=PINS[name]:
        raise ValueError("Review required for source "+name)
    return b.decode("utf-8-sig").replace("\r\n","\n")

def make_dat_source(*, overlap=False):
    v=locked("vt_port/vt_dat_active.cl")
    e=locked("ee_port/ee_dat_active.cl")
    p=locked("dat_pipeline_port/project_boundary.cl")
    common_args="""__global const int* counts,__global const int* broad_fault,int max_pairs,
                           int nvertices,int nprimitive,float gamma) {"""
    for is_vt in (True,False):
        s=v if is_vt else e
        old="vt_dat_trace" if is_vt else "ee_dat_trace"
        new="resident_vt_clip" if is_vt else "resident_ee_clip"
        s=one(s,"__kernel void "+old,"__kernel void "+new)
        tail="__global float* diagnostics,float gamma) {"
        if not is_vt: tail="__global float* diagnostics,float gamma) {";s=one(s,tail,"volatile __global uint* fault,"+common_args)
        else:s=one(s,tail,common_args)
        if is_vt:
            s=one(s,"    const size_t row=get_global_id(0);\n    const int2 pair=pairs[row];", """    const size_t _lane=get_global_id(0), _stride=get_global_size(0);
    int nc=counts[0];
    if(broad_fault[0] || *fault) return;
    if(nc<0 || nc>max_pairs) { if(_lane==0) atomic_or(fault,2u); return; }
    for(size_t row=_lane;row<(size_t)nc;row+=_stride) {
    if(broad_fault[0] || *fault) return;
    const int2 pair=pairs[row];
    if(pair.x<0 || pair.x>=nvertices || pair.y<0 || pair.y>=nprimitive) { atomic_or(fault,2u); continue; }""")
            s=one(s,"""    __global float* out=diagnostics+row*ROW;
    for (uint i=0;i<13u;++i) out[i]=0.0f;
    vstore4((float4)(1.0f),0,out+13);
""","")
            s=one(s,"    if (separated(vload3(2*v,vb),vload3(2*v+1,vb),vload3(2*f,fb),vload3(2*f+1,fb))) return;",
                  "    if (separated(vload3(2*v,vb),vload3(2*v+1,vb),vload3(2*f,fb),vload3(2*f+1,fb))) continue;")
            s=one(s,"    if (lensq(dv)==0.0f && lensq(da)==0.0f && lensq(db)==0.0f && lensq(dc)==0.0f) return;",
                  "    if (lensq(dv)==0.0f && lensq(da)==0.0f && lensq(db)==0.0f && lensq(dc)==0.0f) continue;")
            s=one(s,"    out[0]=1.0f; out[1]=s.gap; out[2]=eps;\n","")
            s=one(s,"    if (s.gap<=0.0f) return;","    if (s.gap<=0.0f) continue;")
            s=one(s,"""    out[0]=2.0f;out[3]=ratio;
    vstore3(n,0,out+4);vstore3(s.support,0,out+7);vstore3(plane,0,out+10);vstore4(raw,0,out+13);
""","")
            s=one(s,"    clip_min(fractions+q.y,raw.z,fault);clip_min(fractions+q.z,raw.w,fault);\n}",
                  "    clip_min(fractions+q.y,raw.z,fault);clip_min(fractions+q.z,raw.w,fault);\n    }\n}")
        else:
            s=one(s,"    const size_t i=get_global_id(0);\n    const int2 ids=pairs[i];", """    const size_t _lane=get_global_id(0), _stride=get_global_size(0);
    int nc=counts[1];
    if(broad_fault[0] || *fault) return;
    if(nc<0 || nc>max_pairs) { if(_lane==0) atomic_or(fault,2u); return; }
    for(size_t i=_lane;i<(size_t)nc;i+=_stride) {
    if(broad_fault[0] || *fault) return;
    const int2 ids=pairs[i];
    if(ids.x<0 || ids.x>=nprimitive || ids.y<=ids.x || ids.y>=nprimitive) { atomic_or(fault,2u); continue; }""")
            s=one(s,"""    __global float* out=diagnostics+i*ROW_WORDS;
    for (uint k=0;k<13u;++k) out[k]=0.0f;
    vstore4((float4)(1.0f),0,out+13);
""","")
            s=one(s,"""    if (aabbs_separated(vload3(2*ids.x,bounds),vload3(2*ids.x+1,bounds),
                        vload3(2*ids.y,bounds),vload3(2*ids.y+1,bounds))) return;""",
                  """    if (aabbs_separated(vload3(2*ids.x,bounds),vload3(2*ids.x+1,bounds),
                        vload3(2*ids.y,bounds),vload3(2*ids.y+1,bounds))) continue;""")
            s=one(s,"    if (len_sq(da0)==0.0f && len_sq(da1)==0.0f && len_sq(db0)==0.0f && len_sq(db1)==0.0f) return;",
                  "    if (len_sq(da0)==0.0f && len_sq(da1)==0.0f && len_sq(db0)==0.0f && len_sq(db1)==0.0f) continue;")
            s=one(s,"""    out[0]=1.0f;
    out[1]=sep.gap;
    out[2]=eps;
""","")
            s=one(s,"    if (sep.gap<=0.0f) return;","    if (sep.gap<=0.0f) continue;")
            s=one(s,"""    out[0]=2.0f; out[3]=ratio;
    vstore3(n,0,out+4);
    vstore3(sep.support,0,out+7);
    vstore3(plane,0,out+10);
    vstore4(t,0,out+13);
""","""    if(!all(isfinite(t)) || any(t<0.0f) || any(t>1.0f) ||
        any((as_uint4(t)&0x80000000u)!=(uint4)(0u))) { atomic_or(fault,4u); continue; }
""")
            s=one(s,"    clip_min(fractions,eb.x,t.z); clip_min(fractions,eb.y,t.w);\n}",
                  "    clip_min(fractions,eb.x,t.z); clip_min(fractions,eb.y,t.w);\n    }\n}")
        if is_vt:v=s
        else:e=s
    if overlap:
        # Only in the explicit overlap mode. Full force catalogue is retained;
        # DAT receives proposal-local certified primitive subsets.
        decl = "int nvertices,int nprimitive,float gamma) {"
        args = ("int nvertices,int nprimitive,float gamma,"
                "__global const long *exclusions,int exclusion_count,volatile __global uint* skip_count) {")
        for is_vt in (True,False):
            src=v if is_vt else e
            src=one(src,decl,args)
            pair="pair" if is_vt else "ids"
            anchor=("    const int v=pair.x,f=pair.y;" if is_vt else
                    "    const int2 ea=edges[ids.x],eb=edges[ids.y];")
            code=(
                "    long key=(long)"+pair+".x*(long)nprimitive+(long)"+pair+".y;\n"
                "    int lo=0,hi=exclusion_count;\n"
                "    while(lo<hi){int mid=lo+(hi-lo)/2; "
                "if(exclusions[mid]<key)lo=mid+1;else hi=mid;}\n"
                "    if(lo<exclusion_count && exclusions[lo]==key){atomic_inc(skip_count+"+
                ("0" if is_vt else "1")+");continue;}\n")
            src=one(src,anchor,code+anchor)
            if is_vt:v=src
            else:e=src
    return tuple(q.encode() for q in (v,e,p+"\n"+BOUNDARY))

class NativeDAT:
    def __init__(self,arena,scalar,n,nf,ne,vc,ec,*,radius,gamma,tag="dat/",ground=None,overlap=False):
        if (not all(isinstance(t,int) and t>0 for t in (n,nf,ne,vc,ec)) or not all(map(math.isfinite,(radius,gamma)))
            or radius<=0 or not 0<gamma<1):
            raise ValueError("Unsupported DAT domain")
        self.n,self.nf,self.ne,self.vc,self.ec=n,nf,ne,vc,ec
        self._vt_hint=None
        self._ee_hint=None
        self.a=arena;self.S=scalar
        if ground is not None and (ground.a is not arena or ground.n!=n):
            raise ValueError("GroundDAT must share the DAT queue and vertex order")
        self.ground=ground
        self.radius=float(radius);self.gamma=float(gamma)
        self.overlap=bool(overlap)
        v,e,p=make_dat_source(overlap=True) if self.overlap else make_dat_source()
        arena.compile(v,("init_vt_projection","build_vt_face_bounds","resident_vt_clip"))
        arena.compile(e,("build_ee_bounds","resident_ee_clip"))
        arena.compile(p,("apply_dat_truncation","reset_dat_refresh","choose_initial_now"))
        self.d=arena.reserve(tag+"delta",12*n)
        self.vb=arena.reserve(tag+"vertex_bounds",24*n)
        self.fb=arena.reserve(tag+"face_bounds",24*nf);self.eb=arena.reserve(tag+"edge_bounds",24*ne)
        self.fraction=arena.reserve(tag+"fraction",4*n)
        self.refresh=arena.reserve(tag+"refresh",8)
        self.budget=arena.reserve(tag+"budget",4*n)
        self.fault=arena.reserve(tag+"fault",4)
        self.choice=arena.reserve(tag+"initial_choice",12*n)
        if self.overlap:
            # Per authorized pair at most 6 VT and 9 EE primitive witnesses.
            self.overlap_cap=(256*6,256*9)
            self.overlap_buffers=tuple(arena.reserve(tag+"overlap_"+k,8*c)
                for k,c in zip(("vt","ee"),self.overlap_cap))
            self.overlap_counts=(0,0)
            self.overlap_skip_count=arena.reserve(tag+"overlap_actual_skipped",8)

    def set_overlap_exclusions(self, vt, ee):
        if not self.overlap:
            raise ValueError("No proposal-local overlap stage")
        counts=[]
        for keys,cap,buf,limit in zip((vt,ee),self.overlap_cap,self.overlap_buffers,
                                      (self.n*self.nf,self.ne*self.ne)):
            keys=np.asarray(sorted(set(keys)),dtype="<i8")
            if (len(keys)>cap or (len(keys) and (keys[0]<0 or keys[-1]>=limit))):
                raise ValueError("Overlap certificate keys outside resident DAT ABI")
            full=np.zeros(cap,dtype="<i8")
            full[:len(keys)]=keys
            self.a.write(buf,full.tobytes())
            counts.append(len(keys))
        self.overlap_counts=tuple(counts)
    def exclusion_args(self,i):
        return (self.overlap_buffers[i],self.qi(self.overlap_counts[i]),self.overlap_skip_count) if self.overlap else ()

    def set_dispatch_hint(self, vt_hint, ee_hint):
        self._vt_hint=None if vt_hint is None else max(0,int(vt_hint))
        self._ee_hint=None if ee_hint is None else max(0,int(ee_hint))
    @staticmethod
    def _pair_lanes(hint, capacity, *, min_lanes=256, align=256, initial_lanes=16384):
        cap=int(capacity)
        floor=min(min_lanes,cap)
        raw=min(cap,initial_lanes) if hint is None else hint+max(hint//4,align)
        aligned=((raw+align-1)//align)*align
        return max(floor,min(cap,aligned))
    def qi(self,v):return self.S(C.c_int32,int(v))
    def qf(self,v):return self.S(C.c_float,float(v))
    def begin(self,*,clear_fault=True,clear_refresh=True):
        if self.overlap:self.a.write(self.overlap_skip_count,bytes(8))
        if clear_refresh:self.a.write(self.refresh,bytes(8))
        if clear_fault:
            self.a.write(self.fault,bytes(4))
            if self.ground is not None:self.ground.begin()
    def prepare_initial_target(self,target):
        g=self.ground
        return target if g is None else g.clip(target,g.initial_target)
    def choose(self,target,current):
        if self.ground is not None and target is not self.ground.initial_target:
            raise ValueError("The predictor target must be clipped before DAT refresh selection")
        self.a.dispatch("choose_initial_now",self.n,target,current,self.refresh,self.choice)
        return self.choice
    def step(self,current,proposed,after,reference,faces,edges,counts,vt_pairs,ee_pairs,broad_fault,*,track=-1,
             initial=False):
        if len({b.name for b in (current,proposed,after,reference)})!=4 or not -1<=track<self.n:
            raise ValueError("Disjoint DAT buffers required")
        g=self.ground
        if g is not None:
            if initial:
                if proposed is not g.initial_target and proposed is not self.choice:
                    raise ValueError("The initial DAT pass requires a prepared target")
                # A no-refresh selection already chose current. Clamping it
                # now could move an admissible (within tolerance) resting row
                # after the CPU path would have stopped initializing.
            else:
                if any(b.name==g.clipped.name for b in (current,proposed,after,reference)):
                    raise ValueError("The GroundDAT scratch may not alias physical DAT state")
                proposed=g.clip(proposed,g.clipped)
        L=self.a.dispatch
        L("reset_dat_refresh",1,self.refresh)
        L("init_vt_projection",self.n,current,proposed,self.d,self.vb,self.fraction)
        L("build_vt_face_bounds",self.nf,current,self.d,faces,self.fb)
        L("build_ee_bounds",self.ne,current,self.d,edges,self.eb)
        vt_lanes=self._pair_lanes(self._vt_hint,self.vc)
        ee_lanes=self._pair_lanes(self._ee_hint,self.ec)
        L("resident_vt_clip",vt_lanes,current,self.d,faces,vt_pairs,self.vb,self.fb,self.fraction,self.fault,
          counts,broad_fault,self.qi(self.vc),self.qi(self.n),self.qi(self.nf),self.qf(self.gamma),*self.exclusion_args(0))
        L("resident_ee_clip",ee_lanes,current,self.d,edges,ee_pairs,self.eb,self.fraction,self.fault,
          counts,broad_fault,self.qi(self.ec),self.qi(self.n),self.qi(self.ne),self.qf(self.gamma),*self.exclusion_args(1))
        L("apply_dat_truncation",self.n,reference,current,self.d,self.fraction,self.qf(self.radius),
          after,self.qf(self.radius*(1.-1e-6)),self.qi(track),self.refresh,self.budget)
        if g is not None:g.inspect_accepted(after)
        return self.refresh
    def check_status(self,fault_word,ground_fault_word=0):
        if int(fault_word):raise FloatingPointError("Invalid resident DAT fraction/candidate")
        if self.ground is not None:self.ground.check_status(ground_fault_word)
    def check(self):
        fault_word=int.from_bytes(self.a.read(self.fault),"little")
        if fault_word:raise FloatingPointError("Invalid resident DAT fraction/candidate")
        if self.ground is not None:self.ground.check()
