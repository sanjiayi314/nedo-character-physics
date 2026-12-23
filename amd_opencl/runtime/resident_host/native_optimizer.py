"""Private NativeOpenCL optimizer: gradients -> proposal and explicit post-DAT history.

No GPU import is necessary to construct the independent array contract.
Device methods require the owner's tested Arena and are not a CPU fallback.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import ctypes as C
import math
import numpy as np

HERE=Path(__file__).resolve().parent
LOWER=-11.0
UPPER=-6.5
SHAPES=((9,96),(96,96),(96,96),(96,384),(384,96),(96,96),(96,3),(96,96),(96,3))
APOS=(("feat","x0"),("sil0","x1"),("emb","prj"),("norm1","mlp0"),("gelu","mlp1"),
      ("norm2","direction0"),("sil1","d0"),("pooled","s0"),("sil2","s1"))
AFTER=(
 ("dense",0),("silu","x0","sil0"),("dense",1),("norm",0,"x1","norm0"),
 ("graph","norm0","emb"),("dense",2),("norm",1,"x2","norm1"),("dense",3),
 ("gelu","mlp0","gelu"),("dense",4),("norm",2,"x3","norm2"),("dense",5),
 ("silu","direction0","sil1"),("dense",6),("pool","norm2","pooled"),("dense",7),
 ("silu","s0","sil2"),("dense",8)
)
NATIVE={
 "nef_full":("free_rms.cl","features_221.cl","optimizer_port/terminal/legacy_vml_221.cl"),
 "heads":("optimizer_port/dense/optimizer_dense_221.cl","optimizer_port/optimizer_layers.cl",
          "optimizer_port/optimizer_fp64_silu.cl","optimizer_port/graph_pool/optimizer_graph_pool_221.cl"),
 "terminal":("optimizer_port/terminal/legacy_vml_221.cl","optimizer_port/terminal/optimizer_terminal_221.cl"),
}
ACCEPT=b"""
// SPDX-License-Identifier: Apache-2.0
#pragma OPENCL FP_CONTRACT OFF
__kernel void history_accept221(__global const float* projected,__global const float* before_dat,
                                 __global float* delta,volatile __global uint* invalid) {
    size_t i=get_global_id(0);
    float3 v=vload3(i,projected)-vload3(i,before_dat);
    if(!all(isfinite(v))) atomic_or(invalid,8u);
    vstore3(v,i,delta);
}
__kernel void adopt_scaled_history221(__global const float* network_safe,__global float* permanent_scale,float dat_upper) {
    size_t j=get_global_id(0);permanent_scale[j]=fmin(network_safe[j],dat_upper);
}
"""
I=np.dtype("<i4"); F=np.dtype("<f4"); U=np.dtype("<u4"); D=np.dtype("<f8")

def checked(a,shape,dtype,name,finite=False):
    a=np.asarray(a)
    if a.dtype!=np.dtype(dtype) or a.shape!=tuple(shape) or (finite and not np.isfinite(a).all()):
        raise ValueError((name,a.shape,a.dtype,tuple(shape),dtype))
    return np.ascontiguousarray(a)

@dataclass(frozen=True)
class OptSpec:
    ids:np.ndarray
    group:np.ndarray
    off:np.ndarray
    row:np.ndarray
    src:np.ndarray
    pins:np.ndarray
    weights:tuple
    bias:tuple
    gamma:np.ndarray
    beta:np.ndarray
    eps:np.ndarray
    dat_upper:float

    @property
    def n(self):return len(self.ids)
    @property
    def domains(self):return len(self.off)-1

    def validate(self):
        n=self.n;d=self.domains
        if not 0<n<=32768 or not 0<d<=128 or not math.isfinite(self.dat_upper) or not LOWER<=self.dat_upper<=UPPER:
            raise ValueError("Out-of-contract domain size or DAT scale limit")
        if any(not isinstance(x,np.ndarray) for x in (self.ids,self.group,self.off,self.row,self.src,self.pins)):
            raise ValueError("Explicit typed CPU arrays required")
        ids,group,off,row,src,pins=(checked(x,s,I,k) for x,s,k in (
            (self.ids,(n,),"ids"),(self.group,(n,),"group"),(self.off,(d+1,),"off"),(self.row,(n+1,),"row"),(self.src,(len(self.src),),"src"),(self.pins,(n,),"pins")))
        if not (np.array_equal(np.sort(ids),np.arange(n)) and off[0]==0 and off[-1]==n and np.all(np.diff(off)>0)
                and row[0]==0 and row[-1]==len(src)>0 and np.all(np.diff(row)>0) and np.all((pins==0)|(pins==1))
                and np.array_equal(group,np.repeat(np.arange(d,dtype=I),np.diff(off)))
                and src.min()>=0 and src.max()<n):
            raise ValueError("Ambiguous graph mapping or non-unique vertex domain")
        if np.any(np.diff(off)<8):
            raise ValueError("AMD OpenCL preview requires at least eight points in each optimizer domain")
        if np.any(group[src]!=np.repeat(group,np.diff(row))):raise ValueError("Cross-domain graph edge")
        if len(self.weights)!=len(SHAPES) or len(self.bias)!=len(SHAPES):raise ValueError("Expected nine affine layers")
        for j,(a,b) in enumerate(SHAPES):
            checked(self.weights[j],(a,b),F,f"weights{j}",True);checked(self.bias[j],(b,),F,f"bias{j}",True)
        checked(self.gamma,(3,96),F,"LayerNorm weight",True)
        checked(self.beta,(3,96),F,"LayerNorm bias",True)
        checked(self.eps,(3,),F,"LayerNorm eps",True)
        if np.any(self.eps<=0):raise ValueError("Bad LayerNorm eps")
        return self

    @classmethod
    def from_cpu_optimizer(cls,optimizer,pinned,dat_upper):
        """Exact host model adapters; no CPU inference in the device loop."""
        import torch
        def cpu(t,dtype):
            if not isinstance(t,torch.Tensor) or t.device.type!="cpu" or t.dtype!=dtype:
                raise ValueError("Trusted CPU PyTorch data required")
            return t.detach().contiguous().numpy()
        net=optimizer.network
        if net.training or net.width!=96 or net.depth!=1 or len(net.blocks)!=1 or optimizer.is_fused:
            raise ValueError("Requires the pinned eval-mode width96/depth1 CPU network")
        b=net.blocks[0]
        for seq,act in zip((net.input_encoder,b.mlp,net.direction_head,net.scale_head),
                           (torch.nn.SiLU,torch.nn.GELU,torch.nn.SiLU,torch.nn.SiLU)):
            if len(seq)!=3 or not isinstance(seq[1],act):raise ValueError("Modified architecture")
        if b.mlp[1].approximate!="none":raise ValueError("Modified GELU")
        ids=[]; group=[];off=[0];row=[0];src=[];edgebias=0
        for j,(ix,graph,old) in enumerate(optimizer.domains):
            ii=cpu(ix,torch.long);rp=cpu(graph.row_ptr,torch.long);nb=cpu(graph.neighbors,torch.long)
            if (len(ii)==0 or rp.shape!=(len(ii)+1,) or rp[0]!=0 or rp[-1]!=len(nb)
              or np.any(np.diff(rp)<=0) or np.any((nb<0)|(nb>=len(ii))) or old.inner is not net
              or float(old.min_log_scale)!=LOWER or float(old.max_log_scale)!=UPPER):
                raise ValueError("Modified or malformed domain")
            row.extend((rp[1:]+edgebias).tolist());src.extend((nb+off[-1]).tolist())
            ids.extend(ii.tolist());group.extend([j]*len(ii));off.append(len(ids));edgebias+=len(nb)
        assert off[-1]==int(optimizer.n) and len(off)-1==len(optimizer.domain_order)
        linears=(net.input_encoder[0],net.input_encoder[2],b.projection,b.mlp[0],b.mlp[2],
                 net.direction_head[0],net.direction_head[2],net.scale_head[0],net.scale_head[2])
        norms=(b.norm1,b.norm2,net.output_norm)
        if not all(isinstance(k,torch.nn.Linear) for k in linears) or not all(isinstance(k,torch.nn.LayerNorm) for k in norms):
            raise ValueError("Modified layer types")
        return cls(*(np.asarray(v,dtype=I) for v in (ids,group,off,row,src,cpu(pinned,torch.bool))),
                   tuple(np.ascontiguousarray(cpu(k.weight,torch.float32).T) for k in linears),
                   tuple(cpu(k.bias,torch.float32) for k in linears),np.stack([cpu(k.weight,torch.float32) for k in norms]),
                   np.stack([cpu(k.bias,torch.float32) for k in norms]),np.array([k.eps for k in norms],dtype=F),
                   float(dat_upper)).validate()

@lru_cache(maxsize=1)
def exp2_64():
    from decimal import Decimal,localcontext
    with localcontext() as c:
        c.prec=100
        return np.array([float(Decimal(2)**(Decimal(j)/Decimal(64))) for j in range(64)],dtype=D)

class NativeOptimizer:
    def __init__(self,arena,spec,*,tables,sqrt_bytes,tag="opt/"):
        from arena import Scalar
        self.scalar=Scalar
        self.ar=arena;self.spec=spec.validate();self.tag=tag
        n=spec.n;d=spec.domains
        self.n=n;self.d=d
        def source(p):
            f=HERE/p if (HERE/p).is_file() else HERE.parent/p
            return f.read_bytes().decode("utf-8-sig").encode()
        def src(*p):return b"\n".join(source(f) for f in p)
        arena.compile(src("optimizer_port/terminal/legacy_vml_221.cl","free_rms.cl","features_221.cl"),
                      ("rms_iteration221","features_iteration221"))
        arena.compile(src(*NATIVE["heads"]),("dense_affine221","silu_f64_ref221","ln96_stats","ln96_affine",
                      "csr_graph96","gelu_onednn_221","domain_pool96"))
        arena.compile(src(*NATIVE["terminal"])+b"\n"+ACCEPT,("direction_tanh221","scale_controller221",
                      "scatter_update221","apply_pinned_update221","history_accept221","adopt_scaled_history221"))
        if len(sqrt_bytes)!=1<<22 or not isinstance(sqrt_bytes,bytes):
            raise ValueError("Qualified sqrt table bytes required")
        self.sqrt=self.const("sqrt",sqrt_bytes)
        self.tanh,self.exp=[self.const(k,tables[k]) for k in ("tanh","exp")]
        self.exp2=self.const("exp2",exp2_64())
        self.ids,self.group,self.off,self.row,self.src,self.pins=[self.const(k,getattr(spec,k)) for k in ("ids","group","off","row","src","pins")]
        self.w=[self.const(f"w{i}",a) for i,a in enumerate(spec.weights)]
        self.b=[self.const(f"b{i}",a) for i,a in enumerate(spec.bias)]
        self.gamma=[self.const(f"gamma{i}",a) for i,a in enumerate(spec.gamma)]
        self.beta=[self.const(f"beta{i}",a) for i,a in enumerate(spec.beta)]
        self.eps=[self.const(f"eps{i}",np.asarray([v],dtype=F)) for i,v in enumerate(spec.eps)]
        self.hgrad=self.buf("hgrad",n,3);self.hupdate=self.buf("hupdate",n,3);self.hscale=self.buf("logscale",d,3)
        self.err=self.buf("err",1); self.scratch=self.buf("dead",1)
        self.normstats=self.buf("normstats",n,2)
        self.rms=self.buf("rms",d)
        self.framed={}
        for name,rows,w in (
            ("feat",n,9),("x0",n,96),("sil0",n,96),("x1",n,96),("norm0",n,96),("emb",n,96),
            ("prj",n,96),("x2",n,96),("norm1",n,96),("mlp0",n,384),("gelu",n,384),
            ("mlp1",n,96),("x3",n,96),("norm2",n,96),("direction0",n,96),("sil1",n,96),
            ("d0",n,3),("pooled",d,96),("s0",d,96),("sil2",d,96),("s1",d,3),
            ("directions",n,3),("scaleraw",d,3),("scalesafe",d,3),("factors",d,6),
            ("update",n,3),("proposal",n,3)):
            self.framed[name]=self.buf(name,rows,w)
        self.state="idle"
        self.history_resident=False
        self.calls=self.accepts=self.substeps=0

    def const(self,name,a):
        raw=a if isinstance(a,bytes) else np.ascontiguousarray(a).tobytes()
        b=self.ar.reserve(self.tag+name,len(raw));self.ar.write(b,raw);return b

    def buf(self,name,*shape):return self.ar.reserve(self.tag+name,4*math.prod(shape))
    def qi(self,x):return self.scalar(C.c_int32,int(x))
    def qf(self,x):return self.scalar(C.c_float,float(x))
    def qu(self,x):return self.scalar(C.c_uint32,int(x))
    def invalidate_history(self):
        self.history_resident=False
    def begin(self,grad=None,update=None,logscale=None,*,clear_err=True):
        if self.state!="idle":raise RuntimeError("Close prior substep")
        provided=(grad is not None,update is not None,logscale is not None)
        if any(provided) and not all(provided):
            raise ValueError("Provide all three host history arrays or all None to reuse resident history")
        if all(provided):
            for b,a,shape in ((self.hgrad,grad,(self.n,3)),(self.hupdate,update,(self.n,3)),(self.hscale,logscale,(self.d,3))):
                self.ar.write(b,checked(a,shape,F,b.name,True).tobytes())
        elif not self.history_resident:
            raise RuntimeError("Resident optimizer history has not been initialized")
        if clear_err:
            self.ar.write(self.err,bytes(4))
        self.state="ready"

    def step(self,gradient,current,inertia):
        if self.state!="ready":raise RuntimeError("Missing begin() or post-DAT accept()")
        ar=self.ar;x=self.framed;n=self.n;d=self.d
        ar.dispatch("rms_iteration221",d,self.off,self.ids,self.pins,gradient,self.sqrt,self.rms,self.scratch,self.err,self.qi(0))
        ar.dispatch("features_iteration221",n,self.ids,self.group,self.pins,gradient,self.hgrad,self.hupdate,self.hscale,self.rms,
                    self.qf(LOWER),self.qf(UPPER),self.tanh,self.exp,x["feat"])
        for typ,*a in AFTER:
            if typ=="dense":
                j=a[0];u,v=APOS[j];ki,co=SHAPES[j]
                res,post,tail=(x["x1"],x["x2"],n) if j==2 else (x["x2"],x["x3"],n) if j==4 else (self.scratch,self.scratch,0)
                ar.dispatch("dense_affine221",(d if j>=7 else n)*co,x[u],self.w[j],self.b[j],self.group,
                  self.off,res,x[v],post,self.err,*map(self.qi,(ki,co,j,tail)))
            elif typ=="silu":
                u,v=a;ar.dispatch("silu_f64_ref221",x[v].size//4,x[u],self.exp2,x[v])
            elif typ=="norm":
                j,u,v=a
                ar.dispatch("ln96_stats",n,x[u],self.normstats,self.eps[j],self.qu(n))
                ar.dispatch("ln96_affine",n*96,x[u],self.normstats,self.gamma[j],self.beta[j],x[v],self.qu(n))
            elif typ=="graph":
                u,v=a;ar.dispatch("csr_graph96",n*96,x[u],self.row,self.src,x[v])
            elif typ=="gelu":
                u,v=a;ar.dispatch("gelu_onednn_221",n*384,x[u],x[v])
            elif typ=="pool":
                u,v=a;ar.dispatch("domain_pool96",d*96,x[u],self.off,x[v])
            else:raise AssertionError(typ)
        ar.dispatch("direction_tanh221",n*3,x["d0"],self.tanh,x["directions"])
        ar.dispatch("scale_controller221",d*3,x["s1"],self.hscale,self.tanh,self.exp,x["scaleraw"],x["scalesafe"],x["factors"],
                    self.qf(LOWER),self.qf(UPPER),self.err)
        ar.dispatch("scatter_update221",n,self.ids,self.group,x["directions"],x["factors"],x["update"],self.err)
        ar.dispatch("apply_pinned_update221",n,current,x["update"],self.pins,inertia,x["proposal"],self.err)
        ar.dispatch("adopt_scaled_history221",d*3,x["scalesafe"],self.hscale,self.qf(self.spec.dat_upper))
        self.calls+=1
        self.state="pending"
        return x["proposal"]

    def accept(self,projected,before_dat):
        if self.state!="pending" or projected is before_dat:raise RuntimeError("No unique pending before/after DAT state")
        self.ar.dispatch("history_accept221",self.n,projected,before_dat,self.hupdate,self.err)
        self.accepts+=1
        self.state="ready"

    def read_history(self):
        if self.state!="idle" or not self.history_resident:
            raise RuntimeError("Resident optimizer history is not available for readback")
        if hasattr(self.ar,"read_async"):
            g_req=self.ar.read_async(self.hgrad)
            u_req=self.ar.read_async(self.hupdate)
            scale_raw=self.ar.read(self.hscale)
            arrays=(g_req.as_array(F,(self.n,3)),u_req.as_array(F,(self.n,3)),
                    np.frombuffer(scale_raw,dtype=F).copy().reshape(self.d,3))
        else:
            arrays=tuple(np.frombuffer(self.ar.read(b),dtype=F).copy().reshape(shape)
                         for b,shape in ((self.hgrad,(self.n,3)),(self.hupdate,(self.n,3)),(self.hscale,(self.d,3))))
        for x in arrays:
            if not np.isfinite(x).all():raise FloatingPointError("OpenCL history no longer finite")
        return arrays

    def finish_status(self,flags,*,read_history=False):
        if self.state!="ready" or self.calls!=self.accepts:raise RuntimeError("Every proposal must be accepted")
        if int(flags):
            self.history_resident=False
            raise FloatingPointError(f"OpenCL optimizer failed (status 0x{int(flags):x})")
        self.state="idle"
        self.history_resident=True
        self.substeps+=1
        return self.read_history() if read_history else (None,None,None)

    def finish(self,*,read_history=True):
        if self.state!="ready" or self.calls!=self.accepts:raise RuntimeError("Every proposal must be accepted")
        flags=int.from_bytes(self.ar.read(self.err),"little")
        return self.finish_status(flags,read_history=read_history)
