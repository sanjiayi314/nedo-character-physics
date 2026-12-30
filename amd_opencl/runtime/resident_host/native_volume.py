"""Opt-in conservative total-volume energy, resident ordered OpenCL stages.

Only solver-side authoritative cage groups are accepted. Topology and rest volume
are validated on the CPU at epoch setup; all iterative pressure/force arithmetic
stays on the device. No pressure/history survives a material or topology epoch.
"""
from dataclasses import dataclass
from pathlib import Path
import ctypes as C
import hashlib
import math
import numpy as np

I=np.dtype("<i4"); F=np.dtype("<f4"); D=np.dtype("<f8")
LOCK="f4c6be364bd883c6dad741b99d1d5817bb195fff050be5484bb537863f1983f3"
KERNELS=("cage_volume_geom221","cage_volume_pressure221","cage_volume_gather221")
NODAL_LOCK="93570e09164b19ebe1b1d4cc9b5731c0bb9069f07a96e0cfd686cb69a7d65b2b"
NODAL_KERNELS=("nodal_volume_geom221","nodal_volume_pressure221","nodal_volume_gather221")

def _locked_source(name,lock):
    raw=Path(__file__).with_name(name).read_bytes().replace(b"\r\n",b"\n")
    if hashlib.sha256(raw).hexdigest()!=lock:
        raise ValueError("Changed qualified volume kernel: "+name)
    return raw

def source_bytes():
    return _locked_source("cage_volume_221.cl",LOCK)

def nodal_source_bytes():
    return _locked_source("nodal_volume_221.cl",NODAL_LOCK)


def _arr(x,dtype):
    a=np.ascontiguousarray(x,dtype=dtype).copy()
    a.setflags(write=False)
    return a


def _csr(keys,n):
    if len(keys)>=2**31 or keys.ndim!=1 or not len(keys) or keys.min()<0 or keys.max()>=n:
        raise ValueError("Unsafe cage-volume reduction inventory")
    indices=np.argsort(keys,kind="stable").astype(I)
    offsets=np.r_[0,np.cumsum(np.bincount(keys,minlength=n))].astype(I)
    if len(offsets)!=n+1 or offsets[-1]!=len(keys):
        raise ValueError("Cage-volume reduction does not cover all sources")
    return offsets,indices


@dataclass(frozen=True)
class CageVolumeSpec:
    bulk_pa:float
    tet_cage:np.ndarray
    rest_cage_volumes:np.ndarray
    cage_labels:tuple

    @classmethod
    def from_model(cls,rest,tets,nc,vertex_cage,wrapper_tets,wrapper_groups,wrapper_rest_volumes,wrapper_labels,bulk_pa):
        n=len(rest)
        if (not 0<=nc<n or rest.shape!=(n,3) or rest.dtype!=F or not np.isfinite(rest).all()
                or tets.ndim!=2 or tets.shape[1]!=4 or not len(tets) or tets.dtype!=I
                or tets.min()<nc or tets.max()>=n or vertex_cage.shape!=(n-nc,)
                or vertex_cage.dtype.kind not in "iu" or vertex_cage.min()<0
                or not np.array_equal(wrapper_tets,tets)):
            raise ValueError("Cage-volume source model and wrapper topology disagree")
        ids=vertex_cage[tets-nc]
        if not np.all(ids==ids[:,:1]):raise ValueError("Cage-volume tetrahedron crosses group boundary")
        labels,groups=np.unique(ids[:,0],return_inverse=True)
        if not np.array_equal(labels,np.unique(vertex_cage)):
            raise ValueError("Cage-volume group has vertices but no physical tets")
        if not np.array_equal(wrapper_labels,labels) or not np.array_equal(wrapper_groups,groups):
            raise ValueError("Cage-volume wrapper grouping is not the material grouping")
        p=rest[tets].astype(D);a,b,c=(p[:,i]-p[:,0] for i in (1,2,3))
        d=np.cross(b,c)/6.
        v=(a[:,0]*d[:,0]+a[:,1]*d[:,1])+a[:,2]*d[:,2]
        if not np.isfinite(v).all() or np.any(v<=0.):
            raise ValueError("Nonpositive raw reference tetrahedral cage volume")
        volume=np.zeros(len(labels),D);np.add.at(volume,groups,v)
        if (wrapper_rest_volumes.shape!=volume.shape or wrapper_rest_volumes.dtype!=D
                or not np.isfinite(wrapper_rest_volumes).all() or np.any(wrapper_rest_volumes<=0)
                or not np.allclose(wrapper_rest_volumes,volume,rtol=1e-12,atol=0.)):
            raise ValueError("Cage-volume wrapper reference volume disagrees with geometry")
        out=cls(float(bulk_pa),_arr(groups,I),_arr(wrapper_rest_volumes,D),tuple(int(i) for i in labels))
        return out.validate(n,tets)

    def validate(self,n,tets):
        g=self.tet_cage;v=self.rest_cage_volumes; k=len(v)
        if (not isinstance(n,int) or not 0<n<=32768 or tets.ndim!=2 or tets.shape[1]!=4
                or len(tets)*4>=2**31 or not len(tets) or tets.dtype!=I or tets.min()<0 or tets.max()>=n
                or type(self.bulk_pa) is not float or not math.isfinite(self.bulk_pa) or not 0.<self.bulk_pa<=1e6
                or g.shape!=(len(tets),) or g.dtype!=I or not k or g.min()<0 or g.max()>=k
                or not np.array_equal(np.unique(g),np.arange(k)) or v.shape!=(k,) or v.dtype!=D
                or not np.isfinite(v).all() or np.any(v<=0.)
                or len(self.cage_labels)!=k or tuple(sorted(set(self.cage_labels)))!=self.cage_labels):
            raise ValueError("Invalid cage-volume material specification")
        return self

    def metrics(self):
        return {"bulk_pa":self.bulk_pa,"cage_labels":list(self.cage_labels),
                "rest_cage_volumes_m3":self.rest_cage_volumes.tolist(),"reduction":"fp64_ordered_material_cage"}


class NativeCageVolume:
    def __init__(self,arena,scalar,spec,tets,tet_buffer,n,sticky,tag="force/cage_volume/"):
        self.s=spec.validate(n,tets);self.a=arena;self.S=scalar;self.n=n;self.m=len(tets);self.k=len(spec.cage_labels)
        self.tet=tet_buffer;self.sticky=sticky
        arena.compile(source_bytes(),KERNELS)
        def alloc(k,size):return arena.reserve(tag+k,int(size))
        def upload(k,x):
            b=alloc(k,x.nbytes);arena.write(b,x.tobytes());return b
        co,ci=_csr(spec.tet_cage,self.k)
        # CPU adds FP64 dV/dx in corner-major then input tetra row order.
        # Stable segmented gather reproduces precisely this order for each vertex.
        vo,ix=_csr(tets.T.ravel(),n)
        slot=(ix%self.m*4+ix//self.m).astype(I)
        self.coff=upload("cage_offsets",co);self.cids=upload("cage_tets",ci)
        self.voff=upload("vertex_offsets",vo);self.slots=upload("vertex_slots",slot)
        self.groups=upload("groups",spec.tet_cage);self.rest=upload("rest_volume",spec.rest_cage_volumes)
        self.vol=alloc("tet_volume",self.m*8);self.deriv=alloc("tet_derivative",self.m*96)
        self.current=alloc("cage_volume",self.k*8);self.pressure=alloc("pressure",self.k*8)
        self.extra=alloc("extra_gradient",n*12)
    def dispatch(self,x,base,out):
        a=self.a
        a.dispatch(KERNELS[0],self.m,x,self.tet,self.vol,self.deriv,self.sticky)
        a.dispatch(KERNELS[1],self.k,self.vol,self.coff,self.cids,self.rest,
                   self.S(C.c_double,self.s.bulk_pa),self.current,self.pressure,self.sticky)
        a.dispatch(KERNELS[2],self.n,self.deriv,self.voff,self.slots,self.groups,self.pressure,
                   base,self.extra,out,self.sticky)


@dataclass(frozen=True)
class NodalVolumeSpec:
    bulk_pa:float
    rest_node_volumes:np.ndarray
    num_cloth:int

    @classmethod
    def from_model(cls,rest,tets,nc,wrapper_tets,wrapper_rest_node_volumes,bulk_pa):
        n=len(rest)
        if (not 0<=nc<n or rest.shape!=(n,3) or rest.dtype!=F or not np.isfinite(rest).all()
                or tets.ndim!=2 or tets.shape[1]!=4 or not len(tets) or tets.dtype!=I
                or tets.min()<nc or tets.max()>=n or not np.array_equal(wrapper_tets,tets)):
            raise ValueError("Nodal-volume source model and wrapper topology disagree")
        p=rest[tets].astype(D);a,b,c=(p[:,i]-p[:,0] for i in (1,2,3))
        d=np.cross(b,c)/6.
        v=(a[:,0]*d[:,0]+a[:,1]*d[:,1])+a[:,2]*d[:,2]
        if not np.isfinite(v).all() or np.any(v<=0.):
            raise ValueError("Nonpositive raw reference tetrahedral nodal volume")
        volume=np.zeros(n,D);np.add.at(volume,tets.ravel(),np.repeat(0.25*v,4))
        if (wrapper_rest_node_volumes.shape!=volume.shape or wrapper_rest_node_volumes.dtype!=D
                or not np.isfinite(wrapper_rest_node_volumes).all()
                or not np.allclose(wrapper_rest_node_volumes,volume,rtol=1e-12,atol=0.)):
            raise ValueError("Nodal-volume wrapper reference volume disagrees with geometry")
        return cls(float(bulk_pa),_arr(wrapper_rest_node_volumes,D),int(nc)).validate(n,tets)

    def validate(self,n,tets):
        v=self.rest_node_volumes;nc=self.num_cloth
        if (not isinstance(n,int) or not 0<n<=32768 or not isinstance(nc,int) or not 0<=nc<n
                or tets.ndim!=2 or tets.shape[1]!=4 or not len(tets) or len(tets)*4>=2**31
                or tets.dtype!=I or tets.min()<nc or tets.max()>=n
                or type(self.bulk_pa) is not float or not math.isfinite(self.bulk_pa) or not 0.<self.bulk_pa<=1e6
                or v.shape!=(n,) or v.dtype!=D or not np.isfinite(v).all()
                or np.any(v[:nc]!=0.) or np.any(v[nc:]<=0.)):
            raise ValueError("Invalid nodal-volume material specification")
        return self

    def metrics(self):
        return {"bulk_pa":self.bulk_pa,"mode":"nodal","num_nodes":len(self.rest_node_volumes)-self.num_cloth,
                "rest_total_volume_m3":float(self.rest_node_volumes.sum()),
                "reduction":"fp64_ordered_nodal_pressure"}


class NativeNodalVolume:
    def __init__(self,arena,scalar,spec,tets,tet_buffer,n,sticky,tag="force/nodal_volume/"):
        self.s=spec.validate(n,tets);self.a=arena;self.S=scalar;self.n=n;self.m=len(tets)
        self.tet=tet_buffer;self.sticky=sticky
        arena.compile(nodal_source_bytes(),NODAL_KERNELS)
        def alloc(k,size):return arena.reserve(tag+k,int(size))
        def upload(k,x):
            b=alloc(k,x.nbytes);arena.write(b,x.tobytes());return b
        # Tetrahedron-major (tet, corner) order, the CPU index_add_ order.
        vo,ix=_csr(tets.ravel(),n)
        self.voff=upload("vertex_offsets",vo);self.slots=upload("vertex_slots",ix)
        self.rest=upload("rest_volume",spec.rest_node_volumes)
        self.vol=alloc("tet_volume",self.m*8);self.deriv=alloc("tet_derivative",self.m*96)
        self.current=alloc("node_volume",n*8);self.pressure=alloc("pressure",n*8)
        self.extra=alloc("extra_gradient",n*12)
    def dispatch(self,x,base,out):
        a=self.a
        a.dispatch(NODAL_KERNELS[0],self.m,x,self.tet,self.vol,self.deriv,self.sticky)
        a.dispatch(NODAL_KERNELS[1],self.n,self.vol,self.voff,self.slots,self.rest,
                   self.S(C.c_double,self.s.bulk_pa),self.current,self.pressure,self.sticky)
        a.dispatch(NODAL_KERNELS[2],self.n,self.deriv,self.voff,self.slots,self.tet,self.pressure,
                   base,self.extra,out,self.sticky)
