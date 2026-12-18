# SPDX-License-Identifier: Apache-2.0
"""GroundDAT queue/epoch contract. No OpenCL ICD, hardware or CPU solve is used."""
from contextlib import contextmanager
from dataclasses import dataclass, replace
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest


RUNTIME=Path(__file__).resolve().parents[1]/"amd_opencl"/"runtime"
HOST=RUNTIME/"resident_host"
F=np.float32
I=np.int32
CLIP="ground_clip_proposal"
INSPECT="ground_check_accepted"
PROJECTION=("reset_dat_refresh","init_vt_projection","build_vt_face_bounds","build_ee_bounds",
            "resident_vt_clip","resident_ee_clip","apply_dat_truncation")


@dataclass(frozen=True)
class Buffer:
    name: str
    size: int


@dataclass(frozen=True)
class Scalar:
    ctype: object
    value: object


class Queue:
    """Checks dispatch ABI and transfers; attached data represent inert test bytes."""
    def __init__(self,*,adapter=None,max_bytes=None):
        self.buffers={};self.data={};self.kernels=set();self.commands=[];self.host=[]
        self.inside=False;self.closed=False;self.inject_ground_fault=False

    def _boundary(self,op):
        assert not self.inside, ("forbidden inner",op)
        self.host.append(op)

    def reserve(self,name,size):
        self._boundary("reserve")
        assert name not in self.buffers and type(size) is int and size>0
        buf=self.buffers[name]=Buffer(name,size)
        self.data[buf]=bytes(size)
        return buf

    def compile(self,source,names):
        self._boundary("compile")
        assert not self.kernels.intersection(names)
        assert all(name.encode() in source for name in names)
        self.kernels.update(names)

    def read(self,b):
        self._boundary("read")
        return self.data[b]

    def write(self,b,data):
        self._boundary("write")
        assert len(data)==b.size
        self.data[b]=data

    def note(self,name,*args):
        assert self.inside
        self.commands.append((name,args))

    def dispatch(self,name,count,*args):
        assert name in self.kernels and type(count) is int and count>0
        assert all((isinstance(a, Buffer) and self.buffers[a.name] is a) or isinstance(a, Scalar) for a in args)
        self.note(name,count,*args)
        if name=="init_vt_projection":
            self.data[args[-1]]=np.ones((count,),F).tobytes()
        if name==INSPECT and self.inject_ground_fault:
            self.data[args[-1]]=(8).to_bytes(4,"little")

    @contextmanager
    def resident(self):
        self._boundary("resident_enter")
        self.inside=True
        try:yield self
        finally:self.inside=False


@pytest.fixture
def modules(monkeypatch):
    def load(name,path):
        spec=importlib.util.spec_from_file_location(name,path)
        module=importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules,name,module)
        spec.loader.exec_module(module)
        return module

    # `arena` loads a real ICD on import, so provide the named dependency
    # *before* invoking Epoch and never import a platform compute package.
    monkeypatch.setattr(sys,"path",[str(HOST),str(RUNTIME/"broadphase_port"),*sys.path])
    arena=ModuleType("arena");arena.Arena=Queue;arena.Scalar=Scalar
    monkeypatch.setitem(sys.modules,"arena",arena)
    ground=load("native_ground",HOST/"native_ground.py")
    dat=load("native_dat",HOST/"native_dat.py")
    epoch=load("_test_ground_native_epoch",HOST/"native_epoch.py")
    return ground,dat,epoch


def _ground(g,nc=9):
    free=np.ones((nc,),bool);free[0]=False
    return g.GroundSpec(nc,free,.002,.6,1/300,9.81,.01)


def test_ground_contract_rejects_invalid_parameters_and_starts(modules):
    ground,_,_=modules
    spec=_ground(ground)
    assert spec.validate(17) is spec
    for change in ({"cloth_count":0},{"cloth_count":True},{"cloth_count":18},
                   {"free":spec.free.astype(I)},{"free":spec.free[:,None]},
                   {"mu":-1},{"dt":0},{"dt":1e-100},{"dt":1e100},
                   {"level":float("nan")},{"level":1e50},{"gravity":float("inf")},{"friction_eps":0}):
        with pytest.raises(ValueError):replace(spec,**change).validate(17)
    stage=ground.GroundStage(Queue(),Scalar,spec,n=17)
    x=np.zeros((17,3),F);x[1:9,1]=stage.minimum_y
    stage.check_start(x)  # x[0] and the entire soft suffix may be below the plane.
    x[1,1]=np.nextafter(F(stage.minimum_y),F(-np.inf))
    with pytest.raises(ValueError,match="free cloth vertex starts below"):stage.check_start(x)
    spec.free[:]=False
    assert stage.free[1] and not stage.free.flags.writeable  # snapshot, not CPU alias


def _buffer_args(a,n):
    sizes={"x":12*n,"raw":12*n,"next":12*n,"ref":12*n,"faces":12,"edges":8,
           "counts":8,"vt":8,"ee":8,"broad_bad":4}
    return {k:a.reserve(k,v) for k,v in sizes.items()}


def test_dat_clips_before_swept_bounds_and_never_reclips_no_refresh(modules):
    ground,dat,_=modules
    a=Queue();n=17;b=_buffer_args(a,n)
    g=ground.GroundStage(a,Scalar,_ground(ground),n=n)
    d=dat.NativeDAT(a,Scalar,n,1,1,1,1,radius=.02,gamma=.85,ground=g)
    left=[b[k] for k in ("next","ref","faces","edges","counts","vt","ee","broad_bad")]
    d.begin()
    with a.resident():
        target=d.prepare_initial_target(b["raw"])
        with pytest.raises(ValueError,match="clipped before"):d.choose(b["raw"],b["x"])
        with pytest.raises(ValueError,match="requires a prepared target"):
            d.step(b["x"],b["raw"],*left,initial=True)
        d.step(b["x"],target,*left,initial=True)
        # `choose` may return unchanged current on device; MUST not reclip it.
        choice=d.choose(target,b["x"])
        d.step(b["x"],choice,*left,initial=True)
        d.step(b["x"],b["raw"],*left)
        with pytest.raises(ValueError,match="scratch may not alias"):
            d.step(b["x"],g.clipped,*left)
    assert tuple(name for name,_ in a.commands)==(
        CLIP,*PROJECTION,INSPECT,"choose_initial_now",*PROJECTION,INSPECT,CLIP,*PROJECTION,INSPECT)
    records=[args for name,args in a.commands if name=="init_vt_projection"]
    assert [args[2] for args in records]==[g.initial_target,d.choice,g.clipped]
    assert d.check() is None
    a.inject_ground_fault=True
    with a.resident():d.step(b["x"],b["raw"],*left)
    with pytest.raises(FloatingPointError,match="status 0x8"):d.check()
    a.inject_ground_fault=False
    with a.resident():d.step(b["x"],b["raw"],*left)
    with pytest.raises(FloatingPointError,match="status 0x8"):d.check()  # still sticky


def _epoch(modules,monkeypatch,on):
    g,_,e=modules
    n=17;cloth=9
    a=Queue()
    class Broad:
        def __init__(self,a,spec,**kwargs):
            self.reference=a.reserve("ref",12*n);self.fault=a.reserve("bfault",4)
            self.counts=a.reserve("ncounts",8)
            self.vt_pairs=a.reserve("vt",8);self.ee_pairs=a.reserve("ee",8)
        def initialize(self,x):a.note("broad_start",x)
        def reseed(self,x):a.note("broad_reseed",x)
        def enqueue(self,after,refresh):a.note("broad_refresh",after,refresh)
        def check_boundary(self):a._boundary("broad_check")
    cat=ModuleType("resident_catalog_glue")
    cat.BroadStage=Broad;cat.KERNEL_NAMES=();cat.source_bytes=lambda:b"test broad"
    monkeypatch.setitem(sys.modules,"resident_catalog_glue",cat)
    class Force:
        def __init__(self,a,scalar,spec,angle,**kwargs):
            self.faces=a.reserve("faces",12);self.edges=a.reserve("edges",8)
            self.mass=a.reserve("mass",4*n);self.grad=a.reserve("grad",12*n)
            self.ground=kwargs.get("ground")
        def begin(self,planes,**kwargs):
            self.begin_kwargs=kwargs
            a._boundary("force_begin")
        def evaluate(self,cur,inertia,previous,broad,**kwargs):
            a.note("vertex_elastic_contact_tet")
            if self.ground is not None:self.ground.friction(cur,inertia,previous,self.mass,self.grad)
            a.note("stitch")
            if self.ground is not None:self.ground.kkt(cur,self.grad)
            return self.grad
        def check(self):a._boundary("force_check")
    class Opt:
        def __init__(self,a,spec,**kwargs):
            self.proposal=a.reserve("proposal",12*n);self.calls=0;self.accepts=0
        def begin(self,*args):a._boundary("opt_begin")
        def step(self,*args):a.note("optimizer_step");self.calls+=1;return self.proposal
        def accept(self,*args):a.note("optimizer_accept",*args);self.accepts+=1
        def finish(self):a._boundary("opt_finish");return np.zeros((n,3),F),np.zeros((n,3),F),np.zeros((1,3),F)
    monkeypatch.setattr(e,"NativeForce",Force)
    monkeypatch.setattr(e,"NativeOptimizer",Opt)
    ground=_ground(g) if on else None
    faces=np.array([[0,1,2]],I);edges=np.array([[0,1]],I)
    broad=SimpleNamespace(nverts=n,faces=faces,edges=edges,vt_capacity=1,ee_capacity=1)
    force=SimpleNamespace(n=n,faces=faces,edges=edges,tets=np.array([[9,10,11,12]],I),
                         dt=1/300,gravity=9.81,epsilon=.01/300,validate=lambda:None)
    # One unified optimization domain may cover all 17. Ground-eligibility
    # is the independent, witnessed cloth prefix and pin mask, not offsets.
    opt=SimpleNamespace(n=n,pins=np.r_[1,np.zeros(n-1,I)],off=np.array([0,n],I),validate=lambda:None)
    spec=e.EpochSpec(broad,force,opt,.02,.85,0,"gravity",2,None,{},b"",ground)
    state=np.zeros((n,3),F);state[:cloth,1]=.002
    return a,e,spec,state


@pytest.mark.parametrize("on",[False,True])
def test_epoch_threads_optional_amendments_and_accepts_only_after_dat(modules,monkeypatch,on):
    a,e,spec,x=_epoch(modules,monkeypatch,on)
    ep=e.Epoch(spec,arena=a)
    floor_plan=object();attachment=object()
    y=x.copy();y[0,0]=.025  # exceed the safe one-pass initialization shortcut
    out=ep.substep(x,x,y,x,x,np.zeros((1,3),F),(),pin_boundary=floor_plan,attachment_targets=attachment)
    assert out.initial_limit==8 and ep.opt.calls==ep.opt.accepts==2 and ep.clean
    assert ep.force.begin_kwargs=={"changed_metric":None,"pin_boundary":floor_plan,"attachment_targets":attachment}
    names=[name for name,_ in a.commands]
    assert names.count(CLIP)==(3 if on else 0) and names.count(INSPECT)==(10 if on else 0)
    assert names.count("ground_friction_gradient")==names.count("ground_gradient_kkt")== (2 if on else 0)
    for k in [i for i,name in enumerate(names) if name=="optimizer_accept"]:
        assert names[k-(2 if on else 1)]=="apply_dat_truncation" and names[k+1]=="broad_refresh"
    if on:
        k=names.index("optimizer_step")
        assert names[k-4:k+2]==["vertex_elastic_contact_tet","ground_friction_gradient","stitch",
                                "ground_gradient_kkt","optimizer_step",CLIP]
        # Only clamped target motion counts toward the safe initial shortcut.
        z=x.copy();z[1:9,1]=-1
        out=ep.substep(x,x,z,x,x,np.zeros((1,3),F),())
        assert out.initial_limit==1 and ep.force.begin_kwargs=={"changed_metric":None}
        assert [name for name,_ in a.commands].count("broad_reseed")==1
    else:
        assert not any("ground" in b.name for b in a.buffers.values())


def test_invalid_accepted_ground_poison_prevents_return_or_epoch_reuse(modules,monkeypatch):
    a,e,spec,x=_epoch(modules,monkeypatch,True)
    ep=e.Epoch(spec,arena=a)
    a.inject_ground_fault=True
    args=(x,x,x,x,x,np.zeros((1,3),F),())
    with pytest.raises(FloatingPointError,match="Invalid resident GroundDAT"):ep.substep(*args)
    assert not ep.clean and not ep.receipts and "opt_finish" not in a.host
    with pytest.raises(RuntimeError,match="Discard poisoned epoch"):ep.substep(*args)


def test_epoch_rejects_ground_mappings_with_pinned_or_tet_alias(modules,monkeypatch):
    _,_,spec,_=_epoch(modules,monkeypatch,True)
    mask=spec.ground.free.copy();mask[0]=True
    with pytest.raises(ValueError,match="cloth, pins or physics"):replace(spec,ground=replace(spec.ground,free=mask)).validate()
    spec.force.tets[0,0]=8
    with pytest.raises(ValueError,match="cloth, pins or physics"):spec.validate()
