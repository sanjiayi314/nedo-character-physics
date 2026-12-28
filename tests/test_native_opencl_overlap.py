"""Proposal-local native DAT contract tests (no GPU required)."""
from dataclasses import dataclass
import importlib.util
from pathlib import Path
import numpy as np
import pytest

HOST=Path(__file__).resolve().parents[1]/"amd_opencl/runtime/resident_host"
spec=importlib.util.spec_from_file_location("_native_b_overlap_dat",HOST/"native_dat.py")
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@dataclass(frozen=True)
class Buffer:
    name:str
    size:int


@dataclass(frozen=True)
class Scalar:
    ctype:object
    value:object


class Queue:
    def __init__(self):
        self.buf={}
        self.compiled={}
    def reserve(self,k,n):
        assert k not in self.buf
        b=Buffer(k,n)
        self.buf[k]=[b,bytes(n)]
        return b
    def compile(self,source,names):
        for name in names:
            self.compiled[name]=source
    def write(self,b,data):
        assert len(data)==b.size
        self.buf[b.name][1]=data


def test_overlap_sources_separate_default_from_optin():
    plain=module.make_dat_source()
    guarded=module.make_dat_source(overlap=True)
    for ordinary,checked in zip(plain[:2],guarded[:2]):
        assert b"exclusion_count" not in ordinary
        assert checked.count(b"exclusions[mid]")==1
        assert b"if(broad_fault[0] || *fault) return" in checked
        assert checked.index(b"atomic_or(fault,2u)") < checked.index(b"exclusions[mid]")
    assert plain[2]==guarded[2]


def test_certified_keys_are_sparse_sorted_unique_and_reset():
    q=Queue()
    dat=module.NativeDAT(q,Scalar,20,8,12,100,100,radius=.01,gamma=.5,overlap=True)
    dat.set_overlap_exclusions([15,9,15],[27,38])
    assert dat.overlap_counts==(2,2)
    for b,want in [(dat.overlap_buffers[0],[9,15]),(dat.overlap_buffers[1],[27,38])]:
        arr=np.frombuffer(q.buf[b.name][1],dtype="<i8")
        assert arr[:len(want)].tolist()==want
        assert not np.any(arr[len(want):])
    with pytest.raises(ValueError,match="outside"):
        dat.set_overlap_exclusions([20*8],[])
    dat.set_overlap_exclusions([],[])
    assert dat.overlap_counts==(0,0)
    assert dat.exclusion_args(0)[1].value==0


def test_plain_dat_no_exclusion_buffers_or_kernel_args():
    q=Queue()
    dat=module.NativeDAT(q,Scalar,20,8,12,100,100,radius=.01,gamma=.5)
    assert not any("overlap_" in k for k in q.buf)
    assert dat.exclusion_args(0)==dat.exclusion_args(1)==()
    with pytest.raises(ValueError,match="No proposal-local"):
        dat.set_overlap_exclusions([9],[27])

def test_temporary_prefilter_restores_exact_base_and_forbids_stale_catalogue(monkeypatch):
    # No actual device. Validate packed masks and required fresh reseeding.
    import sys
    path=HOST.parent/"broadphase_port/resident_catalog_glue.py"
    name="_native_b_static_catalogue"
    spec=importlib.util.spec_from_file_location(name,path)
    broad=importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules,name,broad)
    spec.loader.exec_module(broad)
    if not hasattr(broad.BroadStage,"set_boundary_exclusions"):
        pytest.skip("Staged prefilter not installed")
    class BoundaryQueue:
        def __init__(self):
            self.kernels={k:None for k in broad.KERNEL_NAMES}
            self.buffers={}
            self.data={}
            self.inside=False
            self.limit=1<<26
            self.used=0
        def reserve(self,k,n):
            b=Buffer(k,n); self.buffers[k]=b; self.data[b]=bytes(n); self.used+=n
            return b
        def write(self,b,d):
            assert len(d)==b.size
            self.data[b]=d
        def read(self,b):return self.data[b]
    q=BoundaryQueue()
    faces=np.arange(9,dtype="<i4").reshape(3,3)
    edges=np.array([[0,1],[1,2],[3,4],[4,5]],dtype="<i4")
    s=broad.BroadSpec.from_keys(9,faces,edges,np.arange(9,dtype="<i4"),
            np.array([1],dtype="<i8"),np.array([2],dtype="<i8"),.01,
            vt_capacity=10,ee_capacity=10)
    stage=broad.BroadStage(q,s,scalar=Scalar)
    packed=stage._buffers["excluded_vt"],stage._buffers["excluded_ee"]
    before=tuple(q.read(b) for b in packed)
    assert stage.set_boundary_exclusions([1,5],[2,7])==(1,1)
    assert all(q.read(b)!=old for b,old in zip(packed,before))
    assert stage._must_reseed and stage._boundary_exclusion_keys==((1,5),(2,7))
    # It is not safe to enqueue against the invalidated counts and stale reference.
    stage._primed=True; q.inside=True
    with pytest.raises(RuntimeError,match="initialize/reseed"):
        stage.enqueue(None,None)
    q.inside=False
    assert stage.set_boundary_exclusions([],[])==(0,0)
    assert tuple(q.read(b) for b in packed)==before
    assert stage._must_reseed and stage._boundary_exclusion_keys==((),())
