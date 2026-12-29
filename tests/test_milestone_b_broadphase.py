# SPDX-License-Identifier: Apache-2.0
"""Opt-in expanded pair pools never change legacy limits or drop new contacts."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import types
from types import SimpleNamespace as NS

import numpy as np
import pytest

from nedo_hybrid.broadphase_budget import (
    AMD_PAIR_CAPACITY, AMD_PAIR_CAPACITY_MAX, validate_amd_pair_capacity,
    count_broadphase_candidates,
)

ROOT=Path(__file__).resolve().parents[1]
RT=ROOT/"amd_opencl/runtime"


def _load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec)
    sys.modules[name]=mod
    spec.loader.exec_module(mod)
    return mod


def _mesh():
    # Valid disjoint triangles: 0.3 mm width, 0.95 mm spacing, 20 mm envelope.
    k=np.arange(360)
    origins=np.column_stack((k%19*.00095,k//19*.00095,k*0.)).astype("<f4")
    x=(origins[:,None,:]+np.asarray([[0,0,0],[.0003,0,0],[0,.0003,0]],"<f4")).reshape(-1,3)
    f=np.arange(len(x),dtype="<i4").reshape(-1,3)
    e=np.ascontiguousarray(np.stack((f[:,[0,1]],f[:,[0,2]],f[:,[1,2]]),axis=1).reshape(-1,2))
    v=np.arange(len(x),dtype="<i4")
    ids=v.astype("<i8")
    vk=np.sort(ids*len(f)+ids//3)
    ek=np.sort(np.r_[ids[::3]*len(e)+ids[1::3],ids[::3]*len(e)+ids[2::3],ids[1::3]*len(e)+ids[2::3]])
    return x,f,e,v,vk,ek


def test_explicit_ceiling_and_same_numerics():
    assert AMD_PAIR_CAPACITY==524288 and AMD_PAIR_CAPACITY_MAX==2097152
    assert validate_amd_pair_capacity(1048576)==1048576
    for bad in (True,524287,2097153,524288.,float("nan")):
        with pytest.raises(ValueError):
            validate_amd_pair_capacity(bad)
    x,f,e,_,vk,ek=_mesh()
    a=count_broadphase_candidates(x,f,e,vk,ek,.02)
    b=count_broadphase_candidates(x,f,e,vk,ek,.02,capacity=1048576,target=838860)
    assert (a.vt_total,a.ee_total)==(b.vt_total,b.ee_total)==(387720,581580)
    assert not a.fits_capacity and b.fits_capacity
    x[540:]+=[.2,0.,0.]
    c=count_broadphase_candidates(x,f,e,vk,ek,.02,capacity=1048576,target=838860)
    assert (c.vt_total,c.ee_total)==(193320,289980)
    # Restore geometry: no persistent component/ID-based exemption.
    d=count_broadphase_candidates(*_mesh()[:3],vk,ek,.02)
    assert (d.vt_total,d.ee_total)==(a.vt_total,a.ee_total)


def test_native_spec_and_contact_cap_source_contract():
    broad=_load("_milestone_b_broad",RT/"broadphase_port/resident_catalog_glue.py")
    contact=_load("_milestone_b_contact",RT/"contact_grad_port/resident_contact_glue.py")
    x,f,e,v,vk,ek=_mesh()
    default=broad.BroadSpec.from_keys(len(x),f,e,v,vk,ek,.02)
    expanded=broad.BroadSpec.from_keys(len(x),f,e,v,vk,ek,.02,vt_capacity=1048576,ee_capacity=1048576)
    assert default.vt_capacity==default.ee_capacity==524288
    assert expanded.vt_capacity==expanded.ee_capacity==1048576
    for name in ("faces","edges","surface","excluded_vt","excluded_ee"):
        np.testing.assert_array_equal(getattr(default,name),getattr(expanded,name))
    assert expanded.device_bytes>default.device_bytes
    assert b"#define EG_LIMIT 2097152" in contact.program_source()
    with pytest.raises(ValueError):
        broad.BroadSpec.from_keys(len(x),f,e,v,vk,ek,.02,vt_capacity=2097153)
    with pytest.raises(ValueError):
        broad.BroadSpec.from_keys(len(x),f,e,v,vk,ek,.02,vt_capacity=1048576,memory_budget=500000)


class _ArenaWitness:
    def __init__(self,fail=False):
        self.limit=384<<20
        self.used=0
        self.qualified=0
        self.reserved=[]
        self.fail=fail
    def qualify_expanded_capacity(self):
        self.qualified+=1
        if self.fail:raise RuntimeError("physical device telemetry")
    def reserve(self,name,size):
        self.used+=size
        self.reserved.append((name,size))
        return NS(name=name,size=size)


def test_contact_allocation_requires_physical_budget_only_if_expanded():
    contact=_load("_milestone_b_contact",RT/"contact_grad_port/resident_contact_glue.py")
    params=dict(n=1080,face_count=360,edge_count=1080,vt_capacity=524288,ee_capacity=524288)
    a=_ArenaWitness()
    contact.Stage(a,object,**params)
    assert a.qualified==0
    params.update(vt_capacity=1048576,ee_capacity=1048576)
    a=_ArenaWitness()
    contact.Stage(a,object,**params)
    assert a.qualified==1 and a.used>96<<20
    a=_ArenaWitness(fail=True)
    with pytest.raises(RuntimeError,match="telemetry"):
        contact.Stage(a,object,**params)
    assert not a.reserved
    a=_ArenaWitness()
    a.limit=90<<20
    with pytest.raises(ValueError,match="physical Arena"):
        contact.Stage(a,object,**params)
    assert not a.reserved


def test_blender_preflight_capacity_and_cache_are_not_gpu_clearance():
    pkg=types.ModuleType("_milestone_b_blender")
    pkg.__path__=[str(ROOT/"blender_nedo")]
    sys.modules[pkg.__name__]=pkg
    import importlib
    bp=importlib.import_module(pkg.__name__+".amd_broadphase_preflight")
    x,f,e,_,vk,ek=_mesh()
    parts=[("garment",x,f,())]
    legacy=bp._calculate(parts,(),.02,None)
    expanded=bp._calculate(parts,(),.02,None,1048576)
    assert legacy["state"]=="EXCEEDED" and legacy["ee"]==524289
    assert expanded["state"]=="COMPLETE" and expanded["ee"]==581580
    assert not any(expanded["lower_bound"].values())
    assert bp._signature(parts,(),.02)!=bp._signature(parts,(),.02,1048576)
    assert bp.requested_capacity(NS())==524288
    with pytest.raises(ValueError):
        bp.requested_capacity(NS(broadphase_pair_capacity=True))
    bp.invalidate_budget()
    try:
        r=bp.assess_snapshot_budget(parts,(),.02,capacity=1048576,wait_s=10)
        assert r["state"]=="COMPLETE" and r["requested_capacity"]==1048576
        assert r["physical_device_qualified"] is False
    finally:
        bp.invalidate_budget()

def test_component_front_filter_counts_same_live_geometry():
    # Two columns separated along Y while X sweep windows still overlap.
    x,f,e,_,vk,ek=_mesh()
    # Force a large X span (axis selected for sweep) without changing one
    # group's component labels or deleting any pairs by identity.
    x[540:,1]+=.25
    x[:,0]*=25.
    plain=count_broadphase_candidates(x,f,e,vk,ek,.02,capacity=1048576)
    grouped=count_broadphase_candidates(x,f,e,vk,ek,.02,capacity=1048576,component_filter=True)
    assert (plain.vt_total,plain.ee_total)==(grouped.vt_total,grouped.ee_total)
    assert grouped.component_rejected_vt+grouped.component_rejected_ee>0
    assert "component_rejected_raw_combinations" in grouped.to_dict()
    assert "component_rejected_raw_combinations" not in plain.to_dict()
    # Re-enter the conservative reach; previous component labels do not
    # exempt future contacts.
    x[540:,1]-=.25
    a=count_broadphase_candidates(x,f,e,vk,ek,.02)
    b=count_broadphase_candidates(x,f,e,vk,ek,.02,component_filter=True)
    assert (a.vt_total,a.ee_total)==(b.vt_total,b.ee_total)


def test_preflight_component_owner_filter_exact_mixed_owner_fallback():
    import importlib
    pkg=types.ModuleType("_milestone_b_blender")
    pkg.__path__=[str(ROOT/"blender_nedo")]
    sys.modules.setdefault(pkg.__name__,pkg)
    bp=importlib.import_module(pkg.__name__+".amd_broadphase_preflight")
    x,f,e,_,vk,ek=_mesh()
    own=np.repeat([0,1],540)
    x[540:,1]+=.25
    kw=dict(vt_filter=vk,ee_filter=ek,owners=own,names=["L","R"],early_exit_above=None,capacity=1048576)
    plain=bp.count_solver_budget(x,f,e,.02,**kw)
    grouped=bp.count_solver_budget(x,f,e,.02,component_filter=True,**kw)
    assert (plain["vt"],plain["ee"])==(grouped["vt"],grouped["ee"])
    assert grouped["component_filter_effective"]
    kw["owners"]=own.copy();kw["owners"][1]=1
    plain=bp.count_solver_budget(x,f,e,.02,**kw)
    grouped=bp.count_solver_budget(x,f,e,.02,component_filter=True,**kw)
    assert (plain["vt"],plain["ee"])==(grouped["vt"],grouped["ee"])
    assert not grouped["component_filter_effective"]
