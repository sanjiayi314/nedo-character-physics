"""Native close-up volume descriptor and resident dispatch contract (not hardware test)."""
import importlib.util
from pathlib import Path
import sys
import numpy as np
import pytest

@pytest.fixture(scope="module")
def native_volume():
    p=Path(__file__).resolve().parents[1]/"amd_opencl/runtime/resident_host/native_volume.py"
    name="_nedo_test_native_volume"
    spec=importlib.util.spec_from_file_location(name,p)
    mod=importlib.util.module_from_spec(spec)
    sys.modules[name]=mod
    try:
        spec.loader.exec_module(mod)
        yield mod
    finally:
        sys.modules.pop(name,None)


def inputs():
    # 1 nonphysical clothing point, then two positively oriented independent solids.
    a=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],dtype="<f4")
    x=np.concatenate((np.zeros((1,3),dtype="<f4"),a,a+np.float32(8)))
    t=np.array([[1,2,3,4],[5,6,7,8]],dtype="<i4")
    groups=np.array([8]*4+[3]*4,dtype="<i8")
    dense=np.array([1,0],dtype="<i8")
    v0=np.array([1/6,1/6],dtype="<f8")
    labels=np.array([3,8],dtype="<i8")
    return [x,t,1,groups,t.astype("<i8"),dense,v0,labels,250000.0]


def test_material_groups_raw_reference_and_source(native_volume):
    s=native_volume.CageVolumeSpec.from_model(*inputs())
    assert s.cage_labels==(3,8)
    assert s.tet_cage.tolist()==[1,0]
    assert s.rest_cage_volumes.tolist()==[1/6,1/6]
    assert not s.tet_cage.flags.writeable and not s.rest_cage_volumes.flags.writeable
    assert s.metrics()["bulk_pa"]==250000.0
    kernels=native_volume.source_bytes()
    for k in native_volume.KERNELS: assert k.encode() in kernels


@pytest.mark.parametrize("defect",["cross_group","wrapper_group","reference_volume","wrapper_topology","inverted","missing_label","nan_bulk","zero_bulk","huge_bulk"])
def test_cage_volume_fails_closed(native_volume,defect):
    a=inputs()
    if defect=="cross_group":a[3][3]=3
    elif defect=="wrapper_group":a[5]=a[5][::-1]
    elif defect=="reference_volume":a[6][0]*=0.9
    elif defect=="wrapper_topology":a[4][0,0]=5
    elif defect=="inverted":a[1][0,[1,2]]=a[1][0,[2,1]];a[4]=a[1].astype("<i8")
    elif defect=="missing_label":a[7]=np.array([3],dtype="<i8")
    elif defect=="nan_bulk":a[8]=float("nan")
    elif defect=="zero_bulk":a[8]=0.0
    elif defect=="huge_bulk":a[8]=1000000.1
    with pytest.raises(ValueError):native_volume.CageVolumeSpec.from_model(*a)


def test_native_stage_is_three_ordered_device_dispatches(native_volume):
    class ArenaRecorder:
        def __init__(self):self.calls=[]; self.uploads={}
        def compile(self,source,kernels):self.calls.append(("compile",tuple(kernels)))
        def reserve(self,name,size):return (name,size)
        def write(self,b,raw):self.uploads[b[0]]=raw
        def dispatch(self,k,n,*args):self.calls.append((k,n,args))
    _,t,nc,*_=inputs();s=native_volume.CageVolumeSpec.from_model(*inputs());a=ArenaRecorder()
    stage=native_volume.NativeCageVolume(a,lambda tp,v:(tp,v),s,t,"tetbuf",9,"fault")
    before=len(a.uploads);stage.dispatch("x","base","sum")
    assert len(a.uploads)==before  # no per-iteration host copy
    assert [(k,n) for k,n,_ in a.calls[1:]]==list(zip(native_volume.KERNELS,[2,2,9]))
    assert a.calls[1][2][-1]==a.calls[2][2][-1]==a.calls[3][2][-1]=="fault"
