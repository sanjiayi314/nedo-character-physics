"""Milestone B standalone physical catalog + force stress witness.

Run only when GPU owner gives exclusive access and after source manifest freeze.
No CUDA or network. This exercises the exact production allocator, catalog,
contact force dispatch; not a complete NeDO solver job.
"""
import argparse
import ctypes as C
import json
import hashlib
from pathlib import Path
import struct
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
R=ROOT/"amd_opencl/runtime"
sys.path[:0]=[str(ROOT), str(R), str(R/"resident_host"), str(R/"broadphase_port"), str(R/"contact_grad_port")]
import opencl_resident_fp32 as cl
from arena import Arena,Scalar
from resident_catalog_glue import BroadSpec,BroadStage,BroadFault,KERNEL_NAMES,source_bytes
from resident_contact_glue import Stage,Inputs
from nedo_hybrid.broadphase_budget import count_broadphase_candidates


def mesh():
    # 360 disjoint, nondegenerate triangles within 20mm query envelope.
    # All material triangles are 0.3mm wide, located on 0.95mm grid.
    # Distinct components have >=0.65mm rest spacing (>0.1mm contact radius).
    k=np.arange(360)
    origins=np.column_stack((k%19*.00095,k//19*.00095,k*0.)).astype("<f4")
    xyz=(origins[:,None,:]+np.asarray([[0,0,0],[.0003,0,0],[0,.0003,0]],"<f4")).reshape(-1,3)
    f=np.arange(3*len(origins),dtype="<i4").reshape(-1,3)
    e=np.ascontiguousarray(np.stack((f[:,[0,1]],f[:,[0,2]],f[:,[1,2]]),axis=1).reshape(-1,2))
    n=len(xyz); surf=np.arange(n,dtype="<i4")
    # Exact same-component graph exclusions for disconnected triangles.
    vi=np.arange(n,dtype="<i8")
    vk=np.sort(vi*len(f)+vi//3)
    ek=np.sort(np.r_[vi[::3]*len(e)+vi[1::3],vi[::3]*len(e)+vi[2::3],vi[1::3]*len(e)+vi[2::3]])
    return xyz,f,e,surf,vk,ek


def component_mesh():
    # Two connected, densely tessellated panels, distinct z layers; no contact
    # at the 0.1 mm force radius. 2×400 nondegenerate triangles (1260 edges).
    i,j=np.indices((21,11))
    a=np.arange(i.size,dtype="<i4").reshape(i.shape)
    x=np.column_stack((i.ravel()*.00085,j.ravel()*.00085,np.zeros(i.size))).astype("<f4")
    f=np.ascontiguousarray(np.stack((a[:-1,:-1],a[1:,:-1],a[1:,1:]),-1).reshape(-1,3))
    g=np.ascontiguousarray(np.stack((a[:-1,:-1],a[1:,1:],a[:-1,1:]),-1).reshape(-1,3))
    f=np.ascontiguousarray(np.r_[f,g],dtype="<i4")
    v=np.concatenate((x,x+np.array([0,0,.00065],dtype="<f4")))
    f=np.concatenate((f,f+len(x))).astype("<i4")
    edge_rows=np.concatenate((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]))
    e=np.unique(np.sort(edge_rows,axis=1),axis=0).astype("<i4")
    surf=np.arange(len(v),dtype="<i4")
    # Identity + one-hop exclusions, in original global IDs.
    near=np.eye(len(v),dtype=bool)
    near[e[:,0],e[:,1]]=True; near[e[:,1],e[:,0]]=True
    vk=np.flatnonzero(np.any(near[:,f],axis=2)).astype("<i8")
    ee=np.any(near[e[:,None,:,None],e[None,:,None,:]],axis=(2,3))
    ek=np.flatnonzero(ee).astype("<i8")
    return v,f,e,surf,vk,ek


def run(adapter,cap,phases,*,component_filter=False,geometry=mesh):
    xyz,f,e,surf,vk,ek=geometry()
    margin=.02
    spec=BroadSpec.from_keys(len(xyz),f,e,surf,vk,ek,margin,vt_capacity=cap,ee_capacity=cap,component_filter=component_filter)
    results=[]
    ar=Arena(max_bytes=384<<20,adapter=adapter)
    try:
        ar.compile(source_bytes(),KERNEL_NAMES)
        broad=BroadStage(ar,spec,scalar=Scalar)
        x=ar.reserve("witness.x",xyz.nbytes)
        prev=ar.reserve("witness.prev",xyz.nbytes)
        grad=ar.reserve("witness.grad",xyz.nbytes)
        # No contact stage required to demonstrate legacy sticky rejection.
        force=None if cap==524288 else Stage(ar,Scalar,n=len(xyz),face_count=len(f),edge_count=len(e),
                                        vt_capacity=cap,ee_capacity=cap,prefix="witness.contact",compile_kernels=True)
        for i in range(phases):
            pos=xyz.copy()
            # Physically independent islands can move clear. Count reduction
            # follows *actual geometry*, not an unconditional island-ID skip.
            if i%2: pos[len(pos)//2:]+=np.array([.2,0,0],dtype="<f4")
            cpu=count_broadphase_candidates(pos,f,e,vk,ek,margin,capacity=cap,target=cap*4//5)
            ar.write(x,pos.tobytes());ar.write(prev,pos.tobytes());ar.write(grad,bytes(pos.nbytes))
            start=time.perf_counter()
            with ar.resident():
                if i==0: broad.initialize(x)
                else: broad.reseed(x)
                if force is not None:
                    force.dispatch(Inputs(x,prev,grad,broad.counts,broad.fault, broad._buffers["faces"],broad._buffers["edges"],
                                                   broad.v_ids,broad.f_ids,broad.e_a,broad.e_b),
                              radius=.0001,stiffness=600.,friction=.1,epsilon=.001,edge_epsilon=1e-5)
            try:
                status=broad.check_boundary()
            except BroadFault as fault:
                assert cap==524288 and cpu.ee_total>cap
                assert fault.status.flags==2 and fault.status.peak_ee==cpu.ee_total
                counts=struct.unpack("<2i",ar.read(broad.counts))
                assert counts==(0,0), counts
                results.append({"frame":i,"expected":cpu.to_dict(),"peak":list((fault.status.peak_vt,fault.status.peak_ee)),"flags":fault.status.flags,"published_counts":list(counts)})
                break
            counts=struct.unpack("<2i",ar.read(broad.counts))
            assert counts==(cpu.vt_total,cpu.ee_total), (counts,cpu)
            if force is not None:
                actual=np.frombuffer(ar.read(grad),"<f4")
                assert np.isfinite(actual).all() and np.count_nonzero(actual)==0
            row={"frame":i,"vt":counts[0],"ee":counts[1],"elapsed_s":time.perf_counter()-start,
                 "gradient_zero":True,"flags":status.flags}
            if geometry is component_mesh:
                row["ordered_vt_digest"]=hashlib.sha256(ar.read(broad.vt_pairs)[:8*counts[0]]).hexdigest()
                row["ordered_ee_digest"]=hashlib.sha256(ar.read(broad.ee_pairs)[:8*counts[1]]).hexdigest()
                row["component_rejections"]=list(broad.component_rejection_counts()) if component_filter else [0,0]
            results.append(row)
        physical=ar.report().get("expanded_capacity")
        if cap>524288: assert physical, "Expansion lacks physical device budget telemetry"
        return {"capacity":cap,"vertices":len(xyz),"triangles":len(f),"edges":len(e),
                "component_filter":component_filter,"components":spec.component_count,
                "physical_memory":physical,"arena_bytes":ar.used,
                "frames":results,"allocate_total":ar.total["allocate"],"fallback":False}
    finally: ar.close()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",required=True,type=Path)
    ap.add_argument("--phases",type=int,default=16)
    args=ap.parse_args()
    if args.phases<3 or args.phases>512: ap.error("--phases must be in 3..512")
    ds=[(d,row) for d,row in cl.devices() if all(row.get(k)==v for k,v in Arena.TARGET.items())]
    assert len(ds)==1,[row for _,row in ds]
    device=ds[0]
    old=run(device,524288,1)
    new=run(device,1048576,args.phases)
    assert len(new["frames"])==args.phases
    # Repeated real deformation, not rest labels. Both modes must produce
    # byte-identical ordered pair payloads at all accepted refresh boundaries.
    raw=run(device,1048576,args.phases,geometry=component_mesh)
    filtered=run(device,1048576,args.phases,geometry=component_mesh,component_filter=True)
    assert len(raw["frames"])==len(filtered["frames"])==args.phases
    assert filtered["components"]==2
    for a,b in zip(raw["frames"],filtered["frames"]):
        for field in ("vt","ee","ordered_vt_digest","ordered_ee_digest"):
            assert a[field]==b[field],(field,a,b)
    assert sum(filtered["frames"][1]["component_rejections"])>0
    assert filtered["frames"][0]["component_rejections"]==filtered["frames"][2]["component_rejections"]==[0,0]
    result={"device":device[1],"legacy":old,"expanded":new,
            "ee_reduction_after_spatial_motion":1.-new["frames"][1]["ee"]/new["frames"][0]["ee"],
            "component_unfiltered":raw,"component_filtered":filtered,"component_ordered_pairs_byte_exact":True}
    # Write only caller-owned report, never any solver source or user assets.
    args.out.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result))
if __name__=="__main__": main()
