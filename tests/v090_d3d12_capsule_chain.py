"""Actual RX D3D12 smoke with capsule parameters from real Blender C2 audit.

This uses two small synthetic adjacent tets (not a RooastDuck animation bake).
Actual measured body capsule data is converted using the production coordinate
transform, streamed over the real worker protocol and swept 0--6 mm near
the tet probes to exercise contact.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from nedo_hybrid.coords import bl_to_nedo
from nedo_hybrid.live_protocol import CapsuleRestDef, LivePreviewClient, PreparedLiveCage, build_prepared_live_model, probe_worker_env


def axis_distance(points,a,b):
    d=b-a
    t=((points-a)@d)/(d@d)
    return np.linalg.norm(points-(a+np.clip(t,0,1)[:,None]*d),axis=1)


def run(path):
    data=json.loads(path.read_text(encoding="utf8"))
    assert data["passed"] and data["scenes"]["roastduck"]["source_unchanged"]
    info=probe_worker_env(sys.executable,backend="auto")
    assert info["ok"] and info["assets_ok"] and info["backend"]=="d3d12"
    assert info["vendor_id"]==0x1002 and "6650 XT" in info["adapter"],info
    caps, probes = [], []
    for side,c in data["scenes"]["roastduck"]["thighs"].items():
        a=bl_to_nedo(np.asarray(c["p0"],dtype=float))
        b=bl_to_nedo(np.asarray(c["p1"],dtype=float))
        r=c["radius_mm"]*.001
        n=np.array([0.,0.,1.])
        d=(b-a)/np.linalg.norm(b-a)
        n-=d*(n@d);n/=np.linalg.norm(n)
        midpoint=(a+b)*.5
        # v0 closest free vertex; others lie farther outward. One fixed
        # far anchor and gravity off isolate the actual moving capsule.
        v0=midpoint+n*(r+.0045)
        u=np.cross(d,n);u/=np.linalg.norm(u)
        verts=np.stack([v0,v0+u*.019+n*.008,v0-d*.019+n*.008,v0+n*.025])
        tet=np.array([[0,1,2,3]],dtype=np.int64)
        if np.linalg.det(verts[1:]-verts[:1])<0:
            tet[0,1],tet[0,2]=tet[0,2],tet[0,1]
        pins=np.array([False,False,False,True])
        probes.append(PreparedLiveCage(name="Probe_"+side,vertices=verts.astype(np.float32),
                      tets=tet,pin_mask=pins,soft_damping=8.,gravity_scale=0.))
        caps.append((a,b,r,n))
    rest_defs=[CapsuleRestDef(name="Thigh_"+str(i),p0=tuple(a),p1=tuple(b),radius=r)
               for i,(a,b,r,n) in enumerate(caps)]
    model=build_prepared_live_model(probes,capsules_rest=rest_defs,physics_dt=1/120,substeps_per_frame=2,iterations=10)
    baseline=model.rest_positions.copy()
    pins=model.rest_pin_positions()
    min_j=1.; min_clearance=1.;max_motion=0.
    with LivePreviewClient(model,backend="auto") as client:
        assert client.init_info["backend"]=="d3d12"
        for i in range(1,17):
            delta=.006*np.sin((i-1)/15*np.pi)
            moving=[{"p0":tuple(a+n*delta),"p1":tuple(b+n*delta),"radius":r}
                    for a,b,r,n in caps]
            seq=client.send_pose(pins,frame_index=i,sim_time=i/60,dt_frame=1/60,capsules=moving)
            assert seq is not None
            frame=client.wait_for_frame(min_seq=seq)
            assert frame.seq==seq and frame.frame==i and np.isfinite(frame.cage_positions).all()
            assert frame.inverted_tets==0 and frame.recoveries_total==0 and frame.min_j>0
            min_j=min(min_j,frame.min_j)
            max_motion=max(max_motion,float(np.linalg.norm(frame.cage_positions-baseline,axis=1).max()))
            for j,(a,b,r,n) in enumerate(caps):
                s,e=model.cage_vert_slices[j]
                gap=axis_distance(frame.cage_positions[s:e],a+n*delta,b+n*delta)-r
                min_clearance=min(min_clearance,float(gap.min()))
    assert max_motion>.0001, "cage contact never moved"
    assert min_clearance>=-.00015, min_clearance
    print(json.dumps(dict(adapter=info["adapter"],backend=info["backend"],frames=16,
          inverted=0,recoveries=0,minJ=min_j,min_clearance_mm=min_clearance*1000,
          max_probe_motion_mm=max_motion*1000,sources=[str(path)],scope="real capsule, synthetic tet probes")))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("capsule_receipt",type=Path)
    run(p.parse_args().capsule_receipt)
