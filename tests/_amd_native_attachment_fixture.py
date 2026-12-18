# SPDX-License-Identifier: Apache-2.0
"""Self-contained planar panels and moving box for synthetic attachment tests.

All arrays are generated from literals. No Blender assets, external jobs,
private evidence, or precomputed binary fixtures are needed.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

F = np.dtype("<f4")
I = np.dtype("<i8")
JOB = "SyntheticNativeAttachments"
FRAMES = 5
FPS = 250.0
SUBSTEPS = 2
CLIP_DT = 1.0 / (FPS * SUBSTEPS)


def piece(x, z):
    x,z = np.meshgrid(x,z,indexing="ij")
    xyz = np.stack((x,np.full_like(x,.15),z),axis=-1).reshape(-1,3).astype(F)
    faces = []
    for i in range(3):
        for j in range(3):
            a = 4*i+j
            faces.extend(((a,a+4,a+5),(a,a+5,a+1)))
    return xyz,np.array(faces,dtype=I)


def body():
    x0,x1,y0,y1,z0,z1 = -.09,.09,.098,.12,-.075,.08
    rest = np.array([[x0,y0,z0],[x1,y0,z0],[x1,y1,z0],[x0,y1,z0],[x0,y0,z1],[x1,y0,z1],
                     [x1,y1,z1],[x0,y1,z1]],dtype="f8")
    face = np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],
                      [2,3,7],[2,7,6],[1,2,6],[1,6,5],[3,0,4],[3,4,7]],dtype=I)
    pivot = np.array([0.,.12,0.],dtype="f8")
    frames = []
    for rad, x, z in ((0.,0.,0.),(.024,.0014,.0005),(.055,.0028,.0013),
                        (.031,.0037,.0019),(-.017,.0024,.0023)):
        c,s = np.cos(rad),np.sin(rad)
        transform = np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
        frames.append((rest-pivot)@transform.T+pivot+[x,0.,z])
    return np.asarray(frames,dtype=F),face


def fixture(mode="per_cage"):
    from nedo_hybrid import native_attachment_input as n
    c0,f0 = piece(np.linspace(-.045,0.,4),[-.018,-.006,.006,.018])
    c1,f1 = piece(np.linspace(.00425,.04925,4),[-.009,.003,.015,.027])
    x = np.concatenate((c0,c1),axis=0)
    body_xyz,body_faces = body()
    rows = np.array([[13,16,17],[14,17,18]],dtype=I)
    ratios = np.array([.25,.25],dtype=F)
    aid = np.array([13,17,14,26],dtype=I)
    # Same stored body faces, preserve the author-chosen cyclic coordinate bases.
    tri = np.array([[2,7,6],[7,2,3],[2,3,7],[6,2,7]],dtype=I)
    weights = np.array([[.2,.3,.5],[.1,.7,.2],[.625,.25,.125],[.4,.4,.2]],dtype=F)
    biases = np.array([[.00035,.00055,.0011],[.00015,.0009,.00135],[-.0003,.0004,.0012],
                       [.00065,.0007,-.0009]],dtype="f8")
    terms = body_xyz[0,tri].astype("f8")
    tangent = terms[:,1]-terms[:,0]
    tangent /= np.linalg.norm(tangent,axis=-1,keepdims=True)
    normal = np.cross(tangent,terms[:,2]-terms[:,0])
    normal /= np.linalg.norm(normal,axis=-1,keepdims=True)
    basis = np.stack((tangent,np.cross(normal,tangent),normal),axis=-1)
    origins = np.sum(terms*weights[...,None],axis=1)
    offset = np.ascontiguousarray(np.einsum("tji,tj->ti",basis,x[aid]+biases-origins),dtype=F)

    cloth_cfg, arrays = [], {"body_frames":body_xyz,"body_faces":body_faces}
    for j,(p,f) in zip((11,4),((c0,f0),(c1,f1)),strict=True):
        name = f"cloth_{j}_"
        cloth_cfg.append({"index":j,"name":f"physical_panel_{j}","density":.2,"stretch_scale":.91,
                          "bending_ke":.001,"output_pc2":f"special_panel_{j}.pc2"})
        arrays.update({name+"rest":p,name+"faces":f,name+"frames":np.repeat(p[None],FRAMES,axis=0),
                       name+"pin_mask":np.zeros(len(p),dtype=bool),
                       name+"inv_world":np.repeat(np.eye(4,dtype=F)[None],FRAMES,axis=0)})
    arrays.update(dict(zip(n.ARRAYS,(rows,ratios,aid,tri,weights,offset),strict=True)))
    config = {"schema_version":1,"job_id":JOB,"num_frames":FRAMES,"fps":FPS,"frame_start":1,"frame_end":FRAMES,
              "body":{"object_name":"moving_clear_proxy","source_body_name":"proxy"},
              "softs":[],"cloths":cloth_cfg,
              "solver":{"substeps":SUBSTEPS,"iterations":30,"pre_roll_seconds":0.0,"gravity":0.0,
                        "damping_rate":5.0,"body_contact_radius":.002,"cloth_contact_radius":.0015,
                        "normalization_mode":mode},
              n.KEY:{"schema":n.SCHEMA,"coordinate_space":n.SPACE,"target_time":n.TIME,
                     "cloth_index_space":n.CLOTH_SPACE,"stitch_stiffness":500.0,"attachment_stiffness":2100.0}}
    source = {
        "cloth_positions":x,"rest":x.copy(),"cloth_velocities":np.zeros_like(x),
        "triangles":np.concatenate((f0,f1+len(c0)),axis=0),
        "component_id":np.repeat((0,1),16),
        "stitch_indices":rows,"stitch_ratio":ratios,"cloth_vertex_ids":aid,
        "body_vertex_ids":tri,"barycentric":weights,"local_offset":offset,
    }
    collider = {"vertices":body_xyz,"body_triangles":body_faces,"timestamps":np.arange(FRAMES,dtype="f8")/FPS}
    return config,arrays,source,collider


def write_upstream(path, source, collider):
    path.mkdir()
    for name,arrays in (("garment.npz",source),("body.npz",collider)):
        with (path/name).open("xb") as h:
            np.savez_compressed(h,**arrays)


def file_sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def build_case(directory):
    """Build both input representations and a local checksum witness."""
    from nedo_hybrid.manifest import save_job_npz, verify_manifest, write_manifest

    config, arrays, upstream, collider = fixture()
    directory.mkdir()
    inbox = directory / JOB
    inbox.mkdir()
    save_job_npz(inbox / "job.npz", arrays, config)
    write_manifest(inbox, ["job.npz"], job_id=JOB, version=1)
    (inbox / "ready.flag").write_bytes(JOB.encode("ascii") + b"\n")
    verify_manifest(inbox)
    raw_scene = directory / "source_dir"
    write_upstream(raw_scene, upstream, collider)
    report = {
        "schema": "synthetic_native_attachment_inputs_1",
        "worker_input": {name: file_sha(inbox / name)
                         for name in ("job.npz", "manifest.json", "ready.flag")},
        "upstream_scene_sources": {name: file_sha(raw_scene / name)
                                   for name in ("garment.npz", "body.npz")},
    }
    with (directory / "sealed_inputs.json").open("x", encoding="ascii", newline="\n") as file:
        json.dump(report, file, sort_keys=True, indent=2, allow_nan=False)
        file.write("\n")
    return report
