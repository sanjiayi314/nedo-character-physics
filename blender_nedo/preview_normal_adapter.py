# SPDX-License-Identifier: Apache-2.0
"""M5 Blender adapter candidate; only the explicitly owned preview copy is writable.

No import-time side effects. No PC2 path is installed. The observed legacy
custom_normal INT16_2D storage remains the format used for exact preservation.
"""
from __future__ import annotations
import hashlib
import uuid
import numpy as np
from .normal_transport import build_fans, BatchedNormalTransport


def _get(collection, attribute, shape, dtype):
    a=np.empty(shape,dtype=dtype)
    collection.foreach_get(attribute,a.ravel())
    return a


def _uv_layers(mesh):
    arr=[]
    for layer in mesh.uv_layers:
        # Blender 5.4 and older compatible corner UV getters.
        try:
            uv=_get(layer.uv,"vector",(len(mesh.loops),2),np.float32)
        except (AttributeError,TypeError,RuntimeError):
            uv=_get(layer.data,"uv",(len(mesh.loops),2),np.float32)
        arr.append((str(layer.name),uv))
    return arr


def _structure(mesh):
    n=len(mesh.loops);nf=len(mesh.polygons);ne=len(mesh.edges)
    lv=_get(mesh.loops,"vertex_index",(n,),np.int32)
    le=_get(mesh.loops,"edge_index",(n,),np.int32)
    starts=_get(mesh.polygons,"loop_start",(nf,),np.int32)
    sizes=_get(mesh.polygons,"loop_total",(nf,),np.int32)
    smooth=_get(mesh.polygons,"use_smooth",(nf,),np.bool_)
    edges=_get(mesh.edges,"vertices",(ne,2),np.int32)
    sharp=_get(mesh.edges,"use_edge_sharp",(ne,),np.bool_)
    seam=_get(mesh.edges,"use_seam",(ne,),np.bool_)
    materials=_get(mesh.polygons,"material_index",(nf,),np.int32)
    uv=_uv_layers(mesh)
    h=hashlib.sha256()
    for a in [lv,le,starts,sizes,smooth,edges,sharp,seam,materials,*[v for _,v in uv]]:
        h.update(str(a.shape).encode());h.update(a.tobytes())
    h.update(repr([k for k,_ in uv]).encode())
    h.update(repr([int(mat.as_pointer()) if mat else 0 for mat in mesh.materials]).encode())
    h.update(str(len(mesh.vertices)).encode())
    return h.hexdigest(),(lv,starts,sizes,smooth,edges[sharp],edges[seam],tuple(v for _,v in uv))


def _structure_meta(mesh):
    """Lightweight O(1) structural metadata guard for steady-state M5 display frames."""
    attr=mesh.attributes.get("custom_normal")
    custom_meta=(str(attr.domain),str(attr.data_type)) if attr is not None else None
    return (
        int(len(mesh.vertices)),
        int(len(mesh.edges)),
        int(len(mesh.polygons)),
        int(len(mesh.loops)),
        tuple(str(layer.name) for layer in mesh.uv_layers),
        tuple(int(mat.as_pointer()) if mat else 0 for mat in mesh.materials),
        custom_meta,
    )


def _coords(mesh):return _get(mesh.vertices,"co",(len(mesh.vertices),3),np.float32)
def _normals(mesh):return _get(mesh.corner_normals,"vector",(len(mesh.loops),3),np.float32)


def _custom(mesh):
    attr=mesh.attributes.get("custom_normal")
    if attr is None or attr.domain!="CORNER" or attr.data_type!="INT16_2D":
        raise ValueError("M5 requires existing Blender custom_normal INT16_2D")
    return attr


def _encoded(mesh):return _get(_custom(mesh).data,"value",(len(mesh.loops),2),np.int16)
def _set_encoded(mesh,a):
    _custom(mesh).data.foreach_set("value",np.asarray(a,dtype=np.int16).ravel())
    mesh.update()


def _angles(a,b):
    a=a.astype(np.float64);b=b.astype(np.float64)
    den=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
    if np.any(den<1e-20):raise ValueError("zero decoded corner normal")
    return np.rad2deg(np.arccos(np.clip(np.einsum("ij,ij->i",a,b)/den,-1,1)))


class PreviewNormalAdapter:
    """Session-local normal transport, default off and only for an owned copy.

    The caller must confirm preview-object/mesh ownership on each accepted frame
    using existing live-preview pointer/token checks. Source body data is never
    passed here. A scratch Mesh accepts the custom setter, so any Blender
    internal topology or sharp-flag edit is rejected before writing actual data.
    """
    def __init__(self,mesh,target_vertices,*,ownership_check,enabled=False,max_target_fans=1024):
        if not enabled:raise ValueError("M5 opt-in flag is not enabled")
        if not ownership_check(mesh):raise ValueError("M5 requires session-owned preview mesh")
        if mesh.users!=1 or not mesh.is_editable or not mesh.has_custom_normals:
            raise ValueError("preview mesh must be single-user and carry authored normals")
        self.mesh=mesh;self.owner=ownership_check
        self.ptr=int(mesh.as_pointer());self.closed=False
        self.signature,top=_structure(mesh);self.rest=_coords(mesh)
        self.meta_signature=_structure_meta(mesh)
        self._setter_structure_verified=False
        self.base_encoded=_encoded(mesh)
        self.authored=_normals(mesh)
        self.fans=build_fans(len(mesh.vertices),*top[:4],
            sharp_edges=top[4],seam_edges=top[5],corner_uv_layers=top[6],
            target_vertices=target_vertices)
        self.target_fan_count=len(self.fans.target)
        if self.target_fan_count==0:raise ValueError("M5 has no complete target fans")
        if self.target_fan_count>max_target_fans:
            raise ValueError(f"M5 full target fan count {self.target_fan_count} exceeds budget cap {max_target_fans}")
        self.transport=BatchedNormalTransport(self.rest,self.authored,self.fans)
        self.target=np.zeros(len(self.base_encoded),bool)
        for i in self.fans.target:self.target[self.fans.members[i]]=True
        self.latest={}
        self.generation=None;self.last_frame=-1;self.last_accepted_seq=-1
        self.scratch=mesh.copy()
        self.scratch_ptr=int(self.scratch.as_pointer())
        self.scratch_token=uuid.uuid4().hex
        try:
            # A scratch datablock must never masquerade as the main live
            # preview Mesh, whose ownership tags are inherited by .copy().
            self.scratch["_nedo_m5_scratch_token"]=self.scratch_token
            for key in list(self.scratch.keys()):
                if str(key).startswith("_nedo_live_preview_"):
                    del self.scratch[key]
            self.scratch.name="NeDO M5 normal scratch"
            self.scratch.use_fake_user=False
            if _structure(self.scratch)[0]!=self.signature or _structure_meta(self.scratch)!=self.meta_signature:
                raise ValueError("scratch topology or data signature changed on copy")
        except Exception:
            self.close()
            raise

    def apply_display(self,mesh,*,display_revision,accepted_solver_seq,scene_gen_id):
        """Call after the accepted display coordinate write; sequence and display revision differ."""
        if self.closed or int(mesh.as_pointer())!=self.ptr or not self.owner(mesh):
            raise ValueError("M5 ownership/mesh pointer changed")
        generation,frame=int(scene_gen_id),int(display_revision)
        if accepted_solver_seq is None:
            raise ValueError("M5 display requires an actual accepted solver sequence")
        accepted=int(accepted_solver_seq)
        if self.generation is not None and (generation!=self.generation or frame<=self.last_frame or accepted<self.last_accepted_seq):
            raise ValueError("M5 stale/foreign accepted epoch; recreate adapter at generation change")
        self.generation=generation;self.last_frame=frame;self.last_accepted_seq=accepted
        current=_coords(mesh);before=_encoded(mesh)
        if _structure_meta(mesh)!=self.meta_signature:
            raise ValueError("M5 topology/material/UV/seams changed")
        s=self.scratch
        report={"displayRevision":frame,"acceptedSolverSeq":int(accepted_solver_seq),"sceneGenId":generation,"applied":False}
        try:
            if (int(s.as_pointer())!=self.scratch_ptr or s.users!=0
                or s.get("_nedo_m5_scratch_token")!=self.scratch_token
                or _structure_meta(s)!=self.meta_signature):
                raise ValueError("M5 scratch identity or structure changed")
            s.vertices.foreach_set("co",current.ravel());s.update();_set_encoded(s,self.base_encoded)
            fallback=_normals(s)
            result=self.transport.apply(current,fallback_normals=fallback)
            report.update(result.stats);report["failedFans"]=list(result.failures)
            if result.stats["restIdentity"]:
                # Rest encoding is exact, no Blender quantization round trip.
                new=before.copy();new[result.updated]=self.base_encoded[result.updated]
            else:
                # Any unsupported Blender custom-normal setter behavior must
                # fail on scratch before modifying the real preview.
                s.normals_split_custom_set(result.normals.tolist());s.update()
                if not self._setter_structure_verified:
                    if _structure(s)[0]!=self.signature or _structure_meta(s)!=self.meta_signature or not np.array_equal(_coords(s),current):
                        raise ValueError("Blender custom-normal setter modified structural data")
                    self._setter_structure_verified=True
                elif _structure_meta(s)!=self.meta_signature or not np.array_equal(_coords(s),current):
                    raise ValueError("Blender custom-normal setter modified structural data")
                decoded=_normals(s)
                max_error=float(_angles(decoded[result.updated],result.normals[result.updated]).max(initial=0))
                report["scratchDecodedMaxAngleDeg"]=max_error
                if max_error>0.1:raise ValueError("Blender custom-normal setter failed to represent desired fan normals")
                new=before.copy();new[result.updated]=_encoded(s)[result.updated]
            # The failed target fans fall back to the original authored encoding,
            # not a stale earlier-frame transported normal. Non-target exact.
            target=self.target
            new[target & ~result.updated]=self.base_encoded[target & ~result.updated]
            _set_encoded(mesh,new)
            if _structure_meta(mesh)!=self.meta_signature or not np.array_equal(_coords(mesh),current) or not np.array_equal(_encoded(mesh)[~target],before[~target]):
                raise ValueError("M5 actual preview structural/position/non-target exact guard failed")
            actual=_normals(mesh)
            max_error=float(_angles(actual[result.updated],result.normals[result.updated]).max(initial=0))
            report["actualDecodedMaxAngleDeg"]=max_error
            non_target_error=float(_angles(actual[~target],fallback[~target]).max(initial=0))
            report["nonTargetDecodedMaxAngleDeg"]=non_target_error
            if non_target_error>0.001:
                raise ValueError("M5 would affect decoded normals outside the complete target fans")
            if max_error>0.1:raise ValueError("actual custom encoding cannot preserve the complete transported fan")
            report["applied"]=bool(result.updated.any());report["updatedCorners"]=int(result.updated.sum())
            report["nonTargetRawEncodingExact"]=True
            report["positionsAndStructureExact"]=True
        except Exception as exc:
            # The only actual write was encoded normals; roll back exact prior
            # values even if an unsupported Blender setter behavior occurred.
            try: _set_encoded(mesh,before)
            except Exception as rollback:
                raise RuntimeError(f"M5 failed and exact normal rollback failed: {rollback}") from exc
            if not np.array_equal(_encoded(mesh),before):
                raise RuntimeError("M5 failed and exact normal rollback could not be verified") from exc
            report["applied"]=False;report["error"]=str(exc);report["exactRollback"]=True
        self.latest=report
        return report

    def restore_baseline(self,mesh):
        """Whole-target exact legacy raw encoding restore on an owned mesh."""
        if self.closed or int(mesh.as_pointer())!=self.ptr or not self.owner(mesh):
            raise ValueError("M5 restore refused on non-owned mesh")
        current=_coords(mesh);before=_encoded(mesh)
        if _structure(mesh)[0]!=self.signature:
            raise ValueError("M5 restore refused after structural change")
        if not np.array_equal(before[~self.target],self.base_encoded[~self.target]):
            raise ValueError("M5 non-target raw encoding changed externally")
        new=before.copy();new[self.target]=self.base_encoded[self.target]
        try:
            _set_encoded(mesh,new)
            if (not np.array_equal(_encoded(mesh),self.base_encoded)
                or not np.array_equal(_coords(mesh),current)
                or _structure(mesh)[0]!=self.signature):
                raise RuntimeError("M5 full legacy normal restore was not exact")
        except Exception:
            # Preserve the actual pre-write words; a failed restore is fatal
            # to the caller's preview lifecycle, not a pretend fallback.
            _set_encoded(mesh,before)
            if not np.array_equal(_encoded(mesh),before):
                raise RuntimeError("M5 failed to restore the pre-write normal encoding")
            raise
        return True

    def close(self):
        # Scratch only. Refuse sharing/token tamper, allow lifecycle retry
        # and never remove a linked or separately-owned mesh.
        if self.closed:return
        if hasattr(self,"scratch"):
            s=self.scratch
            if (s.users!=0 or int(s.as_pointer())!=self.scratch_ptr
                    or s.get("_nedo_m5_scratch_token")!=self.scratch_token):
                raise RuntimeError("M5 scratch not safely removable; ownership changed")
            import bpy
            bpy.data.meshes.remove(s)
        self.closed=True
