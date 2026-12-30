"""Explicit CPU-boundary adapter between NeDO model assembly and NativeOpenCL.

CPU is used only for mesh setup, BVH body planes, predictor and host validation.
No CPU fallback inside or after a failed device loop. Never select this
backend by scene data, by a global environment flag or through AUTO.
"""
from pathlib import Path
import hashlib
import json
import math
import sys
import time
import numpy as np

H=Path(__file__).resolve().parent
sys.path[:0]=[str(H),str(H.parent/"optimizer_port/terminal"),str(H.parent/"broadphase_port")]
from legacy_vml_tables_221 import load_legacy_tables
from native_epoch import Epoch,EpochSpec
from native_force import ForceSpec
from native_optimizer import OptSpec,I,F

TABLE_SHA={
 "atan2f_public_table.json":"5530e538c50e1f9f063a08e116aa5d08329a9978dcde9f4df08fc518574b8677",
 "Sqrt221R01.bin":"c0774fdb84709da8592ae26734d7a9efc3dc55ae0d2fe57e1ff8af75698a4110",
}

def cpu(v,f,shape=None):
    if hasattr(v,"device"):
        d=v.device
        if not (getattr(d,"type",None)=="cpu" or getattr(d,"is_cpu",False)):
            raise ValueError("Clean CPU NeDO model data required")
        v=(v.detach() if hasattr(v,"detach") else v).numpy()
    q=np.asarray(v,dtype=f)
    if shape is not None:
        q=q.reshape(shape)
    return np.ascontiguousarray(q)

def signature(t,*,omit_version=False):
    if t is None:return None
    if getattr(getattr(t,"device",None),"type",None)!="cpu":raise ValueError("Non-CPU model or topology")
    return (t.data_ptr(),tuple(t.shape),str(t.dtype),None if omit_version else t._version)

def body_arrays(body):
    if body is None:return ()
    z=tuple(cpu(getattr(body,k),F) for k in ("collision_points","collision_displacement","collision_normals"))
    if len({tuple(x.shape) for x in z})!=1 or z[0].ndim!=3 or z[0].shape[-1]!=3:
        raise ValueError("Unsupported collision plane bundle")
    if not z[0].shape[1]:return ()
    return z

def fileback(root):
    root=Path(root).resolve(strict=True)
    def verify(label):
        p=(root/label).resolve(strict=True)
        if p.parent!=root:raise ValueError("Untrusted derived table location")
        q=p.read_bytes()
        if hashlib.sha256(q).hexdigest()!=TABLE_SHA[label]:raise ValueError("Unverified table: "+label)
        return q
    raw=verify("atan2f_public_table.json")
    angle=np.array([int(v,16) for v in json.loads(raw)["uint64hex"]],dtype="<u8").view("<f8")
    sqrt=verify("Sqrt221R01.bin")
    return angle,load_legacy_tables(root),sqrt

class OpenCLBridge:
    backend_name="opencl_rx6650xt"
    supports_animation_preroll=True
    supports_animation_overlap=True
    supports_soft_pinch_recovery=True
    supports_closeup_volume_bulk=True
    supports_closeup_volume_nodal=True
    supports_body_surface_contact=True
    supported_normalization_modes=frozenset(("per_cage","dual_domain","unified"))
    def __init__(self,root,*,adapter,cancel_check=None):
        self.adapter=adapter
        self.angle,self.table,self.sqrt=fileback(root)
        self.last=None
        self.closed=False
        self.saved=[]
        self.substeps=0
        self.bind_seconds=0.0
        self.cancel_check=cancel_check
    def identity(self):
        return {"backend":self.backend_name,"requested":self.backend_name,"experimental":True,
                "device_bound_from_verified_context":self.last is not None,
                "scope":"ordered geometry, contact, broadphase, network, DAT and history on one native OpenCL queue",
                "cpu_outside_iterations":["mesh/BVH preparation","predictor and retiming","output checks and cache"],
                "no_fallback":True,"nvidia_cuda_toolkit_used_by_opencl":False}
    def _signature(self,sv,body):
        m=sv.model;filtered=sv.detector.model;c=m.config;q=sv.config
        dims=0 if not body else body[0].shape[1]
        identity=(id(sv),id(sv.optimizer),sv.normalization_mode,tuple(sv.domain_order),id(sv.dat),id(sv.energy),id(sv.detector),id(m),id(filtered),int(dims))
        for k in ("rest","faces","edges","pinned","vertex_mass","face_area","bending_indices","bending_weight","tets"):
            identity+=signature(getattr(m,k,None)),
        for k in ("vertex_triangle_filter","edge_edge_filter"):
            identity+=signature(getattr(filtered,k)),
        identity+=signature(m.dm_inverse,omit_version=True),
        identity+=(c.dt,c.gravity,c.body_contact_radius,c.cloth_contact_radius,c.body_contact_stiffness,c.cloth_contact_stiffness,
                   c.friction_eps,q.query_radius,q.dat_gamma,q.initialization,q.iterations,m.material.tri_ke,m.material.tri_ka,
                   m.material.friction,m.material.cloth_friction)
        return identity
    @staticmethod
    def _wrappers(sv):
        from nedo_hybrid.cloth_controls import (
            CompliantPinEnergy, _GroundComplementarity, _GroundEnergy, _GroundStitchGradient,
        )
        from nedo_hybrid.soft_gravity import SoftGravityCompensationEnergy
        from nedo_hybrid.cage_volume import CageVolumeEnergy, NodalVolumeEnergy
        from nedo_hybrid.body_surface_contact import BodySurfaceContactEnergy
        rt=sv.runtime
        en=sv.energy
        tape=[]
        seen=set()
        kkt_tags=[]
        ground=stitch=pins=gravity=volume=surface=None
        while type(en) not in (rt.TetEnergy,rt.Energy):
            if id(en) in seen:
                raise ValueError("Cyclic native force chain")
            seen.add(id(en))
            cls=type(en)
            hook=vars(en).get("gradient")
            if cls is rt.StitchEnergy and stitch is None:
                if hook is not None:
                    orig=getattr(hook,"gradient",None)
                    if (type(hook) is not _GroundStitchGradient or getattr(orig,"__self__",None) is not en
                            or getattr(orig,"__func__",None) is not rt.StitchEnergy.gradient):
                        raise ValueError("Unverified stitched gradient override")
                    kkt_tags.append(hook)
                    tape.append("ground_kkt")
                stitch=en
                if len(stitch.indices) or len(stitch.attachment_ids):
                    tape.append("stitch")
            elif hook is not None:
                raise ValueError("Unverified gradient override")
            elif cls is _GroundComplementarity:
                kkt_tags.append(en)
                tape.append("ground_kkt")
            elif cls is _GroundEnergy and ground is None:
                ground=en
                if en.apply_kkt:
                    tape.append("ground_kkt")
                tape.append("ground_friction")
            elif cls is CompliantPinEnergy and pins is None:
                pins=en
                tape.append("compliant")
            elif cls in (CageVolumeEnergy,NodalVolumeEnergy) and volume is None:
                if type(en.base) is not rt.TetEnergy:
                    raise ValueError("Cage-volume energy must directly wrap the physical tetra energy")
                volume=en
                tape.append("cage_volume" if cls is CageVolumeEnergy else "nodal_volume")
            elif cls is BodySurfaceContactEnergy and surface is None:
                if type(en.base) not in (rt.TetEnergy,rt.Energy,CageVolumeEnergy,NodalVolumeEnergy):
                    raise ValueError("Surface contact must directly wrap the physical or volume energy")
                surface=en
                tape.append("surface_contact")
            elif cls is SoftGravityCompensationEnergy and gravity is None:
                gravity=en
                tape.append("soft_gravity")
            else:
                raise ValueError("Unsupported or repeated native force wrapper")
            en=en.base
        return en,tuple(reversed(tape)),ground,stitch,pins,gravity,tuple(kkt_tags)

    @staticmethod
    def _stage_wrapper(sv,order,stage,cls):
        if stage not in order:return None
        en=sv.energy
        # _wrappers already verified the complete force chain and its acyclic order.
        while type(en) is not cls:
            en=en.base
        return en

    @staticmethod
    def _cage_volume_wrapper(sv,order):
        from nedo_hybrid.cage_volume import CageVolumeEnergy
        return OpenCLBridge._stage_wrapper(sv,order,"cage_volume",CageVolumeEnergy)

    @staticmethod
    def _optional_wrappers(sv,order):
        from nedo_hybrid.cage_volume import NodalVolumeEnergy
        from nedo_hybrid.body_surface_contact import BodySurfaceContactEnergy
        return (OpenCLBridge._stage_wrapper(sv,order,"nodal_volume",NodalVolumeEnergy),
                OpenCLBridge._stage_wrapper(sv,order,"surface_contact",BodySurfaceContactEnergy))

    def _ground(self, sv, wrapper, kkt_tags, order):
        from nedo_hybrid.cloth_controls import _GroundDAT
        rt=sv.runtime
        if wrapper is None:
            if type(sv.dat) is not rt.DAT or kkt_tags:
                raise ValueError("This preview does not silently ignore custom DAT constraints")
            return None
        if type(sv.dat) is not _GroundDAT or type(sv.dat.dat) is not rt.DAT or "ground_kkt" not in order:
            raise ValueError("Expected authoritative matching native ground projection and forces")
        from native_ground import GroundSpec
        mass,free,level,mu,dt,g,eps=wrapper.args
        m=sv.model
        nc=int(sv.domain_info.num_cloth_verts)
        mask=cpu(free,np.bool_)
        if (mass is not m.vertex_mass or not 0<nc<=len(m.rest)
                or mask.shape!=(nc,) or getattr(free,"dtype",None)!=m.pinned.dtype
                or not np.array_equal(mask,~cpu(m.pinned,np.bool_)[:nc])
                or not np.array_equal(mask,cpu(sv.dat.free,np.bool_))
                or float(sv.dat.level)!=float(level)
                or (dt,g,eps)!=(m.config.dt,m.config.gravity,m.config.friction_eps)
                or any(float(k.level)!=float(level) or not np.array_equal(mask,cpu(k.free,np.bool_)) for k in kkt_tags)):
            raise ValueError("Ground force/projector mask, units, or parameters disagree")
        return GroundSpec(nc,mask,float(level),float(mu),float(dt),float(g),float(eps))

    def _setup(self,sv,body,chain=None):
        from resident_catalog_glue import BroadSpec
        m=sv.model;cfg=sv.config;c=m.config;rt=sv.runtime
        filtered=sv.detector.model
        en,order,gnd,st,pins,gravity,kkt_tags=chain if chain is not None else self._wrappers(sv)
        ground=self._ground(sv,gnd,kkt_tags,order)
        amendments=None
        if pins is not None or gravity is not None:
            from force_amendments import ForceAmendmentSpec
            amendments=ForceAmendmentSpec.from_wrappers(len(m.rest),sv.domain_info.num_cloth_verts,
                    cpu(m.pinned,np.bool_),soft_gravity=gravity,compliant_pins=pins)
        for k in ("faces","edges","rest","pinned"):
            if getattr(filtered,k) is not getattr(m,k):
                raise ValueError("Detector/model topology disagreement")
        n=len(m.rest)
        stitch_rows=np.empty((0,3),I);ratios=np.empty((0,),F);ks=0.
        stitch_plan=None
        attachment_stiffness=0.0
        if st is not None:
            if hasattr(st.indices,"dtype") and str(st.indices.dtype) not in ("torch.int32","torch.int64"):
                raise ValueError("Expected integer stitch indices")
            original_rows=cpu(st.indices,"<i8",(-1,3))
            ratios=cpu(st.ratios,F,(-1,))
            if str(st.attachment_ids.dtype) not in ("torch.int32","torch.int64"):
                raise ValueError("Expected integer attachment indices")
            ids=cpu(st.attachment_ids,"<i8",(-1,))
            if np.any(original_rows<0) or np.any(original_rows>=n) or np.any(ids<0) or np.any(ids>=n):
                raise ValueError("Stitch or attachment indices outside the physical mesh")
            stitch_rows=original_rows.astype(I)
            ks=float(st.stiffness)
            # Preserve the exact historical disjoint kernel when possible.
            if (len(ids) or (len(stitch_rows) and
                    (not np.all(stitch_rows[:,1]==stitch_rows[:,2]) or not np.all(ratios.view("<u4")==0)
                     or len(np.unique(stitch_rows[:,:2]))!=2*len(stitch_rows)))):
                sys.path.insert(0,str(H.parent/"stitch_port"))
                from resident_stitch import build_plan
                stitch_plan=build_plan(n,original_rows,ratios,ids,allow_ordered=True)
                attachment_stiffness=float(st.attachment_stiffness)
        tets=np.empty((0,4),I);tet_dm=np.empty((0,3,3),F);tet_vol=np.empty((0,),F);mu=lam=0.
        if type(en) is rt.TetEnergy:
            if "gradient" in vars(en):raise ValueError("No custom cage gradient fallback")
            tets=cpu(en._tets_wp,I,(-1,4));tet_dm=cpu(en._dm_inv_wp,F,(-1,3,3))
            tet_vol=cpu(en._volume_wp,F,(-1,));mu=float(en.mu);lam=float(en.lam)
            en=en.base
        if type(en) is not rt.Energy or "gradient" in vars(en):
            raise ValueError("No custom energy/soft-gravity/compliance fallback")
        faces=cpu(m.faces,I,(-1,3));edges=cpu(m.edges,I,(-1,2))
        surf=np.unique(faces).astype(I)
        # Same conservative envelope as CpuDetector. Keep the DAT radius itself unchanged.
        radius=float(cfg.query_radius)
        margin=max(radius,float(cfg.dat_gamma)*radius+float(c.cloth_contact_radius))
        capacity=getattr(sv,"broadphase_pair_capacity",524288)
        opts={} if capacity==524288 else dict(vt_capacity=capacity,ee_capacity=capacity)
        if getattr(sv,"broadphase_component_filter",False):
            opts["component_filter"]=True
        broad=BroadSpec.from_keys(n,faces,edges,surf,cpu(filtered.vertex_triangle_filter,"<i8"),
                                  cpu(filtered.edge_edge_filter,"<i8"),margin,**opts)
        cloth_mu=float(m.material.tri_ke)
        bulk=cloth_mu+float(m.material.tri_ka)
        slope=(bulk*(1e-10-1.)-cloth_mu)/(2e-10)
        volume=self._cage_volume_wrapper(sv,order)
        cage_volume=None
        if volume is not None:
            from native_volume import CageVolumeSpec
            info=sv.domain_info
            cage_volume=CageVolumeSpec.from_model(cpu(m.rest,F),tets,int(info.num_cloth_verts),
               cpu(info.tet_cage_ids,"<i8"),cpu(volume.tets,"<i8"),cpu(volume.tet_cage_ids,"<i8"),
               cpu(volume.rest_cage_volumes,"<f8"),cpu(volume.cage_ids,"<i8"),volume.bulk_pa)
        nodal,surface=self._optional_wrappers(sv,order)
        nodal_volume=surface_contact=None
        if nodal is not None:
            from native_volume import NodalVolumeSpec
            nodal_volume=NodalVolumeSpec.from_model(cpu(m.rest,F),tets,int(sv.domain_info.num_cloth_verts),
               cpu(nodal.tets,"<i8"),cpu(nodal.rest_node_volumes,"<f8"),nodal.bulk_pa)
        if surface is not None:
            if (surface.radius!=float(c.body_contact_radius)
                    or surface.stiffness!=float(c.body_contact_stiffness)
                    or surface.plane_points is None):
                raise ValueError("Surface contact disagrees with the model or has no substep planes")
            from native_force import SurfaceContactSpec
            surface_contact=SurfaceContactSpec(cpu(surface.faces,I,(-1,3)),int(surface.plane_points.shape[1]))
        fc=ForceSpec(n,cpu(m.vertex_mass,F),faces,edges,cpu(m.dm_inverse,F,(-1,2,2)),cpu(m.face_area,F),
              cpu(m.bending_indices,I,(-1,4)),cpu(m.bending_weight,F),tets,tet_dm,tet_vol,
              stitch_rows,ratios,float(c.dt),float(c.gravity),cloth_mu,bulk,slope,mu,lam,ks,
              float(c.body_contact_radius),float(c.cloth_contact_radius),float(c.body_contact_stiffness),
              float(c.cloth_contact_stiffness),float(m.material.friction),
              float(m.material.friction if m.material.cloth_friction is None else m.material.cloth_friction),
              float(c.friction_eps*c.dt),float(getattr(cfg,"edge_degenerate_eps",1e-5)),bool(en.has_cloth_elasticity),order,amendments,stitch_plan,attachment_stiffness,cage_volume,
              nodal_volume,surface_contact)
        cap=min(-6.5,math.log(.5*cfg.dat_gamma*cfg.query_radius))
        opt=OptSpec.from_cpu_optimizer(sv.optimizer,m.pinned,cap)
        args=(broad,fc,opt,float(sv.dat.radius),float(sv.dat.gamma),body[0].shape[1] if body else 0,
              str(cfg.initialization),int(cfg.iterations),self.angle,self.table,self.sqrt)
        return EpochSpec(*args) if ground is None else EpochSpec(*args,ground=ground)
    @classmethod
    def _normalization_record(cls, solver, spec):
        mode=solver.normalization_mode
        if mode not in cls.supported_normalization_modes:
            raise ValueError("Unsupported optimizer normalization mode")
        info=solver.domain_info
        nc,nt=int(info.num_cloth_verts),int(info.num_tet_verts)
        if mode=="per_cage":
            order=tuple(info.per_cage_order)
        elif mode=="dual_domain" and nc and nt:
            order=("cloth","tet")
        else:
            order=("unified",)
        sizes=tuple(int(v) for v in np.diff(spec.optimizer.off))
        if (tuple(solver.domain_order)!=order or len(sizes)!=len(order)
                or sum(sizes)!=nc+nt or any(s<8 for s in sizes)):
            raise ValueError("AMD optimizer layout does not match its selected mode")
        if mode!="per_cage" and sizes!=((nc,nt) if order==("cloth","tet") else (nc+nt,)):
            raise ValueError("AMD optimizer domain sizes do not match the physical groups")
        digest=hashlib.sha256()
        for block in (spec.optimizer.ids,spec.optimizer.off,spec.optimizer.row,spec.optimizer.src):
            digest.update(len(block).to_bytes(8,"little"));digest.update(block.tobytes())
        return {"normalization_mode":mode,"optimizer_domain_order":list(order),
                "optimizer_domain_sizes":list(sizes),"optimizer_layout_sha256":digest.hexdigest()}

    def substep(self,solver,x,inertia,target,history,body,body_stiffness,cloth_stiffness,*,need_snapshot=False):
        if self.closed:raise RuntimeError("OpenCL bridge no longer valid")
        if self.cancel_check is not None:self.cancel_check()
        clean=body_arrays(body)
        chain=self._wrappers(solver)
        base,order,ground,stitch,pins,gravity,kkt_tags=chain
        guard=getattr(solver,"_initial_overlap_guard",None)
        key=self._signature(solver,clean)+(order,id(base),id(ground),id(stitch),id(pins),id(gravity))
        if guard is not None:
            from nedo_hybrid.initial_overlap import OverlapDAT
            if type(guard) is not OverlapDAT or guard.base is not solver.dat:
                raise ValueError("Unverified native overlap guard")
            key+=("overlap",id(guard))
        cap=getattr(solver,"broadphase_pair_capacity",524288)
        if cap!=524288:key+=("broadphase_pair_capacity",cap)
        if getattr(solver,"broadphase_component_filter",False):
            key+=("broadphase_component_filter",True)
        if ground is not None:
            _,free,level,mu,dt,g,eps=ground.args
            key+=(signature(free),float(level),float(mu),dt,g,eps,
                  signature(solver.dat.free),float(solver.dat.level),
                  tuple((signature(t.free),float(t.level)) for t in kkt_tags))
        if stitch is not None:
            key+=(float(stitch.stiffness),float(stitch.attachment_stiffness),
                  signature(stitch.indices),signature(stitch.ratios),signature(stitch.attachment_ids))
        if pins is not None:
            key+=(signature(pins.indices),)
        if gravity is not None:
            key+=(signature(gravity.free_indices),signature(gravity.comp_force_y),
                  tuple(sorted(gravity.scale_by_cage.items())))
        volume=self._cage_volume_wrapper(solver,order)
        if volume is not None:
            key+=(id(volume),float(volume.bulk_pa),signature(volume.tets),signature(volume.tet_cage_ids),
                  signature(volume.rest_cage_volumes),tuple(int(i) for i in volume.cage_ids))
        nodal,surface=self._optional_wrappers(solver,order)
        if nodal is not None:
            key+=(id(nodal),float(nodal.bulk_pa),signature(nodal.tets),signature(nodal.rest_node_volumes))
        if surface is not None:
            if surface.plane_points is None:
                raise ValueError("Surface-contact planes were not prepared for this substep")
            key+=(id(surface),signature(surface.faces),int(surface.plane_points.shape[1]),
                  surface.radius,surface.stiffness)
        dm=solver.model.dm_inverse
        if self.last is None or self.last["key"]!=key:
            self._retire()
            start=time.perf_counter()
            spec=self._setup(solver,clean,chain)
            layout=self._normalization_record(solver,spec)
            if set(order)-{"stitch"} or spec.force.stitch_plan is not None:
                layout["force_stage_order"]=list(order)
            if spec.force.stitch_plan is not None:
                layout["ordered_stitch"]=spec.force.stitch_plan.metrics()
            if spec.force.cage_volume is not None:
                layout["cage_volume"]=spec.force.cage_volume.metrics()
            if spec.force.nodal_volume is not None:
                layout["nodal_volume"]=spec.force.nodal_volume.metrics()
            if spec.force.surface_contact is not None:
                layout["surface_contact"]=spec.force.surface_contact.metrics()
            self.last={"key":key,"epoch":Epoch(spec,adapter=self.adapter,
                       **({} if guard is None else {"overlap_guard":guard})),"dm_epoch":dm._version,
                       "dm_refreshes":0,"optimizer_layout":layout}
            self.bind_seconds+=time.perf_counter()-start
        info=self.last;epoch=info["epoch"]
        changed=dm._version!=info["dm_epoch"]
        boundary={}
        if pins is not None:
            from force_amendments import PinAmendmentBoundary
            boundary["pin_boundary"]=PinAmendmentBoundary.from_wrapper(pins)
        if stitch is not None and len(stitch.attachment_ids):
            if stitch.targets is None or str(stitch.targets.dtype)!="torch.float32":
                raise ValueError("A finite FP32 attachment target is required each substep")
            boundary["attachment_targets"]=cpu(stitch.targets,F)
        if surface is not None:
            boundary["surface_planes"]=(cpu(surface.plane_points,F),cpu(surface.plane_normals,F))
        # Concrete, independent CPU snapshot is the public contract. Cache
        # immutable bytes, never a Tensor version (NumPy/data aliases can mutate
        # backing storage without incrementing a torch version counter).
        history_arrays=tuple(cpu(v,F,(-1,3)) for v in
                             (history.last_gradient,history.last_update,history.log_scale))
        expected_shapes=((epoch.s.force.n,3),(epoch.s.force.n,3),(epoch.opt.d,3))
        if any(v.shape!=shape or not np.isfinite(v).all() for v,shape in zip(history_arrays,expected_shapes)):
            raise ValueError("Incomplete or nonfinite public OpenCL history")
        payload=tuple(v.tobytes() for v in history_arrays)
        reuse=(getattr(epoch.opt,"history_resident",False) and
               info.get("resident_history_bytes")==payload)
        inputs=(None,None,None) if reuse else tuple(np.frombuffer(v,dtype=F).reshape(-1,3) for v in payload)
        try:
            value=epoch.substep(cpu(x,F),cpu(inertia,F),cpu(target,F),*inputs,clean,
                 dm=cpu(dm,F,(-1,2,2)) if changed else None,body_stiffness=body_stiffness,
                 cloth_stiffness=cloth_stiffness,want_reference=need_snapshot,**boundary)
            if self.cancel_check is not None:self.cancel_check()
            import torch
            arrays=(value.last_gradient,value.last_update,value.log_scale)
            if any(v is None for v in arrays):
                raise RuntimeError("Public OpenCL boundary requires complete history")
            history_bytes=tuple(v.tobytes() for v in arrays)
            h=type(history)(*(torch.from_numpy(v.copy()[None]) for v in arrays))
            snapshot=None
            if need_snapshot:
                snapshot=solver.detect(torch.from_numpy(value.reference))
                q=snapshot.contacts
                diagnostic_counts=(len(q.vertex_ids),len(q.edge_a))
                if guard is not None and any(epoch.last_prefilter_keys):
                    # The force-free static subset was actually removed from
                    # the native catalogue after a GPU certificate. Match
                    # diagnostic *counts* against precisely the same canonical
                    # keys, but keep full CPU snapshot for energy reporting:
                    # zero-gradient authored crossings can have nonzero energy.
                    vk=q.vertex_ids.long()*guard.nf+q.face_ids.long()
                    ek=torch.minimum(q.edge_a.long(),q.edge_b.long())*guard.ne+torch.maximum(
                        q.edge_a.long(),q.edge_b.long())
                    diagnostic_counts=tuple(int((~torch.isin(keys,torch.as_tensor(excluded,
                         dtype=torch.long,device=keys.device))).sum()) if excluded else len(keys)
                         for keys,excluded in zip((vk,ek),epoch.last_prefilter_keys))
                if diagnostic_counts!=value.counts:
                    raise RuntimeError("CPU boundary diagnostics disagreed with the actual OpenCL catalogue")
            solver.dat._fractions.copy_(torch.from_numpy(value.fraction))
            info["dm_epoch"]=dm._version
            info["dm_refreshes"]+=int(changed)
            info["resident_history_bytes"]=history_bytes
            self.substeps+=1
            return torch.from_numpy(value.position),h,snapshot
        except BaseException:
            self.reject_substep()
            raise

    def reject_substep(self):
        """A failed outer boundary cannot seed or account another accepted step."""
        if self.last is not None:
            e=self.last["epoch"]
            e.clean=False
            self.last.pop("resident_history_bytes",None)
            if hasattr(e.opt,"invalidate_history"):e.opt.invalidate_history()

    def flush_history(self,state):
        # Public History is already an independent concrete snapshot.
        return getattr(state,"history",None)
    def _retire(self):
        info=self.last
        if info is None:return
        self.last=None
        try:
            e=info["epoch"]
            if e.clean:self.saved.append({**e.metrics(),**info["optimizer_layout"],"dm_refreshes":info["dm_refreshes"]})
        finally:
            info["epoch"].close()
    def metrics(self):
        chunks=self.saved.copy()
        if self.last is not None:
            e=self.last["epoch"]
            if not e.clean:raise RuntimeError("No metrics completion for failed device solve")
            chunks.append({**e.metrics(),**self.last["optimizer_layout"],"dm_refreshes":self.last["dm_refreshes"]})
        if not chunks or sum(x["solved_substeps"] for x in chunks)!=self.substeps:
            raise RuntimeError("Missing full real device accounting")
        for c in chunks:
            d=c["device"]
            if d["inner_transfer"] or d["inner_wait"] or d["cpu_fallback"] or c["optimizer_calls"]!=c["optimizer_accepted"]:
                raise RuntimeError("Unqualified device-loop receipt")
        layout={k:chunks[0][k] for k in ("normalization_mode","optimizer_domain_order","optimizer_domain_sizes")}
        if any(any(e[k]!=v for k,v in layout.items()) for e in chunks):
            raise RuntimeError("Optimizer domains changed during the solved job")
        return {**self.identity(),**layout,"gpu_verified":True,"fallback":False,"epoch_count":len(chunks),
                "substeps":self.substeps,"iterations":sum(c["iterations"] for c in chunks),
                "bind_s":self.bind_seconds,"epochs":chunks}
    def close(self):
        if not self.closed:self._retire()
        self.closed=True
