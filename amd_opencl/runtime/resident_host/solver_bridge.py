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
import weakref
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

class _LazyResidentHistory:
    """Device-resident optimizer history proxy; flushes to CPU only when inspected."""
    __slots__=("_history_cls","_epoch","_substep_id","_resident_log_scale_shape",
               "_cached","_versions","_invalidated","__weakref__")
    def __init__(self,history_cls,epoch,substep_id,log_scale_shape):
        self._history_cls=history_cls
        self._epoch=epoch
        self._substep_id=int(substep_id)
        self._resident_log_scale_shape=tuple(log_scale_shape)
        self._cached=None
        self._versions=None
        self._invalidated=False
    def _materialize(self):
        if self._cached is not None:
            return self._cached
        ep=self._epoch
        if (self._invalidated or ep is None or not ep.clean or ep.a.closed
                or getattr(ep.opt,"substeps",None)!=self._substep_id):
            raise RuntimeError("Resident OpenCL optimizer history is no longer available")
        g,u,s=ep.read_history()
        import torch
        tensors=(torch.from_numpy(g[None]),torch.from_numpy(u[None]),torch.from_numpy(s[None]))
        self._cached=tensors
        self._versions=tuple(t._version for t in tensors)
        return tensors
    def _matches_resident(self,epoch):
        if (self._invalidated or self._epoch is not epoch or not epoch.clean
                or not getattr(epoch.opt,"history_resident",False)
                or getattr(epoch.opt,"substeps",None)!=self._substep_id):
            return False
        if self._cached is not None:
            return tuple(t._version for t in self._cached)==self._versions
        return True
    @property
    def last_gradient(self): return self._materialize()[0]
    @property
    def last_update(self): return self._materialize()[1]
    @property
    def log_scale(self): return self._materialize()[2]
    def clone(self):
        return self._history_cls(*(t.clone() for t in self._materialize()))
    def detach(self):
        return self._history_cls(*(t.detach() for t in self._materialize()))

class OpenCLBridge:
    backend_name="opencl_rx6650xt"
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
        rt=sv.runtime
        en=sv.energy
        tape=[]
        seen=set()
        kkt_tags=[]
        ground=stitch=pins=gravity=None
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
            elif cls is SoftGravityCompensationEnergy and gravity is None:
                gravity=en
                tape.append("soft_gravity")
            else:
                raise ValueError("Unsupported or repeated native force wrapper")
            en=en.base
        return en,tuple(reversed(tape)),ground,stitch,pins,gravity,tuple(kkt_tags)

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
        broad=BroadSpec.from_keys(n,faces,edges,surf,cpu(filtered.vertex_triangle_filter,"<i8"),
                                  cpu(filtered.edge_edge_filter,"<i8"),margin)
        cloth_mu=float(m.material.tri_ke)
        bulk=cloth_mu+float(m.material.tri_ka)
        slope=(bulk*(1e-10-1.)-cloth_mu)/(2e-10)
        fc=ForceSpec(n,cpu(m.vertex_mass,F),faces,edges,cpu(m.dm_inverse,F,(-1,2,2)),cpu(m.face_area,F),
              cpu(m.bending_indices,I,(-1,4)),cpu(m.bending_weight,F),tets,tet_dm,tet_vol,
              stitch_rows,ratios,float(c.dt),float(c.gravity),cloth_mu,bulk,slope,mu,lam,ks,
              float(c.body_contact_radius),float(c.cloth_contact_radius),float(c.body_contact_stiffness),
              float(c.cloth_contact_stiffness),float(m.material.friction),
              float(m.material.friction if m.material.cloth_friction is None else m.material.cloth_friction),
              float(c.friction_eps*c.dt),float(getattr(cfg,"edge_degenerate_eps",1e-5)),bool(en.has_cloth_elasticity),order,amendments,stitch_plan,attachment_stiffness)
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
        key=self._signature(solver,clean)+(order,id(base),id(ground),id(stitch),id(pins),id(gravity))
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
            self.last={"key":key,"epoch":Epoch(spec,adapter=self.adapter),"dm_epoch":dm._version,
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
        history_cls=history._history_cls if isinstance(history,_LazyResidentHistory) else type(history)
        reuse_history=isinstance(history,_LazyResidentHistory) and history._matches_resident(epoch)
        if reuse_history:
            hgrad=hupdate=hscale=None
        else:
            hgrad=cpu(history.last_gradient,F,(-1,3))
            hupdate=cpu(history.last_update,F,(-1,3))
            hscale=cpu(history.log_scale,F,(-1,3))
        prev_ref=info.get("pending_history")
        prev_pending=None if prev_ref is None else prev_ref()
        can_lazy=bool(getattr(epoch,"_packed_io",False) and hasattr(epoch.opt,"substeps") and hasattr(epoch.opt,"d"))
        value=epoch.substep(cpu(x,F),cpu(inertia,F),cpu(target,F),
             hgrad,hupdate,hscale,clean,
             dm=cpu(dm,F,(-1,2,2)) if changed else None,body_stiffness=body_stiffness,
             cloth_stiffness=cloth_stiffness,want_reference=need_snapshot,
             read_history=not can_lazy,**boundary)
        if prev_pending is not None and prev_pending._cached is None:
            prev_pending._invalidated=True
        info["dm_epoch"]=dm._version
        info["dm_refreshes"]+=int(changed)
        if self.cancel_check is not None:self.cancel_check()
        import torch
        solver.dat._fractions.copy_(torch.from_numpy(value.fraction))
        if can_lazy and value.last_gradient is None:
            h=_LazyResidentHistory(history_cls,epoch,epoch.opt.substeps,(1,epoch.opt.d,3))
            info["pending_history"]=weakref.ref(h)
        else:
            info["pending_history"]=None
            h=history_cls(torch.from_numpy(value.last_gradient[None]),
                 torch.from_numpy(value.last_update[None]),torch.from_numpy(value.log_scale[None]))
        snapshot=None
        if need_snapshot:
            snapshot=solver.detect(torch.from_numpy(value.reference))
            q=snapshot.contacts
            if (len(q.vertex_ids),len(q.edge_a))!=value.counts:
                raise RuntimeError("CPU boundary diagnostics disagreed with the actual OpenCL catalogue")
        self.substeps+=1
        return torch.from_numpy(value.position),h,snapshot
    def flush_history(self,state):
        h=getattr(state,"history",None)
        if isinstance(h,_LazyResidentHistory):
            g,u,s=h._materialize()
            state.history=h._history_cls(g,u,s)
        return getattr(state,"history",None)
    def _retire(self):
        info=self.last
        if info is None:return
        self.last=None
        try:
            e=info["epoch"]
            ref=info.get("pending_history")
            pending=None if ref is None else ref()
            if pending is not None:
                if e.clean and not e.a.closed:
                    pending._materialize()
                else:
                    pending._invalidated=True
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
