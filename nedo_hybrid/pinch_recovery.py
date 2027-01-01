"""Opt-in local recovery from *proved* opposing moving body-plane constraints.

Never disables DAT, triangle contacts, or the body energy. For an affected free
cloth vertex only, relax the two contradictory clearance targets to a common
mid-plane; move inertial target toward that plane by a bounded amount and damp
the accepted velocity. Reject ambiguity, excessive local/global deformation,
and nonfinite geometry. The original body planes are independently requeried
after the solve; the reported residual is physical signed-plane depth, NOT a
guarantee that all rendered triangles are collision-free.
"""
from __future__ import annotations
from dataclasses import replace
import math
import numpy as np

MAX_VERTICES = 32
MAX_FRACTION = .05
MAX_RESIDUAL = .00025
MAX_PREDICTOR = .00025
MAX_LOCAL_STEP = .001
MAX_GLOBAL_STEP = .025
MAX_FRAME_FRACTION = .10
MAX_CONSECUTIVE = 3
POLICY = "opposing_body_planes_local_soft_margin_v1"

class PinchRecoveryError(ValueError):
    def __init__(self, message, receipt):
        super().__init__(message)
        self.pinch_recovery_receipt = receipt

class PinchRecovery:
    def __init__(self, enabled, frame_start, frame_count, frame_substeps=1):
        if type(enabled) is not bool or type(frame_start) is not int or type(frame_count) is not int or frame_count <= 0 or type(frame_substeps) is not int or frame_substeps <= 0:
            raise ValueError("Invalid soft_pinch_recovery policy")
        self.enabled = enabled
        self.frame_start = frame_start
        self.frame_count = frame_count
        self.frame_substeps = frame_substeps
        self.entries = []
        self.frame = frame_start
        self.substep = 0
        self.context = None
        self.global_fuse = False

    def set_step(self, frame_idx, substep):
        self.frame = self.frame_start+int(frame_idx)
        self.substep = int(substep)

    def receipt(self):
        return {"frames": sorted({r["frame"] for r in self.entries}),
                "entries": list(self.entries),
                "max_residual_penetration_mm": max((r["max_residual_penetration_mm"] for r in self.entries),default=0.0),
                "global_fuse": self.global_fuse,"policy": POLICY}

    def reject(self,message):
        self.global_fuse=True
        raise PinchRecoveryError("Local pinch recovery refused: "+message,self.receipt())

    def note_failure(self,error,state,control):
        """Preserve an existing solver exception; annotate physical failures only."""
        if hasattr(error,"pinch_recovery_receipt"):
            return
        physical=isinstance(error,FloatingPointError)
        if isinstance(error,ValueError) and ("initial overlap:" in str(error) or "dynamic crossing" in str(error)):
            physical=True
        # Invalid input shape/dtype, cancellations and ordinary programming
        # errors are not recast as physical recoveries. A nonfinite real
        # solver/control tensor is an independent physical-fuse witness.
        if isinstance(error,(ValueError,FloatingPointError)):
            import torch
            for source in (state,control,getattr(state,"history",None)):
                for key in ("positions","candidate","inertial","velocity","previous_velocity",
                            "body_current","body_next","pin_targets","last_gradient","last_update","log_scale"):
                    t=getattr(source,key,None)
                    if isinstance(t,torch.Tensor) and not torch.isfinite(t).all():
                        physical=True
                        break
        if physical:
            self.global_fuse=True
            error.pinch_recovery_receipt=self.receipt()

    def begin(self, solver, x, control, body, inertia, target):
        self.context = None
        self._current = x.detach().clone() if self.enabled else None
        if body is None:
            return body
        import torch
        nc = int(solver.domain_info.num_cloth_verts)
        if nc <= 0:
            return body
        points=body.collision_points
        normals=body.collision_normals
        motion=body.collision_displacement
        if not all(torch.isfinite(t).all() for t in (points,normals,motion,x,inertia,target)):
            self.reject("nonfinite body state or predictor")
        if points.shape != normals.shape or points.shape != motion.shape or points.ndim != 3 or points.shape[0]!=len(x) or points.shape[2]!=3:
            self.reject("invalid body plane dimensions")
        if points.shape[1] < 2:
            return body
        radius=float(solver.model.config.body_contact_radius)
        if not math.isfinite(radius) or radius <= 0:
            self.reject("invalid contact radius")
        gap=((x[:,None]-points)*normals).sum(-1)
        closing=(motion*normals).sum(-1)
        # Do not exclude deep negative distances: an extreme opposed
        # penetration is fatal rather than "no eligible pinch".
        active=(gap[:nc] < radius)
        # Find sparse candidate vertices from contacting 2+ body components;
        # no blanket component exclusions. Selection requires opposing normals.
        rows=(active.sum(1)>=2).nonzero().flatten()
        selected=[]
        for idx in rows.tolist():
            ids=active[idx].nonzero().flatten().tolist()
            qualifying=[]
            for k,i in enumerate(ids):
                for j in ids[k+1:]:
                    ni,nj=normals[idx,i],normals[idx,j]
                    if abs(float(ni.norm())-1)>1.e-5 or abs(float(nj.norm())-1)>1.e-5:
                        continue
                    # Warp closest-point normals can differ by a few fp32 ulps
                    # divided by a shallow signed distance. Bound the sum of
                    # normals and its possible motion within the local trust ball.
                    deviation=float((ni+nj).norm())
                    if deviation > 1.e-3:
                        continue
                    gi,gj=map(float,gap[idx,[i,j]])
                    span=gi+gj
                    close=float(closing[idx,i]+closing[idx,j])
                    # Contact targets are impossible in this local slab; both
                    # components converge this substep, and actual contact is
                    # active (at least one penetration). Never act on a flat
                    # near-gap merely because another component is nearby.
                    if span+MAX_LOCAL_STEP*deviation < radius and close > 1.e-5 and min(gi,gj)<-1.e-6:
                        qualifying.append((i,j,span,gi,gj))
            if qualifying:
                if len(qualifying)!=1 or len(ids)!=2:
                    self.reject("ambiguous multi-plane pinch")
                if bool(solver.model.pinned[idx]):
                    self.reject("hard pin in opposed-contact pinch")
                selected.append((idx,*qualifying[0]))
        if not selected:
            return body
        if not self.enabled:
            raise PinchRecoveryError("Proven local opposing-plane clearance pinch (strict mode)",self.receipt())
        # Require locality in the entire live cloth and bounded history.
        if len(selected)>MAX_VERTICES or len(selected)>max(1,int(nc*MAX_FRACTION)):
            self.reject("too many vertices in pinch")
        frames={r["frame"] for r in self.entries}
        # Permit a short isolated recovered frame, never a long sustained jam.
        limit=max(1,int(self.frame_count*MAX_FRAME_FRACTION))
        if len(frames|{self.frame})>limit:
            self.reject("recovered-frame fraction exceeded")
        if len(self.entries)>=max(1,int(self.frame_count*self.frame_substeps*MAX_FRAME_FRACTION)):
            self.reject("recovered-substep fraction exceeded")
        if self.substep<1 or self.substep>self.frame_substeps:
            self.reject("invalid recovery substep")
        seen={(r["frame"],r["substep"]) for r in self.entries}
        if (self.frame,self.substep) in seen:
            self.reject("duplicate recovery ledger key")
        if sum(r["frame"]==self.frame for r in self.entries)>=min(self.frame_substeps,8):
            self.reject("per-frame recovery substep limit exceeded")
        if all(self.frame-d in frames for d in range(1,MAX_CONSECUTIVE+1)):
            self.reject("consecutive recovery frame limit exceeded")
        shifts=points.clone()
        affected=torch.as_tensor([k[0] for k in selected],device=x.device,dtype=torch.long)
        correction=torch.zeros_like(x[affected])
        for k,(idx,i,j,span,gi,gj) in enumerate(selected):
            if span < -2*MAX_RESIDUAL:
                self.reject("opposing planes are too deeply interpenetrating")
            # Two local target half-spaces share the slab centre. Shift their
            # penalty-plane origins on the outward normal only; all other
            # constraints and contact gradient terms retained.
            relax=radius-span*.5+1.e-6
            correction[k]=normals[idx,i]*(gj-gi)*.5
            # Positive gi along ni, negative gj along -ni: moving towards the
            # midpoint balances original signed distances.
            shifts[idx,i] -= relax*normals[idx,i]
            shifts[idx,j] -= relax*normals[idx,j]
        length=correction.norm(dim=-1,keepdim=True)
        correction *= (MAX_PREDICTOR/length.clamp_min(MAX_PREDICTOR))
        # Real, finite, capped displacement in the existing inertia model, not
        # a post-solve vertex shift or skipped DAT proposal.
        delta=correction-.5*(inertia[affected]-x[affected])
        norm=delta.norm(dim=-1,keepdim=True)
        delta *= (MAX_PREDICTOR/norm.clamp_min(MAX_PREDICTOR))
        inertia[affected]+=delta
        if target is not inertia:
            target[affected]+=delta
        self.context=(affected,gap.detach().clone(),[(i,j) for _,i,j,_,_,_ in selected],x.detach().clone())
        return replace(body,collision_points=shifts)

    def _check_tets(self, solver, candidate, message):
        import torch
        cells = solver.model.tets
        if cells is not None and len(cells):
            tet = candidate[cells].double()
            j = torch.linalg.det(tet[:, 1:] - tet[:, :1]) / (6 * solver.model.tet_volume.double())
            if not torch.isfinite(j).all() or (j <= 0).any():
                self.reject(message)

    def audit_cloth_penetration(self, solver, candidate, control):
        """Audit cloth-only residual body penetration without querying soft-body vertices."""
        body_query = getattr(solver, "body_query", None)
        if body_query is None:
            return 0.0
        domain_info = getattr(solver, "domain_info", None)
        nc = int(getattr(domain_info, "num_cloth_verts", 0))
        if nc <= 0:
            return 0.0
        import torch
        cloth_candidate = candidate[:nc]
        actual = body_query.query(cloth_candidate, control.body_next, control.body_current)
        raw = ((cloth_candidate[:, None] - actual.collision_points) * actual.collision_normals).sum(-1)
        if not torch.isfinite(raw).all():
            self.reject("excessive cloth residual penetration outside recovery")
        max_pen = float((-raw).clamp_min(0).max()) if raw.numel() else 0.0
        if max_pen > MAX_RESIDUAL:
            self.reject("excessive cloth residual penetration outside recovery")
        return max_pen

    def finish(self, solver, candidate, velocity, control, *, tets_checked: bool = False):
        if not all(map(lambda t:bool(t.isfinite().all()),(candidate,velocity))):
            self.reject("nonfinite accepted candidate")
        import torch
        tet_verified = bool(tets_checked)
        # Entire accepted state remains globally bounded for the optional
        # continuation mode, even in non-recovered substeps.
        if self.enabled and self._current is not None:
            if float((candidate-self._current).norm(dim=-1).max())>MAX_GLOBAL_STEP:
                self.reject("global accepted displacement exceeds safe bound")
            ratio=solver.model.edge_ratios(candidate)
            if not torch.isfinite(ratio).all() or (len(ratio) and (ratio.max()>3 or ratio.min()<.33)):
                self.reject("global edge deformation exceeds safe bound")
            if not tet_verified:
                self._check_tets(solver, candidate, "global tetrahedron inverted")
                tet_verified = True
        if self.context is None:
            return velocity
        affected, prior_gap, pair_ids, prior=self.context
        # Only validate original unmodified contact geometry. Every other
        # vertex must retain no worse penetration than before the pinch step.
        body=solver.body_query.query(candidate, control.body_next, control.body_current)
        gap=((candidate[:,None]-body.collision_points)*body.collision_normals).sum(-1)
        if not torch.isfinite(gap).all() or gap.shape!=prior_gap.shape:
            self.reject("bad independent body requery")
        raw_depth=(-gap).clamp_min(0)
        nc=solver.domain_info.num_cloth_verts
        depth=float(raw_depth[:nc].max())
        affected_depth=float(raw_depth[affected].max())
        untouched=torch.ones(len(candidate),dtype=torch.bool,device=candidate.device)
        untouched[affected]=False
        other_depth=float(raw_depth[:nc][untouched[:nc]].max()) if untouched[:nc].any() else 0.0
        allowed=(-prior_gap[untouched]).clamp_min(0)+1.e-6
        if (raw_depth[untouched]>allowed).any() or depth>MAX_RESIDUAL:
            self.reject("nonlocal or excessive residual body penetration")
        step=(candidate-prior).norm(dim=-1)
        if float(step.max())>MAX_GLOBAL_STEP or float(step[affected].max())>MAX_LOCAL_STEP:
            self.reject("accepted step displacement exceeds local/global bound")
        pins=solver.model.pinned
        if pins.any() and not torch.equal(candidate[pins], control.pin_targets):
            self.reject("hard pin missed its target")
        ratios=solver.model.edge_ratios(candidate)
        if not torch.isfinite(ratios).all() or (len(ratios) and (ratios.max()>2 or ratios.min()<.5)):
            self.reject("edge quality outside safe range")
        model=solver.model
        if not tet_verified:
            self._check_tets(solver, candidate, "inverted tetrahedron")
            tet_verified = True
        # All non-body contacts continue through DAT. Independently audit
        # accepted cloth<->tet/self intersections, honoring only still-live A4.
        from .hybrid_solver import count_domain_intersections, _count_cross_intersections
        from .initial_overlap import solver_face_ids
        guard=getattr(solver,"_initial_overlap_guard",None)
        ncf=solver.domain_info.num_cloth_faces
        permitted=() if guard is None else solver_face_ids(guard.pairs[guard.active],
                             model.faces[:ncf].detach().cpu().numpy())
        ct,cc=count_domain_intersections(candidate,model.faces[:ncf],model.faces[ncf:],
                           **({"allowed_initial_face_pairs":permitted,"certify_separation":True} if guard is not None else {}))
        if ct or cc:
            self.reject("new cloth/cage triangle intersection")
        # A positive signed vertex depth is not a triangle-level certificate
        # (e.g. a folded body triangle can pierce a wide otherwise clear face).
        # The narrowly supported slab fixture permits shallow contained
        # penetration, but no new proper body/cloth crossing. Check the original
        # unmodified body mesh, not the relaxed penalty planes.
        body_faces=solver.body_query.faces.detach().cpu().numpy().astype(np.int64)
        p=candidate.detach().cpu().numpy().astype(np.float64)
        b=control.body_next.detach().cpu().numpy().astype(np.float64)
        garment_faces=model.faces[:ncf].detach().cpu().numpy().astype(np.int64)
        collisions=_count_cross_intersections(np.concatenate((p,b)),garment_faces,
                               body_faces+len(p),certify_separation=True)
        if collisions:
            self.reject("accepted cloth/body proper triangle intersection")
        result=velocity.clone()
        result[affected] *= .5
        self.entries.append({"frame":self.frame,"substep":self.substep,
                 "reduced_pair_count": len(pair_ids)*2,
                 "max_residual_penetration_mm":depth*1000,
                 "max_affected_residual_penetration_mm":affected_depth*1000,
                 "max_other_cloth_residual_penetration_mm":other_depth*1000,
                 "max_step_displacement_mm":float(step[affected].max())*1000})
        self.context=None
        return result
