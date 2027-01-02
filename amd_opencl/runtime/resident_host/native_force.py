"""OpenCL force evaluator using ordered cloth, contact, tet, and stitch phases."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import math
import ctypes as C
import hashlib
import sys

H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/"contact_grad_port"))
from resident_contact_glue import Stage as OrderedContact, Inputs
I=np.dtype("<i4");F=np.dtype("<f4");D=np.dtype("<f8")

LOCK={
 "vertex_grad_221.cl":"100c0e7f8fd215721eeb3dc23a51ace4f9ecb1546aed88762bb9000e951a674e",
 "tet_grad_221.cl":"3cb5aaa93efeb15645b3861e56d89e34360812021de31d4ad786141622c33f05",
 "cloth_angle_port/atan2_ref221.cl":"bffdb2bee87d8dd3fd8eaabac11469333a52c6327948c3cce95bb5d183a1cb6f",
 "stitch_port/ordered_stitch.cl":"88dc7a71d4c17804fc601141e2ae770aee70810cca351a744763d2b035016403",
 "body_surface_contact_221.cl":"e023c7d992c592f76984e8b022decb51bebd53351d693ba12f2911e04e2e05e1",
}

def read_source(name,locked=True):
    q=H/name
    if not q.is_file():q=H.parent/name
    b=q.read_bytes()
    if locked and hashlib.sha256(b).hexdigest()!=LOCK[name]:
        raise ValueError("Changed qualified source: "+name)
    return b.decode("utf-8-sig").encode()

def expected(a,shape,dtype,name,finite=False):
    x=np.asarray(a)
    if x.shape!=tuple(shape) or x.dtype!=np.dtype(dtype) or (finite and not np.isfinite(x).all()):
        raise ValueError((name,"typed shape",x.shape,x.dtype,tuple(shape),dtype))
    return np.ascontiguousarray(x)

def graph_slots(table,n):
    flat=table.ravel()
    ix=np.flatnonzero(flat>=0)
    order=ix[np.argsort(flat[ix],kind="stable")].astype(I)
    off=np.r_[0,np.cumsum(np.bincount(flat[ix],minlength=n))].astype(I)
    if len(off)!=n+1 or off[-1]!=len(order) or len(order)>=2**31:raise ValueError("Unsafe reduction table")
    return off,order

SURFACE_KERNELS=("surface_contact_load221","surface_contact_gather221")

@dataclass(frozen=True)
class SurfaceContactSpec:
    faces:np.ndarray
    planes:int

    def validate(self,n):
        f=self.faces
        if (not isinstance(f,np.ndarray) or f.dtype!=I or f.ndim!=2 or f.shape[1]!=3 or not len(f)
                or len(f)*4>=2**31 or f.min()<0 or f.max()>=n
                or np.any((f[:,0]==f[:,1])|(f[:,1]==f[:,2])|(f[:,2]==f[:,0]))
                or type(self.planes) is not int or not 0<self.planes<=32):
            raise ValueError("Invalid surface-contact specification")
        return self

    def metrics(self):
        return {"triangles":len(self.faces),"samples_per_triangle":4,"planes_per_sample":self.planes,
                "reduction":"fp64_ordered_face_samples"}

@dataclass(frozen=True)
class ForceSpec:
    n:int
    mass:np.ndarray
    faces:np.ndarray
    edges:np.ndarray
    dm:np.ndarray
    area:np.ndarray
    hinges:np.ndarray
    bw:np.ndarray
    tets:np.ndarray
    tet_dm:np.ndarray
    tet_vol:np.ndarray
    stitch:np.ndarray
    ratios:np.ndarray
    dt:float
    gravity:float
    cloth_mu:float
    cloth_bulk:float
    cloth_slope:float
    tet_mu:float
    tet_lam:float
    stitch_stiffness:float
    body_radius:float
    contact_radius:float
    body_stiffness:float
    contact_stiffness:float
    friction:float
    contact_friction:float
    epsilon:float
    edge_epsilon:float
    elastic:bool=True
    order:tuple=()
    amendments:object=None
    stitch_plan:object=None
    attachment_stiffness:float=0.0
    cage_volume:object=None
    nodal_volume:object=None
    surface_contact:object=None

    def validate(self):
        n=self.n
        if not isinstance(n,int) or not 0<n<=32768:
            raise ValueError("OpenCL geometry domain outside qualified range")
        expected(self.mass,(n,),F,"mass",True)
        if np.any(self.mass<0):raise ValueError("Negative mass")
        for k,w in (("faces",3),("edges",2),("hinges",4),("tets",4),("stitch",3)):
            a=getattr(self,k);expected(a,(len(a),w),I,k)
            if len(a) and (a.min()<0 or a.max()>=n):raise ValueError("Out-of-range topology "+k)
        if not len(self.faces) or not len(self.edges):raise ValueError("Empty collision topology")
        expected(self.dm,(len(self.faces),2,2),F,"rest metric",True);expected(self.area,(len(self.faces),),F,"area",True)
        expected(self.bw,(len(self.hinges),),F,"bend",True)
        expected(self.tet_dm,(len(self.tets),3,3),F,"tet dm",True)
        expected(self.tet_vol,(len(self.tets),),F,"tet volume",True);expected(self.ratios,(len(self.stitch),),F,"ratios",True)
        if np.any(self.area<0) or np.any(self.bw<0) or np.any(self.tet_vol<=0):raise ValueError("Invalid rest measure")
        if len(self.stitch) and self.stitch_plan is None:
            s=self.stitch
            if (not np.all(s[:,1]==s[:,2]) or not np.all(self.ratios.view(U32)==0)
                or len(np.unique(s[:,:2]))!=2*len(s)):
                raise ValueError("This restricted preview requires 0-ratio disjoint point seams; CPU not silently selected")
        if self.cage_volume is not None:
            from native_volume import CageVolumeSpec
            if type(self.cage_volume) is not CageVolumeSpec:
                raise ValueError("Unverified cage-volume spec")
            self.cage_volume.validate(n,self.tets)
        if self.nodal_volume is not None:
            from native_volume import NodalVolumeSpec
            if type(self.nodal_volume) is not NodalVolumeSpec or self.cage_volume is not None:
                raise ValueError("Unverified or duplicate nodal-volume spec")
            self.nodal_volume.validate(n,self.tets)
        if self.surface_contact is not None:
            if type(self.surface_contact) is not SurfaceContactSpec:
                raise ValueError("Unverified surface-contact spec")
            self.surface_contact.validate(n)
        numbers=(self.dt,self.gravity,self.cloth_mu,self.cloth_bulk,self.cloth_slope,self.tet_mu,self.tet_lam,
          self.stitch_stiffness,self.body_radius,self.contact_radius,self.body_stiffness,self.contact_stiffness,self.friction,
          self.contact_friction,self.epsilon,self.edge_epsilon)
        if not all(math.isfinite(float(q)) for q in numbers) or not (
            self.dt>0 and self.body_radius>0 and self.contact_radius>0 and self.epsilon>0 and self.edge_epsilon>=0 and
            self.friction>=0 and self.contact_friction>=0 and self.contact_stiffness>=0 and self.body_stiffness>=0 and
            (not len(self.tets) or self.tet_lam>0) and self.stitch_stiffness>=0):
            raise ValueError("Unsupported or invalid material")
        return self
U32=np.dtype("<u4")

class NativeForce:
    def __init__(self,arena,scalar,spec,angle,*,vc,ec,body_count,tag="force/",ground=None):
        self.ar=arena;self.s=spec.validate();s=self.s;self.S=scalar;self.n=s.n;self.tag=tag
        self.bc=int(body_count)
        if not 0<=self.bc<=32:raise ValueError("Body plane capacity")
        self.sticky=arena.reserve(tag+"contact_fault",4)
        self.g0=arena.reserve(tag+"grad0",12*s.n);self.g1=arena.reserve(tag+"grad1",12*s.n)
        self.mass=self.up("mass",s.mass)
        self.ground=ground
        self.amendments=None
        if s.amendments is not None:
            from force_amendments import NativeForceAmendments
            self.amendments=NativeForceAmendments(arena,scalar,s.amendments,tag=tag+"amend/",fault=self.sticky)
        self.stitch_stage=None
        if s.stitch_plan is not None:
            sys.path.insert(0,str(H.parent/"stitch_port"))
            from resident_stitch import StitchStage
            self.stitch_stage=StitchStage(arena,scalar,s.stitch_plan,stiffness=s.stitch_stiffness,
                           attachment_stiffness=s.attachment_stiffness,prefix=tag+"sparse_stitch/")
        has_stitch=bool(len(s.stitch) or self.stitch_stage)
        order=s.order or (("stitch",) if has_stitch else ())
        valid={"stitch","ground_friction","ground_kkt","compliant","soft_gravity","cage_volume",
               "nodal_volume","surface_contact"}
        volume_stage=("cage_volume" if s.cage_volume is not None else
                      "nodal_volume" if s.nodal_volume is not None else None)
        if (any(k not in valid for k in order) or order.count("stitch")!=has_stitch
                or order.count("ground_friction")!=bool(ground)
                or order.count("cage_volume")!=(s.cage_volume is not None)
                or order.count("nodal_volume")!=(s.nodal_volume is not None)
                or order.count("surface_contact")!=(s.surface_contact is not None)
                or (volume_stage and (not order or order[0]!=volume_stage))
                or (s.surface_contact is not None and order.index("surface_contact")!=bool(volume_stage))
                or (ground is None and "ground_kkt" in order)
                or (self.amendments is None and ({"compliant","soft_gravity"} & set(order)))):
            raise ValueError("Unverified ordered OpenCL force-stage inventory")
        self.order=order
        self.faces=self.up("faces",s.faces);self.edges=self.up("edges",s.edges)
        self.dm=self.up("dm",s.dm)
        self.body=[arena.reserve(tag+k,max(4,12*s.n*self.bc)) for k in ("points","displacements","normals")]
        self._body_bytes=[None]*3
        arena.compile(read_source("vertex_grad_221.cl"),("vertex_gradient",))
        self.ix=OrderedContact(arena,scalar,n=s.n,face_count=len(s.faces),edge_count=len(s.edges),
                               vt_capacity=vc,ee_capacity=ec,prefix=tag+"contact",compile_kernels=True)
        if s.elastic:
            arena.compile(read_source("cloth_angle_port/atan2_ref221.cl")+b"\n"+read_source("cloth_elastic.cl",False),
                          ("ordered_elastic_terms","ordered_elastic_gather"))
            cs=max(len(s.faces),len(s.hinges))
            model=np.full((cs,7),-1,dtype=I)
            model[:len(s.faces),:3]=s.faces;model[:len(s.hinges),3:]=s.hinges
            self.coff,self.cids=[self.up(k,q) for k,q in zip(("coff","cids"),graph_slots(model,s.n))]
            self.cs=arena.reserve(tag+"cloth_slots",12*7*cs)
            self.area=self.up("area",s.area);self.hinge=self.up("hinge",s.hinges);self.bw=self.up("bw",s.bw)
            self.angle=self.up("angle",expected(angle,(241,),D,"angle",True))
        if len(s.tets):
            arena.compile(read_source("tet_grad_221.cl"),("tet_terms","tet_gather"))
            self.tm,self.inv,self.vol=[self.up(q,getattr(s,q)) for q in ("tets","tet_dm","tet_vol")]
            self.toff,self.tids=[self.up(k,q) for k,q in zip(("toff","tids"),graph_slots(s.tets,s.n))]
            self.ts=arena.reserve(tag+"tet_slots",12*4*len(s.tets))
        self.volume=None
        if s.cage_volume is not None:
            from native_volume import NativeCageVolume
            self.volume=NativeCageVolume(arena,scalar,s.cage_volume,s.tets,self.tm,s.n,self.sticky,tag=tag+"cage_volume/")
        elif s.nodal_volume is not None:
            from native_volume import NativeNodalVolume
            self.volume=NativeNodalVolume(arena,scalar,s.nodal_volume,s.tets,self.tm,s.n,self.sticky,tag=tag+"nodal_volume/")
        self.surface=None
        if s.surface_contact is not None:
            self.surface=NativeSurfaceContact(arena,scalar,s.surface_contact,s.n,self.sticky,
                                              radius=s.body_radius,tag=tag+"surface_contact/")
        if len(s.stitch) and self.stitch_stage is None:
            arena.compile(read_source("stitch_port/ordered_stitch.cl"),("stitch_grad_disjoint",))
            self.st=self.up("st",s.stitch);self.srat=self.up("srat",s.ratios)
    def up(self,key,a):
        raw=np.ascontiguousarray(a).tobytes()
        b=self.ar.reserve(self.tag+key,max(4,len(raw)))
        self.ar.write(b,raw or bytes(4));return b
    def qi(self,k):return self.S(C.c_int32,int(k))
    def qf(self,k):return self.S(C.c_float,float(k))
    def begin_inputs(self,body,changed_metric=None,*,pin_boundary=None,attachment_targets=None,
                     surface_planes=None):
        a=self.ar
        if self.surface is not None:
            self.surface.begin(surface_planes)
        elif surface_planes is not None:
            raise ValueError("Surface planes supplied without an enabled native surface-contact stage")
        if self.stitch_stage is not None:
            self.stitch_stage.begin(attachment_targets)
        elif attachment_targets is not None:
            raise ValueError("Attachment targets supplied without an enabled native stitch stage")
        if self.amendments is not None:
            self.amendments.begin(pin_boundary)
        elif pin_boundary is not None:
            raise ValueError("Pin boundary supplied to an epoch without a native pin stage")
        if changed_metric is not None:
            a.write(self.dm,expected(changed_metric,(len(self.s.faces),2,2),F,"changed cloth rest",True).tobytes())
        if self.bc:
            if len(body)!=3:raise ValueError("Missing body planes")
            # Only these three buffers are read-only by all kernels. Their
            # ctypes staging is not an equality oracle: retain an independent
            # immutable snapshot and compare bytes, not NumPy/Torch identity.
            # Cap *extra* host memory: very large moving collider batches stream.
            cache=(self.n*self.bc*36 <= (16<<20))
            for index,(b,c) in enumerate(zip(self.body,body)):
                raw=expected(c,(self.n,self.bc,3),F,"body input",True).tobytes()
                if cache and self._body_bytes[index]==raw:
                    a.total["body_input_writes_elided"]+=1
                    a.total["body_input_bytes_elided"]+=len(raw)
                    continue
                self._body_bytes[index]=None
                a.write(b,raw)
                if cache:self._body_bytes[index]=raw
        elif len(body):raise ValueError("Declared no body planes for epoch")
    def begin(self,body,changed_metric=None,*,pin_boundary=None,attachment_targets=None,surface_planes=None):
        self.ar.write(self.sticky,bytes(4))
        self.begin_inputs(body,changed_metric=changed_metric,pin_boundary=pin_boundary,
                          attachment_targets=attachment_targets,surface_planes=surface_planes)
    def set_contact_dispatch_hint(self, vt_hint, ee_hint):
        self.ix.set_dispatch_hint(vt_hint, ee_hint)
    def evaluate(self,position,inertia,previous,cat,*,body_stiffness=None,cloth_stiffness=None):
        s=self.s;n=self.n;a=self.ar
        bk=float(s.body_stiffness if body_stiffness is None else body_stiffness)
        ck=float(s.contact_stiffness if cloth_stiffness is None else cloth_stiffness)
        if not math.isfinite(bk) or not math.isfinite(ck) or min(bk,ck)<0:raise ValueError("Invalid variable stiffness")
        out,tmp=self.g0,self.g1
        a.dispatch("vertex_gradient",n,position,inertia,previous,self.mass,*self.body,out,self.qi(n),self.qi(self.bc),
                  *map(self.qf,(s.dt,s.gravity,s.body_radius,bk,s.friction,s.epsilon)))
        if s.elastic:
            a.dispatch("ordered_elastic_terms",max(len(s.faces),len(s.hinges)),position,self.faces,self.dm,self.area,self.hinge,self.bw,
                       self.qi(len(s.faces)),self.qi(len(s.hinges)),*map(self.qf,(s.cloth_mu,s.cloth_bulk,s.cloth_slope)),self.angle,self.cs)
            a.dispatch("ordered_elastic_gather",n,self.coff,self.cids,self.cs,out,tmp)
            out,tmp=tmp,out
        self.ix.dispatch(Inputs(position,previous,out,cat.counts,self.sticky,self.faces,self.edges,
                                cat.v_ids,cat.f_ids,cat.e_a,cat.e_b,
                                getattr(cat,"vt_csr_off",None),getattr(cat,"vt_csr_slots",None),
                                getattr(cat,"ee_csr_off",None),getattr(cat,"ee_csr_slots",None)),
                         radius=s.contact_radius,stiffness=ck,friction=s.contact_friction,
                         epsilon=s.epsilon,edge_epsilon=s.edge_epsilon)
        if len(s.tets):
            a.dispatch("tet_terms",len(s.tets),position,self.tm,self.inv,self.vol,self.qf(s.tet_mu),self.qf(s.tet_lam),self.ts)
            a.dispatch("tet_gather",n,self.toff,self.tids,self.ts,out,tmp)
            out,tmp=tmp,out
        for stage in self.order:
            if stage in ("cage_volume","nodal_volume"):
                self.volume.dispatch(position,out,tmp)
                out,tmp=tmp,out
            elif stage=="surface_contact":
                self.surface.dispatch(position,out,tmp,bk)
                out,tmp=tmp,out
            elif stage=="stitch":
                if self.stitch_stage is not None:
                    self.stitch_stage.dispatch(position,out)
                else:
                    a.dispatch("stitch_grad_disjoint",len(s.stitch),position,out,self.st,self.srat,self.qi(len(s.stitch)),self.qf(s.stitch_stiffness))
            elif stage=="ground_friction":
                self.ground.friction(position,inertia,previous,self.mass,out)
            elif stage=="ground_kkt":
                self.ground.kkt(position,out)
            elif stage=="soft_gravity":
                self.amendments.gravity(out)
            elif stage=="compliant":
                self.amendments.compliant(position,out)
        return out
    def check_status(self,sticky_word):
        if int(sticky_word):
            raise FloatingPointError("Invalid ordered contact or force-amendment computation")
        if self.stitch_stage is not None:
            self.stitch_stage.end()
    def check(self):
        self.check_status(int.from_bytes(self.ar.read(self.sticky),"little"))


class NativeSurfaceContact:
    """Cloth face-sample rigid contact; planes are replaced at every substep boundary."""

    def __init__(self,arena,scalar,spec,n,sticky,*,radius,tag="force/surface_contact/"):
        self.s=spec.validate(n);self.a=arena;self.S=scalar;self.n=n;self.sticky=sticky
        self.radius=float(radius);self.ns=4*len(spec.faces);self._ready=False
        arena.compile(read_source("body_surface_contact_221.cl"),SURFACE_KERNELS)
        rows=self.ns*spec.planes
        off,slot=graph_slots(spec.faces,n)
        def upload(k,x):
            b=arena.reserve(tag+k,x.nbytes);arena.write(b,x.tobytes());return b
        self.faces=upload("faces",spec.faces)
        self.voff=upload("vertex_offsets",off);self.slots=upload("vertex_slots",slot)
        self.q=arena.reserve(tag+"plane_points",12*rows);self.nrm=arena.reserve(tag+"plane_normals",12*rows)
        self.load=arena.reserve(tag+"load",8*rows);self.extra=arena.reserve(tag+"extra_gradient",12*n)

    def begin(self,planes):
        self._ready=False
        if planes is None or len(planes)!=2:
            raise ValueError("Missing surface-contact planes for this substep")
        shape=(self.ns,self.s.planes,3)
        q=expected(planes[0],shape,F,"surface plane points",True)
        n=expected(planes[1],shape,F,"surface plane normals",True)
        self.a.write(self.q,q.tobytes());self.a.write(self.nrm,n.tobytes())
        self._ready=True

    def dispatch(self,x,base,out,stiffness):
        if not self._ready:raise RuntimeError("Surface contact requires a valid substep boundary")
        a=self.a;k=self.S(C.c_int32,self.s.planes)
        a.dispatch(SURFACE_KERNELS[0],self.ns,x,self.faces,self.q,self.nrm,k,self.S(C.c_double,self.radius),
                   self.S(C.c_double,0.25*(float(stiffness)/self.radius)),self.load,self.sticky)
        a.dispatch(SURFACE_KERNELS[1],self.n,self.voff,self.slots,self.load,self.nrm,k,base,self.extra,out,self.sticky)
