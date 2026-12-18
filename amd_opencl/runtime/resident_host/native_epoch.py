"""Private NativeOpenCL closed substep orchestration, one GPU queue, no fallback."""
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import sys
import time
import numpy as np

H=Path(__file__).resolve().parent
sys.path[:0]=[str(H),str(H.parent/"broadphase_port")]
from arena import Arena,Scalar
from native_dat import NativeDAT
from native_force import ForceSpec,NativeForce,expected
from native_ground import GroundSpec,GroundStage
from native_optimizer import NativeOptimizer,OptSpec,F,checked

@dataclass(frozen=True)
class EpochSpec:
    broad: object
    force: ForceSpec
    optimizer: OptSpec
    dat_radius: float
    dat_gamma: float
    body_count: int
    initial_strategy: str
    iterations: int
    angle: object
    lut: dict
    sqrt: bytes
    ground: GroundSpec | None=None

    def validate(self):
        if (not 0<self.iterations<=512 or self.initial_strategy not in ("adaptive","gravity","inertial")
          or not (0<self.dat_radius<1e4 and 0<self.dat_gamma<1)
          or self.force.n!=self.optimizer.n or self.force.n!=self.broad.nverts
          or not np.array_equal(self.force.faces,self.broad.faces) or not np.array_equal(self.force.edges,self.broad.edges)):
            raise ValueError("Incompatible NativeOpenCL epoch configuration")
        self.force.validate();self.optimizer.validate()
        if self.ground is not None:
            g=self.ground
            if type(g) is not GroundSpec:raise ValueError("Explicit GroundDAT specification required")
            g.validate(self.force.n)
            if (not np.array_equal(g.free,self.optimizer.pins[:g.cloth_count]==0)
                or np.any(self.force.tets<g.cloth_count)
                or g.dt!=self.force.dt or g.gravity!=self.force.gravity
                or g.friction_eps*g.dt!=self.force.epsilon):
                raise ValueError("GroundDAT cloth, pins or physics disagree with the resident epoch")
        return self

@dataclass(frozen=True)
class BoundaryResult:
    position: np.ndarray
    last_gradient: np.ndarray
    last_update: np.ndarray
    log_scale: np.ndarray
    fraction: np.ndarray
    reference: np.ndarray|None
    counts: tuple
    initial_limit: int
    elapsed_s: float

class Epoch:
    def __init__(self,spec:EpochSpec,*,tag="native/",arena=None,adapter=None):
        s=spec.validate();self.s=s;self.tag=tag
        self.owned=arena is None
        a=Arena(max_bytes=384<<20,adapter=adapter) if arena is None else arena
        self.a=a
        try:
            from resident_catalog_glue import BroadStage,KERNEL_NAMES,source_bytes
            a.compile(source_bytes(),KERNEL_NAMES)
            self.broad=BroadStage(a,s.broad,scalar=Scalar,prefix=tag.replace("/", "_")+"broad")
            vc,ec=s.broad.vt_capacity,s.broad.ee_capacity
            n=s.force.n
            self.ground=None if s.ground is None else GroundStage(a,Scalar,s.ground,n=n,tag=tag+"ground/")
            self.force=NativeForce(a,Scalar,s.force,s.angle,vc=vc,ec=ec,body_count=s.body_count,tag=tag+"force/",
                                   **({} if self.ground is None else {"ground":self.ground}))
            self.dat=NativeDAT(a,Scalar,n,len(s.force.faces),len(s.force.edges),vc,ec,
                               radius=s.dat_radius,gamma=s.dat_gamma,tag=tag+"dat/",ground=self.ground)
            self.opt=NativeOptimizer(a,s.optimizer,tables=s.lut,sqrt_bytes=s.sqrt,tag=tag+"opt/")
            self.x,self.inertia,self.target,self.ps0,self.ps1=[a.reserve(tag+k,12*n) for k in
                    ("initial_state","inertia","target","ping","pong")]
            self.clean=True
            self.receipts=[]
        except BaseException:
            if self.owned:a.close()
            raise
    def _project(self,current,proposed,after,*,initial=False):
        cat=self.broad
        self.dat.step(current,proposed,after,cat.reference,self.force.faces,self.force.edges,
                       cat.counts,cat.vt_pairs,cat.ee_pairs,cat.fault,track=-1,initial=initial)
    def substep(self,x,inertia,target,hgrad,hupdate,hscale,planes,*,dm=None,body_stiffness=None,
                cloth_stiffness=None,want_reference=False,iterations=None,pin_boundary=None,attachment_targets=None):
        if not self.clean:raise RuntimeError("Discard poisoned epoch before continuing")
        self.clean=False
        s=self.s;a=self.a;n=s.force.n
        it=s.iterations if iterations is None else int(iterations)
        if not 0<it<=s.iterations:raise ValueError("Diagnostic iteration count out of range")
        tick=time.perf_counter()
        x=checked(x,(n,3),F,"initial",True)
        target=checked(target,(n,3),F,"target",True)
        g=self.ground
        if g is not None:g.check_start(x)
        for dev,cpu in ((self.x,x),(self.inertia,checked(inertia,(n,3),F,"inertia",True)),(self.target,target)):
            a.write(dev,cpu.tobytes())
        amendments={}
        if pin_boundary is not None:amendments["pin_boundary"]=pin_boundary
        if attachment_targets is not None:amendments["attachment_targets"]=attachment_targets
        self.force.begin(planes,changed_metric=dm,**amendments)
        self.dat.begin()
        self.opt.begin(hgrad,hupdate,hscale)
        limit=8 if s.force.gravity and s.initial_strategy!="inertial" else 1
        pose=float(np.abs(x).max())+float(np.abs(target).max())+1.0
        delta=target.astype("f8")-x.astype("f8")
        if g is not None:
            # The boundary-only reseed shortcut must bound the *clipped*
            # target motion. Across iterations all actual clipping stays on
            # the device; this updates only the host's conservative bound.
            m=g.free & (target[:g.nc,1]<g.level)
            if np.any(m):
                delta[:g.nc,1][m]=g.level-x[:g.nc,1][m].astype("f8")
                pose+=abs(g.level)
        dist=np.linalg.norm(delta,axis=1).max()
        if float(dist)+1e-5*pose < s.dat_radius*.5:limit=1
        cur,after=self.x,self.ps0
        with a.resident():
            if self.receipts:
                self.broad.reseed(cur)
            else:
                self.broad.initialize(cur)
            initial_target=self.dat.prepare_initial_target(self.target)
            for j in range(limit):
                proposed=initial_target if j==0 else self.dat.choose(initial_target,cur)
                self._project(cur,proposed,after,initial=True)
                self.broad.enqueue(after,self.dat.refresh)
                cur,after=after,self.ps1 if after is self.ps0 else self.ps0
            for _ in range(it):
                grad=self.force.evaluate(cur,self.inertia,self.x,self.broad,body_stiffness=body_stiffness,
                                         cloth_stiffness=cloth_stiffness)
                proposal=self.opt.step(grad,cur,self.inertia)
                self._project(cur,proposal,after)
                self.opt.accept(after,cur)
                self.broad.enqueue(after,self.dat.refresh)
                cur,after=after,cur
        self.dat.check();self.force.check()
        self.broad.check_boundary()
        last_g,last_u,scale=self.opt.finish()
        out=np.frombuffer(a.read(cur),dtype="<f4").copy().reshape(n,3)
        if not np.isfinite(out).all():raise FloatingPointError("Finite positions required")
        fraction=np.frombuffer(a.read(self.dat.fraction),dtype="<f4").copy()
        if not (np.isfinite(fraction).all() and np.all((0<=fraction)&(fraction<=1))):
            raise FloatingPointError("Unsupported truncation state")
        counts=tuple(int(k) for k in np.frombuffer(a.read(self.broad.counts),dtype="<i4"))
        reference=None
        if want_reference:
            reference=np.frombuffer(a.read(self.broad.reference),dtype="<f4").copy().reshape(n,3)
        self.receipts.append({"iterations":it,"initial_limit":limit,"counts":counts,
             "seconds":time.perf_counter()-tick})
        self.clean=True
        return BoundaryResult(out,last_g,last_u,scale,fraction,reference,counts,limit,time.perf_counter()-tick)
    def metrics(self):
        return {"solved_substeps":len(self.receipts),"iterations":sum(k["iterations"] for k in self.receipts),
                "steps":self.receipts.copy(),"device":self.a.report(),"optimizer_calls":self.opt.calls,
                "optimizer_accepted":self.opt.accepts,"backend":"opencl_rx6650xt", "cpu_fallback":False}
    def close(self):
        if self.owned and not self.a.closed:self.a.close()
    def __enter__(self):return self
    def __exit__(self,t,e,tb):self.close()
