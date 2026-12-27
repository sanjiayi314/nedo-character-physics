# SPDX-License-Identifier: Apache-2.0
"""Resident GroundDAT operator. All proposal, energy and KKT writes stay on one queue."""
from dataclasses import dataclass
from pathlib import Path
import ctypes as C
import math

import numpy as np


KERNELS=("ground_clip_proposal", "ground_friction_gradient", "ground_gradient_kkt", "ground_check_accepted")


def ground_tolerance(level):
    # Keep the exact CPU bounds in cloth_controls._ground_tol/_apply_ground_kkt.
    return max(1e-6, 8.0 * float(np.finfo(np.float32).eps) * abs(level))


@dataclass(frozen=True)
class GroundSpec:
    cloth_count: int
    free: np.ndarray
    level: float
    mu: float
    dt: float
    gravity: float
    friction_eps: float  # velocity threshold, not ForceSpec.epsilon (displacement)

    def constants(self):
        level,mu,dt,gravity,epsilon=map(float,(self.level,self.mu,self.dt,self.gravity,self.friction_eps))
        if not all(map(math.isfinite,(level,mu,dt,gravity,epsilon))) or mu<0 or dt<=0 or epsilon<=0:
            raise ValueError("Invalid GroundDAT parameters")
        dt2=dt*dt
        dt32=C.c_float(dt).value
        dt32sq=C.c_float(dt32*dt32).value
        if not (math.isfinite(dt2) and dt2>0 and math.isfinite(dt32sq) and dt32sq>0):
            raise ValueError("GroundDAT timestep is not representable")
        tol=ground_tolerance(level)
        # CPU PyTorch casts Python scalar expressions once when used with the
        # float32 tensor. In particular the dt-dependent quantities must not
        # be recomputed from device dt32, nor epsilon multiplied by dt twice.
        values=tuple(C.c_float(v).value for v in (level,level-tol,level+max(1e-5,tol),
                 gravity*dt*dt,mu/dt2,max(epsilon*dt,1e-12)))
        if not all(map(math.isfinite,values)):
            raise ValueError("GroundDAT constants are not representable")
        return values

    def validate(self,n):
        if (type(n) is not int or type(self.cloth_count) is not int or not 0<self.cloth_count<=n<=32768
            or not isinstance(self.free,np.ndarray) or self.free.dtype!=np.dtype(bool)
            or self.free.shape!=(self.cloth_count,)):
            raise ValueError("GroundDAT requires a typed mask for the actual cloth prefix")
        self.constants()
        return self


class GroundStage:
    def __init__(self,arena,scalar,spec,*,n,tag="ground/"):
        self.spec=spec.validate(n)
        self.n=n;self.nc=spec.cloth_count;self.a=arena
        self.free=np.array(spec.free,dtype=bool,order="C",copy=True)
        self.free.flags.writeable=False
        self.level,self.minimum_y,self.contact_y,gs,load,eps=spec.constants()
        self.nc_arg=scalar(C.c_int32,self.nc)
        self.level_arg,self.minimum_arg,self.contact_arg,self.gs_arg,self.load_arg,self.eps_arg=(
            scalar(C.c_float,q) for q in (self.level,self.minimum_y,self.contact_y,gs,load,eps))
        source=Path(__file__).with_name("ground_221.cl").read_bytes().replace(b"\r\n",b"\n")
        arena.compile(source,KERNELS)
        self.mask=arena.reserve(tag+"free_cloth",4*self.nc)
        self.fault=arena.reserve(tag+"fault",4)
        self.initial_target=arena.reserve(tag+"clipped_initial_target",12*n)
        self.clipped=arena.reserve(tag+"clipped_proposal",12*n)
        arena.write(self.mask,self.free.astype("<i4").tobytes())

    def begin(self):
        self.a.write(self.fault,bytes(4))

    def check_start(self,initial):
        floor=initial[:self.nc,1][self.free]
        if np.any(floor<self.minimum_y):
            raise ValueError(f"A free cloth vertex starts below the GroundDAT contact level {self.spec.level:.6g} "
                             f"(min_y={float(floor.min()):.6g}, ground_z + cloth_contact_radius)")

    def _xyz(self,*buffers):
        if any(q.size!=12*self.n for q in buffers) or len({q.name for q in buffers})!=len(buffers):
            raise ValueError("GroundDAT requires disjoint packed XYZ buffers")

    def clip(self,proposal,output):
        self._xyz(proposal,output)
        self.a.dispatch(KERNELS[0],self.n,proposal,output,self.mask,self.nc_arg,self.level_arg,self.fault)
        return output

    def friction(self,candidate,inertial,previous,mass,gradient):
        # On the first iteration the candidate uses a separate Device Buffer
        # already, but detached diagnostics may evaluate exactly at previous.
        self._xyz(*{q.name:q for q in (candidate,inertial,previous,gradient)}.values())
        if (mass.size!=4*self.n or gradient.name in (candidate.name,inertial.name,previous.name)
            or mass.name in (candidate.name,inertial.name,previous.name,gradient.name)):
            raise ValueError("Ground friction requires the epoch mass and a separate gradient")
        self.a.dispatch(KERNELS[1],self.nc,candidate,inertial,previous,mass,self.mask,self.level_arg,
                        self.gs_arg,self.load_arg,self.eps_arg,gradient,self.fault)

    def kkt(self,candidate,gradient):
        self._xyz(candidate,gradient)
        self.a.dispatch(KERNELS[2],self.nc,candidate,self.mask,self.contact_arg,gradient,self.fault)

    def inspect_accepted(self,accepted):
        self._xyz(accepted)
        self.a.dispatch(KERNELS[3],self.n,accepted,self.mask,self.nc_arg,self.minimum_arg,self.fault)

    def check_status(self,status):
        status=int(status)
        if status:
            raise FloatingPointError(f"Invalid resident GroundDAT state (status 0x{status:x}; proposal, friction, KKT, accepted)")

    def check(self):
        self.check_status(int.from_bytes(self.a.read(self.fault),"little"))
