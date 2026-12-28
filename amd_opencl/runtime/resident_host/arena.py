"""Private OpenCL reference host; in-order, device buffers, fail-closed loop boundary."""
from __future__ import annotations
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import ctypes as C
import hashlib
import sys
import threading
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import opencl_resident_fp32 as cl

WRITE=cl.bind("clEnqueueWriteBuffer",cl.i,cl.p,cl.p,cl.ui,cl.n,cl.n,cl.p,cl.ui,cl.pp,cl.pp)
FINISH=cl.bind("clFinish",cl.i,cl.p)
# A failed drain cannot safely free host staging; quarantine until retry/process exit.
_FAILED_DRAINS=[]

@dataclass(frozen=True)
class Buffer:
    name: str
    size: int
    handle: int

@dataclass(frozen=True)
class Scalar:
    ctype: type
    value: int|float

class PendingRead:
    __slots__=("_arena","_buf","_stage","_gen")
    def __init__(self,arena,buf,stage,gen):
        self._arena=arena
        self._buf=buf
        self._stage=stage
        self._gen=gen
    def _ready(self):
        a=self._arena
        a._owner()
        if self._buf.name in a._read_inflight:
            raise RuntimeError(f"Async read for {self._buf.name} has not been synchronized")
        if a._read_gen.get(self._buf.name)!=self._gen:
            raise RuntimeError(f"Staging buffer for {self._buf.name} was overwritten by a later read")
    def raw(self):
        self._ready()
        return self._stage.raw
    def as_array(self,dtype,shape=None):
        import numpy as np
        self._ready()
        arr=np.frombuffer(self._stage,dtype=dtype).copy()
        return arr if shape is None else arr.reshape(shape)

class Arena:
    TARGET={"board":"AMD Radeon RX 6650 XT","name":"gfx1032","vendor_id":"0x1002",
            "driver":"3652.0 (PAL,LC)"}
    OPTIONS=b"-cl-std=CL1.2 -cl-fp32-correctly-rounded-divide-sqrt"
    @classmethod
    def select(cls, pci):
        selected=[(d,r) for d,r in cl.devices() if all(r.get(k)==v for k,v in cls.TARGET.items())
                  and r.get("pci")==pci]
        if len(selected)!=1:raise RuntimeError("No unique qualified RX 6650 XT OpenCL device")
        return selected[0]
    def __init__(self,max_bytes=256<<20,*,adapter):
        self.device,self.identity=adapter
        if (int(self.identity["single_fp_config"],16)&0xa7)!=0xa7 or (int(self.identity["double_fp_config"],16)&0x27)!=0x27:
            raise RuntimeError("Missing required rounding/FP64 capabilities")
        self.owner=threading.get_ident()
        self.limit=max_bytes
        self.single_limit=max_bytes
        self.capacity_receipt=None
        self.used=0
        self.buffers={}
        self.kernels={}
        self._arg_cache={}
        self.program_ids=[]
        self.resources=[]
        self._write_stage={}
        self._read_stage={}
        self._write_inflight=set()
        self._read_inflight=set()
        self._read_gen={}
        self.inside=False
        self.closed=False
        self.total=Counter()
        self.inner=Counter()
        self.enqueues=Counter()
        self.denied=Counter()
        self.wall=Counter()
        self.device_ref=cl.p(self.device)
        self.ctx=self._new("Context",cl.mk_context,None,1,C.byref(self.device_ref),None,None)
        try: self.queue=self._new("CommandQueue",cl.mk_queue,self.ctx,self.device,0)
        except BaseException:
            self.close();raise
    def _new(self,label,fn,*args):
        rc=cl.i();v=fn(*args,C.byref(rc));cl.ok(rc.value,label)
        if not v: raise RuntimeError("Null OpenCL "+label)
        self.resources.append((label,v))
        return v
    def _owner(self):
        if self.closed or self.owner!=threading.get_ident():
            raise RuntimeError("Closed or wrong owner")
    def _boundary(self,op):
        self._owner()
        if self.inside:
            self.denied[op]+=1
            raise RuntimeError(f"{op} forbidden while NeDO iteration is resident")
    def qualify_expanded_capacity(self):
        """Fail closed if this ICD cannot substantiate a larger pair arena.

        Free VRAM is a snapshot, not a reservation. Leave >=75% headroom,
        enforce each subsequent allocation before it reaches the driver, and
        propagate clCreateBuffer failure. Never substitute board marketing VRAM.
        """
        self._boundary("qualify_expanded_capacity")
        if self.capacity_receipt is not None:
            return dict(self.capacity_receipt)
        glob=int(cl.attr(self.device,0x101f,C.c_uint64))
        single=int(cl.attr(self.device,0x1010,C.c_uint64))
        length=cl.n()
        has_amd="cl_amd_device_attribute_query" in self.identity.get("extensions",())
        rc=cl.get_info(self.device,0x4039,0,None,C.byref(length)) if has_amd else -30
        if rc!=0:
            raise RuntimeError(f"Free VRAM telemetry unavailable on selected AMD device ({rc})")
        if length.value not in (8,16):
            raise RuntimeError("Unsupported AMD free VRAM report size")
        words=(C.c_uint64*(length.value//8))()
        cl.ok(cl.get_info(self.device,0x4039,length.value,words,None),"AMD free VRAM")
        free=int(words[0])*1024
        # Some AMD ICDs report only the total. Do not label that figure as
        # a measured contiguous block; clCreateBuffer/runtime must still succeed.
        largest=int(words[1])*1024 if len(words)==2 else None
        bound=free if largest is None else largest
        if not (0<bound<=free<=glob and 0<single<=glob):
            raise RuntimeError("Invalid AMD physical memory report")
        total_limit=min(self.limit,glob//4,free//4)
        single_limit=min(total_limit,single,bound//4)
        if self.used>total_limit or any(b.size>single_limit for b in self.buffers.values()):
            raise RuntimeError("Existing arena exceeds safe expanded physical budget")
        self.limit,self.single_limit=total_limit,single_limit
        self.capacity_receipt=dict(source="CL_DEVICE_GLOBAL_FREE_MEMORY_AMD",global_bytes=glob,max_allocation_bytes=single,
            free_bytes_at_qualification=free,reported_largest_contiguous_bytes=largest,
            budget_bytes=total_limit,single_budget_bytes=single_limit)
        return dict(self.capacity_receipt)
    def reserve(self,name,size):
        self._boundary("allocate")
        if type(size) is not int or not 0<size<=self.single_limit or name in self.buffers or self.used+size>self.limit:
            raise ValueError((name,size,self.used,self.limit))
        b=Buffer(name,size,self._new("MemObject",cl.mk_buffer,self.ctx,1,size,None))
        self.buffers[name]=b
        self.used+=size
        self.total["allocate"]+=1
        return b
    def compile(self,src,names):
        self._boundary("compile")
        if not isinstance(src,bytes) or not src or len(src)>1<<20 or b"\0" in src:
            raise ValueError("OpenCL C source bytes required")
        srcp=C.c_char_p(src);ns=cl.n(len(src))
        id_=hashlib.sha256(src).hexdigest()
        prog=self._new("Program",cl.mk_program,self.ctx,1,C.byref(srcp),C.byref(ns))
        t=time.monotonic()
        rc=cl.build(prog,1,C.byref(self.device_ref),self.OPTIONS,None,None)
        self.wall["compile_s"]+=time.monotonic()-t
        if rc:
            ln=cl.n()
            cl.ok(cl.program_log(prog,self.device,0x1183,0,None,C.byref(ln)),"source build log length")
            b=C.create_string_buffer(max(1,ln.value))
            cl.ok(cl.program_log(prog,self.device,0x1183,ln,b,None),"source build log")
            raise RuntimeError((id_,rc,b.value.decode(errors="replace")))
        for name in names:
            if name in self.kernels: raise ValueError(f"Duplicate {name}")
            self.kernels[name]=self._new("Kernel",cl.mk_kernel,prog,name.encode("ascii"))
        self.program_ids.append(id_)
        self.total["compile"]+=1
    def _owned_buffer(self,b):
        if not isinstance(b,Buffer) or self.buffers.get(b.name) is not b:
            raise ValueError("Unknown or cross-arena device buffer")
    def _sync_inflight(self):
        t=time.monotonic()
        cl.ok(FINISH(self.queue),"finish")
        self._write_inflight.clear()
        self._read_inflight.clear()
        self.total["wait"]+=1
        self.total["blocking_sync"]+=1
        self.wall["wait_s"]+=time.monotonic()-t
    def _stage_write(self,b):
        stage=self._write_stage.get(b.name)
        if stage is None:
            stage=C.create_string_buffer(b.size)
            self._write_stage[b.name]=stage
        return stage
    def _stage_read(self,b):
        stage=self._read_stage.get(b.name)
        if stage is None:
            stage=C.create_string_buffer(b.size)
            self._read_stage[b.name]=stage
        return stage
    def write(self,b,data):
        self._boundary("write")
        self._owned_buffer(b)
        view=memoryview(data).cast("B")
        if len(view)!=b.size: raise ValueError((len(view),b.size))
        if b.name in self._write_inflight:
            self._sync_inflight()
        stage=self._stage_write(b)
        memoryview(stage).cast("B")[:]=view
        t=time.monotonic()
        cl.ok(WRITE(self.queue,b.handle,0,0,b.size,stage,0,None,None),"write")
        self._write_inflight.add(b.name)
        self.total["write"]+=1
        self.wall["async_transfer_s"]+=time.monotonic()-t
    def read_async(self,b):
        self._boundary("read")
        self._owned_buffer(b)
        if b.name in self._read_inflight:
            self._sync_inflight()
        out=self._stage_read(b)
        gen=self._read_gen.get(b.name,0)+1
        self._read_gen[b.name]=gen
        t=time.monotonic()
        cl.ok(cl.read(self.queue,b.handle,0,0,b.size,out,0,None,None),"read_async")
        self._read_inflight.add(b.name)
        self.total["read_async"]+=1
        self.wall["async_transfer_s"]+=time.monotonic()-t
        return PendingRead(self,b,out,gen)
    def read(self,b):
        self._boundary("read")
        self._owned_buffer(b)
        if b.name in self._read_inflight:
            raise RuntimeError(f"Async read already pending for {b.name}")
        out=self._stage_read(b)
        self._read_gen[b.name]=self._read_gen.get(b.name,0)+1
        t=time.monotonic()
        cl.ok(cl.read(self.queue,b.handle,1,0,b.size,out,0,None,None),"read")
        self._write_inflight.clear()
        self._read_inflight.clear()
        self.total["read"]+=1
        self.total["blocking_sync"]+=1
        self.wall["blocking_transfer_s"]+=time.monotonic()-t
        return out.raw
    def wait(self):
        self._boundary("wait")
        self._sync_inflight()
    def dispatch(self,name,count,*args):
        self._owner()
        if not self.inside: raise RuntimeError("Declare a resident span before enqueuing")
        k=self.kernels[name]
        if type(count) is not int or count<=0: raise ValueError("Invalid NDRANGE")
        t=time.monotonic()
        # OpenCL retains argument *bytes* on the kernel object. This arena is
        # their sole writer and uses a single owner thread. Keep bindings for
        # the object's lifetime, not per animation frame; never reuse a foreign
        # buffer or compare floating-point values numerically (+0/-0 differ).
        cache=self._arg_cache.setdefault(name,{})
        reused=0
        for ix,arg in enumerate(args):
            if isinstance(arg,Buffer):
                self._owned_buffer(arg)
                if cache.get(ix) is arg:
                    reused+=1
                    continue
                token=arg
                tmp=cl.p(arg.handle)
            elif isinstance(arg,Scalar) and arg.ctype in (C.c_uint32,C.c_int32,C.c_float,C.c_double,C.c_uint64):
                tmp=arg.ctype(arg.value)
                token=(arg.ctype,bytes(tmp))
                if cache.get(ix)==token:
                    reused+=1
                    continue
            else: raise ValueError("All parameter types must be explicit")
            # On a driver exception do not assume which old value survived.
            cache.pop(ix,None)
            cl.ok(cl.set_arg(k,ix,C.sizeof(tmp),C.byref(tmp)),(name,ix))
            cache[ix]=token
        self.total["kernel_arg_reuse"]+=reused
        self.total["kernel_arg_bind"]+=len(args)-reused
        r=cl.n(count)
        cl.ok(cl.ndrange(self.queue,k,1,None,C.byref(r),None,0,None,None),name)
        self.total["dispatch"]+=1
        self.inner["dispatch"]+=1
        self.enqueues[name]+=1
        self.wall["enqueue_s"]+=time.monotonic()-t
    @contextmanager
    def resident(self):
        self._owner()
        if self.inside: raise RuntimeError("Nested resident span")
        self.inside=True
        try: yield self
        finally: self.inside=False
    def report(self):
        self._boundary("report")
        return {"schema":"nedo-opencl-queue-arena-1","adapter":self.identity,
                "process_opencl_runtime":"System32 OpenCL ICD","queue":"single in-order host enqueue",
                "physical_dispatches":dict(self.enqueues),"actual_operations":dict(self.total),
                "forbidden_operations_blocked_before_driver":dict(self.denied),
                "inner_dispatch_count":self.inner["dispatch"],"inner_transfer":0,"inner_wait":0,
                "expanded_capacity":dict(self.capacity_receipt) if self.capacity_receipt else None,
                "peak_device_bytes_reserved":self.used,"program_sha256":self.program_ids,
                "build_options":self.OPTIONS.decode(),"timing_host_s":dict(self.wall),
                "recorded_command_buffers":False,"cpu_fallback":False}
    def close(self):
        self._boundary("close")
        try:
            if (self._write_inflight or self._read_inflight) and hasattr(self,"queue"):
                cl.ok(FINISH(self.queue),"finish")
                self._write_inflight.clear()
                self._read_inflight.clear()
            # Successful releases are removed immediately, so a later retry
            # cannot double-release a handle after a partial cleanup failure.
            while self.resources:
                label,ptr=self.resources[-1]
                cl.ok(cl.releases[label](ptr),"release "+label)
                self.resources.pop()
        except BaseException:
            if self not in _FAILED_DRAINS:_FAILED_DRAINS.append(self)
            raise
        self._write_stage.clear()
        self._read_stage.clear()
        self._arg_cache.clear()
        if self in _FAILED_DRAINS:_FAILED_DRAINS.remove(self)
        self.closed=True
    def __enter__(self): return self
    def __exit__(self,t,e,tb): self.close()
