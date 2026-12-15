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

@dataclass(frozen=True)
class Buffer:
    name: str
    size: int
    handle: int

@dataclass(frozen=True)
class Scalar:
    ctype: type
    value: int|float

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
        self.used=0
        self.buffers={}
        self.kernels={}
        self.program_ids=[]
        self.resources=[]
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
    def reserve(self,name,size):
        self._boundary("allocate")
        if type(size) is not int or not 0<size<=self.limit or name in self.buffers or self.used+size>self.limit:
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
    def write(self,b,data):
        self._boundary("write")
        self._owned_buffer(b)
        if len(data)!=b.size: raise ValueError((len(data),b.size))
        payload=C.create_string_buffer(data)
        t=time.monotonic()
        cl.ok(WRITE(self.queue,b.handle,1,0,b.size,payload,0,None,None),"write")
        self.total["write"]+=1
        self.wall["blocking_transfer_s"]+=time.monotonic()-t
    def read(self,b):
        self._boundary("read")
        self._owned_buffer(b)
        out=C.create_string_buffer(b.size)
        t=time.monotonic()
        cl.ok(cl.read(self.queue,b.handle,1,0,b.size,out,0,None,None),"read")
        self.total["read"]+=1
        self.wall["blocking_transfer_s"]+=time.monotonic()-t
        return out.raw
    def wait(self):
        self._boundary("wait")
        t=time.monotonic()
        cl.ok(FINISH(self.queue),"finish")
        self.total["wait"]+=1
        self.wall["wait_s"]+=time.monotonic()-t
    def dispatch(self,name,count,*args):
        self._owner()
        if not self.inside: raise RuntimeError("Declare a resident span before enqueuing")
        k=self.kernels[name]
        if type(count) is not int or count<=0: raise ValueError("Invalid NDRANGE")
        t=time.monotonic()
        for ix,arg in enumerate(args):
            if isinstance(arg,Buffer):
                self._owned_buffer(arg)
                tmp=cl.p(arg.handle)
            elif isinstance(arg,Scalar) and arg.ctype in (C.c_uint32,C.c_int32,C.c_float,C.c_double,C.c_uint64):
                tmp=arg.ctype(arg.value)
            else: raise ValueError("All parameter types must be explicit")
            cl.ok(cl.set_arg(k,ix,C.sizeof(tmp),C.byref(tmp)),(name,ix))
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
                "peak_device_bytes_reserved":self.used,"program_sha256":self.program_ids,
                "build_options":self.OPTIONS.decode(),"timing_host_s":dict(self.wall),
                "recorded_command_buffers":False,"cpu_fallback":False}
    def close(self):
        self._boundary("close")
        for label,ptr in reversed(self.resources):
            cl.ok(cl.releases[label](ptr),"release "+label)
        self.closed=True
    def __enter__(self): return self
    def __exit__(self,t,e,tb): self.close()
