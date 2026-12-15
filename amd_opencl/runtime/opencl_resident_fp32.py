"""Neutral OpenCL 1.2 smoke: explicitly no CUDA, torch, Vulkan or assets."""
from pathlib import Path
import ctypes as c
import json, os, struct, sys

p=c.c_void_p
ui=c.c_uint32
i=c.c_int32
u64=c.c_uint64
n=c.c_size_t
pp=c.POINTER(p)
ip=c.POINTER(i)
uip=c.POINTER(ui)
np=c.POINTER(n)
sysdll=Path(os.environ["SystemRoot"])/"System32"/"OpenCL.dll"
lib=c.WinDLL(str(sysdll))
def bind(name,ret,*args):
    f=getattr(lib,name); f.restype=ret; f.argtypes=args
    return f
get_platforms=bind("clGetPlatformIDs",i,ui,pp,uip)
get_devices=bind("clGetDeviceIDs",i,p,u64,ui,pp,uip)
get_info=bind("clGetDeviceInfo",i,p,ui,n,p,np)
mk_context=bind("clCreateContext",p,p,ui,pp,p,p,ip)
mk_queue=bind("clCreateCommandQueue",p,p,p,u64,ip)
mk_buffer=bind("clCreateBuffer",p,p,u64,n,p,ip)
mk_program=bind("clCreateProgramWithSource",p,p,ui,c.POINTER(c.c_char_p),np,ip)
build=bind("clBuildProgram",i,p,ui,pp,c.c_char_p,p,p)
program_log=bind("clGetProgramBuildInfo",i,p,p,ui,n,p,np)
mk_kernel=bind("clCreateKernel",p,p,c.c_char_p,ip)
set_arg=bind("clSetKernelArg",i,p,ui,n,p)
ndrange=bind("clEnqueueNDRangeKernel",i,p,p,ui,np,np,np,ui,pp,pp)
read=bind("clEnqueueReadBuffer",i,p,p,ui,n,n,p,ui,pp,pp)
releases={s:bind("clRelease"+s,i,p) for s in ("Kernel","Program","MemObject","CommandQueue","Context")}
def ok(result,op):
    if result!=0: raise RuntimeError((op,int(result)))
def attr(d,key,kind=None):
    a=n()
    ok(get_info(d,key,0,None,c.byref(a)),f"Device info size {key:x}")
    if kind is None:
        b=c.create_string_buffer(a.value)
        ok(get_info(d,key,a.value,b,None),f"Device info text {key:x}")
        return b.value.decode("utf-8","replace")
    val=kind()
    if a.value!=c.sizeof(val): raise RuntimeError((key,a.value,c.sizeof(val)))
    ok(get_info(d,key,a.value,c.byref(val),None),f"Device info scalar {key:x}")
    return val.value
def devices():
    count=ui()
    ok(get_platforms(0,None,c.byref(count)),"platforms")
    ids=(p*count.value)()
    ok(get_platforms(count,ids,None),"platforms")
    result=[]
    for plat in ids:
        k=ui()
        err=get_devices(plat,4,0,None,c.byref(k))  # GPU only
        if err==-1: continue
        ok(err,"GPU count")
        ids_gpu=(p*k.value)()
        ok(get_devices(plat,4,k,ids_gpu,None),"GPU list")
        for d in ids_gpu:
            exts=attr(d,0x1030).split()
            row={"name":attr(d,0x102b),"vendor":attr(d,0x102c),"vendor_id":hex(attr(d,0x1001,ui)),
                 "driver":attr(d,0x102d),"opencl":attr(d,0x102f),"language":attr(d,0x103d),
                 "device_type":hex(attr(d,0x1000,u64)),"single_fp_config":hex(attr(d,0x101b,u64)),
                 "double_fp_config":hex(attr(d,0x1032,u64)),"extensions":exts}
            if "cl_amd_device_attribute_query" in exts:
                row["board"]=attr(d,0x4038)
                raw=(c.c_ubyte*24)()
                ok(get_info(d,0x4037,c.sizeof(raw),raw,None),"AMD PCI topology")
                if int.from_bytes(bytes(raw[:4]),"little")==1:
                    row["pci"]="%04x:%02x:%02x.%x"%(0,*raw[-3:])
            if "cl_khr_pci_bus_info" in exts:
                data=(ui*4)()
                ok(get_info(d,0x410f,c.sizeof(data),data,None),"PCI bus info")
                row["pci"]="%04x:%02x:%02x.%x"%tuple(data)
            result.append((d,row))
    return result
SOURCE=b"""
#pragma OPENCL FP_CONTRACT OFF
__kernel void produce(__global const float4* in, __global uint4* middle,
                      volatile __global unsigned int* count) {
    int j = get_global_id(0);
    float4 q = in[j];
    float split = q.x * q.y + q.z;
    float fused = fma(q.x, q.y, q.z);
    float tiny = q.w * (q.y - 1.0f);
    middle[j] = (uint4)(as_uint(split), as_uint(fused), as_uint(tiny), (uint)(j+1));
    atomic_inc(count);
}
__kernel void consume(__global const uint4* middle, __global const uint* count,
                      __global uint4* output) {
    int j = get_global_id(0);
    uint4 row = middle[j];
    output[j] = (uint4)(row.x, row.y, row.z, row.w + *count);
}
"""
def smoke(d,row,nonce):
    current=[]
    def made(label,fn,*args):
        rc=i()
        value=fn(*args,c.byref(rc))
        ok(rc.value,label)
        if not value: raise RuntimeError(label+" null")
        current.append((label,value))
        return value
    d_arg=p(d)
    try:
        ctx=made("Context",mk_context,None,1,c.byref(d_arg),None,None)
        q=made("CommandQueue",mk_queue,ctx,d,0)
        inp=(c.c_float*16)(*([1+2**-13,1+2**-13,-(1+2**-12),2**-126]*4))
        zeros=ui(0)
        a=made("MemObject",mk_buffer,ctx,4|32,c.sizeof(inp),inp)
        middle=made("MemObject",mk_buffer,ctx,1,64,None)
        count=made("MemObject",mk_buffer,ctx,1|32,4,c.byref(zeros))
        out=made("MemObject",mk_buffer,ctx,1,64,None)
        salt=int(nonce[:8],16)
        source=SOURCE.replace(b"row.w + *count", f"(row.w + *count) ^ {salt}u".encode("ascii"))
        src=c.c_char_p(source)
        src_size=n(len(source))
        prog=made("Program",mk_program,ctx,1,c.byref(src),c.byref(src_size))
        rc=build(prog,1,c.byref(d_arg),b"-cl-std=CL1.2",None,None)
        logsize=n()
        ok(program_log(prog,d,0x1183,0,None,c.byref(logsize)),"build log len")
        buildlog=c.create_string_buffer(max(1,logsize.value))
        ok(program_log(prog,d,0x1183,logsize,buildlog,None),"build log")
        if rc: raise RuntimeError(("OpenCL build",rc,buildlog.value.decode(errors="replace")))
        for name,args in ((b"produce",[a,middle,count]),(b"consume",[middle,count,out])):
            k=made("Kernel",mk_kernel,prog,name)
            for ix,addr in enumerate(args):
                tmp=p(addr)
                ok(set_arg(k,ix,c.sizeof(tmp),c.byref(tmp)),(name,ix))
            four=n(4)
            ok(ndrange(q,k,1,None,c.byref(four),None,0,None,None),name)
        buf=(ui*16)()
        ok(read(q,out,1,0,c.sizeof(buf),buf,0,None,None),"only read back final result array")
        bits=lambda x:struct.unpack("<I",struct.pack("<f",x))[0]
        want=[bits(0.0),bits(2**-26),bits(2**-139)]
        if not all(list(buf[j*4:j*4+4])==want+[(j+5)^salt] for j in range(4)):
            raise RuntimeError("Native OpenCL arithmetic and device challenge failed")
        return {"adapter":row,"passes":True,"queues":"two sequential kernels and a device-only intermediate",
                "atomics":"uint counter 4 before final kernel","bits":[hex(x) for x in want],
                "observed_final_words":[hex(x) for x in buf],"compiler_log":buildlog.value.decode(errors="replace")}
    finally:
        for label,h in reversed(current): releases[label](h)

