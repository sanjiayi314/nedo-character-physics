# SPDX-License-Identifier: Apache-2.0
"""Host-only exact packing of the two locally regenerated FP32 catalogues."""
from pathlib import Path
import hashlib
import numpy as np

SPECS={
    "tanh":("TanhCore221R01.u32","445915cd5f7755afd4e4336bfae60907fd06a5165c948813bd26da2a28c12a49",0x3800,0x4180,85405),
    "exp":("ExpCore221R01.u32","c026ec8f0a50eda09e8faf2b67af99e879985d59cfff7f26108cefb2dc3c499d",0x3200,0x4200,2705008),
}


def load_legacy_tables(lut_root):
    """Return {'tanh': uint32[], 'exp': uint32[]} for the OpenCL helpers."""
    root=Path(lut_root).resolve(strict=True)
    packed={}
    for name,(file,pin,first,last,n) in SPECS.items():
        p=(root/file).resolve(strict=True)
        if p.parent!=root or not p.is_file() or p.stat().st_size!=n*12:
            raise ValueError(f"Wrong LUT file/shape: {file}")
        raw=p.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=pin:
            raise ValueError(f"Unexpected LUT SHA: {file}")
        x=np.frombuffer(raw,dtype="<u4").reshape(n,3)
        if x[0,0]>>16 < first or x[-1,0]>>16 > last or not np.all(x[:-1,0]<x[1:,0]):
            raise ValueError("Noncanonical magnitude order")
        b=np.searchsorted(x[:,0],np.arange(first,last+2,dtype="<u4")<<np.uint32(16)).astype("<u4")
        packed[name]=np.concatenate((b,x[:,0],x[:,1],x[:,2])).astype("<u4",copy=False)
    return packed


def cpu_legacy_call(name, x, packed, *, return_hits=False):
    """Independent finite-input NumPy reference, not an OpenCL CPU fallback."""
    _,_,first,last,n=SPECS[name]
    header=last-first+2
    if packed.size!=header+3*n or packed.dtype!=np.dtype("<u4"):
        raise ValueError("Incorrect packed VML layout")
    a=np.ascontiguousarray(x,dtype="<f4")
    raw=a.reshape(-1).view("<u4")
    key=raw&np.uint32(0x7fffffff)
    keys=packed[header:header+n]
    slot=np.minimum(np.searchsorted(keys,key),n-1)
    hit=keys[slot]==key
    op={"tanh":np.tanh,"exp":np.exp}[name]
    out=op(a.astype("<f8")).astype("<f4")
    uv=out.reshape(-1).view("<u4")
    sign=(raw[hit]&np.uint32(0x80000000))!=0
    uv[hit]=packed[header+n+slot[hit]+sign*n]
    return (out,int(np.count_nonzero(hit))) if return_hits else out

