# SPDX-License-Identifier: Apache-2.0
"""Opt-in curated worker input for the upstream point-to-edge/attachment energy.

This is NOT the Blender seam exporter ABI. It never turns on by NPZ content
alone and does not replace ordinary/timed cross-stitch or hard/soft pin paths.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import hmac
import io
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
import zipfile

import numpy as np

KEY = "native_stitch"
PREFIX = "native_stitch_"
SCHEMA = "nedo_special_stitch_attachment_v1"
SPACE = "nedo_world_y_up_m"
TIME = "body_next_substep"
CLOTH_SPACE = "concatenated_original_cloth_vertices"
ARRAYS = tuple(PREFIX+i for i in ("indices","ratios","cloth_vertex_ids","body_vertex_ids","barycentric","local_offset"))
CONFIG_FIELDS = {"schema","coordinate_space","target_time","cloth_index_space","stitch_stiffness","attachment_stiffness"}
F = np.dtype("<f4")
I = np.dtype("<i8")
# Curated special ABI only, not ordinary endpoint seams. At two filter
# rings the actual upstream sparse matrices have at most N*F (VT),
# E*E (EE) and E*N (intermediate) entries. An augmented edge membership
# has at most 2+R elements, so neighbor expansion is <=1024*18*18.
MAX_VERTICES = 512
MAX_FACES = 768
MAX_EDGES = 1024
MAX_STITCH_ROWS = 16
MAX_ATTACHMENT_ROWS = 128
MAX_BODY_VERTICES = 16384
MAX_BODY_FACES = 8192
MAX_BODY_VERTEX_SAMPLES = 1 << 19
MAX_FRAMES = 128
MAX_SUBSTEPS = 8
MAX_ITERATIONS = 64
MAX_JOB_BYTES = 16 << 20
MAX_CONFIG_BYTES = 16384
MAX_ZIP_DIRECTORY_BYTES = 16384
MAX_ZIP_MEMBERS = 128
MIN_FEATURE_M = 1e-6
_HASH = re.compile(r"[0-9a-f]{64}\Z")
_NPY_NAME = re.compile(r"[a-z][a-z0-9_]{0,63}\.npy\Z")


def _freeze(x, dtype):
    a = np.ascontiguousarray(x,dtype=dtype)
    return np.frombuffer(a.tobytes(),dtype=dtype).reshape(a.shape)


def _float(a, shape, label):
    a = np.asarray(a)
    if a.dtype != F or a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"{label} must be finite float32, shape {shape}")
    return _freeze(a,F)


def _index(a, tail, hi, label):
    a = np.asarray(a)
    if a.ndim != 1+len(tail) or a.shape[1:] != tail or a.dtype.kind not in "iu":
        raise ValueError(f"{label} must contain integer indices of shape (N,{tail})")
    if a.size and (int(a.min())<0 or int(a.max())>=hi):
        raise ValueError(f"Index out of range in {label}")
    return _freeze(a,I)


def _stiffness(x,k):
    if type(x) not in (int,float) or not 0 <= x <= float(np.finfo(F).max) or not math.isfinite(x):
        raise ValueError(f"{KEY}.{k} must be finite nonnegative FP32")
    if x and np.float32(x)==0:
        raise ValueError(f"{KEY}.{k} underflows FP32")
    return float(x)


def _nonzero(a):
    return a is not None and np.asarray(a).size > 0


def _authored_schema(cfg, arrays):
    # Deliberately narrow first acceptance: no hidden composed force path and
    # no pre-roll silently missing attachment targets. Static hard pins are
    # allowed except at attachment owners; any scheduled job stitch is separate.
    solver = cfg.get("solver",{})
    if not isinstance(solver,dict):
        raise ValueError("Expected solver object")
    fps = cfg.get("fps")
    pre_roll = solver.get("pre_roll_seconds",0.6)
    if (type(fps) not in (int,float) or not 1 <= fps <= 1000
        or type(pre_roll) not in (int,float) or pre_roll != 0):
        raise ValueError("Special stitch requires FPS in [1,1000] and explicit pre_roll_seconds=0")
    frames = cfg.get("num_frames")
    substeps, iterations = solver.get("substeps",5), solver.get("iterations",30)
    if (type(frames) is not int or not 2 <= frames <= MAX_FRAMES
        or type(substeps) is not int or not 1 <= substeps <= MAX_SUBSTEPS
        or type(iterations) is not int or not 1 <= iterations <= MAX_ITERATIONS):
        raise ValueError("Special stitch frame/substep/iteration budget exceeded")
    if cfg.get("schema_version") != 1 or solver.get("fixed_baseline") or "fixed_baseline_sha256" in cfg:
        raise ValueError("Special stitch v1 expects a self-contained job without external/fixed baselines")
    if (cfg.get("softs") or _nonzero(cfg.get("cross_stitches")) or solver.get("ground_enabled")
        or solver.get("post_release_friction") is not None):
        raise ValueError("Special stitch v1 cannot compose with soft cages, ordinary cross stitches, ground or friction events")
    cloths = cfg.get("cloths")
    if not isinstance(cloths,list) or not cloths:
        raise ValueError("Special stitch requires at least one declared cloth")
    ids,lengths = [],[]
    face_count = 0
    for i,c in enumerate(cloths):
        if not isinstance(c,dict):
            raise ValueError("Invalid cloth record for special stitch")
        j = c.get("index",i)
        if type(j) is not int or j<0 or j in ids:
            raise ValueError("Invalid or duplicate cloth index for special stitch")
        if (_nonzero(c.get("seam_pairs")) or c.get("seam_open_frame") not in (None,-1)
            or c.get("pin_release_frame") not in (None,-1) or c.get("pin_stiffness") not in (None,0,0.0)
            or c.get("shrink_ratio",1.0) != 1.0):
            raise ValueError("Special stitch v1 cannot compose with ordinary/timed seams, pin release, compliance or shrink")
        key = f"cloth_{j}_"
        a = np.asarray(arrays.get(key+"rest"))
        if a.dtype!=F or a.ndim!=2 or a.shape[1]!=3 or not 0<len(a)<=MAX_VERTICES or not np.isfinite(a).all():
            raise ValueError("Special stitch original cloth vertex budget or invalid finite float32 XYZ")
        cf = np.asarray(arrays.get(key+"faces"))
        if cf.ndim!=2 or cf.shape[1]!=3 or not 0<len(cf)<=MAX_FACES:
            raise ValueError("Special stitch original cloth triangle budget")
        _index(cf,(3,),len(a),key+"faces")
        for name,shape in (("frames",(frames,len(a),3)),("inv_world",(frames,4,4))):
            v = np.asarray(arrays.get(key+name))
            if v.dtype!=F or v.shape!=shape or not np.isfinite(v).all():
                raise ValueError("Invalid special stitch source "+key+name)
        pin = np.asarray(arrays.get(key+"pin_mask"))
        if pin.shape!=(len(a),) or pin.dtype!=np.dtype(bool):
            raise ValueError("Special stitch cloth pin mask must be bool with declared vertices")
        ids.append(j)
        lengths.append(len(a))
        face_count += len(cf)
        if sum(lengths)>MAX_VERTICES or face_count>MAX_FACES:
            raise ValueError("Special stitch aggregate original cloth topology budget")
    return tuple(ids),tuple(lengths)


def _scene_sha(meta,arrays):
    h = hashlib.sha256()
    h.update(str(sorted(meta.items())).encode("ascii"))
    for a in arrays:
        h.update(struct.pack("<" + "I"*(1+a.ndim),a.ndim,*a.shape))
        h.update(a.dtype.str.encode("ascii") + a.tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class NativeAttachmentInput:
    cloth_indices: tuple
    original_cloth_lengths: tuple
    body_count: int
    indices: np.ndarray
    ratios: np.ndarray
    attachment_ids: np.ndarray
    attachment_body_ids: np.ndarray
    barycentric: np.ndarray
    local_offset: np.ndarray
    stitch_stiffness: float
    attachment_stiffness: float
    data_sha256: str

    def metrics(self):
        return {"native_stitch_schema":SCHEMA, "native_stitch_input_sha256":self.data_sha256,
                "native_stitch_rows":len(self.indices),"native_attachment_rows":len(self.attachment_ids),
                "native_attachment_sample_time":TIME}

    def prepare(self, cloths):
        if len(cloths)!=len(self.cloth_indices):
            raise ValueError("Special stitch cloth order changed after sanitation")
        mapped, cursor = [], 0
        for cloth,j,n in zip(cloths,self.cloth_indices,self.original_cloth_lengths,strict=True):
            m = np.asarray(cloth.sanitize.sim_to_orig)
            k = len(cloth.sanitize.vertices)
            if (cloth.index!=j or m.shape!=(n,) or m.dtype.kind != "i"
                or cloth.vert_slice.start!=cursor or cloth.vert_slice.stop!=cursor+k
                or np.any((m < -1) | (m>=k))):
                raise ValueError("Unexpected special stitch sanitation/concatenation map")
            mapped.append(np.where(m>=0,m.astype(I)+cursor,-1))
            cursor += k
        old_to_sim = np.concatenate(mapped)
        rows, aids = old_to_sim[self.indices],old_to_sim[self.attachment_ids]
        if np.any(rows<0) or np.any(aids<0):
            raise ValueError("Special stitch/attachment references an orphaned sanitized cloth vertex")
        return PreparedNativeAttachment(self,cursor,_freeze(rows,I),_freeze(aids,I))


def parse_native_attachment(config, arrays, *, allow=False):
    """Decode authorized fields only. Every active special job has >=1 attachment."""
    if type(allow) is not bool:
        raise TypeError("Special stitch permission is a trusted bool")
    present = {k for k in arrays if k.startswith(PREFIX)}
    if KEY not in config:
        if present:
            raise ValueError("Orphaned special stitch payload requires its explicit schema")
        return None
    if not allow:
        raise ValueError("Native special stitch/attachment job needs explicit trusted caller opt-in")
    cfg = config[KEY]
    if (not isinstance(cfg,dict) or set(cfg)!=CONFIG_FIELDS or
        cfg["schema"]!=SCHEMA or cfg["coordinate_space"]!=SPACE
        or cfg["target_time"]!=TIME or cfg["cloth_index_space"]!=CLOTH_SPACE or present!=set(ARRAYS)):
        raise ValueError("Unrecognized special stitch schema, index space, units, clock or member set")
    cloth_ids,lengths = _authored_schema(config,arrays)
    n = sum(lengths)
    x = np.asarray(arrays.get("body_frames"))
    if (x.ndim!=3 or x.shape[0]!=config["num_frames"] or not 3<=x.shape[1]<=MAX_BODY_VERTICES
        or x.shape[0]*x.shape[1]>MAX_BODY_VERTEX_SAMPLES or x.shape[2]!=3 or x.dtype!=F or not np.isfinite(x).all()):
        raise ValueError("Special attachment needs bounded finite moving body_frames float32 (T,B,3)")
    bf = np.asarray(arrays.get("body_faces"))
    if bf.ndim!=2 or not 1<=len(bf)<=MAX_BODY_FACES:
        raise ValueError("Special stitch body face budget exceeded")
    bfaces = _index(bf,(3,),x.shape[1],"body_faces")
    a,s,c,b,u,o = (np.asarray(arrays[k]) for k in ARRAYS)
    if a.ndim<1 or c.ndim<1 or len(a)>MAX_STITCH_ROWS or len(c)>MAX_ATTACHMENT_ROWS:
        raise ValueError("Special stitch/attachment row budget exceeded")
    a = _index(a,(3,),n,ARRAYS[0])
    s = _float(s,(len(a),),ARRAYS[1])
    c = _index(c,(),n,ARRAYS[2])
    if not len(c):
        raise ValueError("Special stitch v1 requires a genuine body attachment row")
    b = _index(b,(3,),x.shape[1],ARRAYS[3])
    if b.shape!=(len(c),3) or np.any(np.diff(np.sort(b,axis=1),axis=1)==0):
        raise ValueError("Each attachment must name 3 distinct body triangle vertices")
    body_keys = set(map(tuple,np.sort(bfaces,axis=1).tolist()))
    if not all(tuple(q) in body_keys for q in np.sort(b,axis=1).tolist()):
        raise ValueError("Special attachment triangle is absent from the actual body mesh")
    u = _float(u,(len(c),3),ARRAYS[4])
    o = _float(o,(len(c),3),ARRAYS[5])
    if (np.any(s<0) or np.any(s>1) or np.any(u<0) or np.any(u>1)
        or np.any(np.abs(u.astype("f8").sum(axis=1)-1)>8*np.finfo(F).eps)):
        raise ValueError("Curated stitch ratios must be [0,1] and each body barycentric row sum to 1")
    ks,ka = (_stiffness(cfg[i],i) for i in ("stitch_stiffness","attachment_stiffness"))
    if (len(a)>0)!=(ks>0) or ka==0:
        raise ValueError("Require positive stiffness for present stitch/attachment rows")
    p = x[0,b].astype("f8")
    e = p[:,1]-p[:,0]
    r = p[:,2]-p[:,0]
    ell = np.linalg.norm(e,axis=1)
    ortho = np.linalg.norm(np.cross(e,r),axis=1)
    if np.any(ell<MIN_FEATURE_M) or np.any(ortho<MIN_FEATURE_M*ell):
        raise ValueError("Special attachment rest body triangle has degenerate local basis")
    return NativeAttachmentInput(cloth_ids,lengths,x.shape[1],a,s,c,b,u,o,ks,ka,
        _scene_sha(cfg,(a,s,c,b,u,o)))


@dataclass(frozen=True)
class PreparedNativeAttachment:
    source: NativeAttachmentInput
    n: int
    rows: np.ndarray
    attachment_ids: np.ndarray

    def bind(self, solver, inv_perm, *, stitch_filter_keys, attachment_targets):
        """Apply exact project reorder and the actual upstream point-edge filters."""
        import torch
        s = self.source
        m = solver.model
        rings = solver.config.filter_rings
        if (not 1<=self.n<=MAX_VERTICES or len(m.faces)>MAX_FACES or len(m.edges)>MAX_EDGES
            or len(self.rows)>MAX_STITCH_ROWS or len(self.attachment_ids)>MAX_ATTACHMENT_ROWS
            or type(rings) is not int or not 1<=rings<=2):
            raise ValueError("Special stitch expanded topology/filter budget exceeded")
        if (not callable(stitch_filter_keys) or not callable(attachment_targets)
            or inv_perm.device.type!="cpu" or inv_perm.dtype!=torch.long or inv_perm.shape!=(self.n,)
            or len(m.rest)!=self.n or not torch.equal(inv_perm.sort().values,torch.arange(self.n))
            or type(solver.energy) is not solver.runtime.Energy):
            raise ValueError("Special stitch requires an exact clean cloth-only CPU-host epoch")
        rows = inv_perm[torch.tensor(self.rows,dtype=torch.long)].contiguous()
        ratios = torch.tensor(s.ratios,dtype=torch.float32)
        ids = inv_perm[torch.tensor(self.attachment_ids,dtype=torch.long)].contiguous()
        if bool(m.pinned[ids].any()):
            raise ValueError("Curated special stitch attachments must affect actual unpinned cloth vertices")
        body_ids = torch.tensor(s.attachment_body_ids,dtype=torch.long)
        bary = torch.tensor(s.barycentric,dtype=torch.float32)
        local = torch.tensor(s.local_offset,dtype=torch.float32)
        detector = solver.detector
        if len(rows):
            i,j,k = rows.T
            interior = (ratios>0) & (ratios<1)
            end_a,end_b = i[~interior],torch.where(ratios[~interior]==0,j[~interior],k[~interior])
            if bool((end_a==end_b).any()) or bool(((j==k)|(i==j)|(i==k))[interior].any()):
                raise ValueError("Sanitization collapsed a real special stitch")
            if bool(interior.any()):
                edges = {tuple(q) for q in m.edges.sort(dim=1).values.tolist()}
                binds = torch.stack((j[interior],k[interior]),dim=1).sort(dim=1).values
                if any(tuple(q) not in edges for q in binds.tolist()):
                    raise ValueError("Interior special stitch must reference a real post-sanitation cloth edge")
            vt,ee = stitch_filter_keys(m.faces,m.edges,self.n,solver.config.filter_rings,rows,ratios)
            component_filter = (
                bool(getattr(solver, "broadphase_component_filter", False))
                or getattr(detector, "component_labels", None) is not None
            )
            detector = type(detector)(replace(m,vertex_triangle_filter=vt,edge_edge_filter=ee),solver.config)
            if component_filter:
                detector.enable_component_filter()
        solver.attach_stitch_energy(rows,ratios,s.stitch_stiffness,ids,s.attachment_stiffness)
        solver.detector = detector
        return BoundNativeAttachment(s.body_count,body_ids,bary,local,attachment_targets)


@dataclass(frozen=True)
class BoundNativeAttachment:
    body_count: int
    body_ids: object
    bary: object
    local: object
    evaluate_target: object

    def targets(self, body_next):
        import torch
        if (not isinstance(body_next,torch.Tensor) or body_next.device.type!="cpu"
            or body_next.shape!=(self.body_count,3) or body_next.dtype!=torch.float32
            or not torch.isfinite(body_next).all()):
            raise ValueError("Wrong current FP32 CPU body_next for special stitch")
        # Validate the exact FP32 rails of the upstream basis, at the actual
        # interpolated body_next. Returning finite xyz alone is not enough:
        # overflow can zero a normalized basis and thus silently lose offsets.
        a,b,c = body_next[self.body_ids].unbind(dim=1)
        e1,e2 = b-a,c-a
        d1 = torch.linalg.vector_norm(e1,dim=1)
        if not bool(torch.isfinite(e1).all() and torch.isfinite(e2).all() and torch.isfinite(d1).all()):
            raise ValueError("Nonfinite FP32 body attachment edge or first norm")
        if bool((d1<MIN_FEATURE_M).any()):
            raise ValueError("Degenerate body attachment triangle at this actual substep")
        first = torch.nn.functional.normalize(e1,dim=-1)
        cross = torch.linalg.cross(first,e2,dim=-1)
        d2 = torch.linalg.vector_norm(cross,dim=1)
        if not bool(torch.isfinite(first).all() and torch.isfinite(cross).all() and torch.isfinite(d2).all()):
            raise ValueError("Nonfinite FP32 body attachment normal or second norm")
        if bool((d2<MIN_FEATURE_M).any()):
            raise ValueError("Degenerate body attachment triangle at this actual substep")
        result = self.evaluate_target(body_next,self.body_ids,self.bary,self.local)
        if (result.dtype!=torch.float32 or result.device.type!="cpu"
            or result.shape!=self.local.shape or not torch.isfinite(result).all()):
            raise ValueError("Invalid exact upstream current body target result")
        return result.contiguous()


def _bounded_local_read(inbox, name, limit, *, expected=None):
    """Read one canonical local file; no reopen after validating its bytes."""
    p = inbox / name
    def regular(s):
        flags = getattr(s,"st_file_attributes",0)
        if (not stat.S_ISREG(s.st_mode) or s.st_nlink!=1
            or flags & getattr(stat,"FILE_ATTRIBUTE_REPARSE_POINT",0x400)):
            raise ValueError("Special stitch requires a regular, unredirected local "+name)
    try:
        before = p.lstat()
        regular(before)
        if p.resolve(strict=True)!=p or not 0<before.st_size<=limit or (
            expected is not None and before.st_size!=expected
        ):
            raise ValueError("Invalid canonical special stitch input size/path: "+name)
        with p.open("rb") as f:
            opened = os.fstat(f.fileno())
            regular(opened)
            if (opened.st_dev,opened.st_ino,opened.st_size)!=(before.st_dev,before.st_ino,before.st_size):
                raise ValueError("Special stitch input replaced before reading "+name)
            # The immutable returned byte string, not the path, is hashed and
            # parsed. A concurrent ordinary file edit is at worst rejected.
            raw = f.read(before.st_size+1)
    except OSError as exc:
        raise ValueError("Cannot open canonical special stitch "+name) from exc
    if len(raw)!=before.st_size:
        raise ValueError("Special stitch input size changed while reading "+name)
    return raw


def _strict_json(raw,label):
    def pairs(seq):
        out={}
        for k,v in seq:
            if k in out:
                raise ValueError("Duplicate special stitch JSON field in "+label)
            out[k]=v
        return out

    def finite(value):
        f=float(value)
        if not math.isfinite(f):
            raise ValueError("Invalid special stitch JSON number in "+label)
        return f
    try:
        result=json.loads(raw.decode("utf-8"),object_pairs_hook=pairs,parse_float=finite,parse_constant=finite)
    except (UnicodeDecodeError,json.JSONDecodeError,RecursionError) as exc:
        raise ValueError("Invalid special stitch JSON: "+label) from exc
    if not isinstance(result,dict):
        raise ValueError("Expected special stitch JSON object: "+label)
    return result


def _check_zip_outer(raw):
    # Verify a bounded single-disk directory before constructing ZipInfo
    # objects. A small tuple claiming one member cannot hide a huge directory.
    if len(raw)<22 or raw[:4]!=b"PK\x03\x04":
        raise ValueError("Invalid special stitch NPZ signature")
    sig,disk,dir_disk,number_disk,number,directory_bytes,start,comment=struct.unpack("<4s4H2IH",raw[-22:])
    if (sig!=b"PK\x05\x06" or disk or dir_disk or comment or number!=number_disk
        or not 1<=number<=MAX_ZIP_MEMBERS or not 0<directory_bytes<=MAX_ZIP_DIRECTORY_BYTES
        or start+directory_bytes!=len(raw)-22):
        raise ValueError("Special stitch NPZ directory/member budget or format rejected")
    return number


def _read_verified_npz(raw):
    from .manifest import CONFIG_JSON_KEY
    count = _check_zip_outer(raw)
    headers = {}
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            members=z.infolist()
            sizes=sum(m.file_size for m in members)
            if len(members)!=count or not 0<sizes<=MAX_JOB_BYTES:
                raise ValueError("Special stitch NPZ expanded byte/member budget rejected")
            for m in members:
                name=m.filename
                if (not _NPY_NAME.fullmatch(name) or name in headers
                    or m.flag_bits & 1 or m.compress_type not in (zipfile.ZIP_STORED,zipfile.ZIP_DEFLATED)
                    or stat.S_IFMT(m.external_attr >> 16) not in (0,stat.S_IFREG)):
                    raise ValueError("Unknown, duplicated or non-regular special stitch NPZ entry")
                with z.open(m) as stream:
                    version=np.lib.format.read_magic(stream)
                    if version==(1,0):
                        shape,fortran,dtype=np.lib.format.read_array_header_1_0(stream,max_header_size=4096)
                    elif version==(2,0):
                        shape,fortran,dtype=np.lib.format.read_array_header_2_0(stream,max_header_size=4096)
                    else:
                        raise ValueError("Unsupported special stitch NPY header version")
                    if (fortran or not 1<=len(shape)<=3 or any(type(j) is not int or j<0 for j in shape)
                        or dtype.kind not in "buif" or dtype.itemsize not in (1,2,4,8)
                        or dtype.fields is not None or dtype.subdtype is not None
                        or math.prod(shape)*dtype.itemsize!=m.file_size-stream.tell()):
                        raise ValueError("Special stitch NPY shape/dtype/payload mismatch")
                    headers[name]=(shape,dtype)
        key=CONFIG_JSON_KEY+".npy"
        if (key not in headers or len(headers[key][0])!=1 or headers[key][1]!=np.dtype("u1")
            or not 0<headers[key][0][0]<=MAX_CONFIG_BYTES):
            raise ValueError("Missing bounded uint8 special stitch config")
        with np.load(io.BytesIO(raw),allow_pickle=False,max_header_size=4096) as z:
            config=_strict_json(z[CONFIG_JSON_KEY].tobytes(),"config_json")
            if KEY not in config:
                raise ValueError("Special stitch opt-in requires an explicit native_stitch payload")
            entries=config.get("cloths")
            if not isinstance(entries,list) or not entries:
                raise ValueError("Special stitch requires declared original cloths")
            fields={"body_frames","body_faces",*ARRAYS}
            for i,item in enumerate(entries):
                j=item.get("index",i) if isinstance(item,dict) else None
                if type(j) is not int or not 0<=j<2**31:
                    raise ValueError("Unknown special stitch original cloth ID")
                fields.update(f"cloth_{j}_{q}" for q in ("rest","faces","frames","inv_world","pin_mask"))
            if set(headers)!={k+".npy" for k in fields|{CONFIG_JSON_KEY}}:
                raise ValueError("Unsupported or missing array in self-contained special stitch job")
            arrays={k:z[k] for k in sorted(fields)}
    except (zipfile.BadZipFile,EOFError,OverflowError) as exc:
        raise ValueError("Invalid or truncated special stitch NPZ") from exc
    return config,arrays


def load_verified_special_job(inbox_dir):
    """Only call from the trusted special worker opt-in; other jobs use legacy I/O.

    Untrusted bytes must be in the one checked member of a ready, self-contained
    local job. Digests bind content, not the origin of an unsigned manifest.
    """
    from .manifest import validate_safe_job_id
    inbox=Path(inbox_dir).absolute()
    if os.name=="nt" and (not inbox.drive or inbox.drive.startswith(chr(92)*2)):
        raise ValueError("Special stitch requires a local drive, not UNC or redirected storage")
    if inbox.resolve(strict=True)!=inbox or not inbox.is_dir():
        raise ValueError("Special stitch requires a canonical local inbox directory")
    job=validate_safe_job_id(inbox.name)
    manifest=_strict_json(_bounded_local_read(inbox,"manifest.json",MAX_CONFIG_BYTES),"manifest")
    if (set(manifest)!={"job_id","version","files"} or manifest["job_id"]!=job
        or type(manifest["version"]) is not int or manifest["version"]!=1 or
        not isinstance(manifest["files"],list) or len(manifest["files"])!=1):
        raise ValueError("Special stitch manifest must bind its own ready job and only job.npz")
    entry=manifest["files"][0]
    if (not isinstance(entry,dict) or set(entry)!={"name","size","sha256"} or entry["name"]!="job.npz"
        or type(entry["size"]) is not int or not 0<entry["size"]<=MAX_JOB_BYTES
        or not isinstance(entry["sha256"],str) or not _HASH.fullmatch(entry["sha256"])):
        raise ValueError("Special stitch manifest must contain the canonical job.npz member and hash")
    ready=_bounded_local_read(inbox,"ready.flag",256)
    label=job.encode("ascii")
    if ready not in (label,label+b"\n",label+b"\r\n"):
        raise ValueError("Special stitch ready.flag must match the manifest job ID")
    raw=_bounded_local_read(inbox,"job.npz",MAX_JOB_BYTES,expected=entry["size"])
    digest=hashlib.sha256(raw).hexdigest()
    if not hmac.compare_digest(digest,entry["sha256"]):
        raise ValueError("Special stitch job.npz SHA-256 differs from its manifest")
    config,arrays=_read_verified_npz(raw)
    if config.get("job_id")!=job:
        raise ValueError("Special stitch config job ID must match ready.flag and manifest")
    return manifest,config,arrays,digest

