
"""Actual archive-level and pre-copy security regressions for hardened NPZ."""
import builtins, io, os, pathlib, struct, zipfile, zlib
import pytest
import numpy as np
from nedo_hybrid import safe_npz as m
from nedo_hybrid import live_protocol as lp
REPO = pathlib.Path(__file__).resolve().parent.parent
positive=[]; negative=[]
def opens(path, **overrides):
    return m.open_safe_npz(path,max_compressed_bytes=overrides.get('max_compressed_bytes',8<<20),max_uncompressed_bytes=overrides.get('max_uncompressed_bytes',8<<20),max_members=overrides.get('max_members',16))
def reject(label,fn):
    try:fn()
    except (ValueError, OSError) as exc:negative.append([label,type(exc).__name__,str(exc)[:220]])
    else:raise AssertionError('accepted '+label)
def consume(path,**kw):
    with opens(path,**kw) as z:
        for k in z.files:_=z[k]
def npy(a):
    buf=io.BytesIO();np.save(buf,a,allow_pickle=False);return buf.getvalue()
def rawzip(path,members,method=zipfile.ZIP_DEFLATED):
    with zipfile.ZipFile(path,'w',compression=method) as z:
        for name,payload in members:z.writestr(name,payload)
def check(path,expected):
    with opens(path) as z:
        assert z.files==list(expected)
        for k,v in expected.items():
            a=z[k];assert a.dtype==v.dtype and a.shape==v.shape;np.testing.assert_array_equal(a,v)
class NoSeek(io.BytesIO):
    def seekable(self):return False
    def seek(self,*a):raise io.UnsupportedOperation
    def tell(self):raise io.UnsupportedOperation
def test_hardened_raw_npz_and_central_directory(tmp_path):
    td=tmp_path;a={'x':np.arange(400000,dtype=np.float32).reshape(-1,4),'f':np.asfortranarray(np.arange(12,dtype=np.float64).reshape(3,4)),'s':np.array([(1,2.0)],dtype=[('id','i4'),('v','f4')]),'e':np.zeros((0,3),dtype=np.float32),'scalar':np.array(2)}
    for name,save in [('stored',np.savez),('deflate',np.savez_compressed)]:
        q=td/(name+'.npz');save(q,**a);check(q,a);positive.append(name)
    # Confirm a single filename open; ZipFile receives that same handle.
    q=td/'stored.npz';old=builtins.open;calls=[]
    def hooked(*a,**kw):
        if isinstance(a[0],(str,os.PathLike)) and pathlib.Path(a[0])==q:calls.append(a[0])
        return old(*a,**kw)
    builtins.open=hooked
    try:check(q,a)
    finally:builtins.open=old
    assert len(calls)==1,calls;positive.append('single path open')
    # Actual nonseekable ZIP output creates descriptors (including ZIP64 local)
    ns=NoSeek()
    with zipfile.ZipFile(ns,'w',compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('x.npy',npy(a['scalar']))
        with z.open('f.npy','w',force_zip64=True) as out:out.write(npy(a['f']))
    q=td/'descriptor.npz';q.write_bytes(ns.getvalue());check(q,{'x':a['scalar'],'f':a['f']});positive.append('descriptor 32/64')
    # Genuine ZIP64 EOCD, no need >4GB: lower writer limit temporarily.
    oldlimit=zipfile.ZIP_FILECOUNT_LIMIT;zipfile.ZIP_FILECOUNT_LIMIT=0
    try:
        q=td/'zip64.npz';rawzip(q,[('x.npy',npy(a['scalar']))])
    finally:zipfile.ZIP_FILECOUNT_LIMIT=oldlimit
    check(q,{'x':a['scalar']});positive.append('single-disk ZIP64 EOCD')
    q=td/'badcount.npz';rawzip(q,[('x.npy',npy(a['scalar'])),('f.npy',npy(a['f']))]);b=bytearray(q.read_bytes());i=b.rfind(b'PK\x05\x06');struct.pack_into('<HH',b,i+8,1,1);q.write_bytes(b);reject('forged count',lambda:consume(q,max_members=1))
    # Prove central count rejection occurs before even constructing ZipFile.
    oldzip=m.zipfile.ZipFile
    def no_zip(*args,**kwargs): raise AssertionError("ZipFile constructed before bounded count")
    m.zipfile.ZipFile=no_zip
    try:reject('central precheck before ZipFile allocation',lambda:consume(q,max_members=1))
    finally:m.zipfile.ZipFile=oldzip
    # Real extra compressed trailing bytes (beyond deflate EOF), with
    # adjusted local/central compressed size and directory offset.
    extra=td/'compressed-trailing.npz';rawzip(extra,[('x.npy',npy(a['scalar']))])
    rb=bytearray(extra.read_bytes());cd=rb.find(b'PK\x01\x02');eo=rb.rfind(b'PK\x05\x06');cs=struct.unpack_from('<I',rb,18)[0];more=b'EXTRA';rb[cd:cd]=more;struct.pack_into('<I',rb,18,cs+len(more));struct.pack_into('<I',rb,cd+len(more)+20,cs+len(more));struct.pack_into('<I',rb,eo+len(more)+16,cd+len(more));extra.write_bytes(rb)
    reject('unused compressed bytes after true deflate EOF',lambda:consume(extra))
    # ZIP64 locator falsely points into payload: must fail before ZipFile.
    q=td/'zip64bad.npz';b=bytearray((td/'zip64.npz').read_bytes());loc=b.rfind(b'PK\x06\x07');struct.pack_into('<Q',b,loc+8,1);q.write_bytes(b);reject('malformed ZIP64 locator',lambda:consume(q))
    q=td/'forged.npz';payload=npy(a['scalar']);rawzip(q,[('x.npy',payload+b'forged trailing')]);b=bytearray(q.read_bytes());i=b.find(b'PK\x01\x02');crc=zlib.crc32(payload);struct.pack_into('<I',b,14,crc);struct.pack_into('<I',b,22,len(payload));struct.pack_into('<I',b,i+16,crc);struct.pack_into('<I',b,i+24,len(payload));q.write_bytes(b);reject('raw forged size/CRC',lambda:consume(q))
    q=td/'trailer.npz';rawzip(q,[('x.npy',payload+b'actual trailing')]);reject('NPY trailing',lambda:consume(q))
    q=td/'badcrc.npz';rawzip(q,[('x.npy',payload)]);b=bytearray(q.read_bytes());i=b.find(b'PK\x01\x02');struct.pack_into('<I',b,14,0);struct.pack_into('<I',b,i+16,0);q.write_bytes(b);reject('raw CRC mismatch',lambda:consume(q))
    q=td/'zero-width.npz';rawzip(q,[('x.npy',npy(np.empty((2,),dtype='V0')))]);reject('zero itemsize',lambda:consume(q))
    q=td/'zero-axis.npz';buf=io.BytesIO();np.lib.format.write_array_header_1_0(buf,{'descr':'<f4','fortran_order':False,'shape':(0,2**61)});rawzip(q,[('x.npy',buf.getvalue())]);reject('zero shape huge dimension',lambda:consume(q))
    q=td/'path.npz';rawzip(q,[('a//x.npy',payload)]);reject('noncanonical lexical path',lambda:consume(q))
    q=td/'budget.npz';rawzip(q,[('x.npy',npy(a['x']))]);reject('declared payload cap',lambda:consume(q,max_uncompressed_bytes=100000))
def test_blender_and_runtime_loader_sources_identical():
    assert (REPO/'nedo_hybrid/safe_npz.py').read_bytes()==(REPO/'blender_nedo/safe_npz.py').read_bytes()


def test_live_materialization_preflight_before_coercion(monkeypatch):
    helper=lp._load_live_arrays_before_copy
    raw={'rest_positions':np.zeros((4,3),np.float32),'tets':np.zeros((1,4),np.int64),'tet_volume':np.zeros(1,np.float64),'tet_dm_inv':np.zeros((1,3,3),np.float32),'tet_stiffness_scale':np.zeros(1,np.float32),'tet_density':np.zeros(1,np.float32),'tet_cage_ids':np.zeros(1,np.int32),'vertex_cage_ids':np.zeros(4,np.int32),'vertex_mass':np.zeros(4,np.float32),'pin_mask':np.zeros(4,np.bool_),'pin_indices':np.zeros(0,np.int64),'pin_weights':np.zeros(0,np.float32)}
    meta={'cages':[{}],'cage_vert_slices':[[0,4]],'cage_tet_slices':[[0,1]],'cage_pin_slices':[[0,0]]}
    helper(raw,meta);positive.append('canonical live pre-copy shape/slices')
    old=np.ascontiguousarray;calls=[]
    def forbid(*a,**kw):calls.append(1);raise AssertionError('converted before validation')
    np.ascontiguousarray=forbid
    try:
        reject('32 overlap slices before conversion',lambda:helper(raw,{**meta,'cages':[{}]*32,'cage_vert_slices':[[0,4]]*32,'cage_tet_slices':[[0,1]]*32,'cage_pin_slices':[[0,0]]*32}))
        reject('wrong cast kind before conversion',lambda:helper({**raw,'tets':np.zeros((1,4),np.float32)},meta))
        reject('noncanonical malformed dimensions before conversion',lambda:helper({**raw,'tets':np.zeros((1,3),np.int64)},meta))
        monkeypatch.setattr(lp,'MAX_LIVE_MODEL_NPZ_BYTES',10)
        reject('copy allocation budget before conversion',lambda:helper(raw,meta))
    finally:np.ascontiguousarray=old
    assert not calls

@pytest.mark.parametrize("compression", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
def test_stdlib_config_and_opaque_stream_in_isolated_worker(tmp_path, compression):
    import io
    import subprocess
    import sys
    config_file = io.BytesIO()
    np.save(config_file, np.frombuffer(b'{"n":2}', dtype=np.uint8), allow_pickle=False)
    sample = io.BytesIO()
    np.save(sample, np.arange(300, dtype=np.int16), allow_pickle=False)
    path = tmp_path / "job.npz"
    with zipfile.ZipFile(path, "x", compression) as z:
        z.writestr("config_json.npy", config_file.getvalue())
        z.writestr("sample.npy", sample.getvalue())
    code = """
import hashlib, io, runpy, sys
m = runpy.run_path(sys.argv[1])
with m['open_job_npz_raw'](sys.argv[2], 256) as a:
    raw = a.read_member_bytes('config_json', 256)
    assert m['uint8_npy_payload'](raw) == b'{"n":2}'
    sink = io.BytesIO()
    a.copy_member_to('sample', sink)
    assert hashlib.sha256(sink.getvalue()).hexdigest() == sys.argv[3]
assert 'numpy' not in sys.modules
"""
    import hashlib
    subprocess.run([sys.executable, "-I", "-S", "-B", "-c", code, str(REPO / "nedo_hybrid/safe_npz.py"),
                    str(path), hashlib.sha256(sample.getvalue()).hexdigest()], check=True, timeout=12)
    from nedo_hybrid.safe_npz import open_job_npz_raw
    with pytest.raises(ValueError):
        open_job_npz_raw(path, config_file.tell() - 1)


def test_raw_config_parser_keeps_strict_single_dimension_and_version_policy():
    import io
    from nedo_hybrid.safe_npz import uint8_npy_payload
    for arr in (np.array([[1]], dtype=np.uint8), np.array([4], dtype=np.uint16), np.array([], dtype=np.uint8)):
        buf = io.BytesIO()
        np.save(buf, arr, allow_pickle=False)
        with pytest.raises(ValueError):
            uint8_npy_payload(buf.getvalue())
    buf = io.BytesIO()
    np.lib.format.write_array(buf, np.array([42], dtype=np.uint8), version=(3, 0), allow_pickle=False)
    with pytest.raises(ValueError):
        uint8_npy_payload(buf.getvalue())
    assert uint8_npy_payload(buf.getvalue(), allow_v3=True) == bytes([42])
