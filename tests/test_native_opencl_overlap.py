"""Proposal-local native DAT contract tests (no GPU required)."""
from dataclasses import dataclass
import importlib.util
from pathlib import Path
import numpy as np
import pytest

HOST=Path(__file__).resolve().parents[1]/"amd_opencl/runtime/resident_host"
spec=importlib.util.spec_from_file_location("_native_b_overlap_dat",HOST/"native_dat.py")
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@dataclass(frozen=True)
class Buffer:
    name:str
    size:int


@dataclass(frozen=True)
class Scalar:
    ctype:object
    value:object


class Queue:
    def __init__(self):
        self.buf={}
        self.compiled={}
    def reserve(self,k,n):
        assert k not in self.buf
        b=Buffer(k,n)
        self.buf[k]=[b,bytes(n)]
        return b
    def compile(self,source,names):
        for name in names:
            self.compiled[name]=source
    def write(self,b,data):
        assert len(data)==b.size
        self.buf[b.name][1]=data


def test_overlap_sources_separate_default_from_optin():
    plain=module.make_dat_source()
    guarded=module.make_dat_source(overlap=True)
    for ordinary,checked in zip(plain[:2],guarded[:2]):
        assert b"exclusion_count" not in ordinary
        assert checked.count(b"exclusions[mid]")==1
        assert b"if(broad_fault[0] || *fault) return" in checked
        assert checked.index(b"atomic_or(fault,2u)") < checked.index(b"exclusions[mid]")
    assert plain[2]==guarded[2]


def test_certified_keys_are_sparse_sorted_unique_and_reset():
    q=Queue()
    dat=module.NativeDAT(q,Scalar,20,8,12,100,100,radius=.01,gamma=.5,overlap=True)
    dat.set_overlap_exclusions([15,9,15],[27,38])
    assert dat.overlap_counts==(2,2)
    for b,want in [(dat.overlap_buffers[0],[9,15]),(dat.overlap_buffers[1],[27,38])]:
        arr=np.frombuffer(q.buf[b.name][1],dtype="<i8")
        assert arr[:len(want)].tolist()==want
        assert not np.any(arr[len(want):])
    with pytest.raises(ValueError,match="outside"):
        dat.set_overlap_exclusions([20*8],[])
    dat.set_overlap_exclusions([],[])
    assert dat.overlap_counts==(0,0)
    assert dat.exclusion_args(0)[1].value==0


def test_plain_dat_no_exclusion_buffers_or_kernel_args():
    q=Queue()
    dat=module.NativeDAT(q,Scalar,20,8,12,100,100,radius=.01,gamma=.5)
    assert not any("overlap_" in k for k in q.buf)
    assert dat.exclusion_args(0)==dat.exclusion_args(1)==()
    with pytest.raises(ValueError,match="No proposal-local"):
        dat.set_overlap_exclusions([9],[27])

def test_temporary_prefilter_restores_exact_base_and_forbids_stale_catalogue(monkeypatch):
    # No actual device. Validate packed masks and required fresh reseeding.
    import sys
    path=HOST.parent/"broadphase_port/resident_catalog_glue.py"
    name="_native_b_static_catalogue"
    spec=importlib.util.spec_from_file_location(name,path)
    broad=importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules,name,broad)
    spec.loader.exec_module(broad)
    class BoundaryQueue:
        def __init__(self):
            self.kernels={k:None for k in broad.KERNEL_NAMES}
            self.buffers={}
            self.data={}
            self.inside=False
            self.limit=1<<26
            self.used=0
        def reserve(self,k,n):
            b=Buffer(k,n); self.buffers[k]=b; self.data[b]=bytes(n); self.used+=n
            return b
        def write(self,b,d):
            assert len(d)==b.size
            self.data[b]=d
        def read(self,b):return self.data[b]
    q=BoundaryQueue()
    faces=np.arange(9,dtype="<i4").reshape(3,3)
    edges=np.array([[0,1],[1,2],[3,4],[4,5]],dtype="<i4")
    s=broad.BroadSpec.from_keys(9,faces,edges,np.arange(9,dtype="<i4"),
            np.array([1],dtype="<i8"),np.array([2],dtype="<i8"),.01,
            vt_capacity=10,ee_capacity=10)
    stage=broad.BroadStage(q,s,scalar=Scalar)
    packed=stage._buffers["excluded_vt"],stage._buffers["excluded_ee"]
    before=tuple(q.read(b) for b in packed)
    assert stage.set_boundary_exclusions([1,5],[2,7])==(1,1)
    assert all(q.read(b)!=old for b,old in zip(packed,before))
    assert stage._must_reseed and stage._boundary_exclusion_keys==((1,5),(2,7))
    # It is not safe to enqueue against the invalidated counts and stale reference.
    stage._primed=True; q.inside=True
    with pytest.raises(RuntimeError,match="initialize/reseed"):
        stage.enqueue(None,None)
    q.inside=False
    assert stage.set_boundary_exclusions([],[])==(0,0)
    assert tuple(q.read(b) for b in packed)==before
    assert stage._must_reseed and stage._boundary_exclusion_keys==((),())


def test_set_overlap_exclusions_caches_unchanged_and_empty_without_writes():
    class CountingQueue(Queue):
        def __init__(self):
            super().__init__()
            self.writes=[]
        def write(self,b,data):
            self.writes.append(b.name)
            super().write(b,data)

    q=CountingQueue()
    dat=module.NativeDAT(q,Scalar,20,8,12,100,100,radius=.01,gamma=.5,overlap=True)
    # Already empty on init -> zero writes.
    dat.set_overlap_exclusions([],[])
    assert q.writes==[] and dat.overlap_counts==(0,0)

    # First non-empty upload writes both buffers.
    dat.set_overlap_exclusions([15,9,15],[27,38])
    assert len(q.writes)==2 and dat.overlap_counts==(2,2)

    # Identical sorted unique key sets skip all writes.
    q.writes.clear()
    dat.set_overlap_exclusions([9,15],[38,27,27])
    assert q.writes==[] and dat.overlap_counts==(2,2)

    # Only VT changes -> only VT buffer is written and stale tail is zeroed.
    dat.set_overlap_exclusions([9],[27,38])
    assert len(q.writes)==1 and q.writes[0].endswith("overlap_vt")
    arr=np.frombuffer(q.buf[dat.overlap_buffers[0].name][1],dtype="<i8")
    assert arr[:2].tolist()==[9,0]

    # Out-of-bounds fails atomically without writing either buffer or mutating cache.
    q.writes.clear()
    with pytest.raises(ValueError,match="outside"):
        dat.set_overlap_exclusions([20*8],[1])
    assert q.writes==[] and dat.overlap_counts==(1,2)

    # Clearing writes both buffers once, then repeated empty calls perform zero writes.
    dat.set_overlap_exclusions([],[])
    assert len(q.writes)==2 and dat.overlap_counts==(0,0)
    q.writes.clear()
    dat.set_overlap_exclusions([],[])
    assert q.writes==[] and dat.overlap_counts==(0,0)


def _setup_overlap_epoch(monkeypatch, *, iterations=30, step_callback=None):
    from contextlib import contextmanager
    from types import SimpleNamespace
    from nedo_hybrid.initial_overlap import OverlapDAT
    from tests.test_native_opencl_async_transfers import _adapter, _load_runtime, _make_epoch_spec

    drv, mods = _load_runtime(monkeypatch)
    orig_exec = drv._exec_kernel
    step_counter = [0]

    def exec_with_overlap(name, count, args):
        if name == "gather_overlap_stencils":
            xyz_h, ids_h, out_h = args[0], args[1], args[2]
            xyz = np.frombuffer(drv.buffers[xyz_h], dtype="<f4").reshape(-1, 3)
            ids = np.frombuffer(drv.buffers[ids_h], dtype="<i4")[:count]
            drv.buffers[out_h][:] = xyz[ids].astype("<f4").tobytes()
            return
        if name == "gather_overlap_stencils_slot":
            xyz_h, ids_h, out_h, offset = args[0], args[1], args[2], int(args[3])
            xyz = np.frombuffer(drv.buffers[xyz_h], dtype="<f4").reshape(-1, 3)
            ids = np.frombuffer(drv.buffers[ids_h], dtype="<i4")[:count]
            out_arr = np.frombuffer(drv.buffers[out_h], dtype="<f4").reshape(-1, 3).copy()
            out_arr[offset:offset + count] = xyz[ids]
            drv.buffers[out_h][:] = out_arr.tobytes()
            return
        if name == "apply_dat_truncation" and step_callback is not None:
            current_h, after_h, refresh_h = args[1], args[5], args[8]
            cur_arr = np.frombuffer(drv.buffers[current_h], dtype="<f4").reshape(-1, 3).copy()
            nxt = step_callback(step_counter[0], cur_arr)
            step_counter[0] += 1
            drv.buffers[after_h][:] = nxt.astype("<f4").tobytes()
            drv.buffers[refresh_h][:] = bytes(8)
            return
        orig_exec(name, count, args)

    drv._exec_kernel = exec_with_overlap

    # Build two disjoint triangles (verts 0..2 and 3..5) plus extra vertices for n=12
    n = 12
    faces = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]], dtype="<i4")
    edges = np.unique(np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0).astype("<i4")
    spec = _make_epoch_spec(mods, with_ground=False, n=n, body_count=0, iterations=iterations)
    # Rebuild broad + force with our disjoint overlap triangles
    broad_mod = mods["resident_catalog_glue"]
    force_mod = mods["native_force"]
    epoch_mod = mods["native_epoch"]
    surf = np.unique(faces).astype("<i4")
    broad = broad_mod.BroadSpec.from_keys(
        n, faces, edges, surf, np.empty((0,), dtype="<i8"), np.empty((0,), dtype="<i8"), 0.05
    )
    fspec = force_mod.ForceSpec(
        n=n, mass=spec.force.mass, faces=faces, edges=edges,
        dm=np.broadcast_to(np.eye(2, dtype="<f4"), (len(faces), 2, 2)).copy(),
        area=np.full((len(faces),), 0.1, dtype="<f4"),
        hinges=spec.force.hinges, bw=spec.force.bw, tets=spec.force.tets,
        tet_dm=spec.force.tet_dm, tet_vol=spec.force.tet_vol,
        stitch=spec.force.stitch, ratios=spec.force.ratios,
        dt=spec.force.dt, gravity=spec.force.gravity,
        cloth_mu=spec.force.cloth_mu, cloth_bulk=spec.force.cloth_bulk, cloth_slope=spec.force.cloth_slope,
        tet_mu=0.0, tet_lam=0.0, stitch_stiffness=0.0, body_radius=0.01, contact_radius=0.005,
        body_stiffness=100.0, contact_stiffness=100.0, friction=0.3, contact_friction=0.3,
        epsilon=spec.force.epsilon, edge_epsilon=1e-5, elastic=False, order=(),
    )
    espec = epoch_mod.EpochSpec(
        broad=broad, force=fspec, optimizer=spec.optimizer, dat_radius=0.02, dat_gamma=0.85,
        body_count=0, initial_strategy="inertial", iterations=iterations,
        angle=spec.angle, lut=spec.lut, sqrt=spec.sqrt, ground=None,
    )

    rest = np.zeros((n, 3), dtype="<f4")
    rest[0:3] = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]]
    rest[3:6] = [[0.5, 0.5, -0.125], [0.5, 0.5, 0.5], [0.5, 1.0, 0.5]]
    rest[6:9] = [[4.0, 0.0, 0.0], [5.0, 0.0, 0.0], [4.0, 1.0, 0.0]]
    rest[9:12] = [[6.0, 0.0, 0.0], [7.0, 0.0, 0.0], [6.0, 1.0, 0.0]]

    model = SimpleNamespace(faces=faces, edges=edges, config=SimpleNamespace(cloth_contact_radius=0.005))
    pairs = np.array([[[0, 1, 2], [3, 4, 5]]], dtype=np.int64)
    guard = OverlapDAT(None, model, pairs, rest)

    epoch = epoch_mod.Epoch(espec, adapter=_adapter(), overlap_guard=guard)

    resident_spans = [0]
    orig_resident = epoch.a.resident

    @contextmanager
    def counted_resident():
        resident_spans[0] += 1
        with orig_resident() as r:
            yield r

    epoch.a.resident = counted_resident
    return drv, epoch, guard, rest, resident_spans


def test_retired_overlap_substep_uses_single_resident_span_and_one_blocking_sync(monkeypatch):
    def gentle_separate(step_idx, cur):
        nxt = cur.copy()
        nxt[3:6, 2] += np.float32(1e-3)
        return nxt

    drv, epoch, guard, rest, resident_spans = _setup_overlap_epoch(
        monkeypatch, iterations=30, step_callback=gentle_separate
    )
    with epoch:
        # Start separated and retired
        guard.active[:] = False
        x = rest.copy()
        x[3:6, 2] += np.float32(0.5)
        hgrad = np.zeros_like(x)
        hupdate = np.zeros_like(x)
        hscale = np.zeros((1, 3), dtype="<f4")
        planes = ()

        # Run 5 substeps (LONG_DANCE preset: 5 substeps x 30 iterations)
        for s in range(5):
            spans_before = resident_spans[0]
            syncs_before = epoch.a.report()["actual_operations"].get("blocking_sync", 0)
            writes_before = len(drv.write_calls)
            res = epoch.substep(x, x, x, hgrad, hupdate, hscale, planes, read_history=False)
            assert epoch.clean is True
            assert resident_spans[0] - spans_before == 1
            syncs_after = epoch.a.report()["actual_operations"].get("blocking_sync", 0)
            assert syncs_after - syncs_before == 1
            overlap_writes = [
                w for w in drv.write_calls[writes_before:]
                if w["name"].endswith(("overlap_vt", "overlap_ee"))
            ]
            assert overlap_writes == []
            x = res.position

        assert epoch.a.report()["actual_operations"]["blocking_sync"] == 5
        assert epoch.metrics()["initial_overlap_native"]["retired"] == 1


def test_retired_overlap_batch_validation_catches_single_step_repenetration(monkeypatch):
    def repenetrate_mid_substep(step_idx, cur):
        nxt = cur.copy()
        if step_idx == 2:
            # Cross all the way through triangle 0 on step 2
            nxt[3:6, 2] -= np.float32(2.0)
        elif step_idx == 3:
            # Jump back to separated side on step 3 so final endpoint looks clean
            nxt[3:6, 2] += np.float32(2.0)
        else:
            nxt[3:6, 2] += np.float32(1e-3)
        return nxt

    _, epoch, guard, rest, _ = _setup_overlap_epoch(
        monkeypatch, iterations=5, step_callback=repenetrate_mid_substep
    )
    with epoch:
        guard.active[:] = False
        x = rest.copy()
        x[3:6, 2] += np.float32(0.5)
        hgrad = np.zeros_like(x)
        hupdate = np.zeros_like(x)
        hscale = np.zeros((1, 3), dtype="<f4")
        planes = ()

        with pytest.raises(ValueError, match="retired"):
            epoch.substep(x, x, x, hgrad, hupdate, hscale, planes, read_history=False)
        assert epoch.clean is False
        with pytest.raises(RuntimeError, match="poisoned"):
            epoch.substep(x, x, x, hgrad, hupdate, hscale, planes, read_history=False)


def test_mid_substep_retirement_switches_to_resident_batching(monkeypatch):
    def separate_on_first_step(step_idx, cur):
        nxt = cur.copy()
        if step_idx == 0:
            # Translate triangle 1 cleanly out of triangle 0 to retire on initial projection
            nxt[3:6, 2] += np.float32(0.5)
        else:
            nxt[3:6, 2] += np.float32(1e-3)
        return nxt

    _, epoch, guard, rest, resident_spans = _setup_overlap_epoch(
        monkeypatch, iterations=10, step_callback=separate_on_first_step
    )
    with epoch:
        assert guard.active.tolist() == [True]
        x = rest.copy()
        hgrad = np.zeros_like(x)
        hupdate = np.zeros_like(x)
        hscale = np.zeros((1, 3), dtype="<f4")
        planes = ()

        res = epoch.substep(x, x, x, hgrad, hupdate, hscale, planes, read_history=False)
        assert epoch.clean is True
        assert guard.active.tolist() == [False]
        # Only initial guarded step + 1 coalesced resident span for all 10 remaining optimizer iterations
        assert resident_spans[0] <= 8
        # Next substep is fully retired -> exactly 1 resident span and 1 blocking sync
        spans_before = resident_spans[0]
        syncs_before = epoch.a.report()["actual_operations"].get("blocking_sync", 0)
        epoch.substep(res.position, res.position, res.position, hgrad, hupdate, hscale, planes, read_history=False)
        assert resident_spans[0] - spans_before == 1
        assert epoch.a.report()["actual_operations"]["blocking_sync"] - syncs_before == 1

