# SPDX-License-Identifier: Apache-2.0
"""Tests for async OpenCL writes, reusable staging buffers, resident history, and packed status readback."""
from __future__ import annotations

import ctypes as C
from dataclasses import dataclass
import importlib.util
from pathlib import Path
import struct
import sys
import time
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "amd_opencl" / "runtime"
HOST = RUNTIME / "resident_host"
F = np.dtype("<f4")
I = np.dtype("<i4")


class _DeferredFakeOpenCL:
    """In-order OpenCL 1.2 fake driver with deferred command queue execution.

    Non-blocking writes and reads only touch the host pointer when the queue is
    flushed by a blocking read or clFinish, catching any premature overwrite or
    use-after-free of host staging buffers.
    """

    def __init__(self, *, sync_latency_s: float = 0.0):
        self.sync_latency_s = float(sync_latency_s)
        self._next_handle = 100
        self.buffers: dict[int, bytearray] = {}
        self.buffer_names: dict[int, str] = {}
        self.kernels: dict[int, str] = {}
        self.kernel_args: dict[int, dict[int, object]] = {}
        self.queue: list[tuple] = []
        self.write_calls: list[dict] = []
        self.read_calls: list[dict] = []
        self.finish_calls: int = 0
        self.released: list[tuple[str, int]] = []
        self.inject_fault: dict[str, int] = {}

    def _alloc(self) -> int:
        self._next_handle += 1
        return self._next_handle

    def _flush(self):
        if self.sync_latency_s > 0.0:
            time.sleep(self.sync_latency_s)
        pending = self.queue
        self.queue = []
        for op in pending:
            kind = op[0]
            if kind == "write":
                _, handle, offset, size, host_ptr = op
                raw = C.string_at(host_ptr, size)
                self.buffers[handle][offset:offset + size] = raw
            elif kind == "read":
                _, handle, offset, size, host_ptr = op
                raw = bytes(self.buffers[handle][offset:offset + size])
                C.memmove(host_ptr, raw, size)
            elif kind == "kernel":
                _, name, count, args = op
                self._exec_kernel(name, count, args)

    def _exec_kernel(self, name: str, count: int, args: dict[int, object]):
        if name == "clear_substep_faults":
            dat_f, sticky, opt_err, g_fault, has_g = (args[k] for k in range(5))
            self.buffers[dat_f][:] = bytes(4)
            self.buffers[sticky][:] = bytes(4)
            self.buffers[opt_err][:] = bytes(4)
            if has_g:
                self.buffers[g_fault][:] = bytes(4)
        elif name == "pack_substep_status":
            dat_f, sticky, broad_f, opt_err, broad_c, g_fault, has_g, out = (args[k] for k in range(8))
            d0 = struct.unpack("<I", self.buffers[dat_f])[0]
            s0 = struct.unpack("<I", self.buffers[sticky])[0]
            bf0, bf1, bf2 = struct.unpack("<3i", self.buffers[broad_f])
            e0 = struct.unpack("<I", self.buffers[opt_err])[0]
            c0, c1 = struct.unpack("<2i", self.buffers[broad_c])
            g0 = struct.unpack("<I", self.buffers[g_fault])[0] if has_g else 0
            self.buffers[out][:] = struct.pack("<IIiiiIiiI", d0, s0, bf0, bf1, bf2, e0, c0, c1, g0)
        elif name == "init_vt_projection":
            # args: current, proposed, delta, vb, fraction
            frac = args[4]
            self.buffers[frac][:] = np.ones((count,), dtype=F).tobytes()
        elif name == "apply_dat_truncation":
            # args: reference, current, d, fraction, radius, after, r_eps, track, refresh, budget
            current, after, refresh = args[1], args[5], args[8]
            cur_arr = np.frombuffer(self.buffers[current], dtype=F).copy()
            # Deterministic small position advance per DAT step
            cur_arr = (cur_arr + np.float32(1e-4)).astype(F)
            self.buffers[after][:] = cur_arr.tobytes()
            self.buffers[refresh][:] = bytes(8)
            if "dat" in self.inject_fault:
                for h, bname in self.buffer_names.items():
                    if bname.endswith("dat/fault"):
                        self.buffers[h][:] = struct.pack("<I", self.inject_fault["dat"])
        elif name == "ground_check_accepted":
            if "ground" in self.inject_fault:
                self.buffers[args[4]][:] = struct.pack("<I", self.inject_fault["ground"])
        elif name == "vertex_gradient":
            # args: position, inertia, previous, mass, bp0, bp1, bp2, out, ...
            pos, out = args[0], args[7]
            p = np.frombuffer(self.buffers[pos], dtype=F).copy()
            g = (p * np.float32(0.5) + np.float32(0.1)).astype(F)
            self.buffers[out][:] = g.tobytes()
            if "force" in self.inject_fault:
                for h, bname in self.buffer_names.items():
                    if bname.endswith("force/contact_fault"):
                        self.buffers[h][:] = struct.pack("<I", self.inject_fault["force"])
        elif name == "bp_unzip_checked":
            # args: gate, cand_counts, fault, cv, ce, vt_pairs, ee_pairs, v_ids, f_ids, e_a, e_b, counts
            fault_h, counts_h = args[2], args[11]
            self.buffers[counts_h][:] = struct.pack("<2i", 0, 0)
            if "broad" in self.inject_fault:
                self.buffers[fault_h][:] = struct.pack("<3i", self.inject_fault["broad"], 0, 0)
        elif name == "features_iteration221":
            # args: ids, domain, pinned, gradient, history_g, history_u, scales, rms, ...
            grad_h, hg_h = args[3], args[4]
            self.buffers[hg_h][:] = bytes(self.buffers[grad_h])
        elif name == "adopt_scaled_history221":
            # args: network_safe, permanent_scale, dat_upper
            scale_h = args[1]
            s = np.frombuffer(self.buffers[scale_h], dtype=F).copy()
            s = np.minimum(s + np.float32(0.01), np.float32(args[2])).astype(F)
            self.buffers[scale_h][:] = s.tobytes()
            if "opt" in self.inject_fault:
                for h, bname in self.buffer_names.items():
                    if bname.endswith("opt/err"):
                        self.buffers[h][:] = struct.pack("<I", self.inject_fault["opt"])
        elif name == "history_accept221":
            # args: projected, before_dat, delta, invalid
            proj_h, before_h, delta_h = args[0], args[1], args[2]
            proj = np.frombuffer(self.buffers[proj_h], dtype=F)
            before = np.frombuffer(self.buffers[before_h], dtype=F)
            self.buffers[delta_h][:] = (proj - before).astype(F).tobytes()
        elif name == "apply_pinned_update221":
            # args: current, update, pins, inertia, proposal, err
            cur_h, prop_h = args[0], args[4]
            cur = np.frombuffer(self.buffers[cur_h], dtype=F).copy()
            self.buffers[prop_h][:] = (cur + np.float32(2e-4)).astype(F).tobytes()

    def build_module(self) -> ModuleType:
        drv = self
        mod = ModuleType("opencl_resident_fp32")
        mod.p = C.c_void_p
        mod.ui = C.c_uint32
        mod.i = C.c_int32
        mod.u64 = C.c_uint64
        mod.n = C.c_size_t
        mod.pp = C.POINTER(mod.p)
        mod.ip = C.POINTER(mod.i)
        mod.uip = C.POINTER(mod.ui)
        mod.np = C.POINTER(mod.n)

        def ok(result, op):
            if result != 0:
                raise RuntimeError((op, int(result)))

        def mk_context(props, num_dev, devs, pfn, user, err_p):
            err_p._obj.value = 0
            return drv._alloc()

        def mk_queue(ctx, dev, props, err_p):
            err_p._obj.value = 0
            return drv._alloc()

        def mk_buffer(ctx, flags, size, host_ptr, err_p):
            err_p._obj.value = 0
            h = drv._alloc()
            drv.buffers[h] = bytearray(size)
            return h

        def mk_program(ctx, count, srcs, lens, err_p):
            err_p._obj.value = 0
            return drv._alloc()

        def build(prog, num_dev, devs, opts, pfn, user):
            return 0

        def program_log(prog, dev, param, size, buf, out_size):
            if out_size is not None:
                out_size._obj.value = 1
            return 0

        def mk_kernel(prog, name_b, err_p):
            err_p._obj.value = 0
            h = drv._alloc()
            drv.kernels[h] = name_b.decode("ascii")
            drv.kernel_args[h] = {}
            return h

        def set_arg(k, ix, sz, val_p):
            obj = val_p._obj
            drv.kernel_args[k][ix] = obj.value
            return 0

        def ndrange(q, k, dim, goff, gsize_p, lsize, nw, wl, ev):
            name = drv.kernels[k]
            count = int(gsize_p._obj.value)
            args = dict(drv.kernel_args[k])
            drv.queue.append(("kernel", name, count, args))
            return 0

        def write_buf(q, buf_h, blocking, offset, size, host_buf, nw, wl, ev):
            ptr = C.addressof(host_buf)
            drv.write_calls.append({
                "handle": buf_h,
                "name": drv.buffer_names.get(buf_h, ""),
                "blocking": int(blocking),
                "size": int(size),
                "ptr": ptr,
            })
            drv.queue.append(("write", buf_h, int(offset), int(size), ptr))
            if blocking:
                drv._flush()
            return 0

        def read_buf(q, buf_h, blocking, offset, size, host_buf, nw, wl, ev):
            ptr = C.addressof(host_buf)
            drv.read_calls.append({
                "handle": buf_h,
                "name": drv.buffer_names.get(buf_h, ""),
                "blocking": int(blocking),
                "size": int(size),
                "ptr": ptr,
            })
            drv.queue.append(("read", buf_h, int(offset), int(size), ptr))
            if blocking:
                drv._flush()
            return 0

        def finish(q):
            drv.finish_calls += 1
            drv._flush()
            return 0

        def bind(name, ret, *args):
            if name == "clEnqueueWriteBuffer":
                return write_buf
            if name == "clFinish":
                return finish
            raise KeyError(name)

        def _release(label):
            def fn(ptr):
                drv.released.append((label, ptr))
                return 0
            return fn

        mod.ok = ok
        mod.bind = bind
        mod.mk_context = mk_context
        mod.mk_queue = mk_queue
        mod.mk_buffer = mk_buffer
        mod.mk_program = mk_program
        mod.build = build
        mod.program_log = program_log
        mod.mk_kernel = mk_kernel
        mod.set_arg = set_arg
        mod.ndrange = ndrange
        mod.read = read_buf
        mod.releases = {s: _release(s) for s in ("Kernel", "Program", "MemObject", "CommandQueue", "Context")}
        return mod


def _adapter():
    return (1, {
        "board": "AMD Radeon RX 6650 XT",
        "name": "gfx1032",
        "vendor_id": "0x1002",
        "driver": "3652.0 (PAL,LC)",
        "single_fp_config": "0xa7",
        "double_fp_config": "0x27",
    })


def _load_runtime(monkeypatch, *, sync_latency_s: float = 0.0):
    drv = _DeferredFakeOpenCL(sync_latency_s=sync_latency_s)
    fake_cl = drv.build_module()
    monkeypatch.setattr(sys, "path", [
        str(HOST),
        str(RUNTIME),
        str(RUNTIME / "broadphase_port"),
        str(RUNTIME / "contact_grad_port"),
        str(RUNTIME / "optimizer_port" / "terminal"),
        *sys.path,
    ])
    monkeypatch.setitem(sys.modules, "opencl_resident_fp32", fake_cl)

    loaded = {}
    for name, path in (
        ("arena", HOST / "arena.py"),
        ("native_ground", HOST / "native_ground.py"),
        ("native_dat", HOST / "native_dat.py"),
        ("native_force", HOST / "native_force.py"),
        ("native_optimizer", HOST / "native_optimizer.py"),
        ("resident_catalog_glue", RUNTIME / "broadphase_port" / "resident_catalog_glue.py"),
        ("native_epoch", HOST / "native_epoch.py"),
        ("solver_bridge", HOST / "solver_bridge.py"),
    ):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, mod)
        spec.loader.exec_module(mod)
        loaded[name] = mod

    orig_reserve = loaded["arena"].Arena.reserve

    def tracked_reserve(self, bname, size):
        b = orig_reserve(self, bname, size)
        drv.buffer_names[b.handle] = b.name
        return b

    monkeypatch.setattr(loaded["arena"].Arena, "reserve", tracked_reserve)
    return drv, loaded


def _make_epoch_spec(mods, *, with_ground: bool = False, n: int = 12, body_count: int = 2, iterations: int = 2):
    broad_mod = mods["resident_catalog_glue"]
    force_mod = mods["native_force"]
    opt_mod = mods["native_optimizer"]
    ground_mod = mods["native_ground"]
    epoch_mod = mods["native_epoch"]

    faces = np.array([[0, 1, 2], [1, 2, 3], [2, 3, 4]], dtype=I)
    edges = np.array([[0, 1], [1, 2], [2, 3], [3, 4]], dtype=I)
    surf = np.unique(faces).astype(I)
    vt_filter = np.empty((0,), dtype="<i8")
    ee_filter = np.empty((0,), dtype="<i8")
    broad = broad_mod.BroadSpec.from_keys(n, faces, edges, surf, vt_filter, ee_filter, 0.05)

    mass = np.ones((n,), dtype=F)
    dm = np.broadcast_to(np.eye(2, dtype=F), (len(faces), 2, 2)).copy()
    area = np.full((len(faces),), 0.1, dtype=F)
    hinges = np.empty((0, 4), dtype=I)
    bw = np.empty((0,), dtype=F)
    tets = np.empty((0, 4), dtype=I)
    tet_dm = np.empty((0, 3, 3), dtype=F)
    tet_vol = np.empty((0,), dtype=F)
    stitch = np.empty((0, 3), dtype=I)
    ratios = np.empty((0,), dtype=F)

    order = ("ground_friction", "ground_kkt") if with_ground else ()
    fspec = force_mod.ForceSpec(
        n=n, mass=mass, faces=faces, edges=edges, dm=dm, area=area,
        hinges=hinges, bw=bw, tets=tets, tet_dm=tet_dm, tet_vol=tet_vol,
        stitch=stitch, ratios=ratios, dt=1.0 / 300.0, gravity=9.81,
        cloth_mu=10.0, cloth_bulk=20.0, cloth_slope=1.0, tet_mu=0.0, tet_lam=0.0,
        stitch_stiffness=0.0, body_radius=0.01, contact_radius=0.005,
        body_stiffness=100.0, contact_stiffness=100.0, friction=0.3,
        contact_friction=0.3, epsilon=0.01 / 300.0, edge_epsilon=1e-5,
        elastic=False, order=order,
    )

    ids = np.arange(n, dtype=I)
    group = np.zeros((n,), dtype=I)
    off = np.array([0, n], dtype=I)
    row = np.arange(n + 1, dtype=I)
    src = np.arange(n, dtype=I)
    pins = np.zeros((n,), dtype=I)
    pins[0] = 1
    weights = tuple(np.zeros(sh, dtype=F) for sh in opt_mod.SHAPES)
    bias = tuple(np.zeros((sh[1],), dtype=F) for sh in opt_mod.SHAPES)
    gamma = np.ones((3, 96), dtype=F)
    beta = np.zeros((3, 96), dtype=F)
    eps = np.full((3,), 1e-5, dtype=F)
    ospec = opt_mod.OptSpec(ids, group, off, row, src, pins, weights, bias, gamma, beta, eps, -7.0)

    ground = None
    if with_ground:
        free = (pins == 0).astype(bool)
        ground = ground_mod.GroundSpec(n, free, 0.0, 0.5, 1.0 / 300.0, 9.81, 0.01)

    angle = np.zeros((241,), dtype="<f8")
    lut = {"tanh": bytes(64), "exp": bytes(64)}
    sqrt_bytes = bytes(1 << 22)
    return epoch_mod.EpochSpec(
        broad=broad, force=fspec, optimizer=ospec, dat_radius=0.02, dat_gamma=0.85,
        body_count=body_count, initial_strategy="inertial", iterations=iterations,
        angle=angle, lut=lut, sqrt=sqrt_bytes, ground=ground,
    )




def test_resident_arg_reuse_exact_bytes_and_failure_invalidation(monkeypatch):
    drv, mods = _load_runtime(monkeypatch)
    m = mods["arena"]
    with m.Arena(max_bytes=4096, adapter=_adapter()) as a:
        a.compile(b"__kernel void k(__global int* p,float v){}", ["k"])
        b = a.reserve("x", 4)
        c = a.reserve("y", 4)
        with a.resident():
            for buf, val in [(b, 0.0), (b, 0.0), (b, -0.0), (c, -0.0)]:
                a.dispatch("k", 1, buf, m.Scalar(C.c_float, val))
        frames = [row[-1] for row in drv.queue if row[0] == "kernel"]
        assert [f[0] for f in frames] == [b.handle, b.handle, b.handle, c.handle]
        assert [struct.pack("<f", f[1]) for f in frames] == [
            struct.pack("<f", x) for x in (0., 0., -0., -0.)]
        assert a.total["kernel_arg_bind"] == 4 and a.total["kernel_arg_reuse"] == 4
        original = m.cl.set_arg
        def failed(*args):
            original(*args)  # even a faulty driver that updated storage is safe
            return -50
        with a.resident():
            monkeypatch.setattr(m.cl, "set_arg", failed)
            with pytest.raises(RuntimeError):
                a.dispatch("k", 1, b, m.Scalar(C.c_float, -0.0))
            monkeypatch.setattr(m.cl, "set_arg", original)
            a.dispatch("k", 1, c, m.Scalar(C.c_float, -0.0))
        assert drv.kernel_args[a.kernels["k"]][0] == c.handle


def test_expanded_pair_capacity_checks_real_vram_and_each_allocation(monkeypatch):
    drv, mods = _load_runtime(monkeypatch)
    m = mods["arena"]
    with m.Arena(max_bytes=65536, adapter=_adapter()) as a:
        monkeypatch.setattr(m.cl, "attr", lambda dev,k,typ: {0x101f:131072,0x1010:32768}[k], raising=False)
        with pytest.raises(RuntimeError, match="telemetry"):
            a.qualify_expanded_capacity()
        a.identity = dict(a.identity, extensions=["cl_amd_device_attribute_query"])
        def get_info(dev,key,size,buf,out):
            assert key == 0x4039
            if not size:
                out._obj.value = 16
            else:
                buf[0],buf[1] = 64, 32
            return 0
        monkeypatch.setattr(m.cl, "get_info", get_info, raising=False)
        r = a.qualify_expanded_capacity()
        assert r["budget_bytes"] == 16384 and r["single_budget_bytes"] == 8192
        assert a.qualify_expanded_capacity() == r
        with pytest.raises(ValueError):
            a.reserve("oversized",8193)
        a.reserve("one",8192)
        a.reserve("two",8192)
        with pytest.raises(ValueError):
            a.reserve("three",1)
        assert a.total["allocate"] == 2


def test_arena_async_write_and_staging_buffer_reuse(monkeypatch):
    drv, mods = _load_runtime(monkeypatch)
    Arena = mods["arena"].Arena

    with Arena(max_bytes=1 << 20, adapter=_adapter()) as a:
        b1 = a.reserve("buf1", 16)
        b2 = a.reserve("buf2", 16)

        p1 = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
        p2 = struct.pack("<4f", 5.0, 6.0, 7.0, 8.0)
        a.write(b1, p1)
        a.write(b2, p2)

        # Both writes must be non-blocking (blocking_write=0) and still queued
        assert [c["blocking"] for c in drv.write_calls] == [0, 0]
        assert drv.finish_calls == 0
        assert a.total["blocking_sync"] == 0

        # Writing b1 a second time without an intervening sync must trigger clFinish
        # BEFORE overwriting b1's staging buffer so the deferred queue preserves p1 first.
        p1_next = struct.pack("<4f", 9.0, 10.0, 11.0, 12.0)
        a.write(b1, p1_next)
        assert drv.finish_calls == 1
        assert a.total["blocking_sync"] == 1
        # Staging buffer address for b1 is reused (no fresh allocation)
        assert drv.write_calls[0]["ptr"] == drv.write_calls[2]["ptr"]

        # Async read must be non-blocking and fail-closed before synchronization
        req1 = a.read_async(b1)
        assert drv.read_calls[-1]["blocking"] == 0
        with pytest.raises(RuntimeError, match="has not been synchronized"):
            req1.raw()
        with pytest.raises(RuntimeError, match="Async read already pending"):
            a.read(b1)

        # One blocking read of b2 synchronizes both b1's async write/read and b2
        got2 = a.read(b2)
        assert got2 == p2
        assert req1.raw() == p1_next
        assert a.total["blocking_sync"] == 2  # 1 write-reuse wait + 1 blocking read

        # Staging read buffer for b1 is reused on subsequent read_async
        ptr_before = drv.read_calls[0]["ptr"]
        req1_again = a.read_async(b1)
        assert drv.read_calls[-1]["ptr"] == ptr_before
        a.wait()
        assert req1_again.raw() == p1_next
        # Old PendingRead detects staging buffer overwrite
        with pytest.raises(RuntimeError, match="overwritten by a later read"):
            req1.raw()

        # Fail-closed resident boundary blocks write, read, read_async, wait
        with a.resident():
            for fn in (lambda: a.write(b1, p1), lambda: a.read(b1), lambda: a.read_async(b1), a.wait):
                with pytest.raises(RuntimeError, match="forbidden while NeDO iteration is resident"):
                    fn()
        rep = a.report()
        assert rep["inner_transfer"] == 0
        assert rep["inner_wait"] == 0
        assert rep["cpu_fallback"] is False
        assert rep["forbidden_operations_blocked_before_driver"] == {"write": 1, "read": 2, "wait": 1}

        # Leave an inflight write before closing; Arena.close() must flush before release
        finishes_before_close = drv.finish_calls
        a.write(b1, p1)
    assert drv.finish_calls == finishes_before_close + 1


def test_native_dat_begin_omits_redundant_refresh_write(monkeypatch):
    drv, mods = _load_runtime(monkeypatch)
    Arena = mods["arena"].Arena
    Scalar = mods["arena"].Scalar
    NativeDAT = mods["native_dat"].NativeDAT

    with Arena(max_bytes=8 << 20, adapter=_adapter()) as a:
        dat = NativeDAT(a, Scalar, 12, 3, 4, 8, 8, radius=0.02, gamma=0.85)
        drv.write_calls.clear()
        dat.begin()
        written_names = [c["name"] for c in drv.write_calls]
        assert written_names == ["dat/refresh","dat/fault"]
        # Standalone boundary preserves the old refresh initialization.
        # Only the closed packed Epoch knows j=0 projects before choose().
        drv.write_calls.clear()
        dat.begin(clear_fault=False,clear_refresh=False)
        assert drv.write_calls == []


@pytest.mark.parametrize("with_ground", [False, True])
@pytest.mark.parametrize("want_reference", [False, True])
def test_epoch_packed_io_one_blocking_sync_per_substep(monkeypatch, with_ground, want_reference):
    drv, mods = _load_runtime(monkeypatch)
    Epoch = mods["native_epoch"].Epoch
    spec = _make_epoch_spec(mods, with_ground=with_ground, n=12, body_count=2, iterations=2)

    with Epoch(spec, adapter=_adapter()) as ep:
        assert ep._packed_io is True
        # No init-time blocking syncs
        assert ep.a.total["blocking_sync"] == 0

        n = spec.force.n
        x = np.full((n, 3), 0.1, dtype=F)
        inertia = x.copy()
        target = x.copy()
        hgrad = np.zeros((n, 3), dtype=F)
        hupdate = np.zeros((n, 3), dtype=F)
        hscale = np.full((1, 3), -8.0, dtype=F)
        planes = tuple(np.zeros((n, 2, 3), dtype=F) for _ in range(3))

        # Substep 0: uploads initial host history, does not read back history
        drv.write_calls.clear()
        drv.read_calls.clear()
        r0 = ep.substep(x, inertia, target, hgrad, hupdate, hscale, planes,
                        want_reference=want_reference, read_history=False)
        assert r0.last_gradient is None and r0.last_update is None and r0.log_scale is None
        assert (r0.reference is not None) is want_reference
        assert ep.a.total["blocking_sync"] == 1
        assert ep.a.total["read"] == 1
        assert all(c["blocking"] == 0 for c in drv.write_calls)
        assert [c["blocking"] for c in drv.read_calls].count(1) == 1
        # Host fault words are NOT written from host (cleared by clear_substep_faults kernel)
        written_names = {c["name"] for c in drv.write_calls}
        assert not (written_names & {"native/dat/fault", "native/dat/refresh",
                                     "native/force/contact_fault", "native/opt/err", "native/ground/fault"})

        # Substeps 1..4: 0 host-device transfers of hgrad, hupdate, hscale; 1 blocking sync each
        drv.write_calls.clear()
        drv.read_calls.clear()
        for _ in range(4):
            res = ep.substep(r0.position, inertia, target, None, None, None, planes,
                             want_reference=want_reference, read_history=False)
            assert res.last_gradient is None
            r0 = res

        assert ep.a.total["body_input_writes_elided"] == 12
        assert ep.a.total["body_input_bytes_elided"] == sum(v.nbytes for v in planes)*4
        hist_bufs = {"native/opt/hgrad", "native/opt/hupdate", "native/opt/logscale"}
        assert not (hist_bufs & {c["name"] for c in drv.write_calls})
        assert not (hist_bufs & {c["name"] for c in drv.read_calls})
        assert ep.a.total["blocking_sync"] == 5
        assert ep.a.total["read"] == 5
        assert ep.a.total["wait"] == 0

        rep = ep.a.report()
        assert rep["inner_transfer"] == 0
        assert rep["inner_wait"] == 0
        assert rep["cpu_fallback"] is False
        assert rep["actual_operations"]["dispatch"] == rep["inner_dispatch_count"]
        assert sum(rep["physical_dispatches"].values()) == rep["inner_dispatch_count"]
        assert rep["physical_dispatches"]["clear_substep_faults"] == 5
        assert rep["physical_dispatches"]["pack_substep_status"] == 5

        # Lazy history readback returns updated device-resident history in 1 blocking sync
        g, u, s = ep.read_history()
        assert g.shape == (n, 3) and u.shape == (n, 3) and s.shape == (1, 3)
        assert np.all(np.isfinite(g)) and np.all(np.isfinite(u)) and np.all(np.isfinite(s))
        assert np.allclose(s, -8.0 + 5 * 2 * 0.01, atol=1e-5)
        assert ep.a.total["blocking_sync"] == 6

        # A NumPy alias changes underlying bytes without changing object ID.
        planes[0].view().flat[0] += np.float32(0.0001)
        drv.write_calls.clear()
        ep.force.begin_inputs(planes)
        assert [call["name"] for call in drv.write_calls] == ["native/force/points"]


@pytest.mark.parametrize("stage,exc_cls,match", [
    ("dat", FloatingPointError, "Invalid resident DAT"),
    ("force", FloatingPointError, "Invalid ordered contact"),
    ("broad", Exception, "Broad"),
    ("opt", FloatingPointError, "OpenCL optimizer failed"),
    ("ground", FloatingPointError, "Invalid resident GroundDAT"),
])
def test_epoch_packed_status_faults_fail_closed(monkeypatch, stage, exc_cls, match):
    drv, mods = _load_runtime(monkeypatch)
    Epoch = mods["native_epoch"].Epoch
    spec = _make_epoch_spec(mods, with_ground=(stage == "ground"), n=12, body_count=0, iterations=1)

    with Epoch(spec, adapter=_adapter()) as ep:
        n = spec.force.n
        x = np.full((n, 3), 0.1, dtype=F)
        h = np.zeros((n, 3), dtype=F)
        s = np.full((1, 3), -8.0, dtype=F)
        drv.inject_fault[stage] = 4
        with pytest.raises(exc_cls):
            ep.substep(x, x, x, h, h, s, (), read_history=False)
        assert not ep.clean
        with pytest.raises(RuntimeError, match="Discard poisoned epoch"):
            ep.read_history()
        with pytest.raises(RuntimeError, match="Discard poisoned epoch"):
            ep.substep(x, x, x, None, None, None, (), read_history=False)


def test_bridge_concrete_history_snapshots_resident_upload_and_failure(monkeypatch):
    drv, mods = _load_runtime(monkeypatch)
    Epoch = mods["native_epoch"].Epoch
    bridge_mod = mods["solver_bridge"]
    spec = _make_epoch_spec(mods, with_ground=False, n=12, body_count=0, iterations=2)

    @dataclass
    class FakeHistory:
        last_gradient: torch.Tensor
        last_update: torch.Tensor
        log_scale: torch.Tensor

    def make_bridge_and_state():
        # Bypass LUT file verification by constructing bridge attributes directly
        bridge = object.__new__(bridge_mod.OpenCLBridge)
        bridge.adapter = _adapter()
        bridge.angle = spec.angle
        bridge.table = spec.lut
        bridge.sqrt = spec.sqrt
        bridge.last = None
        bridge.closed = False
        bridge.saved = []
        bridge.substeps = 0
        bridge.bind_seconds = 0.0
        bridge.cancel_check = None

        monkeypatch.setattr(bridge, "_wrappers", lambda sv: (sv.energy, (), None, None, None, None, ()))
        monkeypatch.setattr(bridge, "_signature", lambda sv, body: ("fixed_key",))
        monkeypatch.setattr(bridge, "_setup", lambda sv, body, chain=None: spec)
        monkeypatch.setattr(bridge, "_normalization_record", lambda sv, sp: {
            "normalization_mode": "unified",
            "optimizer_domain_order": ["unified"],
            "optimizer_domain_sizes": [spec.force.n],
            "optimizer_layout_sha256": "0" * 64,
        })

        n = spec.force.n
        solver = SimpleNamespace(
            energy=object(),
            model=SimpleNamespace(dm_inverse=torch.eye(2, dtype=torch.float32).repeat(3, 1, 1)),
            dat=SimpleNamespace(_fractions=torch.zeros(n, dtype=torch.float32)),
            domain_order=("unified",),
            normalization_mode="unified",
        )
        x = torch.full((n, 3), 0.1, dtype=torch.float32)
        h = FakeHistory(
            torch.zeros((1, n, 3), dtype=torch.float32),
            torch.zeros((1, n, 3), dtype=torch.float32),
            torch.full((1, 1, 3), -8.0, dtype=torch.float32),
        )
        return bridge, solver, x, h

    # Public snapshots are eager in the SAME one blocking batch; only unchanged
    # history H2D is removed. Keep real old snapshots across subsequent steps.
    bridge, solver, x, h = make_bridge_and_state()
    state=SimpleNamespace(positions=x.clone(),history=h)
    hist_bufs={"native/opt/hgrad","native/opt/hupdate","native/opt/logscale"}
    retained=[]
    for i in range(10):
        drv.write_calls.clear();drv.read_calls.clear()
        pos,nh,_=bridge.substep(solver,state.positions,state.positions,state.positions,
                                state.history,None,None,None)
        assert isinstance(nh,FakeHistory)
        assert hist_bufs.issubset({c["name"] for c in drv.read_calls})
        assert [c["blocking"] for c in drv.read_calls].count(1)==1
        if i:assert not (hist_bufs & {c["name"] for c in drv.write_calls})
        retained.append((nh,nh.last_gradient.clone(),nh.last_update.clone(),nh.log_scale.clone()))
        state.positions,state.history=pos,nh
    ep=bridge.last["epoch"]
    assert ep.a.total["blocking_sync"]==10
    # Old, externally retained concrete histories are still independently valid.
    for old,g,u,saved_scale in retained:
        assert torch.equal(old.last_gradient,g)
        assert torch.equal(old.last_update,u)
        assert torch.equal(old.log_scale,saved_scale)
    drv.read_calls.clear()
    assert bridge.flush_history(state) is state.history
    assert drv.read_calls==[]
    # No-op version bump does not force upload; real numpy alias mutation does,
    # even though the ordinary torch mutation counter didn't change.
    state.history.log_scale.add_(0.0)
    drv.write_calls.clear()
    pos,nh,_=bridge.substep(solver,state.positions,state.positions,state.positions,state.history,None,None,None)
    assert not (hist_bufs & {c["name"] for c in drv.write_calls})
    state.positions,state.history=pos,nh
    ver=nh.log_scale._version
    nh.log_scale.numpy()[0,0,0]+=.125
    assert nh.log_scale._version==ver
    drv.write_calls.clear()
    pos,nh,_=bridge.substep(solver,state.positions,state.positions,state.positions,state.history,None,None,None)
    assert hist_bufs.issubset({c["name"] for c in drv.write_calls})
    state.positions,state.history=pos,nh
    bridge.close()
    assert torch.isfinite(state.history.log_scale).all()
    # Exact oracle: deliberately force H2D every substep, including same mutation.
    bridge_eager,solver_eager,x_eager,h_eager=make_bridge_and_state()
    pos_e=x_eager.clone();hist_e=h_eager
    for i in range(12):
        if i==11:hist_e.log_scale.numpy()[0,0,0]+=.125
        if bridge_eager.last is not None:bridge_eager.last.pop("resident_history_bytes",None)
        pos_e,hist_e,_=bridge_eager.substep(solver_eager,pos_e,pos_e,pos_e,hist_e,None,None,None)
    bridge_eager.close()
    assert torch.equal(state.positions,pos_e)
    assert torch.equal(state.history.last_gradient,hist_e.last_gradient)
    assert torch.equal(state.history.last_update,hist_e.last_update)
    assert torch.equal(state.history.log_scale,hist_e.log_scale)
    # Cancellation AFTER GPU completion but BEFORE publication poisons the
    # resident epoch and cannot modify the retained input history.
    bridge,solver,x,h=make_bridge_and_state()
    pos,prior,_=bridge.substep(solver,x,x,x,h,None,None,None)
    keep=prior.log_scale.clone()
    calls=[]
    def cancel():
        calls.append(1)
        if len(calls)==2:raise RuntimeError("cancel after actual device boundary")
    bridge.cancel_check=cancel
    with pytest.raises(RuntimeError,match="cancel after"):
        bridge.substep(solver,pos,pos,pos,prior,None,None,None)
    assert not bridge.last["epoch"].clean
    assert not bridge.last["epoch"].opt.history_resident
    assert "resident_history_bytes" not in bridge.last
    assert torch.equal(prior.log_scale,keep)
    bridge.cancel_check=None
    with pytest.raises(RuntimeError,match="Discard poisoned epoch"):
        bridge.substep(solver,pos,pos,pos,prior,None,None,None)
    bridge.close()


def test_failed_async_drain_quarantines_live_staging(monkeypatch):
    drv,mods=_load_runtime(monkeypatch)
    ar=mods["arena"]
    a=ar.Arena(max_bytes=8<<20,adapter=_adapter())
    buf=a.reserve("pending_write",16)
    a.write(buf,b"x"*16)
    actual=ar.FINISH
    monkeypatch.setattr(ar,"FINISH",lambda q:-5)
    with pytest.raises(RuntimeError):a.close()
    assert a in ar._FAILED_DRAINS and not a.closed
    assert "pending_write" in a._write_stage and a._write_inflight
    assert not drv.released
    monkeypatch.setattr(ar,"FINISH",actual)
    a.close()
    assert a.closed and a not in ar._FAILED_DRAINS and not a._write_stage


@pytest.mark.parametrize("bad_counts", [(-1,0),(9,0),(0,9)])
def test_packed_status_rejects_out_of_range_counts(monkeypatch,bad_counts):
    drv,mods=_load_runtime(monkeypatch)
    spec=_make_epoch_spec(mods,with_ground=False,n=12,body_count=0,iterations=1)
    # Explicit values relative to actual certified catalogue capacity.
    counts=(bad_counts[0] if bad_counts[0]<=0 else spec.broad.vt_capacity+1,
            bad_counts[1] if bad_counts[1]<=0 else spec.broad.ee_capacity+1)
    execute=drv._exec_kernel
    def corrupted(name,count,args):
        execute(name,count,args)
        if name=="pack_substep_status":
            handle=args[7];words=list(struct.unpack("<IIiiiIiiI",drv.buffers[handle]))
            words[6],words[7]=counts
            drv.buffers[handle][:]=struct.pack("<IIiiiIiiI",*words)
    drv._exec_kernel=corrupted
    with mods["native_epoch"].Epoch(spec,adapter=_adapter()) as ep:
        x=np.full((12,3),.1,dtype=F);h=np.zeros_like(x);scale=np.full((1,3),-8,dtype=F)
        with pytest.raises(FloatingPointError,match="Invalid packed OpenCL pair counts"):
            ep.substep(x,x,x,h,h,scale,())
        assert not ep.clean
