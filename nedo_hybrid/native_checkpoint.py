# SPDX-License-Identifier: Apache-2.0
"""Hash-pinned, pickle-free frame-boundary checkpoints for the native AMD CLI.

The caller supplies a trusted, independently retained SHA-256 when resuming.
Neither the digest nor the hardware challenge is a public-key signature. A
native segment receipt is produced by the verified worker, never by this module.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
import zipfile

import numpy as np

SCHEMA = "nedo-amd-opencl-checkpoint-1"
WORKER_SCHEMA = "nedo-amd-opencl-v1"
BACKEND = "opencl_rx6650xt"
DEVICE = "AMD Radeon RX 6650 XT"
MAX_FILE = 2 << 30
MAX_METADATA = 32 << 20
MAX_BASELINE = 513 << 20
HEX = re.compile(r"[0-9a-f]{64}\Z")
ORDER_FILE = re.compile(r"[0-9a-f]{64}\.(?:mesh|order)\.npz\Z")
PREVIEW_STATE = re.compile(r"frame_states/f[0-9]{5,}\.npz\Z")
ARRAYS = {
    "positions", "velocity", "previous_velocity", "last_gradient", "last_update",
    "log_scale", "dat_fractions", "dm_inverse", "perm", "frames",
}


def _need(ok, msg):
    if not ok:
        raise ValueError("Native checkpoint: " + msg)


def _int(value):
    return type(value) is int


def _hash(value):
    return isinstance(value, str) and HEX.fullmatch(value) is not None


def _nonce(value):
    return _hash(value) and value != "0" * 64


def _parsed(raw):
    def unique(items):
        result = {}
        for k, v in items:
            _need(k not in result, "duplicate metadata key")
            result[k] = v
        return result

    def nonfinite(_):
        raise ValueError("Native checkpoint: nonfinite JSON")

    return json.loads(raw, object_pairs_hook=unique, parse_constant=nonfinite)


def _encoded(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _sha(file):
    with file.open("rb") as h:
        return hashlib.file_digest(h, "sha256").hexdigest()


def _bytes_equal(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def _array(v):
    if hasattr(v, "detach"):
        _need(v.device.type == "cpu", "not a CPU-boundary buffer")
        v = v.detach().contiguous().numpy()
    return np.ascontiguousarray(v)


def _shape(n, domains, faces, cut, previous):
    return {
        "positions": ("<f4", (n, 3)), "velocity": ("<f4", (n, 3)),
        "previous_velocity": ("<f4", (n, 3) if previous else (0,)),
        "last_gradient": ("<f4", (1, n, 3)), "last_update": ("<f4", (1, n, 3)),
        "log_scale": ("<f4", (1, domains, 3)), "dat_fractions": ("<f4", (n,)),
        "dm_inverse": ("<f4", (faces, 2, 2)), "perm": ("<i8", (n,)),
        "frames": ("<f4", (cut, n, 3)),
    }


def _nbytes(dtype, shape):
    return np.dtype(dtype).itemsize * math.prod(shape)


def _read_array(z, key, spec):
    dtype, shape = spec
    name = key + ".npy"
    info = z.getinfo(name)
    _need(10 <= info.file_size - _nbytes(dtype, shape) <= 4096,
          "invalid byte count for " + key)
    with z.open(info) as f:
        version = np.lib.format.read_magic(f)
        _need(version == (1, 0), "unsupported NPY version for " + key)
        dims, fortran, actual = np.lib.format.read_array_header_1_0(f, max_header_size=4096)
        _need(not fortran and actual.str == dtype and dims == shape, "invalid dtype/shape for " + key)
        raw = f.read(_nbytes(dtype, shape))
        _need(len(raw) == _nbytes(dtype, shape) and not f.read(1), "truncated/extra NPY data for " + key)
    return np.frombuffer(raw, dtype=dtype).reshape(shape).copy()


def challenge(evidence, nonce):
    _need(_nonce(nonce) and isinstance(evidence, dict) and
          set(evidence) == {"adapter", "device", "challenge_words"}, "invalid hardware binding")
    a, d = evidence["adapter"], evidence["device"]
    _need(isinstance(a, dict) and isinstance(d, dict) and
          (a.get("vendor"), a.get("device"), d.get("board"), d.get("name"), d.get("vendor_id"),
           d.get("device_type"), d.get("pci")) == ("1002", "73ef", DEVICE, "gfx1032", "0x1002", "0x4", a.get("pci"))
          and all(isinstance(a.get(k), str) and a[k] for k in ("pci", "display_driver", "revision", "subsystem"))
          and all(isinstance(d.get(k), str) and d[k] for k in ("driver", "opencl")),
          "not the qualified physical OpenCL adapter")
    salt = int(nonce[:8], 16)
    words = [hex(w) for j in range(4) for w in (0, 0x32800000, 0x400, (j + 5) ^ salt)]
    _need(evidence["challenge_words"] == words, "stale device challenge")


def _stable_hardware(evidence):
    return {k: evidence[k] for k in ("adapter", "device")}


def _layout(r):
    mode, order, sizes = [r.get(k) for k in
                          ("normalization_mode", "optimizer_domain_order", "optimizer_domain_sizes")]
    _need(mode in ("per_cage", "dual_domain", "unified") and isinstance(order, list)
          and isinstance(sizes, list) and 0 < len(order) == len(sizes) <= 128
          and all(isinstance(k, str) and k for k in order) and len(set(order)) == len(order)
          and all(_int(v) and v >= 8 for v in sizes), "invalid optimizer slots")
    return mode, order, sizes


def _steps(start, end, pre, substeps):
    return ((pre if start == 0 else 0) + (end - max(start, 1)) * substeps)


def _validate_segment(seg, *, identity, slots, num_frames, pre, substeps, iterations):
    _need(isinstance(seg, dict) and set(seg) == {
        "from_completed_frame", "through_completed_frame", "parent_checkpoint_sha256",
        "boundary_layout_sha256", "worker_receipt",
    }, "invalid segment envelope")
    start, end, parent, layout_sha, r = [seg[k] for k in (
        "from_completed_frame", "through_completed_frame", "parent_checkpoint_sha256",
        "boundary_layout_sha256", "worker_receipt",
    )]
    _need(_int(start) and _int(end) and 0 <= start < end <= num_frames and _hash(layout_sha)
          and ((parent is None) if start == 0 else _hash(parent)), "invalid completed-frame segment")
    expected = _steps(start, end, pre, substeps)
    _need(isinstance(r, dict) and r.get("schema") == WORKER_SCHEMA and r.get("status") == "segment_complete"
          and r.get("job_id") == identity["job_id"] and r.get("backend") == BACKEND
          and r.get("requested_backend") == BACKEND and r.get("config_sha256") == identity["config_sha256"]
          and r.get("code_manifest_sha256") == identity["code_manifest_sha256"]
          and r.get("device_name") == DEVICE and r.get("gpu_verified") is True
          and r.get("ready_to_solve") is True and r.get("no_fallback") is True and r.get("fallback") is False
          and r.get("device_bound_from_verified_context") is bool(expected)
          and r.get("resident_dispatched") is bool(expected)
          and r.get("nvidia_cuda_toolkit_used_by_opencl") is False and _layout(r) == slots,
          "wrong backend, mode, or execution proof")
    ev, nonce = r["hardware_evidence"], r["launch_nonce"]
    challenge(ev, nonce)
    _need(_stable_hardware(ev) == identity["hardware"] and r.get("host_evidence") == identity["host"],
          "device/driver or CPU host changed")
    epochs = r.get("epochs")
    _need(isinstance(epochs, list) and _int(r.get("epoch_count")) and r["epoch_count"] == len(epochs)
          and bool(epochs) is bool(expected) and _int(r.get("substeps")) and r["substeps"] == expected
          and _int(r.get("iterations")) and r["iterations"] == expected * iterations
          and type(r.get("bind_s")) in (int, float) and math.isfinite(r["bind_s"]) and r["bind_s"] >= 0,
          "incorrect segment work totals")
    actual = 0
    for e in epochs:
        d, steps = e.get("device"), e.get("steps")
        count = e.get("solved_substeps")
        _need(_layout(e) == slots and _hash(e.get("optimizer_layout_sha256"))
              and e.get("backend") == BACKEND and e.get("cpu_fallback") is False
              and _int(count) and count > 0 and isinstance(steps, list) and len(steps) == count
              and all(_int(s.get("iterations")) and s["iterations"] == iterations for s in steps)
              and all(_int(e.get(k)) and e[k] == count * iterations for k in
                      ("iterations", "optimizer_calls", "optimizer_accepted"))
              and isinstance(d, dict) and d.get("schema") == "nedo-opencl-queue-arena-1"
              and d.get("adapter") == ev["device"] and d.get("cpu_fallback") is False
              and d.get("inner_transfer") == d.get("inner_wait") == 0
              and d.get("process_opencl_runtime") == "System32 OpenCL ICD"
              and not d.get("forbidden_operations_blocked_before_driver")
              and _int(d.get("inner_dispatch_count")) and d["inner_dispatch_count"] > 0
              and isinstance(d.get("physical_dispatches"), dict)
              and all(_int(v) and v > 0 for v in d["physical_dispatches"].values())
              and sum(d["physical_dispatches"].values()) == d["inner_dispatch_count"]
              and d.get("actual_operations", {}).get("dispatch") == d["inner_dispatch_count"],
              "invalid resident epoch accounting")
        actual += count
    _need(actual == expected and (not epochs or epochs[-1]["optimizer_layout_sha256"] == layout_sha),
          "missing work or altered last epoch layout")


def _validate_segments(segments, *, identity, slots, num_frames, pre, substeps, iterations, cut):
    _need(isinstance(segments, list) and 0 < len(segments) <= min(cut, 1024), "invalid launch lineage")
    prior, used_nonces, used_salts = 0, set(), set()
    for s in segments:
        _validate_segment(s, identity=identity, slots=slots, num_frames=num_frames,
                          pre=pre, substeps=substeps, iterations=iterations)
        _need(s["from_completed_frame"] == prior, "missing or overlapping earlier frames")
        prior = s["through_completed_frame"]
        nonce = s["worker_receipt"]["launch_nonce"]
        _need(nonce not in used_nonces and nonce[:8] not in used_salts, "reused launch challenge")
        used_nonces.add(nonce)
        used_salts.add(nonce[:8])
    _need(prior == cut, "incomplete launch lineage")
    return used_nonces, used_salts


def _extract(z, member, target, max_bytes):
    _need(z.getinfo(member).file_size <= max_bytes and not target.exists(), "invalid output sidecar")
    with z.open(member) as src, target.open("xb") as dst:
        shutil.copyfileobj(src, dst, 1 << 20)


def _write(path, metadata, arrays, extras, cancel):
    """Commit a complete file without replacing any pre-existing checkpoint."""
    raw = _encoded(metadata)
    _need(len(raw) <= MAX_METADATA, "metadata size limit exceeded")
    _need(len(raw) + sum(x.nbytes + 4096 for x in arrays.values())
          + sum(Path(p).stat().st_size + 4096 for p in extras.values()) + 65536 <= MAX_FILE, "checkpoint too large")
    fd, name = tempfile.mkstemp(prefix=".nedo-checkpoint-", suffix=".tmp", dir=path.parent)
    tmp = Path(name)
    committed = False
    try:
        with os.fdopen(fd, "wb") as f:
            with zipfile.ZipFile(f, "w", compression=zipfile.ZIP_STORED) as z:
                z.writestr("checkpoint.json", raw)
                for key, a in arrays.items():
                    cancel()
                    with z.open(key + ".npy", "w", force_zip64=True) as dst:
                        np.lib.format.write_array(dst, a, version=(1, 0), allow_pickle=False)
                for key, p in extras.items():
                    cancel()
                    with z.open(key, "w", force_zip64=True) as dst, p.open("rb") as src:
                        shutil.copyfileobj(src, dst, 1 << 20)
            f.flush()
            os.fsync(f.fileno())
        size, sha256 = tmp.stat().st_size, _sha(tmp)
        _need(0 < size <= MAX_FILE, "checkpoint too large")
        cancel()
        if os.name == "nt":
            # Windows rename is atomic on a local volume and refuses an existing target.
            os.rename(tmp, path)
        else:
            os.link(tmp, path)
        committed = True
        return {"schema": SCHEMA, "file": str(path), "sha256": sha256, "size": size,
                "completed_frames": metadata["completed_frames"], "launch_nonce": metadata["segments"][-1][
                    "worker_receipt"]["launch_nonce"]}
    finally:
        if tmp.exists():
            # The temporary name is private to this writer; never delete a target.
            try:
                tmp.unlink()
            except OSError:
                if not committed:
                    raise


@dataclass(frozen=True)
class Restore:
    state: object
    frames: np.ndarray
    driver: dict
    reports: list[str]


class NativeCheckpoint:
    """Per-invocation trusted configuration and independent, restartable boundary."""
    def __init__(self, *, staged=None, source_sha256=None, target=None, scratch, identity, launch_nonce,
                 hardware_evidence, read_layout, seal_segment, capture, cancel):
        _need((staged is None) == (source_sha256 is None) and
              (staged is not None or target is not None) and (source_sha256 is None or _hash(source_sha256)),
              "expected a hash-pinned source and/or a fresh target")
        challenge(hardware_evidence, launch_nonce)
        _need(identity.get("hardware") == _stable_hardware(hardware_evidence) and
              all(_hash(identity.get(k)) for k in ("config_sha256", "code_manifest_sha256", "worker_sha256",
                                                   "input_manifest_sha256")),
              "unverified runtime identity")
        self.staged, self.parent_sha, self.target, self.scratch = staged, source_sha256, target, scratch
        self.identity, self.launch_nonce, self.capture = identity, launch_nonce, bool(capture)
        self.read_layout, self.seal_segment, self.cancel = read_layout, seal_segment, cancel
        self.old = None
        self.start = 0
        self.pause_result = None
        self.finish_boundary = None

    def prepare(self, *, job_id, num_frames, pause_after, fixed_baseline):
        _need(job_id == self.identity["job_id"] and _int(num_frames) and num_frames >= 2 and
              (pause_after is None or _int(pause_after) and 1 <= pause_after < num_frames) and
              (pause_after is None) == (self.target is None), "invalid job/cut for this checkpoint")
        self.num_frames = num_frames
        self.fixed = bool(fixed_baseline)
        if self.staged is None:
            return
        with self._archive() as z:
            _need(z.getinfo("checkpoint.json").file_size <= MAX_METADATA, "metadata size limit exceeded")
            m = _parsed(z.read("checkpoint.json"))
            _need(isinstance(m, dict) and set(m) == {
                "schema", "identity", "run", "boundary", "driver", "completed_frames", "state_frame",
                "iteration", "previous_velocity_present", "capture_frame_state", "fixed_baseline",
                "substeps", "iterations", "pre_roll_steps", "segments",
            } and m["schema"] == SCHEMA and m["identity"] == self.identity,
                  "job, manifest, code, device or runtime identity changed")
            start = m["completed_frames"]
            _need(_int(start) and 1 <= start < num_frames and (pause_after is None or start < pause_after)
                  and m["capture_frame_state"] is self.capture and m["fixed_baseline"] is self.fixed,
                  "wrong resume boundary, capture mode or fixed-baseline mode")
            expected = {"checkpoint.json"} | {k + ".npy" for k in ARRAYS} | set(self._reports(start))
            if self.fixed:
                expected.add("fixed_baseline.zip")
            _need(set(z.namelist()) == expected, "unexpected checkpoint member set")
            self.old, self.start = m, start
            recent = m["segments"] if isinstance(m["segments"], list) else []
            for s in recent:
                old_nonce = s.get("worker_receipt", {}).get("launch_nonce")
                _need(_nonce(old_nonce) and self.launch_nonce[:8] != old_nonce[:8], "reuse of a launch challenge")

    def _archive(self):
        z = zipfile.ZipFile(self.staged)
        try:
            infos = z.infolist()
            _need(1 <= len(infos) <= 131072 and len(set(z.namelist())) == len(infos)
                  and sum(x.file_size for x in infos) <= MAX_FILE
                  and all(not x.is_dir() and not (x.flag_bits & 1) and not stat.S_ISLNK(x.external_attr >> 16)
                          and x.compress_type == zipfile.ZIP_STORED for x in infos),
                  "unsafe/corrupt checkpoint archive")
        except BaseException:
            z.close()
            raise
        return z

    def _reports(self, end):
        return [f"frame_states/f{f:05d}.npz" for f in range(1, end + 1)] if self.capture else []

    def seed_baseline(self, frozen):
        """Retain only the checked prior mesh/order members in isolated worker scratch."""
        if not (self.old and self.fixed):
            return
        self.scratch.mkdir(parents=True, exist_ok=True)
        old = self.scratch / "previous-baseline.zip"
        with self._archive() as z:
            _extract(z, "fixed_baseline.zip", old, MAX_BASELINE)
        with zipfile.ZipFile(old) as z:
            infos = z.infolist()
            _need(0 < len(infos) <= 1024 and len(set(z.namelist())) == len(infos) and
                  sum(i.file_size for i in infos) <= 512_000_000 and
                  all(ORDER_FILE.fullmatch(i.filename) and not i.is_dir() for i in infos),
                  "unexpected earlier fixed-baseline closure")
            frozen.root.mkdir(parents=True, exist_ok=True)
            for info in infos:
                n = info.filename
                if n in frozen.source_names:
                    frozen.require(n)
                p = frozen.root / n
                if p.exists():
                    with z.open(info) as f:
                        _need(hashlib.file_digest(f, "sha256").hexdigest() == _sha(p), "previous baseline changed")
                else:
                    _extract(z, n, p, MAX_BASELINE)
                frozen.files[n] = p

    def bind(self, run, *, substeps, iterations, pre_roll_steps, slots):
        _need(all(_int(v) and v > 0 for v in (substeps, iterations)) and
              _int(pre_roll_steps) and pre_roll_steps >= 0, "invalid frozen solver budget")
        self.run, self.substeps, self.iters, self.pre = run, substeps, iterations, pre_roll_steps
        self.slots = _layout(slots)
        if self.old:
            o = self.old
            _need(o["run"] == run and o["substeps"] == substeps and o["iterations"] == iterations
                  and o["pre_roll_steps"] == pre_roll_steps, "input, build, mode or frozen budget changed")
            self._validate_segments(o["segments"], self.start)
            _need(o["segments"][-1]["boundary_layout_sha256"] == o["boundary"]["optimizer_layout_sha256"],
                  "checkpoint epoch/receipt mismatch")

    def _validate_segments(self, segments, cut):
        return _validate_segments(segments, identity=self.identity, slots=self.slots, num_frames=self.num_frames,
                                  pre=self.pre, substeps=self.substeps, iterations=self.iters, cut=cut)

    def boundary(self, solver, ordinary, perm):
        layout = self.read_layout(solver)
        _need(_layout(layout) == self.slots and _hash(layout.get("optimizer_layout_sha256")),
              "reconstructed optimizer layout differs")
        filtered = solver.detector.model
        h = hashlib.sha256()
        for tensor in (perm, solver.model.pinned, solver.model.faces, solver.model.edges,
                       filtered.vertex_triangle_filter, filtered.edge_edge_filter):
            a = _array(tensor)
            h.update(repr((a.dtype.str, a.shape)).encode("ascii"))
            if a.size:
                h.update(memoryview(a).cast("B"))
        material = solver.model.material
        return {**ordinary, "slot_order": self.slots[1], "slot_sizes": self.slots[2],
                "optimizer_layout_sha256": layout["optimizer_layout_sha256"], "contact_epoch_sha256": h.hexdigest(),
                "dat_radius": float(solver.dat.radius), "dat_gamma": float(solver.dat.gamma),
                "friction": float(material.friction), "cloth_friction": material.cloth_friction}

    def _expected_shapes(self, solver, end):
        return _shape(len(solver.model.rest), len(self.slots[1]), len(solver.model.faces), end,
                      _steps(0, end, self.pre, self.substeps) > 0)

    def _validate_state(self, arrays, solver, end, perm, state_frame, iteration, previous):
        specs = self._expected_shapes(solver, end)
        _need(set(arrays) == ARRAYS and _int(state_frame) and state_frame == (end - 1) * self.substeps
              and _int(iteration) and iteration == 0 and type(previous) is bool
              and previous == bool(specs["previous_velocity"][1][0]), "invalid frame-bound solver state")
        for k, (dt, shape) in specs.items():
            a = arrays[k]
            _need(a.shape == shape and a.dtype.str == dt and np.isfinite(a).all(), "invalid " + k)
        n = len(solver.model.rest)
        p = arrays["perm"]
        _need(_bytes_equal(p, _array(perm)) and np.array_equal(np.sort(p), np.arange(n)) and
              _bytes_equal(arrays["positions"][np.argsort(p)], arrays["frames"][-1]),
              "position/ordering does not match completed output")
        d = arrays["dat_fractions"]
        _need(np.all((0 <= d) & (d <= 1)), "DAT fractions outside [0,1]")

    def _validate_driver(self, driver, end):
        want_pre = float(self.run["solver"].get("pre_roll_seconds", 0.6)) > 0.0
        stride = max(1, self.num_frames // 10)
        _need(isinstance(driver, dict) and {"diagnostics", "pre_roll", "monitor", "pre_roll_done"} <= driver.keys()
              and isinstance(driver["diagnostics"], list) and
              [r.get("anim_frame") for r in driver["diagnostics"]] == [f for f in range(end) if f % stride == 0]
              and isinstance(driver["pre_roll"], dict) and driver["pre_roll"].get("pre_roll_steps") == self.pre
              and driver["pre_roll_done"] is want_pre
              and isinstance(driver["monitor"], dict) is bool(self.run["solver"].get("cage_diagnostics", False)),
              "invalid diagnostic timeline or pre-roll state")

    def restore(self, solver, boundary, perm, outbox):
        import torch

        o = self.old
        _need(o is not None and o["boundary"] == boundary, "bound epoch, pin release, contact filters or ordering changed")
        with self._archive() as z:
            a = {k: _read_array(z, k, v) for k, v in self._expected_shapes(solver, self.start).items()}
            self._validate_state(a, solver, self.start, perm, o["state_frame"], o["iteration"],
                                 o["previous_velocity_present"])
            driver = o["driver"]
            self._validate_driver(driver, self.start)
            history = solver.runtime.state.History(*(torch.from_numpy(a[k]) for k in
                                                    ("last_gradient", "last_update", "log_scale")))
            state = solver.runtime.state.State(
                positions=torch.from_numpy(a["positions"]), velocity=torch.from_numpy(a["velocity"]),
                previous_velocity=(torch.from_numpy(a["previous_velocity"]) if o["previous_velocity_present"] else None),
                history=history, frame=o["state_frame"], iteration=o["iteration"],
            )
            with torch.no_grad():
                solver.dat._fractions.copy_(torch.from_numpy(a["dat_fractions"]))
                solver.model.dm_inverse.copy_(torch.from_numpy(a["dm_inverse"]))
            reports = self._reports(self.start)
            if reports:
                (outbox / "frame_states").mkdir(exist_ok=False)
                for name in reports:
                    self.cancel()
                    _need(PREVIEW_STATE.fullmatch(name) is not None, "bad frame sidecar name")
                    _extract(z, name, outbox / name, 4 << 20)
        return Restore(state, a["frames"], driver, reports)

    def _capture_segment(self, end, boundary):
        self.cancel()
        expected = _steps(self.start, end, self.pre, self.substeps)
        receipt = self.seal_segment(expected, self.slots)
        _need(receipt.get("launch_nonce") == self.launch_nonce, "live worker nonce changed")
        segment = {"from_completed_frame": self.start, "through_completed_frame": end,
                   "parent_checkpoint_sha256": self.parent_sha,
                   "boundary_layout_sha256": boundary["optimizer_layout_sha256"], "worker_receipt": receipt}
        prior = self.old["segments"] if self.old else []
        segments = [*prior, segment]
        self._validate_segments(segments, end)
        return segments

    def pause(self, solver, state, boundary, perm, frames, driver, end, outbox, reports):
        self.cancel()
        _need(self.target is not None and 1 <= end < self.num_frames and
              reports == self._reports(end) and state.history is not None
              and all(getattr(state, k, None) is None for k in
                      ("candidate", "inertial", "collision_snapshot", "body_contact")), "not a complete native frame boundary")
        previous = state.previous_velocity is not None
        arrays = dict(positions=_array(state.positions), velocity=_array(state.velocity),
                      previous_velocity=_array(state.previous_velocity) if previous else np.empty(0, "<f4"),
                      last_gradient=_array(state.history.last_gradient), last_update=_array(state.history.last_update),
                      log_scale=_array(state.history.log_scale), dat_fractions=_array(solver.dat._fractions),
                      dm_inverse=_array(solver.model.dm_inverse), perm=_array(perm), frames=_array(frames[:end]))
        self._validate_state(arrays, solver, end, perm, state.frame, state.iteration, previous)
        self._validate_driver(driver, end)
        segments = self._capture_segment(end, boundary)
        extras = {k: outbox / k for k in reports}
        if self.fixed:
            extras["fixed_baseline.zip"] = outbox / "fixed_baseline.zip"
        self.pause_result = _write(self.target, {
            "schema": SCHEMA, "identity": self.identity, "run": self.run, "boundary": boundary, "driver": driver,
            "completed_frames": end, "state_frame": state.frame, "iteration": state.iteration,
            "previous_velocity_present": previous, "capture_frame_state": self.capture,
            "fixed_baseline": self.fixed, "substeps": self.substeps, "iterations": self.iters,
            "pre_roll_steps": self.pre, "segments": segments,
        }, arrays, extras, self.cancel)
        return self.pause_result

    def complete(self, boundary):
        _need(self.old is not None and self.target is None and isinstance(boundary, dict), "not a final resume segment")
        segments = self._capture_segment(self.num_frames, boundary)
        latest = segments[-1]["worker_receipt"]
        epochs = [e for s in segments for e in s["worker_receipt"]["epochs"]]
        history = []
        first_epoch = 0
        for s in segments:
            r = s["worker_receipt"]
            end_epoch = first_epoch + r["epoch_count"]
            history.append({
                "completed_frame_range": [s["from_completed_frame"], s["through_completed_frame"]],
                "epoch_slice": [first_epoch, end_epoch], "launch_nonce": r["launch_nonce"],
                "hardware_evidence": r["hardware_evidence"], "substeps": r["substeps"], "iterations": r["iterations"],
                "parent_checkpoint_sha256": s["parent_checkpoint_sha256"],
                "boundary_layout_sha256": s["boundary_layout_sha256"],
            })
            first_epoch = end_epoch
        return {**latest, "status": "complete", "epochs": epochs, "epoch_count": len(epochs),
                "substeps": sum(h["substeps"] for h in history), "iterations": sum(h["iterations"] for h in history),
                "bind_s": sum(s["worker_receipt"]["bind_s"] for s in segments),
                "checkpoint_resume": {"schema": SCHEMA, "source_sha256": self.parent_sha,
                                      "restored_completed_frames": self.start, "segments": history}}

