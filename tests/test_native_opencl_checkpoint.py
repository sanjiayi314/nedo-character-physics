# SPDX-License-Identifier: Apache-2.0
"""Native checkpoint admission, transport and real CPU-physics parity controls.

The GPU bridge, hardware proof and physical accounting here are deliberately
stubbed. Optional pinned dependencies run the actual CPU frame solver;
no OpenCL driver, CUDA, or Blender is initialized by these tests.
"""
from __future__ import annotations

from types import ModuleType, SimpleNamespace
import hashlib
import json
import os
from pathlib import Path
import sys
import zipfile

import numpy as np
import pytest

from nedo_hybrid import native_checkpoint as checkpoint
from nedo_hybrid.manifest import load_job_npz, save_job_npz, verify_manifest, write_manifest
from test_native_opencl_worker import ROOT, SOURCE, _load_module
from test_worker_normalization_modes import _write_job


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def mock_evidence(nonce):
    a = {"pci": "0000:01:00.0", "vendor": "1002", "device": "73ef", "revision": "test",
         "subsystem": "test", "display_driver": "test (not independently verified)"}
    d = {"pci": a["pci"], "board": checkpoint.DEVICE, "name": "gfx1032", "vendor_id": "0x1002",
         "device_type": "0x4", "driver": "mock", "opencl": "mock"}
    return {"adapter": a, "device": d,
            "challenge_words": [hex(x) for j in range(4) for x in (0, 0x32800000, 0x400, int(nonce[:8], 16) ^ (j + 5))]}


def test_atomic_checkpoint_no_clobber_or_cancel(tmp_path):
    dest = tmp_path / "one.npz"
    m = {"completed_frames": 2, "segments": [{"worker_receipt": {"launch_nonce": "23" * 32}}]}
    a = {"positions": np.arange(12, dtype="<f4").reshape(4, 3)}
    good = checkpoint._write(dest, m, a, {}, lambda: None)
    data = dest.read_bytes()
    assert good["sha256"] == sha(dest) and good["size"] == len(data)
    with pytest.raises(FileExistsError):
        checkpoint._write(dest, m, {"positions": -a["positions"]}, {}, lambda: None)
    assert dest.read_bytes() == data
    with zipfile.ZipFile(dest) as z:
        assert checkpoint._read_array(z, "positions", ("<f4", (4, 3))).tobytes() == a["positions"].tobytes()
        with pytest.raises(ValueError, match="dtype/shape"):
            checkpoint._read_array(z, "positions", ("<f4", (3, 4)))
    aborted = tmp_path / "aborted.npz"
    with pytest.raises(RuntimeError, match="cancel"):
        checkpoint._write(aborted, m, a, {}, lambda: (_ for _ in ()).throw(RuntimeError("cancel")))
    assert not aborted.exists() and list(tmp_path.iterdir()) == [dest]


@pytest.mark.parametrize("bad", ["phases", "source-sha", "no-ready", "overwrite", "nested", "paired-options"])
@pytest.mark.skipif(os.name != "nt", reason="Native CLI path/host grammar is Windows-only")
def test_cli_checkpoint_options_fail_before_opencl(tmp_path, monkeypatch, capsys, bad):
    w = _load_module(SOURCE, "_checkpoint_preflight_worker", monkeypatch)
    config = {"config_sha256": "b1" * 32, "code_manifest_sha256": "b2" * 32}
    monkeypatch.setattr(w, "config", lambda p: config)
    monkeypatch.setattr(w, "proof", lambda *a: pytest.fail("Rejected checkpoint started hardware"))
    inp, out, saved = tmp_path / "job", tmp_path / "out", tmp_path / "old.npz"
    out.mkdir()
    _write_job(inp, "dual_domain")
    if bad == "no-ready":
        (inp / "ready.flag").unlink(missing_ok=True)
    else:
        (inp / "ready.flag").write_text("job\n", encoding="utf-8")
    saved.write_bytes(b"immutable bad source")
    expected = saved.read_bytes()
    job_args = ["--config", str(tmp_path / "does-not-exist.json"), "--job-dir", str(inp), "--outbox-dir", str(out),
                "--launch-nonce", "d1" * 32, "--expect-config-sha256", config["config_sha256"]]
    if bad == "phases":
        args = job_args[:2] + ["--validate-config", "--pause-after", "2"]
    elif bad == "source-sha":
        args = job_args + ["--resume-checkpoint", str(saved), "--expect-checkpoint-sha256", "f1" * 32]
    elif bad == "paired-options":
        args = job_args + ["--pause-after", "2"]
    else:
        dest = {"overwrite": saved, "nested": out / "new.npz"}.get(bad, tmp_path / "new.npz")
        args = job_args + ["--pause-after", "2", "--checkpoint-out", str(dest)]
    monkeypatch.setattr(sys, "argv", [str(SOURCE), *args])
    assert w.main() == 2
    expected_message = {"phases": "Unexpected option", "source-sha": "trusted digest", "no-ready": "ready.flag",
                        "overwrite": "already exists", "nested": "outside the inbox", "paired-options": "requires"}
    data = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert expected_message[bad] in data["error"]
    assert saved.read_bytes() == expected
    assert not (out / "manifest.json").exists() and not list(out.glob("*.pc2"))


def _fake_worker(tmp_path, monkeypatch, capsys):
    from nedo_hybrid import cpu_reference

    w = _load_module(SOURCE, "_checkpoint_actual_cpu_worker", monkeypatch)
    layer = ModuleType("solver_bridge")
    layer.__file__ = str(ROOT / "amd_opencl" / "runtime" / "resident_host" / "solver_bridge.py")
    host = {"role": "TEST ONLY: actual CPU arithmetic, mocked device proof and dispatch", "warp_devices": ["cpu"]}
    live = {}
    calls = []
    cfg = {"config_sha256": "ec" * 32, "code_manifest_sha256": "a9" * 32,
           "weights": Path(os.environ["NEDO_CPU_WEIGHTS"]), "upstream_root": Path(os.environ["NEDO_CPU_ROOT"]),
           "lut_dir": tmp_path}
    monkeypatch.setattr(w, "config", lambda path: cfg.copy())

    def proof(cfg, nonce):
        ev = mock_evidence(nonce)
        calls.append(nonce)
        live["ev"] = ev
        return ev["device"], ev

    monkeypatch.setattr(w, "proof", proof)
    monkeypatch.setattr(w, "host", lambda *_: host.copy())
    monkeypatch.setattr(w, "modules", lambda: [])

    class OptSpec:
        @staticmethod
        def from_cpu_optimizer(o, pins, cap):
            return o

    class FakeBridge:
        supported_normalization_modes = frozenset(("per_cage", "dual_domain", "unified"))
        backend_name = checkpoint.BACKEND

        def __init__(self, _path, *, adapter, cancel_check):
            self.device, self.cancel = adapter, cancel_check
            self.substeps, self.closed, self.epochs, self.previous = 0, False, [], None

        def identity(self):
            return {"backend": self.backend_name, "device_bound_from_verified_context": self.substeps > 0,
                    "fallback": False, "no_fallback": True, "nvidia_cuda_toolkit_used_by_opencl": False}

        @staticmethod
        def _normalization_record(s, spec):
            domains = spec.optimizer.domains
            b = hashlib.sha256()
            for ix, graph, _ in domains:
                for t in (ix, graph.row_ptr, graph.neighbors):
                    v = t.contiguous().numpy()
                    b.update(len(v).to_bytes(8, "little"))
                    b.update(v.tobytes())
            return {"normalization_mode": s.normalization_mode, "optimizer_domain_order": list(s.domain_order),
                    "optimizer_domain_sizes": [len(ii) for ii, *_ in domains], "optimizer_layout_sha256": b.hexdigest()}

        def account(self, s):
            self.cancel()
            if s is not self.previous:
                self.previous = s
                rec = self._normalization_record(s, SimpleNamespace(optimizer=s.optimizer))
                self.epochs.append({**rec, "steps": [], "backend": self.backend_name, "cpu_fallback": False})
            self.epochs[-1]["steps"].append({"iterations": s.config.iterations})
            self.substeps += 1

        def metrics(self):
            out = []
            for epoch in self.epochs:
                count = len(epoch["steps"])
                it = sum(x["iterations"] for x in epoch["steps"])
                d = {"schema": "nedo-opencl-queue-arena-1", "adapter": self.device, "inner_transfer": 0,
                     "inner_wait": 0, "cpu_fallback": False, "process_opencl_runtime": "System32 OpenCL ICD",
                     "inner_dispatch_count": it, "physical_dispatches": {"TEST_ONLY": it},
                     "actual_operations": {"dispatch": it}}
                out.append({**epoch, "solved_substeps": count, "iterations": it, "optimizer_accepted": it,
                            "optimizer_calls": it, "device": d})
            return {**self.identity(), **{k:out[-1][k] for k in ("normalization_mode","optimizer_domain_order",
                    "optimizer_domain_sizes")}, "epochs": out, "epoch_count": len(out), "substeps": self.substeps,
                    "bind_s": 0., "iterations": sum(e["iterations"] for e in out)}

        def close(self):
            self.closed = True

    layer.OptSpec, layer.OpenCLBridge = OptSpec, FakeBridge
    monkeypatch.setitem(sys.modules, "solver_bridge", layer)
    original_step = cpu_reference.CpuReferenceSolver.step

    def actual_cpu_step(solver, state, control, **kw):
        bridge, solver._resident_backend = solver._resident_backend, None
        try:
            value = original_step(solver, state, control, **kw)
        finally:
            solver._resident_backend = bridge
        if bridge is not None:
            bridge.account(solver)
        return value

    monkeypatch.setattr(cpu_reference.CpuReferenceSolver, "step", actual_cpu_step)

    def call(inp, output_leaf, nonce_byte, *options):
        out = tmp_path / output_leaf
        out.mkdir()
        args = [str(SOURCE), "--config", str(tmp_path / "stub-config.json"), "--job-dir", str(inp),
                "--outbox-dir", str(out), "--launch-nonce", nonce_byte * 32,
                "--expect-config-sha256", cfg["config_sha256"], "--experimental-normalization-modes",
                "--acceptance-frame-state", *(str(x) for x in options)]
        monkeypatch.setattr(sys, "argv", args)
        code = w.main()
        output = capsys.readouterr().out
        data = next((json.loads(l) for l in reversed(output.splitlines()) if l.startswith('{"schema"')), {})
        return out, code, data

    return SimpleNamespace(call=call, calls=calls, live=live)


@pytest.mark.skipif(os.name != "nt" or not all(os.getenv(k) for k in ("NEDO_CPU_ROOT", "NEDO_CPU_WEIGHTS")),
                    reason="Requires the trusted Windows CPU checkout and real weights (no GPU).")
@pytest.mark.parametrize("mode,first_cut,preroll,second_cut", [
    ("per_cage", 2, 0.04, 3), ("dual_domain", 2, 0., None), ("unified", 1, 0., None),
])
def test_trained_cpu_reference_plus_mock_native_cli_pause_resume(
        tmp_path, monkeypatch, capsys, mode, first_cut, preroll, second_cut):
    inp = tmp_path / "main" / "job"
    _write_job(inp, mode)
    cfg, arrays = load_job_npz(inp / "job.npz")
    cfg["solver"].update(pre_roll_seconds=preroll, fixed_baseline=True, cage_diagnostics=True,
                         relative_damping=True, soft_damping=0.2)
    save_job_npz(inp / "job.npz", arrays, cfg)
    write_manifest(inp, ["job.npz"], job_id=inp.name, version=1)
    (inp / "ready.flag").write_text("job\n", encoding="utf-8")
    w = _fake_worker(tmp_path, monkeypatch, capsys)
    first, second = tmp_path / "cut.npz", tmp_path / "cut-next.npz"

    out, code, result = w.call(inp, "pauseA", "11", "--pause-after", first_cut, "--checkpoint-out", first)
    assert code == 0, result
    assert result["status"] == "paused" and result["checkpoint"]["sha256"] == sha(first)
    assert {x.name for x in out.iterdir()} == {"status.json"}
    m = json.loads((out/"status.json").read_bytes())
    assert m["stage"] == "paused" and m["frame"] == first_cut
    ini = first.read_bytes()
    with zipfile.ZipFile(first) as z:
        meta = json.loads(z.read("checkpoint.json"))
        s = meta["segments"][0]["worker_receipt"]
        assert s["resident_dispatched"] is bool((first_cut - 1) or preroll)
        assert "dat_fractions.npy" in z.namelist() and "dm_inverse.npy" in z.namelist()
        assert f"frame_states/f{first_cut:05d}.npz" in z.namelist()
        assert not any(n.endswith((".pt", ".pkl", ".pc2")) for n in z.namelist())

    options = ("--resume-checkpoint", first, "--expect-checkpoint-sha256", sha(first))
    old_probes = list(w.calls)
    for leaf, nonce, altered in (
        ("sameNonce", "11", options),
        ("mismatchedSha", "12", (*options[:-1], "de"*32)),
    ):
        out, code, result = w.call(inp, leaf, nonce, *altered)
        assert code == 2 and not list(out.glob("*.pc2")) and not (out / "done.flag").exists()
        assert first.read_bytes() == ini
    assert w.calls == old_probes  # Invalid inputs never reached even the mock challenge.

    if mode == "dual_domain":
        # A trusted outer digest alone is not the entire protocol: deliberately
        # repin semantically invalid copies and exercise the actual CLI checks.
        for i, kind in enumerate(("device", "layout", "transfer", "dat"), 1):
            mutant = tmp_path / f"repinned-{kind}.npz"
            with zipfile.ZipFile(first) as src, zipfile.ZipFile(mutant, "w") as dst:
                for name in src.namelist():
                    data = src.read(name)
                    if name == "checkpoint.json" and kind != "dat":
                        j = json.loads(data)
                        if kind == "device":
                            j["identity"]["hardware"]["adapter"]["display_driver"] = "unqualified"
                        elif kind == "layout":
                            j["boundary"]["contact_epoch_sha256"] = "ee" * 32
                        else:
                            j["segments"][0]["worker_receipt"]["epochs"][0]["device"]["inner_transfer"] = 1
                        data = json.dumps(j).encode()
                    if name == "dat_fractions.npy" and kind == "dat":
                        import io
                        a = np.load(io.BytesIO(data), allow_pickle=False)
                        a[0] = 1.75
                        stream = io.BytesIO()
                        np.save(stream, a, allow_pickle=False)
                        data = stream.getvalue()
                    dst.writestr(name, data)
            out, code, result = w.call(inp, f"invalid-{kind}", f"f{i}",
                                       "--resume-checkpoint", mutant, "--expect-checkpoint-sha256", sha(mutant))
            assert code == 2 and {x.name for x in out.iterdir()} == {"status.json"}, result
            assert {"device": "identity changed", "layout": "ordering changed",
                    "transfer": "resident epoch", "dat": "DAT fractions"}[kind] in result["error"]
            assert first.read_bytes() == ini
        # One fixed byte of input changes under a newly written, valid manifest.
        # The same UUID is not a sufficient resume identity.
        altered = tmp_path / "altered" / inp.name
        altered.mkdir(parents=True)
        changed = {**arrays, "cloth_0_frames": arrays["cloth_0_frames"].copy()}
        changed["cloth_0_frames"][1, 0, 0] += .01
        save_job_npz(altered / "job.npz", changed, cfg)
        write_manifest(altered, ["job.npz"], job_id=altered.name, version=1)
        (altered / "ready.flag").write_text("job\n", encoding="utf-8")
        probe_count = len(w.calls)
        out, code, result = w.call(altered, "changed-input", "ae", *options)
        assert code == 2 and "does not bind this job" in result["error"] and not list(out.glob("*.pc2"))
        assert len(w.calls) == probe_count

    if second_cut is not None:
        out, code, result = w.call(inp, "pauseB", "22", *options, "--pause-after", second_cut, "--checkpoint-out", second)
        assert code == 0, result
        assert {x.name for x in out.iterdir()} == {"status.json"}
        assert result["checkpoint"]["sha256"] == sha(second)
        options = ("--resume-checkpoint", second, "--expect-checkpoint-sha256", sha(second))

    out, code, result = w.call(inp, "resumed", "33", *options)
    assert code == 0, result
    cont, code, result = w.call(inp, "continuous", "44")
    assert code == 0, result
    assert verify_manifest(out)["job_id"] == verify_manifest(cont)["job_id"] == inp.name
    assert first.read_bytes() == ini and (second.is_file() == (second_cut is not None))
    a = json.loads((out/"amd_opencl_receipt.json").read_bytes())
    b = json.loads((cont/"amd_opencl_receipt.json").read_bytes())
    assert (a["iterations"], a["substeps"]) == (b["iterations"], b["substeps"])
    assert a["launch_nonce"] == "33" * 32 and a["normalization_mode"] == mode
    rs = a["checkpoint_resume"]
    assert rs["restored_completed_frames"] == (second_cut or first_cut)
    assert len(rs["segments"]) == (3 if second_cut is not None else 2)
    assert rs["source_sha256"] == sha(second if second_cut else first)
    assert len(set(x["launch_nonce"] for x in rs["segments"])) == len(rs["segments"])
    for leaf in ("cloth_0.pc2", "cloth_1.pc2", "soft_0_body.pc2", "soft_7_body.pc2",
                 *(f"frame_states/f{i:05d}.npz" for i in range(1, 5))):
        assert (out / leaf).read_bytes() == (cont / leaf).read_bytes(), leaf
    with zipfile.ZipFile(out / "fixed_baseline.zip") as z, zipfile.ZipFile(cont / "fixed_baseline.zip") as c:
        assert set(z.namelist()) == set(c.namelist())
        assert all(z.read(k) == c.read(k) for k in z.namelist())
    d, e = [json.loads((p/"metrics.json").read_bytes()) for p in (out,cont)]
    for k in ("diagnostics", "final_diagnostics", "pre_roll", "pin_release_frames", "optimizer_domain_order"):
        assert d[k] == e[k]

