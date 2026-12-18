# SPDX-License-Identifier: Apache-2.0
"""CPU-host mode routing and manifest/receipt/checkpoint admission, without a GPU."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from nedo_hybrid import runner
from nedo_hybrid.manifest import load_job_npz, save_job_npz, verify_manifest, write_manifest

from test_staged_pin_release import _build_two_cloth_job


@pytest.mark.parametrize(
    ("requested", "cpu", "cages", "opt_in", "effective"),
    [
        (None, False, 2, False, "dual_domain"),
        ("unified", False, 2, False, "unified"),
        (None, True, 0, False, "per_cage"),
        ("dual_domain", True, 1, False, "per_cage"),
        (None, True, 1, True, "per_cage"),
        (None, True, 2, True, None),  # An omitted setting does not opt in.
        ("dual_domain", True, 2, False, None),
        ("unified", True, 0, False, None),
        ("per_cage", True, 2, False, "per_cage"),
        ("dual_domain", True, 0, True, "dual_domain"),
        ("dual_domain", True, 2, True, "dual_domain"),
        ("unified", True, 2, True, "unified"),
    ],
)
def test_select_mode_without_rewriting_job(requested, cpu, cages, opt_in, effective):
    config = {} if requested is None else {"normalization_mode": requested}
    original = config.copy()
    args = dict(cpu_host=cpu, cage_count=cages, experimental_modes=opt_in)
    if effective is None:
        with pytest.raises(ValueError, match="CPU comparison requires per_cage"):
            runner._select_normalization_mode(config, **args)
    else:
        selection = runner._select_normalization_mode(config, **args)
        assert selection.metadata() == {
            "normalization_mode_requested": requested,
            "normalization_mode": effective,
        }
    assert config == original


@pytest.mark.parametrize("impostor", [None, False, {}, "DUAL_DOMAIN", "join", 1])
def test_explicit_unknown_mode_is_not_a_default(impostor):
    with pytest.raises(ValueError, match="normalization_mode must be"):
        runner._select_normalization_mode(
            {"normalization_mode": impostor}, cpu_host=True, cage_count=0, experimental_modes=True
        )


def _write_job(inbox: Path, mode: str, *, two_cages: bool = True):
    _build_two_cloth_job(inbox, job_id=inbox.name, release_frames=(2, 3),
                         num_frames=4, substeps=1)
    cfg, arrays = load_job_npz(inbox / "job.npz")
    # A signed job cannot grant itself the trusted caller's experimental switch.
    cfg["solver"].update(normalization_mode=mode, experimental_normalization_modes=True)
    if two_cages:
        # Preserve a non-consecutive cage ID and separate the two cages vertically.
        shift = np.array([0.0, -0.50, 0.0], dtype=np.float32)
        for name, a in list(arrays.items()):
            if name.startswith("soft_0_"):
                arrays[name.replace("soft_0_", "soft_7_", 1)] = (
                    a + shift if name in {"soft_0_cage_rest", "soft_0_target_frames"} else a.copy()
                )
        cfg["softs"].append({**cfg["softs"][0], "index": 7, "cage_name": "Soft_H",
                             "output_pc2": "soft_7_body.pc2"})
    save_job_npz(inbox / "job.npz", arrays, cfg)
    write_manifest(inbox, ["job.npz"], job_id=inbox.name, version=1)


@pytest.mark.parametrize("branch", ["flag_missing", "capability_missing", "receipt_empty",
                                   "receipt_wrong_mode", "receipt_wrong_slots", "receipt_wrong_sizes",
                                   "dual_domain", "unified"])
def test_experimental_native_receipt_gates_pc2_and_commit(tmp_path, monkeypatch, branch):
    mode = "unified" if branch == "unified" else "dual_domain"
    inp = tmp_path / "modes"
    _write_job(inp, mode)
    out = tmp_path / "output"
    weights = tmp_path / "fake.pt"
    weights.write_bytes(b"TEST ONLY: no runtime imports and no hardware.")
    calls = []
    slots = {}
    backend = (object() if branch == "capability_missing"
               else SimpleNamespace(supported_normalization_modes=frozenset({"dual_domain", "unified", "per_cage"})))

    def fake_solve(config, body_frames, body_faces, cloths, softs, nc, nt,
                   *args, normalization, resident_backend, **kwargs):
        assert normalization.requested == normalization.effective == config["solver"]["normalization_mode"]
        assert normalization.requested == mode and resident_backend is backend
        assert tuple(s.index for s in softs) == (0, 7)
        assert nc > 0 and nt > 0
        calls.append("solve")
        slots.update(optimizer_domain_order=["unified"] if mode == "unified" else ["cloth", "tet"],
                     optimizer_domain_sizes=[nc + nt] if mode == "unified" else [nc, nt])
        return np.zeros((len(body_frames), nc + nt, 3), np.float32), {**normalization.metadata(), **slots}

    def attestation():
        calls.append("receipt")
        fields = {"normalization_mode": mode, **slots}
        if branch == "receipt_empty":
            return {}
        if branch == "receipt_wrong_mode":
            fields["normalization_mode"] = "per_cage"
        if branch == "receipt_wrong_slots":
            fields["optimizer_domain_order"] = ["tet", "cloth"]
        if branch == "receipt_wrong_sizes":
            n, t = slots["optimizer_domain_sizes"]
            fields["optimizer_domain_sizes"] = [n + 1, t - 1]  # Correct total but wrong ownership.
        return fields

    monkeypatch.setattr(runner, "_run_neural_solve", fake_solve)
    monkeypatch.setenv("NEDO_EXPERIMENTAL_NORMALIZATION_MODES", "1")

    def run():
        return runner.run_job_dir(
            inp, out, weights, experimental_cpu_checkout=tmp_path, resident_backend=backend,
            execution_receipt=attestation, experimental_normalization_modes=branch != "flag_missing",
        )

    if branch not in {"dual_domain", "unified"}:
        with pytest.raises(ValueError, match="per_cage|advertised|attest|receipt"):
            run()
        assert not any(out.glob("*.pc2"))
        assert not any((out / n).exists() for n in ("done.flag", "manifest.json", "amd_opencl_receipt.json"))
        assert json.loads((out / "status.json").read_text())["state"] == "failed"
        assert calls == ([] if branch in {"flag_missing", "capability_missing"} else ["solve", "receipt"])
        return
    result = run()
    assert result["state"] == "done"
    assert calls == ["solve", "receipt"]
    verify_manifest(out)
    for name in ("run_identity.json", "metrics.json", "amd_opencl_receipt.json"):
        observed = json.loads((out / name).read_text())
        assert observed["normalization_mode"] == mode
        if name != "amd_opencl_receipt.json":
            assert observed["normalization_mode_requested"] == mode
    assert (out / "done.flag").is_file()


@pytest.mark.skipif(not all(os.getenv(k) for k in ("NEDO_CPU_ROOT", "NEDO_CPU_WEIGHTS")),
                    reason="Requires a trusted CPU upstream checkout and real weights.")
@pytest.mark.parametrize("mode", ["dual_domain", "unified"])
def test_real_two_cage_cpu_resume_locks_requested_mode(tmp_path, mode):
    import torch
    inp = tmp_path / "input" / "modes"
    other = tmp_path / "other" / "modes"
    _write_job(inp, mode)
    _write_job(other, "unified" if mode == "dual_domain" else "dual_domain")
    weights = Path(os.environ["NEDO_CPU_WEIGHTS"])
    root = Path(os.environ["NEDO_CPU_ROOT"])
    resume = tmp_path / "resumed"
    cont = tmp_path / "continuous"
    ckpt = tmp_path / "checkpoints"

    def run(job, out, **kwargs):
        return runner.run_job_dir(job, out, weights, experimental_cpu_checkout=root,
                                  experimental_normalization_modes=True, **kwargs)

    assert run(inp, resume, checkpoint_dir=ckpt, pause_after=2)["state"] == "paused"
    state_path = ckpt / "modes_state.pt"
    old = state_path.read_bytes()
    data = torch.load(state_path, map_location="cpu", weights_only=True)
    expected_slots = ["cloth", "tet"] if mode == "dual_domain" else ["unified"]
    assert data["metadata"]["normalization_mode"] == data["metadata"]["normalization_mode_requested"] == mode
    assert data["metadata"]["optimizer_domain_order"] == expected_slots
    with pytest.raises(ValueError, match=r"Incompatible checkpoint.*normalization_mode"):
        run(other, tmp_path / "bad_mode", checkpoint_dir=ckpt)
    assert state_path.read_bytes() == old and not (tmp_path / "bad_mode" / "done.flag").exists()

    assert run(inp, resume, checkpoint_dir=ckpt)["state"] == "done"
    assert run(inp, cont)["state"] == "done"
    verify_manifest(resume)
    verify_manifest(cont)
    m = json.loads((resume / "metrics.json").read_text())
    assert m["normalization_mode"] == m["normalization_mode_requested"] == mode
    assert m["optimizer_domain_order"] == expected_slots
    model = m["model"]
    sizes = [model["num_cloth_verts"], model["num_tet_verts"]]
    assert m["optimizer_domain_sizes"] == (sizes if mode == "dual_domain" else [sum(sizes)])
    assert len(m["outputs"]) == 4
    for n in m["outputs"]:
        assert (resume / n).read_bytes() == (cont / n).read_bytes()


def test_legacy_run_identity_is_not_extended_by_reporting_fields(tmp_path, monkeypatch):
    inp = tmp_path / "legacy"
    out = tmp_path / "legacy_out"
    _write_job(inp, "dual_domain", two_cages=False)
    weights = tmp_path / "fake.pt"
    weights.write_bytes(b"TEST ONLY")
    calls = []

    def fake_solve(config, body_frames, body_faces, cloths, softs, nc, nt,
                   *args, normalization, run_info, **kwargs):
        identity = runner.baseline.run_identity(
            config, inp / "job.npz", weights, runner.baseline.geometry_digest(cloths, softs)
        )
        identity["mode"] = "cpu_nedo_experimental"
        assert runner.baseline.signature(run_info) == runner.baseline.signature(identity)
        assert run_info == identity
        assert normalization.requested == "dual_domain"
        assert normalization.effective == "per_cage"
        calls.append(True)
        return np.zeros((len(body_frames), nc + nt, 3), np.float32), normalization.metadata()

    monkeypatch.setattr(runner, "_run_neural_solve", fake_solve)
    result = runner.run_job_dir(inp, out, weights, experimental_cpu_checkout=tmp_path)
    assert calls and result["state"] == "done"
    assert "normalization_mode_requested" not in json.loads((out / "run_identity.json").read_text())
    assert result["metrics"]["normalization_mode"] == "per_cage"
    assert result["metrics"]["normalization_mode_requested"] == "dual_domain"


@pytest.mark.skipif(not all(os.getenv(k) for k in ("NEDO_CPU_ROOT", "NEDO_CPU_WEIGHTS")),
                    reason="Requires a trusted CPU upstream checkout and real weights.")
def test_legacy_checkpoint_schema_cross_runner_with_fixed_implementation_identity(tmp_path, monkeypatch):
    """Separate schema compatibility from intentionally rejected cross-build state."""
    import subprocess
    import sys
    import types

    import torch

    project = Path(__file__).resolve().parents[1]
    old_source = subprocess.run(
        ["git", "show", "3b8f8123b03b3edbdc296faebd9faaa5c3e2e1df:nedo_hybrid/runner.py"],
        cwd=project, check=True, capture_output=True,
    ).stdout
    legacy = types.ModuleType("nedo_hybrid._old_runner_checkpoint_control")
    legacy.__package__ = "nedo_hybrid"
    legacy.__file__ = runner.__file__
    monkeypatch.setitem(sys.modules, legacy.__name__, legacy)
    exec(compile(old_source, "legacy_runner_control.py", "exec"), legacy.__dict__)

    inp = tmp_path / "legacy"
    out = tmp_path / "legacy_out"
    cont = tmp_path / "continuous"
    ckpt = tmp_path / "checkpoints"
    _write_job(inp, "dual_domain", two_cages=False)
    kwargs = dict(weights_path=Path(os.environ["NEDO_CPU_WEIGHTS"]),
                  experimental_cpu_checkout=Path(os.environ["NEDO_CPU_ROOT"]))
    impl = runner.baseline.implementation_digest()
    with monkeypatch.context() as frozen:
        frozen.setattr(runner.baseline, "implementation_digest", lambda: impl)
        assert legacy.run_job_dir(inp, out, checkpoint_dir=ckpt, pause_after=2, **kwargs)["state"] == "paused"
        identity = (out / "run_identity.json").read_bytes()
        path = ckpt / "legacy_state.pt"
        previous = path.read_bytes()
        meta = torch.load(path, map_location="cpu", weights_only=True)["metadata"]
        assert set(meta).isdisjoint({"normalization_mode_requested", "optimizer_domain_sizes"})
        assert meta["optimizer_domain_order"] == ["cloth", "cage:0"]  # Already in the legacy schema.
        assert meta["run_signature"] == runner.baseline.signature(json.loads(identity))
        with monkeypatch.context() as incompatible:
            incompatible.setattr(runner.baseline, "implementation_digest", lambda: "0" * 64)
            with pytest.raises(ValueError, match=r"Incompatible checkpoint.*run_signature"):
                runner.run_job_dir(inp, out, checkpoint_dir=ckpt, **kwargs)
        assert path.read_bytes() == previous and not (out / "done.flag").exists()
        assert runner.run_job_dir(inp, out, checkpoint_dir=ckpt, **kwargs)["state"] == "done"
        assert (out / "run_identity.json").read_bytes() == identity
        assert runner.run_job_dir(inp, cont, **kwargs)["state"] == "done"
        for name in ("cloth_0.pc2", "cloth_1.pc2", "soft_0_body.pc2"):
            assert (out / name).read_bytes() == (cont / name).read_bytes()
