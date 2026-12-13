# SPDX-License-Identifier: Apache-2.0
"""Real CPU neural driver integration with pin release, warmup and restart."""
import json
import os
from pathlib import Path

import pytest

from nedo_hybrid.manifest import load_job_npz, save_job_npz, verify_manifest, write_manifest
from nedo_hybrid.runner import run_job_dir


@pytest.mark.skipif(not all(os.getenv(k) for k in ("NEDO_CPU_ROOT", "NEDO_CPU_WEIGHTS")),
                    reason="Requires a trusted upstream checkout and trained checkpoint")
def test_cpu_restart_with_two_pin_releases(tmp_path):
    from test_staged_pin_release import _build_two_cloth_job

    job = tmp_path / "input"
    _build_two_cloth_job(job, job_id="restart", release_frames=(2, 4),
                         num_frames=6, substeps=1, pre_roll_seconds=0.04)
    cfg, arrays = load_job_npz(job / "job.npz")
    cfg["solver"].update(normalization_mode="per_cage", fixed_baseline=True,
                         cage_diagnostics=True, relative_damping=True)
    save_job_npz(job / "job.npz", arrays, cfg)
    write_manifest(job, ["job.npz"], job_id="restart", version=1)

    def run(name, cut=None):
        return run_job_dir(
            job, tmp_path / name, weights_path=Path(os.environ["NEDO_CPU_WEIGHTS"]),
            checkpoint_dir=tmp_path / (name + "-checkpoints"), pause_after=cut,
            experimental_cpu_checkout=Path(os.environ["NEDO_CPU_ROOT"]),
        )

    assert run("resume", 3)["state"] == "paused"
    assert not (tmp_path / "resume" / "done.flag").exists()
    for name in ("resume", "continuous"):
        run(name)
        out = tmp_path / name
        assert (out / "done.flag").exists()
        verify_manifest(out)
        metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
        assert metrics["mode"] == "cpu_nedo_experimental"
        assert len(metrics["outputs"]) == 3
        assert (out / "fixed_baseline.zip").is_file()
    for cache in metrics["outputs"]:
        assert (tmp_path / "resume" / cache).read_bytes() == (tmp_path / "continuous" / cache).read_bytes()
    with pytest.raises(FileExistsError):
        run("resume")
