# SPDX-License-Identifier: Apache-2.0
"""Stage verified variants of one animation without starting a worker or publishing results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nedo_hybrid import baseline
from nedo_hybrid.manifest import load_job_npz, save_job_npz, sha256_file, verify_manifest, write_manifest
from nedo_hybrid.runner import _prepare_job_meshes
from nedo_hybrid.sparse_transport import validate_sparse_targets

VARIANTS = {
    "reference": ("dual_domain", "off", False),
    "domains": ("per_cage", "off", False),
    "pins": ("dual_domain", "correct", False),
    "damping": ("dual_domain", "off", True),
    "combined": ("per_cage", "correct", True),
    "audit": ("per_cage", "audit", True),
}


def prepare(source, destination, variant, previous=None):
    """Only job.npz and the matching mesh are staged. Never copy old flags, weights or caches."""
    manifest = verify_manifest(source)
    if "job.npz" not in {e["name"] for e in manifest["files"]}:
        raise ValueError("Input NPZ is missing from the manifest")
    cfg, arrays = load_job_npz(source / "job.npz")
    if cfg["job_id"] != manifest["job_id"] or not cfg["softs"]:
        raise ValueError("Expected a matching soft-body job and manifest")
    validate_sparse_targets(cfg, arrays)
    if previous is None and "fixed_baseline_sha256" in cfg:
        previous = source / "fixed_baseline.zip"
        if sha256_file(previous) != cfg["fixed_baseline_sha256"]:
            raise ValueError("Input baseline has changed")
    normalization, pin_mode, relative = VARIANTS[variant]
    cfg["solver"].update(fixed_baseline=True, cage_diagnostics=True, pin_mode=pin_mode,
                          relative_damping=relative, normalization_mode=normalization)
    if destination.exists():
        raise FileExistsError(f"Choose a new experiment folder: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as folder:
        tmp = Path(folder)
        bundle = tmp / "input"
        bundle.mkdir()
        archive = baseline.PortableBaseline(tmp / "mesh", bundle, previous)
        cloth, soft, nc, nt = _prepare_job_meshes(cfg, arrays, tmp, None, frozen=archive)
        if previous:
            # Preserve any GPU release-epoch ordering records in the original package, too.
            shutil.copyfile(previous, archive.destination)
        cfg["fixed_baseline_sha256"] = sha256_file(archive.destination)
        save_job_npz(bundle / "job.npz", arrays, cfg)
        write_manifest(bundle, ["job.npz", "fixed_baseline.zip"], cfg["job_id"])
        verify_manifest(bundle)
        result = {"variant": variant, "frames": cfg["num_frames"], "cloth_vertices": nc,
                  "tet_vertices": nt, "source_sha256": sha256_file(source / "job.npz"),
                  "mesh_sha256": baseline.geometry_digest(cloth, soft),
                  "baseline_sha256": cfg["fixed_baseline_sha256"], "solver": cfg["solver"]}
        (tmp / "experiment.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        destination.mkdir()
        bundle.rename(destination / "input")
        (tmp / "experiment.json").rename(destination / "experiment.json")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--baseline", type=Path, help="Previous fixed_baseline.zip with the same geometry")
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.destination, args.variant, args.baseline), indent=2))


if __name__ == "__main__":
    main()
