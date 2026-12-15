# SPDX-License-Identifier: Apache-2.0
"""Strict, standard-library inventory for the external CPU-oracle payloads."""
from __future__ import annotations

import hashlib
from importlib import metadata, util
from pathlib import Path
import sys

LUT_SPECS = {
    "TanhCore221R01.u32": (1024860, "445915cd5f7755afd4e4336bfae60907fd06a5165c948813bd26da2a28c12a49"),
    "ExpCore221R01.u32": (32460096, "c026ec8f0a50eda09e8faf2b67af99e879985d59cfff7f26108cefb2dc3c499d"),
    "Sqrt221R01.bin": (4194304, "c0774fdb84709da8592ae26734d7a9efc3dc55ae0d2fe57e1ff8af75698a4110"),
    "atan2f_public_table.json": (6453, "5530e538c50e1f9f063a08e116aa5d08329a9978dcde9f4df08fc518574b8677"),
}

VERSIONS = {"torch": "2.2.1+cpu", "numpy": "1.26.4"}
CP311_WINDOWS_BINARY_SHA = {
    "torch": {
        "torch/_C.cp311-win_amd64.pyd": "edb6c1c1a7347b1772a8c018718a8a04d1c863019b044f90edb32b26719c9426",
        "torch/lib/torch_cpu.dll": "8bad1d2951ae41d675fc11107b8051cab3a4ef8b14a6b400ff4ccf0c1e5bad89",
        "torch/lib/torch_python.dll": "0684d56ff5ce58e3df19a866ec5b632f51d66c59251ce9232cf1c3632febb773",
        "torch/lib/c10.dll": "9642cfd8b6dc670cb2cdb39ba74f6a6e12e6bb3ad7326695e18ce81c28fdc3ff",
        "torch/lib/libiomp5md.dll": "8a90e1e81634eae33d65d34a1bc9e02a8f424df2f3ef203069c4f2e632e6fe65",
    },
    "numpy": {
        "numpy/core/_multiarray_umath.cp311-win_amd64.pyd": "c76d812fa5131fe21c8bf9ffbd910f27df80856f910fa61698f23f60cfd9d13e",
        "numpy.libs/libopenblas64__v0.3.23-293-gc2f4bdbb-gcc_10_3_0-2bde3a66a51006b2b53eb373ff767a3f.dll":
            "57b87772bf676b5c2d718c79dddc9f039d79ec3319fee1398cc305adff7b69e5",
    },
}


def sha_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_lut_bytes(name: str, data: bytes) -> str:
    nbytes, expected = LUT_SPECS[name]
    actual = hashlib.sha256(data).hexdigest()
    if len(data) != nbytes or actual != expected:
        raise ValueError(f"Unqualified output {name}; keep the original byte/size lock")
    return actual


def validate_lut_directory(directory: Path) -> dict[str, str]:
    path = directory.resolve(strict=True)
    if not path.is_dir() or {item.name for item in path.iterdir()} != LUT_SPECS.keys():
        raise ValueError("Choose a directory containing exactly the four named oracle tables")
    verified = {}
    for name, (nbytes, expected) in LUT_SPECS.items():
        file = path / name
        if file.is_symlink() or not file.is_file() or file.resolve().parent != path:
            raise ValueError(f"Expected a regular local table: {name}")
        if file.stat().st_size != nbytes or sha_file(file) != expected:
            raise ValueError(f"Unverified table: {name}")
        verified[name] = expected
    return verified


def require_verified_installed_files() -> dict[str, str]:
    """Lock package origin and math ABI before importing any native extension."""
    root = Path(sys.prefix).resolve(strict=True)
    report = {}
    for package, version in VERSIONS.items():
        spec = util.find_spec(package)
        if spec is None or spec.origin is None or metadata.version(package) != version:
            raise RuntimeError(f"Install the locked official Windows wheel for {package} {version}")
        package_init = Path(spec.origin).resolve(strict=True)
        if not package_init.is_relative_to(root):
            raise RuntimeError(f"{package} must come from this dedicated interpreter")
        site_packages = package_init.parent.parent
        for rel, expected in CP311_WINDOWS_BINARY_SHA[package].items():
            path = (site_packages / rel).resolve(strict=True)
            if not path.is_relative_to(site_packages) or sha_file(path) != expected:
                raise RuntimeError(f"Unverified installed CPU binary: {rel}")
            report[rel] = expected
    return report
