# SPDX-License-Identifier: Apache-2.0
"""Build the exact external compatibility tables using public CPU operators only.

No fixture, weights, GPU, DLL contents or existing table is an input.
The only non-mathematical input is the explicitly documented Windows
Torch/NumPy CPU reference runtime. Original artifacts are never overwritten.
"""
from __future__ import annotations

import argparse
from decimal import Decimal, localcontext
import json
import os
from pathlib import Path
import platform
import shutil
import struct
import sys
from tempfile import TemporaryDirectory
import time

from oracle_inventory import VERSIONS, require_verified_installed_files, validate_lut_directory, verify_lut_bytes

TANH = "TanhCore221R01.u32"
EXP = "ExpCore221R01.u32"
SQRT = "Sqrt221R01.bin"
ANGLE = "atan2f_public_table.json"
TABLES = (TANH, EXP, SQRT, ANGLE)
RANGES = {TANH: (0x38000000, 0x41800001), EXP: (0x32000000, 0x42000001)}
ROWS = {TANH: 85405, EXP: 2705008}
TIE = 2e-5
SIGN32 = 0x80000000


def _cpu_runtime():
    if (sys.platform != "win32" or sys.implementation.name != "cpython"
            or sys.version_info[:2] != (3, 11) or struct.calcsize("P") != 8
            or platform.machine().lower() not in ("amd64", "x86_64") or sys.byteorder != "little"):
        raise RuntimeError("Use CPython 3.11 x86-64 on Windows; other math ABIs are not qualified")
    for key in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        os.environ[key] = "-1"
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    import ctypes

    win = ctypes.WinDLL("kernel32.dll", use_last_error=True)
    win.GetCurrentProcess.restype = ctypes.c_void_p
    win.SetPriorityClass.argtypes = (ctypes.c_void_p, ctypes.c_ulong)
    if not win.SetPriorityClass(win.GetCurrentProcess(), 0x40):
        raise ctypes.WinError(ctypes.get_last_error())
    binaries = require_verified_installed_files()
    import numpy as np
    import torch

    cfg = torch.__config__.show()
    wanted = (
        "MSVC 192930151",
        "Intel(R) Math Kernel Library Version 2020.0.2 Product Build 20200624",
        "Intel(R) MKL-DNN v3.3.2 (Git Hash 2dc95a2ad0841e29db8b22fbccaf3e5da7992b01)",
        "CPU capability usage: AVX2",
        "USE_CUDA=0",
    )
    if (np.__version__ != VERSIONS["numpy"] or str(torch.__version__) != VERSIONS["torch"]
            or torch.version.cuda is not None or torch.backends.cpu.get_cpu_capability() != "AVX2"
            or not torch.backends.mkl.is_available() or not torch.backends.mkldnn.is_available()
            or not all(marker in cfg for marker in wanted)):
        raise RuntimeError("The required Windows Torch CPU compiler/math ABI did not match")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_grad_enabled(False)
    if torch.cuda.is_initialized():
        raise RuntimeError("CUDA initialized in a CPU-only oracle")
    stamp = {
        "python": platform.python_version(),
        "python_compiler": platform.python_compiler(),
        "architecture": "Windows x86-64 / AVX2",
        "torch": str(torch.__version__),
        "torch_git_commit": torch.version.git_version,
        "torch_compiler": "MSVC 192930151",
        "mkl": "2020.0.2 Build 20200624",
        "onednn": "3.3.2 (2dc95a2ad0841e29db8b22fbccaf3e5da7992b01)",
        "numpy": np.__version__,
        "threads": torch.get_num_threads(),
        "accelerator_initialized": False,
        "installed_binary_sha256": binaries,
    }
    return np, torch, stamp


def _midpoint(np, ref, oracle):
    ref_bits = ref.astype("f4").view("u4")
    diff = oracle != ref_bits
    if np.any(np.abs(oracle.astype("i8") - ref_bits) > 1):
        raise ValueError("Public CPU oracle deviates by more than one ULP")
    center = ref_bits.view("f4").astype("f8")
    upper = (ref_bits + 1).view("f4").astype("f8")
    lower = (np.maximum(ref_bits, np.uint32(1)) - 1).view("f4").astype("f8")
    spacing = np.where(ref >= center, upper - center, center - lower)
    near = np.abs(np.abs(ref - center) - spacing * 0.5) <= TIE * spacing
    return diff, near


def _sweep(path, name, np, torch):
    # Chunk size and call shape are fixed as in the qualified public sweep.
    start, stop = RANGES[name]
    op = torch.tanh if name == TANH else torch.exp
    rows = 0
    with path.open("xb") as out:
        for lo in range(start, stop, 1 << 19):
            u = np.arange(lo, min(stop, lo + (1 << 19)), dtype=np.uint32)
            x = u.view("f4")
            xp = op(torch.from_numpy(x)).numpy().view("u4")
            xn = op(torch.from_numpy((u | np.uint32(SIGN32)).view("f4"))).numpy().view("u4")
            if name == TANH:
                p = np.tanh(x.astype("f8"))
                a, mid = _midpoint(np, p, xp)
                b, _ = _midpoint(np, p, xn ^ np.uint32(SIGN32))
                hit = a | b | mid
            else:
                p = np.exp(x.astype("f8"))
                n = np.exp(-x.astype("f8"))
                a, ap = _midpoint(np, p, xp)
                b, bp = _midpoint(np, n, xn)
                hit = a | b | ap | bp
            table = np.stack((u[hit], xp[hit], xn[hit]), axis=1).astype("<u4")
            rows += len(table)
            out.write(table.tobytes())
    if rows != ROWS[name]:
        raise ValueError(f"Unexpected qualified table length for {name}: {rows}")


def _sqrt(path, np, torch):
    # Every binary32 mantissa at two exponent parities: [1, 4). The
    # compatibility code is two bits per input: unchanged, +1 ULP, -1 ULP.
    start = 0x3F800000
    span = 1 << 24
    step = 1 << 18
    with path.open("xb") as out:
        for i in range(0, span, step):
            u = np.arange(start + i, start + i + step, dtype="u4")
            x = u.view("f4")
            y = torch.from_numpy(x).sqrt().numpy().view("u4")
            ieee = np.sqrt(x, dtype="f4").view("u4")
            if not np.array_equal(ieee, np.sqrt(x.astype("f8")).astype("f4").view("u4")):
                raise ValueError("CPU square-root reference is not correctly rounded")
            d = y.astype("i8") - ieee
            if np.any(np.abs(d) > 1):
                raise ValueError("Unqualified CPU sqrt ABI")
            c = np.where(d < 0, 2, d).astype("u1")
            packed = c[::4] | (c[1::4] << 2) | (c[2::4] << 4) | (c[3::4] << 6)
            out.write(packed.tobytes())


def _atan_series(x: Decimal) -> Decimal:
    term, square, ans = x, x * x, x
    for n in range(1, 131):
        term = -term * square
        ans += term / (2*n + 1)
    return ans


def angle_bytes() -> bytes:
    """Encode public atan(j/256), truncated toward zero to match MIT win-libm."""
    D = Decimal
    with localcontext() as ctx:
        ctx.prec = 100
        pi = 16*_atan_series(D(1)/5) - 4*_atan_series(D(1)/239)
        words = []
        for j in range(16, 257):
            x = D(j) / 256
            a = _atan_series(x) if x <= D("0.4") else pi/4 + _atan_series((x - 1)/(x + 1))
            f64 = float(a)
            word = struct.unpack('<Q', struct.pack('<d', f64))[0]
            words.append(hex(word - int(D.from_float(f64) > a)))
    content = {"source": "https://github.com/amd/win-libm/blob/master/atan2f.c#L43-L288",
               "spdx": "MIT",
               "notice": "Copyright (c) 2002-2019 Advanced Micro Devices, Inc.",
               "uint64hex": words}
    return (json.dumps(content, indent=2) + "\r\n").encode("utf-8")


def build(root: Path, *, angle_only: bool = False) -> dict[str, str]:
    root = root.resolve()
    if root.exists() or not root.parent.is_dir():
        raise ValueError("Choose a fresh output directory whose parent already exists")
    selected = (ANGLE,) if angle_only else TABLES
    if not angle_only:
        np, torch, _ = _cpu_runtime()
    with TemporaryDirectory(prefix=".nedo-lut-", dir=root.parent) as tmp:
        temp = Path(tmp)
        (temp / ANGLE).write_bytes(angle_bytes())
        need = {ANGLE: verify_lut_bytes(ANGLE, (temp / ANGLE).read_bytes())}
        if not angle_only:
            for name in (TANH, EXP, SQRT):
                clock = time.monotonic()
                if name == SQRT:
                    _sqrt(temp / name, np, torch)
                else:
                    _sweep(temp / name, name, np, torch)
                need[name] = verify_lut_bytes(name, (temp / name).read_bytes())
                print(f"Verified {name} in {time.monotonic() - clock:.2f} sec (CPU)", file=sys.stderr, flush=True)
            if torch.cuda.is_initialized():
                raise RuntimeError("CUDA initialized in CPU reference sweep")
        root.mkdir()
        for name in selected:
            shutil.move(str(temp / name), str(root / name))
    return need


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for name in ("build","verify","angle-only"):
        route = sub.add_parser(name)
        route.add_argument("directory", type=Path)
    sub.add_parser("fingerprint")
    arg = p.parse_args()
    if arg.action == "fingerprint":
        _, _, stamp = _cpu_runtime()
        print(json.dumps(stamp, indent=2), flush=True)
        return
    if arg.action == "verify":
        result = validate_lut_directory(arg.directory)
    else:
        result = build(arg.directory, angle_only=(arg.action == "angle-only"))
    print(json.dumps({"tables": result, "table_payloads_are_external": True}, indent=2), flush=True)


if __name__ == "__main__":
    main()
