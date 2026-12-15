# SPDX-License-Identifier: Apache-2.0
"""Explicit Windows/RX 6650 XT preview worker. No imports from the legacy CUDA worker."""
from __future__ import annotations

import argparse
import ctypes as C
from ctypes import wintypes as W
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys
import tempfile
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "amd_opencl" / "runtime"
SCHEMA = "nedo-amd-opencl-v1"
DEVICE = "AMD Radeon RX 6650 XT"
BACKEND = "opencl_rx6650xt"
DRIVER = "32.0.21045.16010"
HEX = re.compile(r"[0-9a-f]{64}\Z")
DENIED = re.compile(r"^(?:nv(?:cuda|rtc|vm|ml|jitlink|fatbin|toolsext|ptx)|cuda|cu(?:blas|dnn|fft|"
                    r"solver|sparse|rand|pti)|(?:lib)?mathdx|zluda|amdhip|hiprtc)", re.I)
WARP_DLL = {
    "warp.dll": "c06cc6ec715840f60fa9ece4466f9d3e213d3dbb71833372eaf7fe3a47cbb9fa",
    "warp-clang.dll": "205f3d37da1e90a6fd50c77841a66019d6b7fef3f59e05d9570f8eeac24a9afd",
}
LUT = {
    "TanhCore221R01.u32": "445915cd5f7755afd4e4336bfae60907fd06a5165c948813bd26da2a28c12a49",
    "ExpCore221R01.u32": "c026ec8f0a50eda09e8faf2b67af99e879985d59cfff7f26108cefb2dc3c499d",
    "Sqrt221R01.bin": "c0774fdb84709da8592ae26734d7a9efc3dc55ae0d2fe57e1ff8af75698a4110",
    "atan2f_public_table.json": "5530e538c50e1f9f063a08e116aa5d08329a9978dcde9f4df08fc518574b8677",
}
WEIGHTS = "2be06733c735120e89ad008b1a79e216290a3026db9b83d5cb6389e06b3c498f"
UPSTREAM = "50b39c715a5ccbe2599a58eaea6a425e58de780c"
UPSTREAM_LOCK = "b45132fc49d827294df1071b75adc901797e460763b008acb8e8ea91ba23ef61"


def valid_nonce(value):
    return isinstance(value, str) and HEX.fullmatch(value) is not None and value != "0" * 64


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path, *, lf=False):
    if lf:
        return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def unique_pairs(pairs):
    out = {}
    for k, v in pairs:
        require(k not in out, "Duplicate configuration or manifest key")
        out[k] = v
    return out


def parsed(raw):
    return json.loads(raw, object_pairs_hook=unique_pairs)


def explicit(path, *, directory=False):
    require(isinstance(path, str) and "\x00" not in path, "Invalid runtime path")
    p = Path(path)
    require(p.is_absolute() and p.drive and not p.drive.startswith("\\\\"),
            "A local absolute path is required")
    p = p.resolve(strict=True)
    require(p.is_dir() if directory else p.is_file(), "Invalid runtime path type")
    return p


def locked(root, rel):
    p = PurePosixPath(rel)
    require(p.parts and not p.is_absolute() and not {"..", "."}.intersection(p.parts)
            and p.as_posix() == rel and "\\" not in rel and ":" not in rel,
            "Invalid pinned source path")
    path = root.joinpath(*p.parts)
    require(path.is_file() and path.resolve(strict=True) == path, "Missing or redirected pinned source")
    return path


def files_under(root, suffixes):
    return {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and p.suffix in suffixes}


def code_identity():
    p = locked(SOURCES, "source_manifest.json")
    raw = p.read_bytes()
    s = parsed(raw)
    require(set(s) == {"schema", "files"} and s["schema"] == "nedo-opencl-runtime-sources-1"
            and isinstance(s["files"], dict), "Unsupported native source manifest")
    files = s["files"]
    require(set(files) == files_under(SOURCES, {".py", ".cl", ".json"}) - {"source_manifest.json"}
            and len(files) > 21, "Native source closure does not match its manifest")
    for rel, digest in files.items():
        require(type(digest) is str and HEX.fullmatch(digest) and sha(locked(SOURCES, rel), lf=True) == digest,
                "Native source manifest mismatch: " + rel)
    return hashlib.sha256(raw).hexdigest()


def config(path):
    require(sys.platform == "win32" and sys.getwindowsversion().build == 19045
            and sys.version_info[:3] == (3, 12, 5) and C.sizeof(C.c_void_p) == 8
            and sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode,
            "This preview requires Windows 10 x64 build 19045 and isolated CPython 3.12.5 (-I -S -B)")
    p = explicit(path)
    require(p.stat().st_size <= 65536, "Unreasonable local configuration size")
    raw = p.read_bytes()
    data = parsed(raw)
    required = {"schema", "upstream_root", "weights", "lut_dir", "warp_site"}
    require(isinstance(data, dict) and required.issubset(data.keys())
            and set(data) <= required | {"python_extra_sites"} and data["schema"] == "nedo-amd-opencl-config-1",
            "Unsupported native local configuration")
    extras = data.get("python_extra_sites", [])
    require(type(extras) is list and len(extras) <= 4, "Unsupported local dependency sites")
    cfg = {k: explicit(data[k], directory=k != "weights") for k in required - {"schema"}}
    cfg["python_extra_sites"] = tuple(explicit(p, directory=True) for p in extras)
    require(len(set(cfg["python_extra_sites"])) == len(extras), "Duplicate local dependency site")
    cfg["config_sha256"] = hashlib.sha256(raw).hexdigest()
    cfg["code_manifest_sha256"] = code_identity()
    for name, digest in LUT.items():
        require(sha(locked(cfg["lut_dir"], name)) == digest, "Unverified local lookup table: " + name)
    require(sha(cfg["weights"]) == WEIGHTS, "Unverified NeDO checkpoint")
    lock = locked(SOURCES, "upstream_source.json")
    require(sha(lock, lf=True) == UPSTREAM_LOCK, "Upstream source metadata changed")
    q = parsed(lock.read_bytes())
    require(q["git_commit"] == UPSTREAM, "Unverified NeDO upstream commit")
    src = cfg["upstream_root"] / "nedo"
    require(src.is_dir() and src.resolve(strict=True) == src
            and set(q["files_sha256_lf"]) == files_under(src, {".py"}), "Unexpected NeDO source tree")
    for rel, digest in q["files_sha256_lf"].items():
        require(sha(locked(src, rel), lf=True) == digest, "Unverified NeDO source: " + rel)
    for name, digest in WARP_DLL.items():
        require(sha(locked(cfg["warp_site"], "warp/bin/" + name)) == digest,
                "Unverified CPU-only Warp library: " + name)
    return cfg


def api(dll, name, ret, *args):
    f = getattr(dll, name)
    f.restype, f.argtypes = ret, list(args)
    return f


class Guid(C.Structure):
    _fields_ = [("data1", W.DWORD), ("data2", W.WORD), ("data3", W.WORD), ("data4", C.c_ubyte * 8)]


class DevInfo(C.Structure):
    _fields_ = [("size", W.DWORD), ("class_guid", Guid), ("instance", W.DWORD), ("reserved", C.c_size_t)]


def physical():
    import winreg
    setup = C.WinDLL("setupapi.dll", winmode=0x800, use_last_error=True)
    guid = Guid.from_buffer_copy(uuid.UUID("4d36e968-e325-11ce-bfc1-08002be10318").bytes_le)
    create = api(setup, "SetupDiGetClassDevsW", C.c_void_p, C.POINTER(Guid), W.LPCWSTR, W.HWND, W.DWORD)
    enum = api(setup, "SetupDiEnumDeviceInfo", W.BOOL, C.c_void_p, W.DWORD, C.POINTER(DevInfo))
    read = api(setup, "SetupDiGetDeviceRegistryPropertyW", W.BOOL, C.c_void_p, C.POINTER(DevInfo),
               W.DWORD, C.POINTER(W.DWORD), C.c_void_p, W.DWORD, C.POINTER(W.DWORD))
    close = api(setup, "SetupDiDestroyDeviceInfoList", W.BOOL, C.c_void_p)
    handle = create(C.byref(guid), None, None, 0x2)
    require(handle not in (None, C.c_void_p(-1).value), "Cannot enumerate present display devices")
    found = []
    pattern = r"(?i)PCI\\VEN_1002&DEV_73EF&SUBSYS_([0-9a-f]{8})&REV_([0-9a-f]{2})"
    driver_path = r"(?i)\{4d36e968-e325-11ce-bfc1-08002be10318\}\\[0-9]{4}"

    def prop(data, index, dtype):
        buf = C.create_string_buffer(4096)
        needed, got = W.DWORD(), W.DWORD()
        if not read(handle, C.byref(data), index, C.byref(got), buf, len(buf), C.byref(needed)):
            return None
        require(got.value == dtype and 0 < needed.value <= len(buf), "Malformed physical adapter property")
        raw = buf.raw[:needed.value]
        if dtype == 4:
            require(len(raw) == 4, "Malformed physical PCI location")
            return int.from_bytes(raw, "little")
        return raw.decode("utf-16-le").strip("\x00").split("\x00")

    try:
        for i in range(128):
            d = DevInfo()
            d.size = C.sizeof(d)
            if not enum(handle, i, C.byref(d)):
                require(C.get_last_error() == 259, "Unable to enumerate physical adapters")
                require(len(found) == 1, "No unique qualified physical RX 6650 XT is present")
                return found[0]
            ids = prop(d, 1, 7) or ()
            m = next((m for v in ids if (m := re.fullmatch(pattern, v))), None)
            if m is None:
                continue
            bus, addr, key = prop(d, 0x15, 4), prop(d, 0x1c, 4), prop(d, 9, 1)
            require(bus is not None and addr is not None and key and re.fullmatch(driver_path, key[0]),
                    "Cannot bind the Radeon display adapter to OpenCL")
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Class" + "\\" + key[0],
                                0, winreg.KEY_READ | winreg.KEY_WOW64_64KEY) as k:
                version = winreg.QueryValueEx(k, "DriverVersion")[0]
            require(version == DRIVER, "AMD display driver version not qualified for this preview")
            found.append({"pci": f"0000:{bus:02x}:{addr >> 16:02x}.{addr & 0xffff}",
                          "vendor": "1002", "device": "73ef", "subsystem": m[1].lower(),
                          "revision": m[2].lower(), "display_driver": version})
        raise RuntimeError("Unexpected display topology")
    finally:
        close(handle)


def modules():
    k = C.WinDLL("kernel32.dll", winmode=0x800, use_last_error=True)
    enum = api(k, "K32EnumProcessModulesEx", W.BOOL, W.HANDLE, C.POINTER(W.HMODULE),
               W.DWORD, C.POINTER(W.DWORD), W.DWORD)
    name = api(k, "GetModuleFileNameW", W.DWORD, W.HMODULE, W.LPWSTR, W.DWORD)
    process = api(k, "GetCurrentProcess", W.HANDLE)()
    arr, needed = (W.HMODULE * 4096)(), W.DWORD()
    require(enum(process, arr, C.sizeof(arr), C.byref(needed), 3) and needed.value <= C.sizeof(arr),
            "Cannot establish loaded runtime origins")
    found = []
    for module in arr[:needed.value // C.sizeof(W.HMODULE)]:
        buf = C.create_unicode_buffer(32768)
        n = name(module, buf, len(buf))
        require(0 < n < len(buf), "Cannot establish loaded runtime origin")
        p = Path(buf.value)
        require(not DENIED.match(p.name), "An incompatible CUDA/HIP bridge library is loaded: " + p.name)
        found.append(p)
    return found


def clean_environment():
    # All are process-local and only apply to this explicitly selected worker.
    # ROCr/HIP visibility masks can suppress the physical device in AMD ICDs too.
    # No CUDA-capable Python libraries are accepted by this worker in the first place.
    for key in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"):
        os.environ.pop(key, None)
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    for key in ("MKL_CBWR", "MKL_DEBUG_CPU_TYPE", "ATEN_CPU_CAPABILITY", "OMP_DYNAMIC",
                "OCL_ICD_FILENAMES", "OCL_ICD_VENDORS", "OPENCL_VENDOR_PATH",
                "AMD_OCL_BUILD_OPTIONS", "AMD_OCL_COMPILER_OPTIONS_APPEND"):
        os.environ.pop(key, None)


def proof(cfg, nonce):
    require(valid_nonce(nonce), "Invalid hardware challenge")
    hw = physical()
    clean_environment()
    k = C.WinDLL("kernel32.dll", winmode=0x800)
    buf = C.create_unicode_buffer(32768)
    n = api(k, "GetSystemDirectoryW", W.UINT, W.LPWSTR, W.UINT)(buf, len(buf))
    require(0 < n < len(buf), "Cannot establish the Windows runtime directory")
    system32 = Path(buf.value).resolve(strict=True)
    require((Path(os.environ["SystemRoot"]) / "System32").resolve(strict=True) == system32,
            "The OpenCL DLL must load from the Windows system directory")
    # The system OpenCL loader and the physical driver provide the only compute stack.
    sys.path[:0] = [str(SOURCES / "resident_host"), str(SOURCES)]
    import arena
    Arena, cl = arena.Arena, arena.cl
    origin(arena, SOURCES / "resident_host" / "arena.py")
    origin(cl, SOURCES / "opencl_resident_fp32.py")
    adapter = Arena.select(hw["pci"])
    row = adapter[1]
    require((int(row["single_fp_config"], 16) & 0xa7) == 0xa7 and
            (int(row["double_fp_config"], 16) & 0x27) == 0x27, "Missing qualified OpenCL arithmetic")
    try:
        answer = cl.smoke(*adapter, nonce)
    except Exception as exc:
        raise RuntimeError(f"OpenCL hardware proof: {exc}") from exc
    found = modules()
    require(any(p.name.lower() == "opencl.dll" and p.resolve(strict=True).parent == system32 for p in found),
            "No verified Windows system OpenCL loader")
    return adapter, {"adapter": hw, "device": answer["adapter"], "challenge_words": answer["observed_final_words"]}


def origin(module, path):
    require(Path(module.__file__).resolve(strict=True) == path,
            "Loaded module did not come from the reviewed source: " + module.__name__)


def host(cfg, cache):
    # The reviewed package must precede all user-supplied Python dependency sites.
    sys.path[:0] = [str(ROOT), str(SOURCES / "resident_host"), str(SOURCES),
                    str(cfg["warp_site"]), *(str(q) for q in cfg["python_extra_sites"])]
    import numpy as np
    import scipy
    import torch
    import trimesh
    import yaml
    require({"scipy": scipy.__version__, "trimesh": trimesh.__version__, "yaml": yaml.__version__}
            == {"scipy": "1.14.1", "trimesh": "5.1.0", "yaml": "6.0.2"},
            "Unexpected CPU geometry package version")
    require(all(importlib.util.find_spec(k) is None for k in ("wildmeshing", "pytetwild")),
            "Keep the native preview in an isolated SciPy-based host without optional tet generators")
    require(np.__version__ == "1.26.4" and torch.__version__ == "2.2.1+cpu" and torch.version.cuda is None
            and torch.version.hip is None and torch.backends.cpu.get_cpu_capability() == "AVX2",
            "Unsupported stock CPU Torch/NumPy arithmetic; preview requires Torch 2.2.1+cpu AVX2 and NumPy 1.26.4")
    abi = torch.__config__.show()
    require("Math Kernel Library Version 2020.0.2 Product Build 20200624" in abi
            and "MKL-DNN v3.3.2 (Git Hash 2dc95a2ad0841e29db8b22fbccaf3e5da7992b01)" in abi
            and torch.backends.mkl.is_available() and torch.backends.mkldnn.is_available(),
            "Unexpected qualified CPU arithmetic ABI")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    dll = locked(cfg["warp_site"], "warp/bin/warp.dll")
    core = C.CDLL(str(dll), winmode=0x1100)
    for flag in ("wp_is_cuda_enabled", "wp_is_mathdx_enabled", "wp_cuda_driver_version",
                 "wp_cuda_toolkit_version", "wp_nvrtc_supported_arch_count", "wp_cuda_device_get_count"):
        require(api(core, flag, C.c_int)() == 0, "Only the qualified Warp CPU build is permitted")
    import warp as wp
    require(wp.__version__ == "1.18.0" and Path(wp.__file__).resolve(strict=True).parent == dll.parent.parent,
            "Mismatch between verified Warp and imported Warp")
    wp.config.kernel_cache_dir = str(cache)
    wp.config.quiet = True
    wp.init()
    require([d.alias for d in wp.get_devices()] == ["cpu"], "Host preprocessing must use official Warp CPU")
    got = {p.name.lower(): p.resolve(strict=True) for p in modules() if p.name.lower() in WARP_DLL}
    require(got.get("warp.dll") == dll, "Wrong active Warp runtime")
    return {"python": ".".join(map(str,sys.version_info[:3])), "torch": torch.__version__,
            "numpy": np.__version__, "scipy": scipy.__version__, "trimesh": trimesh.__version__,
            "yaml": yaml.__version__, "warp": wp.__version__, "warp_devices": ["cpu"], "torch_cuda": False,
            "mkl": "2020.0.2", "onednn": "3.3.2", "simd": "AVX2"}


def emit(obj):
    print(json.dumps(obj, ensure_ascii=True, separators=(",", ":")), flush=True)


def publish_status(out, job, status, message):
    obj = {"job_id": job, "state": status, "stage": status, "progress": 0.0,
           "message": message, "updated_at": time.time()}
    tmp = out / "status.worker.tmp"
    tmp.write_text(json.dumps(obj), encoding="utf-8")
    os.replace(tmp, out / "status.json")


def ready(first):
    return {**first, "gpu_verified": True, "ready_to_solve": True, "status": "ready",
            "device_name": DEVICE, "fallback": False, "backend": BACKEND}


def solution(args, cfg, first):
    inbox = explicit(args.job_dir, directory=True)
    out = explicit(args.outbox_dir, directory=True)
    require(inbox != out and inbox not in out.parents and out not in inbox.parents
            and not any(out.iterdir()), "A fresh separate outbox is required")
    require(valid_nonce(args.launch_nonce) and args.expect_config_sha256 == cfg["config_sha256"],
            "Config changed after the hardware probe")
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", inbox.name), "Invalid job identifier")
    cancel = inbox / "cancel.flag"
    result, published = None, False
    if cancel.is_file():
        publish_status(out, inbox.name, "cancelled", "Cancelled before startup")
        return 0
    publish_status(out, inbox.name, "solving", "Preparing the verified AMD OpenCL worker")
    try:
        adapter, evidence = proof(cfg, args.launch_nonce)
        first = ready(first)
        with tempfile.TemporaryDirectory(prefix="nedo-opencl-") as tmp:
            sys.pycache_prefix = str(Path(tmp) / "no-bytecode")
            host_identity = host(cfg, Path(tmp) / "warp")
            from nedo_hybrid import runner
            import solver_bridge
            origin(runner, ROOT / "nedo_hybrid" / "runner.py")
            origin(solver_bridge, SOURCES / "resident_host" / "solver_bridge.py")
            bridge = solver_bridge.OpenCLBridge(cfg["lut_dir"], adapter=adapter,
                                                cancel_check=lambda: runner._check_cancelled(cancel))
            try:
                def receipt():
                    m = bridge.metrics()
                    require(m["substeps"] > 0 and m["iterations"] > 0, "No real resident solve dispatched")
                    modules()
                    # A GPU close failure must abort before the canonical two-phase outbox commit.
                    bridge.close()
                    return {**first, **m, "status": "complete", "job_id": inbox.name,
                            "launch_nonce": args.launch_nonce, "resident_dispatched": True,
                            "hardware_evidence": evidence, "host_evidence": host_identity,
                            "requested_backend": BACKEND}
                result = runner.run_job_dir(inbox, out, cfg["weights"], cancel_flag_path=cancel,
                                     experimental_cpu_checkout=cfg["upstream_root"],
                                     resident_backend=bridge, execution_receipt=receipt,
                                     capture_frame_state=args.acceptance_frame_state)
            finally:
                bridge.close()
        if result["state"] == "done":
            require((out / "done.flag").read_text().strip() == inbox.name, "Result commit did not finish")
            published = True
            return 0
        require(result["state"] == "cancelled", "Unexpected native solver terminal state")
        return 0
    except Exception as e:
        publish_status(out, inbox.name, "failed", str(e)[:1200])
        raise
    finally:
        if not published:
            # This job exclusively owned an initially empty outbox. Never leave a
            # readable cache or done marker after an exception/cancellation.
            (out / "done.flag").unlink(missing_ok=True)
            trace = out / "frame_states"
            if trace.is_dir() and trace.resolve(strict=True) == trace:
                for path in trace.iterdir():
                    if re.fullmatch(r"f[0-9]{5,}\.(?:npz|tmp)",path.name) and path.is_file():
                        path.unlink(missing_ok=True)
                if not any(trace.iterdir()):
                    trace.rmdir()
            for path in out.iterdir():
                if path.is_file() and path.name != "status.json":
                    path.unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    phases = p.add_mutually_exclusive_group(required=True)
    phases.add_argument("--validate-config", action="store_true")
    phases.add_argument("--probe", action="store_true")
    phases.add_argument("--job-dir")
    p.add_argument("--probe-nonce")
    p.add_argument("--outbox-dir")
    p.add_argument("--launch-nonce")
    p.add_argument("--expect-config-sha256")
    p.add_argument("--acceptance-frame-state", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    try:
        if args.job_dir:
            require(args.outbox_dir and valid_nonce(args.launch_nonce) and not args.probe_nonce,
                    "Native solve requires an outbox and unique launch challenge")
        else:
            require(not (args.outbox_dir or args.launch_nonce or args.expect_config_sha256
                         or args.acceptance_frame_state), "Unexpected option for config or probe")
        cfg = config(args.config)
        first = {"schema": SCHEMA, "config_verified": True, "gpu_verified": False, "ready_to_probe": True,
                 "ready_to_solve": False, "config_sha256": cfg["config_sha256"],
                 "code_manifest_sha256": cfg["code_manifest_sha256"], "requested_backend": BACKEND}
        if args.validate_config:
            require(not args.probe_nonce, "The config check never starts a compute probe")
            emit({**first, "status": "configured_unverified"})
            return 0
        if args.job_dir:
            require(args.expect_config_sha256 == cfg["config_sha256"], "Config changed after the hardware probe")
        if args.probe:
            _, evidence = proof(cfg, args.probe_nonce)
            first = ready(first)
            with tempfile.TemporaryDirectory(prefix="nedo-opencl-probe-") as tmp:
                sys.pycache_prefix = str(Path(tmp) / "no-bytecode")
                host_identity = host(cfg, Path(tmp) / "warp")
            emit({**first, "probe_nonce": args.probe_nonce, "hardware_evidence": evidence,
                  "host_evidence": host_identity})
            return 0
        return solution(args, cfg, first)
    except Exception as e:
        emit({"schema": SCHEMA, "status": "failed", "error": f"{type(e).__name__}: {e}", "ready_to_solve": False})
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
