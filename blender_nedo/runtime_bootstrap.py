# SPDX-License-Identifier: Apache-2.0
"""Explicit, isolated managed Python environments. No work at import/register time.

Provisioning is not native solver qualification: reviewed weights, upstream,
drivers and AMD lock/config must still pass the existing backend probes.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import threading
from urllib.parse import unquote, urlsplit
import uuid

from .runtime_hardware import default_managed_runtime_root, trusted_uv_path, offline_guidance
from .runtime_process import run_owned


# Everything passed to uv is a constant or a validated absolute local target.
_PACKAGES = {
    "LIVE_PREVIEW": ("numpy>=1.26", "scipy>=1.13", "wgpu==0.33.0"),
    "LOCAL_CPU": ("numpy>=1.26", "scipy>=1.13"),
    "LOCAL_CUDA": (
        "numpy>=1.26", "scipy>=1.13", "warp-lang>=1.5", "torch>=2.4",
        "PyYAML>=6.0",
    ),
    "LOCAL_AMD_OPENCL": ("numpy==1.26.4", "scipy==1.14.1", "pyopencl>=2024.1"),
}
_PREFS = {
    "LIVE_PREVIEW": "live_preview_python_path",
    "LOCAL_CPU": "local_python_path",
    "LOCAL_CUDA": "local_python_path",
    "LOCAL_AMD_OPENCL": "amd_opencl_python_path",
}
_MODULES = {
    "numpy": "numpy",
    "scipy": "scipy",
    "wgpu": "wgpu",
    "warp-lang": "warp",
    "torch": "torch",
    "PyYAML": "yaml",
    "pyopencl": "pyopencl",
}
# The exact four tables pinned by worker/opencl_runner.py. This is a
# read-only convenience check, NOT a substitute for its full lock validation.
_LUT = {
    "TanhCore221R01.u32": "445915cd5f7755afd4e4336bfae60907fd06a5165c948813bd26da2a28c12a49",
    "ExpCore221R01.u32": "c026ec8f0a50eda09e8faf2b67af99e879985d59cfff7f26108cefb2dc3c499d",
    "Sqrt221R01.bin": "c0774fdb84709da8592ae26734d7a9efc3dc55ae0d2fe57e1ff8af75698a4110",
    "atan2f_public_table.json": "5530e538c50e1f9f063a08e116aa5d08329a9978dcde9f4df08fc518574b8677",
}
_MAX_LUT_BYTES = 16 << 20
_MAX_LOG = 32 << 10
_MARKER = "NEDO_MANAGED_SELF_CHECK="
_ACTIVE = frozenset({"queued", "installing", "checking", "cancelling"})
_REPARSE = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)


def _clean(text: object) -> str:
    """Use the same secret redactor as the local/GPUDock status API."""
    try:
        from .gpudock_client import _redact_secret_text
        return _redact_secret_text(str(text))
    except Exception:
        # E.g. a standalone interpreter without bpy. Never return unredacted
        # output on redactor import/runtime failure.
        return "[REDACTED]"


def _reject(message: str) -> dict:
    return {"ok": False, "state": "rejected", "message": message}


def _local_absolute(value: str | os.PathLike, *, require_exists: bool = False) -> Path:
    """Reject unsafe ancestors, including NTFS junctions, before mutation."""
    raw = os.fspath(value)
    if not isinstance(raw, str) or not raw.strip() or any(ord(c) < 32 for c in raw):
        raise ValueError("Choose an absolute, local directory.")
    if raw.startswith(("\\\\", "//")):
        raise ValueError("Network or device paths are not valid managed-runtime targets.")
    p = Path(raw).expanduser()
    if not p.is_absolute() or ".." in p.parts or p == Path(p.anchor):
        raise ValueError("Choose an absolute, non-root local path without traversal.")
    if os.name == "nt":
        import ctypes
        if ctypes.windll.kernel32.GetDriveTypeW(p.anchor) not in (2, 3, 6):
            raise ValueError("Managed runtime requires a local filesystem.")
        for part in p.parts[1:]:
            # Also reject ADS or Windows path aliases with stripped suffixes.
            reserved = getattr(os.path, "isreserved", None)
            if ":" in part or part.endswith((" ", ".")) or (
                reserved(part) if reserved is not None else Path(part).is_reserved()
            ):
                raise ValueError("Reserved Windows path component.")
    for current in (*reversed(p.parents), p):
        try:
            st = current.lstat()
        except FileNotFoundError:
            if require_exists:
                raise ValueError("Required local path does not exist.") from None
            continue
        if stat.S_ISLNK(st.st_mode) or getattr(st, "st_file_attributes", 0) & _REPARSE:
            raise ValueError("Managed runtime paths may not cross links or reparse points.")
    if p.resolve(strict=require_exists) != p:
        raise ValueError("Managed runtime path must be canonical.")
    return p


def _validate_root(value: str | os.PathLike) -> Path:
    root = _local_absolute(value)
    blocked = {Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve()}
    if os.name == "nt":
        for name in ("WINDIR", "ProgramFiles", "ProgramFiles(x86)"):
            if os.environ.get(name):
                blocked.add(Path(os.environ[name]).resolve())
    for prefix in blocked:
        if root == prefix or root.is_relative_to(prefix):
            raise ValueError("Do not place managed runtimes inside an existing Python or system installation.")
    for parent in (root, *root.parents):
        if (parent / "pyvenv.cfg").is_file() or (parent / "conda-meta").is_dir():
            raise ValueError("Do not place managed runtimes inside an existing virtual/Conda environment.")
    if root.exists() and not root.is_dir():
        raise ValueError("Managed runtime root must be a directory.")
    return root


def _trusted_uv() -> Path:
    found = trusted_uv_path()
    if not found:
        raise RuntimeError("uv was not found. Install uv separately or follow the offline instructions.")
    raw = Path(found)
    expected = "uv.exe" if os.name == "nt" else "uv"
    if not raw.is_absolute() or raw.name.lower() != expected or str(raw).startswith(("\\\\", "//")):
        raise ValueError("Only a local, absolute uv executable is allowed.")
    resolved = _local_absolute(raw, require_exists=True)
    if resolved.name.lower() != expected or not resolved.is_file():
        raise ValueError("Invalid uv executable.")
    _local_absolute(resolved, require_exists=True)
    if "windowsapps" in (part.lower() for part in resolved.parts):
        raise ValueError("Windows app aliases are not valid uv executables.")
    if os.name != "nt" and not os.access(resolved, os.X_OK):
        raise ValueError("uv executable is not executable.")
    return resolved


def _lut_check(value: str | os.PathLike | None) -> bool | None:
    if value is None or not str(value).strip():
        return None
    root = _local_absolute(value, require_exists=True)
    if not root.is_dir():
        raise ValueError("LUT path must be a directory.")
    for name, expected in _LUT.items():
        item = _local_absolute(root / name, require_exists=True)
        if not item.is_file() or not 0 < item.stat().st_size <= _MAX_LUT_BYTES:
            raise ValueError(f"Missing or oversized reviewed LUT: {name}")
        with item.open("rb") as f:
            digest = hashlib.sha256()
            remaining = _MAX_LUT_BYTES + 1
            while remaining:
                block = f.read(min(1 << 20, remaining))
                if not block:
                    break
                remaining -= len(block)
                digest.update(block)
        if remaining == 0 or digest.hexdigest() != expected:
            raise ValueError(f"Unverified local lookup table: {name}")
    return True


def _file_identity(path: Path) -> tuple[int, int, int, int]:
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


def _identity(path: Path) -> tuple[int, int]:
    st = path.lstat()
    return st.st_dev, st.st_ino


def _managed_python(gen: Path) -> Path:
    venv = gen / "venv"
    directory = venv / ("Scripts" if os.name == "nt" else "bin")
    _local_absolute(directory, require_exists=True)
    result = directory / ("python.exe" if os.name == "nt" else "python")
    # uv creates legitimate venv symlinks on POSIX. Resolve leaf links
    # one at a time, checking lexical containment BEFORE touching the next
    # target (including UNC). Never follow an external reparse chain.
    resolved = result
    for _ in range(12):
        _local_absolute(resolved.parent, require_exists=True)
        st = resolved.lstat()
        if stat.S_ISLNK(st.st_mode):
            target = os.readlink(resolved)
            if target.startswith(("\\\\", "//")):
                raise ValueError("Generated Python must not link to a network/device path.")
            next_path = Path(os.path.abspath(resolved.parent / target))
            if not next_path.is_relative_to(gen):
                raise ValueError("Generated Python links outside its managed runtime.")
            resolved = next_path
            continue
        if getattr(st, "st_file_attributes", 0) & _REPARSE:
            raise ValueError("Unexpected generated Python reparse point.")
        if not stat.S_ISREG(st.st_mode) or not resolved.is_relative_to(gen):
            raise ValueError("The generated Python does not belong to this managed runtime.")
        break
    else:
        raise ValueError("Generated Python has a cyclic or excessively long link chain.")
    if not re.fullmatch(r"python(?:3(?:\.\d+)?)?(?:\.exe)?", resolved.name, flags=re.I):
        raise ValueError("Unexpected executable in managed environment.")
    _local_absolute(resolved, require_exists=True)
    return result


def _isolated_env(gen: Path) -> dict[str, str]:
    """Never inherit pip/uv overrides, PYTHONPATH, user site, or project config."""
    keep = {
        "PATH", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "PATHEXT",
        "USERPROFILE", "HOME", "HOMEDRIVE", "HOMEPATH", "APPDATA", "LOCALAPPDATA",
        "PROGRAMDATA", "PROGRAMFILES", "PROGRAMFILES(X86)", "NUMBER_OF_PROCESSORS",
        "OS", "PROCESSOR_ARCHITECTURE", "LANG", "LC_ALL", "SSL_CERT_FILE", "SSL_CERT_DIR",
        "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "HTTP_PROXY", "HTTPS_PROXY",
        "ALL_PROXY", "NO_PROXY",
    }
    env = {k: v for k, v in os.environ.items() if k.upper() in keep}
    # Do not let inherited PATH redirect subprocess/DLL discovery. The uv
    # executable is passed by its absolute trusted path, not by a search.
    for k in list(env):
        if k.upper() == "PATH":
            env.pop(k)
    if os.name == "nt":
        system = Path(os.environ.get("SYSTEMROOT", r"C:\Windows"))
        env["PATH"] = os.pathsep.join([str(system / "System32"), str(system)])
    else:
        env["PATH"] = os.pathsep.join(("/usr/bin", "/bin", "/usr/local/bin"))
    private = {
        "HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "HOMEDRIVE", "HOMEPATH",
    }
    env = {k: v for k, v in env.items() if k.upper() not in private}
    env.update({
        "HOME": str(gen / "home"),
        "USERPROFILE": str(gen / "home"),
        "LOCALAPPDATA": str(gen / "localappdata"),
        "APPDATA": str(gen / "appdata"),
        "XDG_DATA_HOME": str(gen / "xdg-data"),
        "XDG_CONFIG_HOME": str(gen / "xdg-config"),
        "XDG_CACHE_HOME": str(gen / "xdg-cache"),
        "TORCH_HOME": str(gen / "cache" / "torch"),
        "CUDA_CACHE_PATH": str(gen / "cache" / "cuda"),
        "TRITON_CACHE_DIR": str(gen / "cache" / "triton"),
        "WARP_CACHE_PATH": str(gen / "cache" / "warp"),
        "UV_PYTHON_INSTALL_DIR": str(gen / "python"),
        "UV_PYTHON_BIN_DIR": str(gen / "bin"),
        "UV_CACHE_DIR": str(gen / "cache"),
        "UV_TOOL_DIR": str(gen / "tools"),
        "UV_TOOL_BIN_DIR": str(gen / "tool-bin"),
        "UV_NO_CONFIG": "1",
        "UV_NO_PROGRESS": "1",
        "UV_NO_MODIFY_PATH": "1",
        "UV_LINK_MODE": "copy",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONIOENCODING": "utf-8",
        "TMP": str(gen / "tmp"),
        "TEMP": str(gen / "tmp"),
        "TMPDIR": str(gen / "tmp"),
    })
    return env


def _proxy_secrets(env: dict[str, str]) -> tuple[str, ...]:
    sensitive = set()
    for key, value in env.items():
        if key.upper() not in {"HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"} or not value:
            continue
        sensitive.add(value)
        try:
            parsed = urlsplit(value if "://" in value else "//" + value)
            for piece in (parsed.username, parsed.password):
                if piece:
                    sensitive.update({piece, unquote(piece)})
        except ValueError:
            pass
    return tuple(sorted(sensitive, key=len, reverse=True))


def _version_ok(version: str, spec: str) -> bool:
    """Small allowlisted version check; no external packaging dependency."""
    match = re.fullmatch(r"([a-zA-Z0-9-]+)(>=|==)([0-9.]+)", spec)
    if not match:
        return False
    target = tuple(map(int, match.group(3).split(".")))
    if match.group(2) == "==":
        return version == match.group(3)
    got = re.match(r"^(\d+(?:\.\d+)*)(.*)$", version)
    if not got:
        return False
    tail = got.group(2)
    if tail and not re.fullmatch(r"(?:\.post\d+)?(?:\+[A-Za-z0-9.-]+)?", tail):
        # Deliberately refuse pre-release/development candidates.
        return False
    values = tuple(map(int, got.group(1).split(".")))
    length = max(len(values), len(target))
    return values + (0,) * (length-len(values)) >= target + (0,) * (length-len(target))


# Same OS shared-memory primitive as the actual Live Preview host/worker,
# with no solver assets, GPU work, ACL changes, or protocol mutation.
_IPC_CHECK_CODE = """
import hashlib, sys
from multiprocessing import shared_memory
try:
    options = {"name": sys.argv[1], "create": False}
    if sys.version_info >= (3, 13):
        options["track"] = False
    memory = shared_memory.SharedMemory(**options)
    try:
        if len(memory.buf) < 64:
            raise ValueError
        challenge = bytes(memory.buf[:32])
        if bytes(memory.buf[32:64]) != bytes(32):
            raise ValueError
        memory.buf[32:64] = hashlib.sha256(b"nedo-managed-ipc-v1" + challenge).digest()
    finally:
        memory.close()
except Exception:
    # Do not print paths, object names, contents or a raw exception.
    raise SystemExit(23)
"""


class _LivePreviewIPCError(RuntimeError):
    """Imported dependencies are not enough if host/worker memory is blocked."""


def _verify_live_preview_ipc(python: Path, execute) -> None:
    """Prove our current host and this exact managed interpreter can share RW memory."""
    from multiprocessing import shared_memory

    memory = None
    try:
        challenge = os.urandom(32)
        expected = hashlib.sha256(b"nedo-managed-ipc-v1" + challenge).digest()
        options = {"create": True, "size": 64}
        if sys.version_info >= (3, 13):
            options["track"] = False
        memory = shared_memory.SharedMemory(**options)
        memory.buf[:64] = challenge + bytes(32)
        # The OS object name travels only to the owned child, never logs.
        # Do not pass the challenge/answer in argv or trust success stdout.
        execute([str(python), "-I", "-B", "-c", _IPC_CHECK_CODE, memory.name],
                timeout=15, executable=python)
        if bytes(memory.buf[:64]) != challenge + expected:
            raise _LivePreviewIPCError()
    except InterruptedError:
        raise
    except Exception:
        raise _LivePreviewIPCError(
            "Live Preview host/managed Python shared-memory read/write check failed. "
            "No interpreter path was changed. Use a reviewed working interpreter "
            "and run the existing Live Preview probe; do not weaken system permissions."
        ) from None
    finally:
        if memory is not None:
            try:
                try:
                    memory.close()
                finally:
                    try:
                        memory.unlink()
                    except FileNotFoundError:
                        # Older POSIX Python's independent resource_tracker may
                        # unlink the dedicated test block before our close.
                        pass
            except Exception:
                raise _LivePreviewIPCError(
                    "Could not safely close the dedicated Live Preview shared-memory test."
                ) from None


def _probe_code(profile: str) -> str:
    pairs = {pkg.partition(">")[0].partition("=")[0]:
             _MODULES[pkg.partition(">")[0].partition("=")[0]] for pkg in _PACKAGES[profile]}
    return (
        "import importlib, importlib.metadata, json, sys\n"
        f"pairs={pairs!r}\n"
        "packages={}\n"
        "for dist, mod in pairs.items():\n"
        "    importlib.import_module(mod)\n"
        "    packages[dist]=importlib.metadata.version(dist)\n"
        "cuda_available=False\n"
        "warp_cuda_available=False\n"
        + ("import torch, warp\n"
           "cuda_available=bool(torch.cuda.is_available())\n"
           "warp_cuda_available=bool(warp.is_cuda_available())\n" if profile == "LOCAL_CUDA" else "")
        + f"print({_MARKER!r}+json.dumps(dict(ok=True,python_version=list(sys.version_info[:3]),"
          "prefix=sys.prefix,packages=packages,cuda_available=cuda_available,"
          "warp_cuda_available=warp_cuda_available)))\n"
    )


_AMD_OPENCL_PYTHON_VERSION: tuple[int, int, int] = (3, 12, 5)


def _parse_probe(raw: str, gen: Path, profile: str) -> dict:
    rows = [line[len(_MARKER):] for line in raw.splitlines() if line.startswith(_MARKER)]
    if len(rows) != 1 or len(rows[0]) > 8192:
        raise RuntimeError("Managed Python self-check did not produce one valid receipt.")
    try:
        result = json.loads(rows[0])
        ver = result["python_version"]
        pkgs = result["packages"]
        if (
            result["ok"] is not True
            or not isinstance(ver, list) or len(ver) != 3
            or any(type(v) is not int for v in ver) or ver[:2] != [3, 12]
            or (profile == "LOCAL_AMD_OPENCL" and ver != list(_AMD_OPENCL_PYTHON_VERSION))
            or Path(result["prefix"]).resolve() != (gen / "venv").resolve()
            or type(pkgs) is not dict
            or set(pkgs) != {x.partition(">")[0].partition("=")[0] for x in _PACKAGES[profile]}
        ):
            raise ValueError
        for spec in _PACKAGES[profile]:
            name = spec.partition(">")[0].partition("=")[0]
            if type(pkgs[name]) is not str or not _version_ok(pkgs[name], spec):
                raise ValueError
        if profile == "LOCAL_CUDA" and (
            result.get("cuda_available") is not True
            or result.get("warp_cuda_available") is not True
        ):
            raise RuntimeError("CUDA or Warp CUDA self-check failed; no preference will be changed.")
    except (TypeError, ValueError, KeyError, AttributeError) as exc:
        raise RuntimeError("Managed Python version, packages or prefix failed self-check.") from exc
    # Build an allowlisted receipt, not arbitrary child JSON.
    return {"python_version": ver, "packages": dict(pkgs),
            "cuda_available": result.get("cuda_available") is True,
            "warp_cuda_available": result.get("warp_cuda_available") is True}


def _weight_guidance() -> dict:
    # Never execute a discovered checkout or deserialize a checkpoint merely
    # for bootstrapping. Check the user's existing explicit runtime pointers.
    weights = os.environ.get("NEDO_WEIGHTS_PATH", "").strip()
    upstream = os.environ.get("NEDO_UPSTREAM_DIR", "").strip()
    present_weights = present_upstream = False
    for value, kind in ((weights, "weights"), (upstream, "upstream")):
        if not value:
            continue
        try:
            candidate = Path(value).expanduser()
            if not candidate.is_absolute() or str(candidate).startswith(("\\\\", "//")):
                continue
            if kind == "weights":
                present_weights = candidate.suffix == ".pt" and candidate.is_file() and candidate.stat().st_size > 0
            else:
                present_upstream = candidate.is_dir() and (candidate / "nedo").is_dir()
        except OSError:
            pass
    return {"weights_path_present": present_weights, "upstream_path_present": present_upstream,
            "note": "Use reviewed NeDO checkout and weights; run the existing solver probe before solving."}


_LOCK = threading.RLock()
_STATE: dict = {"ok": True, "state": "idle", "phase": "", "install_id": "", "profile": "",
                "message": "", "log": "", "python_path": "", "overwrite": False}
_CANCEL: threading.Event | None = None
_APPLIED: str = ""
_GENERATION: tuple[Path, tuple[int, int], tuple[int, int, int, int], str] | None = None


def get_managed_runtime_status() -> dict:
    """JSON-serializable snapshot, never exposes subprocess objects or raw logs."""
    with _LOCK:
        return copy.deepcopy(_STATE)


def _phase(install_id: str, state: str, phase: str, message: str) -> None:
    with _LOCK:
        if _STATE["install_id"] == install_id and _STATE["state"] != "cancelling":
            _STATE.update(state=state, phase=phase, message=message)


def _read_owner(marker: Path) -> bytes:
    _local_absolute(marker, require_exists=True)
    with marker.open("rb") as f:
        return f.read(33)


def _cleanup(gen: Path, owner: tuple[int, int], install_id: str) -> bool:
    """Only delete this attempt's own incomplete generation; never a profile."""
    try:
        _local_absolute(gen, require_exists=True)
        marker = gen / ".install-owner"
        _local_absolute(marker, require_exists=True)
        if (
            _identity(gen) != owner
            or gen.name != install_id
            or marker.stat().st_size != len(install_id)
            or _read_owner(marker) != install_id.encode("ascii")
            or (gen / "managed-runtime.json").exists()
        ):
            return False
        # rmtree does not follow symlink directories or (Python >=3.8) NTFS
        # junction targets. Root and ancestors above were checked separately.
        shutil.rmtree(gen)
        return not gen.exists()
    except (OSError, ValueError):
        return False


def _worker(install_id: str, profile: str, root: Path, overwrite: bool,
            lut_path: str | None, cancel: threading.Event) -> None:
    global _GENERATION
    gen = root / profile / install_id
    identity = None
    uv = None
    uv_identity = None
    secrets: tuple[str, ...] = ()

    def emit(line: str) -> None:
        # Remove configured proxy credentials as well as arbitrary secrets
        # caught by the established gpudock redactor. Never emit raw receipts.
        if line.startswith(_MARKER):
            return
        safe = str(line)
        for value in secrets:
            safe = safe.replace(value, "[REDACTED]")
        safe = _clean(safe)
        with _LOCK:
            if _STATE["install_id"] == install_id:
                _STATE["log"] = (_STATE["log"] + safe.rstrip("\r\n") + "\n")[-_MAX_LOG:]

    def check_cancel() -> None:
        if cancel.is_set():
            raise InterruptedError("Installation cancelled.")

    def execute(command: list[str], *, timeout: float, executable: Path) -> str:
        check_cancel()
        if command[0] != str(executable) or not all(type(x) is str for x in command):
            raise ValueError("Unexpected managed installer command.")
        _local_absolute(gen, require_exists=True)
        if _identity(gen) != identity or _read_owner(gen / ".install-owner") != install_id.encode("ascii"):
            raise ValueError("Managed generation identity changed.")
        # uv is re-resolved before each launch, interpreter belongs to the
        # same newly-created managed generation. No shell, configurable
        # command templates, external scripts or arbitrary user arguments.
        if executable == uv:
            if _trusted_uv() != uv or _file_identity(uv) != uv_identity:
                raise ValueError("uv path changed during installation.")
        elif executable != _managed_python(gen):
            raise ValueError("Managed Python path changed during installation.")
        return run_owned(command, cwd=gen, env=env, cancel=cancel,
                         timeout=timeout, on_output=emit)

    try:
        check_cancel()
        _phase(install_id, "installing", "validating", "Validating managed installation paths.")
        uv = _trusted_uv()
        uv_identity = _file_identity(uv)
        lut_verified = _lut_check(lut_path) if profile == "LOCAL_AMD_OPENCL" else None
        if lut_path and profile != "LOCAL_AMD_OPENCL":
            raise ValueError("LUT path is only valid for LOCAL_AMD_OPENCL.")
        root = _validate_root(root)
        profile_path = root / profile
        _local_absolute(profile_path)
        profile_path.mkdir(parents=True, exist_ok=True)
        _local_absolute(profile_path, require_exists=True)
        check_cancel()
        gen.mkdir(exist_ok=False)
        _local_absolute(gen, require_exists=True)
        identity = _identity(gen)
        with (gen / ".install-owner").open("x", encoding="utf-8") as f:
            f.write(install_id)
        for name in ("tmp", "home", "localappdata", "appdata", "xdg-data", "xdg-config", "xdg-cache"):
            (gen / name).mkdir()
        env = _isolated_env(gen)
        secrets = _proxy_secrets(env)
        selector = "3.12.5" if profile == "LOCAL_AMD_OPENCL" else "3.12"
        _phase(install_id, "installing", "python", "Creating an isolated uv-managed Python environment.")
        execute([str(uv), "--no-config", "venv", "--python", selector, "--managed-python",
                 str(gen / "venv")], timeout=600, executable=uv)
        python = _managed_python(gen)
        if profile == "LIVE_PREVIEW":
            # Cheap stdlib gate before installing wgpu/NumPy/SciPy. An
            # interpreter whose process security boundary blocks IPC cannot
            # function as this Blender host's Live Preview worker.
            _phase(install_id, "checking", "live_preview_ipc",
                   "Checking Live Preview host/worker shared-memory read/write.")
            _verify_live_preview_ipc(python, execute)
        _phase(install_id, "installing", "packages", "Installing the allowlisted dependency profile.")
        backend = ["--torch-backend", "auto"] if profile == "LOCAL_CUDA" else []
        execute([str(uv), "--no-config", "pip", "install", "--python", str(python), *backend,
                 "--only-binary", ":all:", "--link-mode", "copy", *_PACKAGES[profile]],
                timeout=1800, executable=uv)
        _phase(install_id, "checking", "self_check", "Checking imports, versions and interpreter identity.")
        raw = execute([str(python), "-I", "-B", "-c", _probe_code(profile)],
                      timeout=120, executable=python)
        receipt = _parse_probe(raw, gen, profile)
        receipt["lut_verified"] = lut_verified
        if profile == "LIVE_PREVIEW":
            receipt["shared_memory_verified"] = True
        if profile == "LOCAL_CUDA":
            receipt.update(_weight_guidance())
        check_cancel()
        # This installer checks dependency readiness. CUDA and AMD still
        # require the existing complete backend qualification path, and CPU
        # requires explicitly selected reviewed experimental solver inputs.
        solver_ready = False
        message = "Environment installed and import/version checks passed. Run the existing backend probe before solving."
        if profile == "LOCAL_AMD_OPENCL":
            message = "AMD dependency environment installed. A reviewed native runtime JSON, weights, Warp and full OpenCL probe are still required."
        elif profile == "LOCAL_CPU":
            message = "CPU dependency environment installed. Real NeDO CPU solving still requires explicit reviewed experimental inputs."
        # Serialize cancellation versus publication. Keep the generation in
        # place: virtual environment launcher paths must not be relocated.
        with _LOCK:
            check_cancel()
            _managed_python(gen)
            if _identity(gen) != identity:
                raise RuntimeError("Managed generation identity changed during installation.")
            manifest = {"schema": 1, "profile": profile, "install_id": install_id,
                        "python_path": str(python), "self_check": receipt,
                        "solver_ready": solver_ready}
            target = gen / "managed-runtime.json"
            pending = gen / ".managed-runtime-receipt"
            with pending.open("x", encoding="utf-8") as f:
                json.dump(manifest, f, ensure_ascii=False, sort_keys=True)
                f.flush()
                os.fsync(f.fileno())
            if target.exists():
                raise RuntimeError("Unexpected managed runtime receipt already exists.")
            os.replace(pending, target)
            _GENERATION = gen, identity, _file_identity(python), _receipt_sha(target)
            _STATE.update(ok=True, state="succeeded", phase="complete", message=message,
                          python_path=str(python), self_check=receipt,
                          solver_ready=solver_ready, install_dir=str(gen))
    except Exception as exc:
        cancelled = cancel.is_set() or isinstance(exc, InterruptedError)
        cleaned = identity is None or _cleanup(gen, identity, install_id)
        message = "Installation cancelled." if cancelled else _clean(str(exc))
        # Only an incomplete owned attempt is eligible for removal.
        if not cleaned:
            message += " Incomplete owned directory retained because safe cleanup could not be verified."
        with _LOCK:
            if _STATE["install_id"] == install_id:
                _STATE.update(ok=False, state="cancelled" if cancelled else "failed",
                              phase="complete", message=message, cleanup_complete=cleaned,
                              python_path="", solver_ready=False)
                if not cancelled and isinstance(exc, _LivePreviewIPCError):
                    _STATE.update(error_stage="live_preview_ipc",
                                  error_code="LIVE_PREVIEW_IPC_CHECK_FAILED")


def install_managed_runtime(profile: str, *, install_root: str | os.PathLike | None = None,
                            overwrite: bool = False, authorized: bool = False,
                            lut_path: str | None = None) -> dict:
    """Explicitly authorize starting one background uv-managed installation."""
    global _CANCEL, _GENERATION
    if authorized is not True:
        return _reject("Managed installation requires explicit user authorization.")
    if not isinstance(profile, str) or profile not in _PACKAGES:
        return _reject("Unknown managed runtime profile.")
    if type(overwrite) is not bool or (lut_path is not None and not isinstance(lut_path, str)):
        return _reject("Invalid managed installation parameters.")
    # Do not silently substitute a different destination. Reject path mistakes
    # before scheduling any worker or creating any directory.
    try:
        root = _validate_root(install_root if install_root is not None else default_managed_runtime_root())
    except (TypeError, ValueError, OSError):
        return _reject("Invalid or unsafe managed runtime root.")
    with _LOCK:
        if _STATE["state"] in _ACTIVE:
            return _reject("Another managed installation is in progress.")
        install_id = uuid.uuid4().hex
        cancel = threading.Event()
        _CANCEL = cancel
        _GENERATION = None
        _STATE.clear()
        _STATE.update(ok=True, state="queued", phase="queued", profile=profile,
                      install_id=install_id, overwrite=overwrite, python_path="",
                      message="Managed installation queued.", log="", solver_ready=False,
                      offline_guidance=offline_guidance(profile, root))
        worker = threading.Thread(target=_worker, name="nedo-managed-" + install_id[:8],
                                  args=(install_id, profile, root, overwrite, lut_path, cancel),
                                  daemon=True)
        try:
            worker.start()
        except RuntimeError:
            _STATE.update(ok=False, state="failed", phase="complete",
                          message="Could not start the managed installation worker.")
        return get_managed_runtime_status()


def cancel_managed_runtime_install() -> dict:
    """Request cancellation of this install only; cleanup occurs after tree exit."""
    with _LOCK:
        if _STATE["state"] in _ACTIVE and _CANCEL is not None:
            _CANCEL.set()
            _STATE.update(state="cancelling", phase="cancelling", message="Cancelling the managed installation.")
        return get_managed_runtime_status()


def _receipt_sha(path: Path) -> str:
    with path.open("rb") as f:
        raw = f.read(16385)
    if len(raw) > 16384:
        raise ValueError("Oversized managed runtime receipt.")
    return hashlib.sha256(raw).hexdigest()


def apply_managed_runtime_result(prefs, status: dict | None = None) -> dict:
    """Main-thread-only preference application, at most once per generation.

    Never trust a caller-supplied status/path: compare generation identity and
    use the current internal verified result; do not change backend selection.
    """
    global _APPLIED
    with _LOCK:
        current = _STATE
        install_id = current.get("install_id")
        if current.get("state") != "succeeded" or _GENERATION is None:
            return _reject("No successful managed installation is available.")
        if status is not None and (not isinstance(status, dict) or status.get("install_id") != install_id):
            return _reject("Managed installation status is stale.")
        field = _PREFS[current["profile"]]
        try:
            gen, identity, executable_identity, receipt_sha = _GENERATION
            if _identity(gen) != identity or str(_managed_python(gen)) != current["python_path"]:
                return _reject("The verified managed Python is no longer available.")
            manifest = _local_absolute(gen / "managed-runtime.json", require_exists=True)
            if (not manifest.is_file() or _receipt_sha(manifest) != receipt_sha
                    or _file_identity(Path(current["python_path"])) != executable_identity):
                return _reject("Managed runtime verification receipt is missing.")
        except (OSError, ValueError):
            return _reject("The verified managed Python is no longer available.")
        result = {"ok": True, "state": "succeeded", "applied": False,
                  "python_path": current["python_path"], "preference": field,
                  "install_id": install_id}
        if _APPLIED == install_id:
            return {**result, "message": "Managed preference result already processed."}
        if prefs is None:
            return {**result, "ok": False, "message": "Add-on preferences are not available."}
        try:
            existing = str(getattr(prefs, field, "") or "").strip()
            if existing and not current["overwrite"]:
                _APPLIED = install_id
                return {**result, "message": "Existing manually configured Python path preserved."}
            setattr(prefs, field, current["python_path"])
        except (AttributeError, TypeError, ValueError, RuntimeError):
            return {**result, "ok": False, "message": "Could not update managed Python preference."}
        _APPLIED = install_id
        return {**result, "applied": True, "message": "Managed Python preference applied."}
