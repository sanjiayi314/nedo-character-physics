# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib worker Python discovery, single-pass capability probing, and TTL+mtime caching.

Strictly free of ``bpy`` imports so it is safe to run on background threads and in headless tests.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Mapping

_PYTHON_PROBE_CACHE_TTL_S = 60.0
_PY_LAUNCHER_CACHE_TTL_S = 60.0
_PROBE_CACHE_LOCK = threading.Lock()
_PYTHON_PROBE_CACHE: dict[tuple[str, str], tuple[float, tuple[int, int, int, int], "_PythonProbeResult"]] = {}
_PY_LAUNCHER_CACHE: dict[tuple[str, str], tuple[float, tuple[int, int, int, int], str]] = {}

_COMBINED_IMPORT_PROBE_CODE = (
    "import importlib, importlib.util, json, os, site, sys\n"
    "def _chk():\n"
    "    return importlib.util.find_spec('numpy') is not None, importlib.util.find_spec('wgpu') is not None\n"
    "has_np, has_wgpu = _chk()\n"
    "used_user = False\n"
    "if not (has_np and has_wgpu):\n"
    "    try:\n"
    "        us = site.getusersitepackages()\n"
    "        paths = [us] if isinstance(us, str) else list(us or ())\n"
    "        added = False\n"
    "        for p in paths:\n"
    "            if p and os.path.isdir(p) and p not in sys.path:\n"
    "                sys.path.append(p)\n"
    "                added = True\n"
    "        if added:\n"
    "            importlib.invalidate_caches()\n"
    "            has_np2, has_wgpu2 = _chk()\n"
    "            if has_np2 != has_np or has_wgpu2 != has_wgpu:\n"
    "                used_user = True\n"
    "            has_np, has_wgpu = has_np2, has_wgpu2\n"
    "    except Exception:\n"
    "        pass\n"
    "print('NEDO_PY_PROBE:' + json.dumps({'ok': True, 'executable': sys.executable, 'has_numpy': has_np, 'has_wgpu': has_wgpu, 'used_user_site': used_user}))\n"
)


@dataclass(frozen=True)
class _PythonProbeResult:
    ok: bool
    has_numpy: bool
    has_wgpu: bool
    executable: str = ""
    used_user_site: bool = False
    error: str = ""


@dataclass(frozen=True)
class _PythonResolveSnapshot:
    backend: str
    explicit_source: tuple[str, str] | None
    pref_fallback_paths: tuple[str, ...]
    sanitized_env: dict[str, str]
    blender_bin: str
    runtime_root: Path | None = None
    lp: Any = None


def clear_live_preview_probe_caches() -> None:
    """Clear in-process Python capability and py.exe launcher caches."""
    with _PROBE_CACHE_LOCK:
        _PYTHON_PROBE_CACHE.clear()
        _PY_LAUNCHER_CACHE.clear()


def _is_windows_store_stub(path: Path) -> bool:
    if sys.platform != "win32":
        return False
    low = str(path).lower().replace("/", "\\")
    return "\\microsoft\\windowsapps\\" in low


def _is_unc_path(raw: str) -> bool:
    """Return True if ``raw`` is a Windows UNC, mixed-separator UNC, device, or extended-length path."""
    s = str(raw or "").strip()
    if sys.platform == "win32":
        norm = s.replace("/", "\\").lower()
        return norm.startswith("\\\\")
    return False


def _build_sanitized_subprocess_env() -> dict[str, str]:
    """Return an isolated environment stripped of Blender Python overrides."""
    env = os.environ.copy()
    for key in (
        "PYTHONHOME",
        "PYTHONPATH",
        "PYTHONSTARTUP",
        "BLENDER_SYSTEM_SCRIPTS",
        "BLENDER_USER_SCRIPTS",
        "BLENDER_SYSTEM_DATAFILES",
        "BLENDER_USER_DATAFILES",
    ):
        env.pop(key, None)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    return env


def _stat_file_stamp(raw_path: str) -> tuple[int, int, int, int] | None:
    try:
        st1 = os.stat(raw_path)
        resolved = str(Path(raw_path).resolve())
        st2 = os.stat(resolved) if resolved != raw_path else st1
        return (int(st1.st_mtime_ns), int(st1.st_size), int(st2.st_mtime_ns), int(st2.st_size))
    except OSError:
        return None


def _env_cache_fingerprint(env: Mapping[str, str]) -> str:
    keys = ("PYTHONNOUSERSITE", "PYTHONUSERBASE", "VIRTUAL_ENV", "CONDA_PREFIX", "PATH", "PYTHONHOME", "PYTHONPATH")
    payload = "\x00".join(f"{k}={env.get(k, '')}" for k in keys)
    return hashlib.sha256(payload.encode("utf-8", errors="replace")).hexdigest()[:24]


def _validate_python_executable(
    raw_path: str | Path,
    *,
    allow_embedded_blender_python: bool = False,
    blender_bin: str = "",
) -> tuple[bool, str, str]:
    """Validate that ``raw_path`` is a local executable Python interpreter (never Blender GUI binary)."""
    raw_s = str(raw_path or "").strip()
    if not raw_s:
        return False, "", "Empty Python executable path."
    if _is_unc_path(raw_s):
        return False, "", f"Network UNC or device Python path is not allowed: {raw_s!r}."

    p = Path(raw_s)
    if not p.is_absolute():
        return False, "", f"Python executable path must be absolute: {raw_s!r}."
    if sys.platform == "win32":
        if not (len(p.drive) == 2 and p.drive[0].isalpha() and p.drive[1] == ":" and p.root == "\\"):
            return False, "", f"Windows Python executable must use a local drive-letter path: {raw_s!r}."
    if _is_windows_store_stub(p):
        return False, "", f"Windows Store Python alias is not a usable worker interpreter: {raw_s!r}."
    try:
        if not p.is_file():
            return False, "", f"Python executable not found: {raw_s!r}."
        abs_str = os.path.abspath(str(p))
        resolved_p = p.resolve()
        resolved_str = str(resolved_p)
        resolved_cf = resolved_str.casefold()
    except OSError as exc:
        return False, "", f"Cannot inspect Python executable {raw_s!r}: {exc}"

    if _is_unc_path(resolved_str):
        return False, "", f"Resolved Python executable points to a network UNC or device path: {resolved_str!r}."
    if sys.platform == "win32":
        if not (
            len(resolved_p.drive) == 2
            and resolved_p.drive[0].isalpha()
            and resolved_p.drive[1] == ":"
            and resolved_p.root == "\\"
        ):
            return False, "", f"Resolved Windows Python executable must use a local drive-letter path: {resolved_str!r}."
    if _is_windows_store_stub(resolved_p):
        return False, "", f"Resolved Python executable points to a Windows Store alias: {resolved_str!r}."

    if sys.platform == "win32":
        if p.suffix.lower() != ".exe":
            return False, "", f"Windows Python executable must end with .exe: {abs_str!r}."
    else:
        if not os.access(abs_str, os.X_OK):
            return False, "", f"Python executable is not marked executable: {abs_str!r}."

    stem_low = p.stem.lower()
    if (blender_bin and resolved_cf == blender_bin) or stem_low == "blender" or stem_low.startswith("blender-"):
        return False, "", f"Blender application binary cannot be used as worker Python: {abs_str!r}."

    if not allow_embedded_blender_python and sys.executable:
        try:
            if resolved_cf == str(Path(sys.executable).resolve()).casefold():
                return False, "", f"Blender's embedded Python cannot be used for GPU Live Preview: {abs_str!r}."
        except OSError:
            pass

    if not (stem_low == "py" or stem_low.startswith("python")):
        return False, "", f"Executable does not look like a Python interpreter: {abs_str!r}."

    return True, abs_str, ""


def _probe_python_capabilities(
    py_exe: str,
    *,
    env: Mapping[str, str],
    timeout_s: float = 6.0,
    use_cache: bool = True,
) -> _PythonProbeResult:
    """Single-subprocess capability probe checking both ``numpy`` and ``wgpu`` (isolated + user-site fallback)."""
    norm_key = os.path.abspath(str(py_exe)).casefold()
    env_fp = _env_cache_fingerprint(env)
    stamp = _stat_file_stamp(py_exe)
    now = time.monotonic()

    if use_cache and stamp is not None:
        with _PROBE_CACHE_LOCK:
            cached = _PYTHON_PROBE_CACHE.get((norm_key, env_fp))
            if cached is not None:
                c_ts, c_stamp, c_res = cached
                if (now - c_ts) <= _PYTHON_PROBE_CACHE_TTL_S and c_stamp == stamp:
                    return c_res

    creationflags = int(getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)) if sys.platform == "win32" else 0
    try:
        proc = subprocess.run(
            [py_exe, "-B", "-s", "-c", _COMBINED_IMPORT_PROBE_CODE],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=float(timeout_s),
            env=dict(env),
            creationflags=creationflags,
        )
        res: _PythonProbeResult | None = None
        if proc.returncode == 0:
            for line in reversed((proc.stdout or "").splitlines()):
                line = line.strip()
                if line.startswith("NEDO_PY_PROBE:"):
                    data = json.loads(line[len("NEDO_PY_PROBE:"):])
                    has_np = bool(data.get("has_numpy", False))
                    has_wgpu = bool(data.get("has_wgpu", False))
                    err = ""
                    if not has_np:
                        err = "ModuleNotFoundError: No module named 'numpy'"
                    elif not has_wgpu:
                        err = "ModuleNotFoundError: No module named 'wgpu'"
                    res = _PythonProbeResult(
                        ok=True,
                        has_numpy=has_np,
                        has_wgpu=has_wgpu,
                        executable=str(data.get("executable", "") or ""),
                        used_user_site=bool(data.get("used_user_site", False)),
                        error=err,
                    )
                    break
        if res is None:
            detail = (proc.stderr or proc.stdout or "").strip()[-300:]
            res = _PythonProbeResult(
                ok=False,
                has_numpy=False,
                has_wgpu=False,
                error=detail or f"Interpreter exited with code {proc.returncode}",
            )
    except Exception as exc:
        res = _PythonProbeResult(ok=False, has_numpy=False, has_wgpu=False, error=str(exc))

    if use_cache and stamp is not None:
        with _PROBE_CACHE_LOCK:
            _PYTHON_PROBE_CACHE[(norm_key, env_fp)] = (time.monotonic(), stamp, res)
    return res


def _probe_python_imports(
    py_exe: str,
    *,
    require_wgpu: bool,
    env: Mapping[str, str],
    timeout_s: float = 6.0,
) -> tuple[bool, str]:
    """Verify candidate is a working Python interpreter with required imports."""
    cap = _probe_python_capabilities(py_exe, env=env, timeout_s=timeout_s, use_cache=True)
    if not cap.ok:
        return False, cap.error
    if require_wgpu:
        if cap.has_numpy and cap.has_wgpu:
            return True, ""
        if not cap.has_numpy:
            return False, "ModuleNotFoundError: No module named 'numpy'"
        return False, "ModuleNotFoundError: No module named 'wgpu'"
    if cap.has_numpy:
        return True, ""
    return False, "ModuleNotFoundError: No module named 'numpy'"


def _resolve_py_launcher_exe(
    py_launcher: Path,
    env: Mapping[str, str] | None = None,
    *,
    blender_bin: str = "",
) -> str:
    """Validate and resolve the Windows ``py.exe`` launcher to an actual ``python.exe`` path using sanitized env."""
    ok_launcher, abs_launcher, _err = _validate_python_executable(
        py_launcher,
        allow_embedded_blender_python=False,
        blender_bin=blender_bin,
    )
    if not ok_launcher:
        return ""
    run_env = dict(env) if env is not None else _build_sanitized_subprocess_env()
    env_fp = _env_cache_fingerprint(run_env)
    norm_key = abs_launcher.casefold()
    stamp = _stat_file_stamp(abs_launcher)
    now = time.monotonic()

    if stamp is not None:
        with _PROBE_CACHE_LOCK:
            cached = _PY_LAUNCHER_CACHE.get((norm_key, env_fp))
            if cached is not None:
                c_ts, c_stamp, c_resolved = cached
                if (now - c_ts) <= _PY_LAUNCHER_CACHE_TTL_S and c_stamp == stamp:
                    if not c_resolved or Path(c_resolved).is_file():
                        return c_resolved

    resolved_out = ""
    try:
        creationflags = int(getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)) if sys.platform == "win32" else 0
        out = subprocess.check_output(
            [abs_launcher, "-c", "import sys; print(sys.executable)"],
            stderr=subprocess.DEVNULL,
            timeout=5.0,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=run_env,
            creationflags=creationflags,
        ).strip()
        if out:
            line = out.splitlines()[-1].strip()
            ok, abs_py, _err2 = _validate_python_executable(
                line,
                allow_embedded_blender_python=False,
                blender_bin=blender_bin,
            )
            if ok:
                resolved_out = abs_py
    except Exception:
        pass

    if stamp is not None:
        with _PROBE_CACHE_LOCK:
            _PY_LAUNCHER_CACHE[(norm_key, env_fp)] = (time.monotonic(), stamp, resolved_out)
    return resolved_out


def _candidate_worker_pythons_from_snapshot(snapshot: _PythonResolveSnapshot) -> list[str]:
    """Thread-safe candidate discovery from a main-thread ``_PythonResolveSnapshot`` (zero ``bpy`` access)."""
    backend = snapshot.backend
    sanitized_env = snapshot.sanitized_env
    blender_bin = snapshot.blender_bin

    if snapshot.explicit_source is not None:
        src_label, raw_exp = snapshot.explicit_source
        ok, abs_py, err = _validate_python_executable(
            raw_exp,
            allow_embedded_blender_python=(backend == "mock"),
            blender_bin=blender_bin,
        )
        if not ok:
            raise ValueError(f"Invalid {src_label}: {err}")
        if sys.platform == "win32" and Path(abs_py).stem.lower() == "py":
            resolved = _resolve_py_launcher_exe(Path(abs_py), env=sanitized_env, blender_bin=blender_bin)
            if not resolved:
                raise ValueError(f"Invalid {src_label}: failed to resolve py launcher {abs_py!r} to a valid Python interpreter.")
            abs_py = resolved
        return [abs_py]

    raw_list: list[str] = []
    for env_var in ("VIRTUAL_ENV", "CONDA_PREFIX"):
        env_root = os.environ.get(env_var, "").strip()
        if not env_root:
            continue
        r = Path(env_root)
        if sys.platform == "win32":
            raw_list.extend([str(r / "Scripts" / "python.exe"), str(r / "python.exe")])
        else:
            raw_list.extend([str(r / "bin" / "python3"), str(r / "bin" / "python")])

    path_dirs = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
    exe_names = ("python3.exe", "python.exe") if sys.platform == "win32" else ("python3", "python")
    for exe_name in exe_names:
        for pdir in path_dirs:
            raw_list.append(str(Path(pdir) / exe_name))
        found = shutil.which(exe_name)
        if found:
            raw_list.append(found)

    if sys.platform == "win32":
        py_launcher = shutil.which("py")
        if py_launcher:
            resolved_py = _resolve_py_launcher_exe(Path(py_launcher), env=sanitized_env, blender_bin=blender_bin)
            if resolved_py:
                raw_list.append(resolved_py)

    raw_list.extend(snapshot.pref_fallback_paths)

    out: list[str] = []
    seen: set[str] = set()
    for raw in raw_list:
        ok, abs_str, _err = _validate_python_executable(
            raw,
            allow_embedded_blender_python=False,
            blender_bin=blender_bin,
        )
        if not ok:
            continue
        if sys.platform == "win32" and Path(abs_str).stem.lower() == "py":
            abs_str = _resolve_py_launcher_exe(Path(abs_str), env=sanitized_env, blender_bin=blender_bin)
            if not abs_str:
                continue
        key = abs_str.casefold()
        if key not in seen:
            seen.add(key)
            out.append(abs_str)

    if not out and backend == "mock" and sys.executable:
        ok, abs_emb, _err = _validate_python_executable(
            sys.executable,
            allow_embedded_blender_python=True,
            blender_bin=blender_bin,
        )
        if ok:
            out.append(abs_emb)
    return out


def _resolve_live_preview_python_from_candidates(
    cands: list[str],
    *,
    eff_backend: str,
    sanitized_env: Mapping[str, str],
    explicit_present: bool,
    probe_imports_override: Callable[..., tuple[bool, str]] | None = None,
) -> str:
    """Bounded concurrent capability probe over ``cands[:6]`` with deterministic priority selection."""
    if not cands:
        return ""
    checked = cands[:6]

    if probe_imports_override is not None:
        if eff_backend == "mock":
            last_err = ""
            for cand in checked:
                ok, err = probe_imports_override(cand, require_wgpu=False, env=sanitized_env)
                if ok:
                    return cand
                last_err = err
            if explicit_present:
                raise ValueError(f"Configured Live Preview Python failed interpreter/numpy verification: {last_err}")
            return ""

        first_np_python = ""
        last_err = ""
        for cand in checked:
            ok_wgpu, err_wgpu = probe_imports_override(cand, require_wgpu=True, env=sanitized_env)
            if ok_wgpu:
                return cand
            last_err = err_wgpu
            if not first_np_python:
                ok_np, _err_np = probe_imports_override(cand, require_wgpu=False, env=sanitized_env)
                if ok_np:
                    first_np_python = cand
    else:
        if len(checked) == 1:
            results = [_probe_python_capabilities(checked[0], env=sanitized_env, use_cache=True)]
        else:
            max_workers = min(6, len(checked))
            with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="nedo-py-probe") as pool:
                futs = [pool.submit(_probe_python_capabilities, cand, env=sanitized_env, use_cache=True) for cand in checked]
                results = [f.result() for f in futs]

        if eff_backend == "mock":
            last_err = ""
            for cand, cap in zip(checked, results):
                if cap.ok and cap.has_numpy:
                    return cand
                last_err = cap.error or "ModuleNotFoundError: No module named 'numpy'"
            if explicit_present:
                raise ValueError(f"Configured Live Preview Python failed interpreter/numpy verification: {last_err}")
            return ""

        first_np_python = ""
        last_err = ""
        for cand, cap in zip(checked, results):
            if cap.ok and cap.has_numpy and cap.has_wgpu:
                return cand
            if cap.ok and cap.has_numpy:
                if not first_np_python:
                    first_np_python = cand
                last_err = cap.error or "ModuleNotFoundError: No module named 'wgpu'"
            else:
                last_err = cap.error or "ModuleNotFoundError: No module named 'numpy'"

    if explicit_present:
        if first_np_python:
            raise ValueError(
                f"Configured Live Preview Python ({first_np_python}) is missing `wgpu`: "
                f"run `{first_np_python} -m pip install wgpu numpy scipy` or switch Live Preview Backend to Mock."
            )
        raise ValueError(f"Configured Live Preview Python failed interpreter verification: {last_err}")

    if first_np_python:
        raise RuntimeError(
            f"No Python with `wgpu` found for Live Preview ({eff_backend.upper()}; checked {len(checked)} "
            f"interpreter(s), e.g. {first_np_python}). Install `wgpu` (`pip install wgpu numpy scipy`) "
            f"and set 'Live Preview Python' in Add-on Preferences (or switch Backend to Mock)."
        )
    if checked and last_err:
        raise RuntimeError(
            f"No usable Python with `wgpu` found for Live Preview ({eff_backend.upper()}): {last_err}. "
            "Set 'Live Preview Python' in Add-on Preferences (`pip install wgpu numpy scipy`)."
        )
    return ""
