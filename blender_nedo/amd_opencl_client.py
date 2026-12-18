# SPDX-License-Identifier: Apache-2.0
"""Opt-in, subprocess-only client for the native AMD OpenCL preview.

Nothing in this module imports a GPU library or uses scene data, environment
overrides, or download/install actions to discover an AMD worker.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import secrets
import subprocess
import sys
import threading
import time

DEVICE = "AMD_OPENCL"
BACKEND = "opencl_rx6650xt"
SCHEMA = "nedo-amd-opencl-v1"
DEVICE_NAME = "AMD Radeon RX 6650 XT"
DEVICE_LABEL = f"{DEVICE_NAME} (OpenCL)"
_READY_SECONDS = 900.0
_MAX_CONFIG_BYTES = 32_768
_MAX_RECEIPT_BYTES = 256 << 10
RECEIPT_FILENAME = "amd_opencl_receipt.json"
_SOURCE_MANIFEST = Path("amd_opencl/runtime/source_manifest.json")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_UUID = re.compile(r"[0-9a-f]{32}\Z")
_OPT_MODES = frozenset({"per_cage", "dual_domain", "unified"})

# A separate reviewed Python/bootstrap is responsible for its own driver and
# package paths. The built-in CPU/CUDA/GPUDock launch environments are untouched.
_SYSTEM_ENV = frozenset({
    "ALLUSERSPROFILE", "APPDATA", "COMMONPROGRAMFILES", "COMMONPROGRAMFILES(X86)",
    "COMPUTERNAME", "HOMEDRIVE", "HOMEPATH", "LOCALAPPDATA", "NUMBER_OF_PROCESSORS",
    "OS", "PROCESSOR_ARCHITECTURE", "PROGRAMDATA", "PROGRAMFILES", "PROGRAMFILES(X86)",
    "SYSTEMDRIVE", "SYSTEMROOT", "TEMP", "TMP", "USERPROFILE", "WINDIR",
})


def selected_local_device(prefs) -> str:
    return str(getattr(prefs, "local_device", "AUTO") or "AUTO").strip().upper()


def _supported_platform() -> bool:
    return (
        sys.platform == "win32"
        and sys.maxsize > 2**32
        and platform.machine().lower() in {"amd64", "x86_64"}
    )


def _choice(prefs) -> tuple[bool, str, str]:
    return (
        getattr(prefs, "amd_opencl_enabled", False) is True,
        str(getattr(prefs, "amd_opencl_python_path", "") or "").strip(),
        str(getattr(prefs, "amd_opencl_config_path", "") or "").strip(),
    )


def _choice_problem(choice: tuple[bool, str, str]) -> str:
    if not _supported_platform():
        return "AMD OpenCL Preview is unavailable on this platform; Windows x64 only."
    if not choice[0]:
        return "AMD OpenCL Preview is off. Enable it in NeDO Add-on Preferences."
    if not (choice[1] and choice[2]):
        return "Choose the reviewed AMD Python and runtime JSON in NeDO Add-on Preferences."
    return ""


def _local_file(raw: str, kind: str, *, preserve_path: bool = False) -> Path:
    path = Path(raw)
    if not path.is_absolute() or raw.startswith(("\\\\", "//")):
        raise ValueError(f"Choose an absolute local {kind} path (not .blend-relative or UNC).")
    resolved = path.resolve(strict=True)
    if str(resolved).startswith(("\\\\", "//")) or not resolved.is_file():
        raise ValueError(f"The AMD OpenCL Preview {kind} must be a local file.")
    if kind == "Python executable" and any(
        "\\microsoft\\windowsapps\\" in str(candidate).lower() for candidate in (path, resolved)
    ):
        raise ValueError("Choose the reviewed AMD runtime's python.exe, not a Windows app alias.")
    # Venv interpreter discovery may depend on where it was invoked, not the
    # path of the underlying executable it links to.
    return Path(os.path.abspath(path)) if preserve_path else resolved


def _launcher() -> tuple[Path, Path]:
    addon = Path(__file__).resolve().parent
    # Prefer the installed copy. Only an actual source checkout may use the
    # sibling developer path; the ordinary local repo preference is not used.
    bundled = addon / "_bundled_runtime"
    if bundled.is_dir():
        root = bundled.resolve()
        if not root.is_relative_to(addon):
            raise ValueError("The installed AMD OpenCL Preview launcher must be inside this extension.")
    elif (addon.parent / ".git").exists() and (addon.parent / "pyproject.toml").is_file():
        root = addon.parent
    else:
        raise ValueError("This extension does not include the AMD OpenCL Preview launcher.")
    launcher = (root / "worker" / "opencl_runner.py").resolve()
    if not launcher.is_relative_to(root) or not launcher.is_file():
        raise ValueError("This extension does not include the AMD OpenCL Preview launcher.")
    return root, launcher


def _hash_code_manifest(root: Path) -> str:
    path = (root / _SOURCE_MANIFEST).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("The installed AMD OpenCL source manifest must be inside this extension.")
    with path.open("rb") as f:
        blob = f.read(_MAX_RECEIPT_BYTES + 1)
    if not blob or len(blob) > _MAX_RECEIPT_BYTES:
        raise ValueError("The installed AMD OpenCL source manifest is empty or too large.")
    return hashlib.sha256(blob).hexdigest()


@dataclass(frozen=True)
class OpenCLRuntime:
    root: Path
    launcher: Path
    launcher_sha256: str
    code_manifest_sha256: str
    python: Path
    python_identity: tuple[int, int, int, int]
    config: Path
    config_sha256: str
    choice: tuple[bool, str, str]

    @property
    def command(self) -> list[str]:
        return [str(self.python), "-I", "-S", "-B", str(self.launcher), "--config", str(self.config)]


def resolve_opencl_runtime(prefs) -> OpenCLRuntime:
    choice = _choice(prefs)
    problem = _choice_problem(choice)
    if problem:
        raise ValueError(problem)
    python = _local_file(choice[1], "Python executable", preserve_path=True)
    if python.name.lower() not in {"python.exe", "python3.exe"}:
        raise ValueError("Choose the reviewed AMD runtime's python.exe, not an app alias or wrapper.")
    config = _local_file(choice[2], "runtime JSON")
    if config.suffix.lower() != ".json":
        raise ValueError("Choose a reviewed AMD OpenCL Preview .json configuration.")
    with config.open("rb") as f:
        blob = f.read(_MAX_CONFIG_BYTES + 1)
    if not blob or len(blob) > _MAX_CONFIG_BYTES:
        raise ValueError("The AMD OpenCL Preview runtime JSON is empty or too large.")
    root, launcher = _launcher()
    st = python.stat()
    return OpenCLRuntime(
        root, launcher, hashlib.sha256(launcher.read_bytes()).hexdigest(),
        _hash_code_manifest(root),
        python, (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns), config,
        hashlib.sha256(blob).hexdigest(), choice,
    )


def _worker_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k.upper() in _SYSTEM_ENV}
    system_root = next((v for k, v in env.items() if k.upper() == "SYSTEMROOT"), r"C:\Windows")
    env["PATH"] = os.pathsep.join((str(Path(system_root) / "System32"), system_root))
    return env


def _process_kwargs(runtime: OpenCLRuntime) -> dict:
    return {
        "cwd": str(runtime.root),
        "env": _worker_env(),
        "creationflags": int(getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)),
    }


def _strict_json(data: str) -> dict:
    def unique(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError("Duplicate field in AMD OpenCL worker response.")
            obj[key] = value
        return obj

    def reject_constant(_value):
        raise ValueError("Nonfinite value in AMD OpenCL worker response.")

    parsed = json.loads(data, object_pairs_hook=unique, parse_constant=reject_constant)
    if not isinstance(parsed, dict):
        raise ValueError("AMD OpenCL worker response must be an object.")
    return parsed


def _json_result(stdout: str) -> dict:
    # Vendor logs may precede, never follow, the one final result.
    lines = (stdout or "").rstrip().splitlines()
    if not lines or len(lines[-1]) > _MAX_RECEIPT_BYTES:
        raise ValueError("AMD OpenCL Preview launcher did not return its expected result.")
    payload = _strict_json(lines[-1])
    if payload.get("schema") != SCHEMA:
        raise ValueError("AMD OpenCL Preview launcher did not return its expected result.")
    return payload


def _run_check(runtime: OpenCLRuntime, args: list[str], timeout: float) -> dict:
    try:
        proc = subprocess.run(
            [*runtime.command, *args], capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=timeout, **_process_kwargs(runtime),
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError("AMD OpenCL Preview check timed out. No simulation was submitted.") from exc
    try:
        parsed = _json_result(proc.stdout)
    except ValueError as exc:
        tail = (proc.stderr or "").strip().splitlines()[-1:]
        if tail:
            raise ValueError(f"AMD OpenCL Preview check failed: {tail[0][:180]}") from exc
        raise
    if proc.returncode != 0:
        detail = str(parsed.get("message") or parsed.get("error") or f"exit {proc.returncode}")
        raise ValueError(f"AMD OpenCL Preview unavailable: {detail[:200]}")
    return parsed


def validate_opencl_config(runtime: OpenCLRuntime) -> None:
    """Failable CPU-only validation, including exact config readback."""
    data = _run_check(runtime, ["--validate-config"], 20.0)
    if not (
        data.get("status") == "configured_unverified"
        and data.get("config_verified") is True
        and data.get("gpu_verified") is False
        and data.get("ready_to_probe") is True
        and data.get("ready_to_solve") is False
        and data.get("config_sha256") == runtime.config_sha256
        and data.get("code_manifest_sha256") == runtime.code_manifest_sha256
    ):
        raise ValueError("AMD OpenCL Preview configuration check is missing, changed, or untrusted.")


def _probe(runtime: OpenCLRuntime) -> None:
    nonce = secrets.token_hex(32)
    data = _run_check(
        runtime,
        ["--probe", "--probe-nonce", nonce],
        120.0,
    )
    if not (
        data.get("status") == "ready"
        and data.get("config_sha256") == runtime.config_sha256
        and data.get("code_manifest_sha256") == runtime.code_manifest_sha256
        and data.get("probe_nonce") == nonce
        and data.get("gpu_verified") is True
        and data.get("ready_to_solve") is True
        and data.get("backend") == BACKEND
        and data.get("fallback") is False
        and _verified_card(data.get("device_name"))
    ):
        raise ValueError("AMD OpenCL Preview did not verify the selected RX 6650 XT and runtime.")


@dataclass(frozen=True)
class OpenCLStatus:
    state: str
    message: str
    choice: tuple[bool, str, str] | None = None
    runtime: OpenCLRuntime | None = None
    valid_until: float = 0.0

    @property
    def ready(self) -> bool:
        return self.state == "ready" and time.monotonic() < self.valid_until


_PROBE_LOCK = threading.Lock()
_PROBE_STATUS = OpenCLStatus("unchecked", "")
_PROBE_THREAD: threading.Thread | None = None


def opencl_status(prefs) -> OpenCLStatus:
    """Draw-safe/session-only; no subprocess, file access, or trust from a .blend."""
    choice = _choice(prefs)
    problem = _choice_problem(choice)
    if problem:
        return OpenCLStatus("disabled", problem, choice)
    with _PROBE_LOCK:
        result = _PROBE_STATUS
        busy = _PROBE_THREAD is not None and _PROBE_THREAD.is_alive()
    if busy:
        return OpenCLStatus("checking", "Checking real AMD hardware and runtime…", choice)
    if result.choice != choice or result.state == "ready" and not result.ready:
        return OpenCLStatus("unchecked", "Check AMD OpenCL Preview before submitting.", choice)
    return result


def begin_opencl_probe(prefs) -> OpenCLStatus:
    """Only called by the explicit check operator; main thread never waits on the GPU."""
    global _PROBE_STATUS, _PROBE_THREAD
    try:
        runtime = resolve_opencl_runtime(prefs)
    except (OSError, ValueError) as exc:
        with _PROBE_LOCK:
            if _PROBE_THREAD is None or not _PROBE_THREAD.is_alive():
                _PROBE_STATUS = OpenCLStatus("unavailable", str(exc), _choice(prefs))
        raise

    def run() -> None:
        global _PROBE_STATUS
        try:
            validate_opencl_config(runtime)
            with _PROBE_LOCK:
                if _PROBE_THREAD is not threading.current_thread() or _PROBE_STATUS.state != "checking":
                    return
            _probe(runtime)
            result = OpenCLStatus(
                "ready", f"Preview probe passed: {DEVICE_LABEL}. No solve submitted.",
                runtime.choice, runtime, time.monotonic() + _READY_SECONDS,
            )
        except Exception as exc:
            result = OpenCLStatus("unavailable", f"AMD OpenCL Preview check failed: {exc}", runtime.choice)
        with _PROBE_LOCK:
            # An unregister/load can invalidate this in-progress result.
            if _PROBE_THREAD is threading.current_thread() and _PROBE_STATUS.state == "checking":
                _PROBE_STATUS = result

    with _PROBE_LOCK:
        if _PROBE_THREAD is not None and _PROBE_THREAD.is_alive():
            raise ValueError("An AMD OpenCL Preview check is already running.")
        _PROBE_STATUS = OpenCLStatus("checking", "Checking real AMD hardware and runtime…", runtime.choice)
        _PROBE_THREAD = threading.Thread(target=run, daemon=True, name="nedo-amd-opencl-probe")
        _PROBE_THREAD.start()
        return _PROBE_STATUS


def invalidate_opencl_probe() -> None:
    """A new scene file/unregister cannot inherit readiness from an old check."""
    global _PROBE_STATUS
    with _PROBE_LOCK:
        _PROBE_STATUS = OpenCLStatus("unchecked", "")


def opencl_probe_pending() -> bool:
    with _PROBE_LOCK:
        return _PROBE_THREAD is not None and _PROBE_THREAD.is_alive()


def require_ready_opencl(prefs) -> OpenCLRuntime:
    """Require a fresh real probe of the same paths and rerun static validation before export."""
    status = opencl_status(prefs)
    if not status.ready:
        raise ValueError(status.message)
    try:
        runtime = resolve_opencl_runtime(prefs)
        if runtime != status.runtime:
            raise ValueError("AMD OpenCL Preview runtime or configuration changed. Check it again.")
        validate_opencl_config(runtime)
    except (OSError, ValueError, subprocess.SubprocessError):
        invalidate_opencl_probe()
        raise
    return runtime


@dataclass(frozen=True)
class OpenCLJob:
    job_id: str
    nonce: str
    config_sha256: str
    code_manifest_sha256: str
    inbox: Path
    normalization_mode: str | None = None

    def __post_init__(self) -> None:
        if (not _UUID.fullmatch(self.job_id) or self.inbox.name != self.job_id
                or not all(_SHA256.fullmatch(x) for x in
                           (self.nonce, self.config_sha256, self.code_manifest_sha256))
                or self.nonce == "0" * 64
                or (self.normalization_mode is not None and self.normalization_mode not in _OPT_MODES)):
            raise ValueError("AMD OpenCL job identity is not a fresh canonical job binding.")


def spawn_opencl_subprocess(
    runtime: OpenCLRuntime, prefs, inbox_job_dir: Path, outbox_job_dir: Path,
    *, normalization_mode: str | None = None,
) -> tuple[subprocess.Popen, Path, OpenCLJob]:
    """Launch only the explicit external AMD worker, never the legacy local runner."""
    try:
        current = resolve_opencl_runtime(prefs)
    except (OSError, ValueError):
        invalidate_opencl_probe()
        raise
    if current != runtime:
        invalidate_opencl_probe()
        raise ValueError("AMD OpenCL Preview runtime or configuration changed during export. Check it again.")
    inbox = inbox_job_dir.resolve(strict=True)
    outbox = outbox_job_dir.resolve()
    if (
        not _UUID.fullmatch(inbox_job_dir.name)
        or not inbox.is_dir()
        or inbox.name != inbox_job_dir.name or outbox.name != inbox.name
        or inbox.parent.name != "inbox" or outbox.parent.name != "outbox"
        or inbox.parent.parent != outbox.parent.parent
        or str(inbox).startswith(("\\\\", "//")) or str(outbox).startswith(("\\\\", "//"))
        or not (inbox / "job.npz").is_file() or not (inbox / "manifest.json").is_file()
        or (inbox / "cancel.flag").exists()
    ):
        raise ValueError("AMD OpenCL Preview requires the fresh, local exported inbox/outbox pair.")
    mode = None
    if normalization_mode is not None:
        if getattr(prefs, "amd_opencl_experimental_normalization", False) is not True:
            raise ValueError("Enable experimental AMD normalization before launching this mode.")
        mode = str(normalization_mode).strip().lower()
        if mode not in _OPT_MODES:
            raise ValueError("Unknown requested AMD normalization mode.")
    proof = OpenCLJob(inbox.name, secrets.token_hex(32), runtime.config_sha256,
                      runtime.code_manifest_sha256, inbox, mode)
    # A private, fresh outbox avoids confusing a receipt from a previous job.
    outbox.mkdir(parents=True, exist_ok=False)
    # The worker owns the result directory. The live Windows log handle must
    # stay outside its fresh outbox and never be part of its result manifest.
    log_dir = outbox.parent.parent / "logs" / proof.job_id
    if log_dir.resolve().parent.parent != outbox.parent.parent:
        raise ValueError("AMD OpenCL Preview log path escaped the private local work directory.")
    log_dir.mkdir(parents=True, exist_ok=False)
    log_path = log_dir / "amd_opencl.log"
    command = [
        *runtime.command, "--job-dir", str(inbox),
        "--outbox-dir", str(outbox),
        "--launch-nonce", proof.nonce,
        "--expect-config-sha256", proof.config_sha256,
    ]
    if proof.normalization_mode is not None:
        command.append("--experimental-normalization-modes")
    with log_path.open("x", encoding="utf-8") as log:
        proc = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, **_process_kwargs(runtime),
        )
    return proc, log_path, proof


def _verified_card(name: object) -> bool:
    return name == DEVICE_NAME


def _verified_optimizer_receipt(payload: dict, mode: str) -> bool:
    if payload.get("normalization_mode") != mode:
        return False
    order, sizes, epochs = (payload.get(k) for k in ("optimizer_domain_order", "optimizer_domain_sizes", "epochs"))
    if (not isinstance(order, list) or not isinstance(sizes, list) or not order or len(order) != len(sizes)
            or any(type(n) is not int or n < 8 for n in sizes)
            or not isinstance(epochs, list) or not epochs or type(payload.get("epoch_count")) is not int
            or len(epochs) != payload["epoch_count"]):
        return False
    if mode == "dual_domain" and order not in (["cloth", "tet"], ["unified"]):
        return False
    if mode == "unified" and order != ["unified"]:
        return False
    step_count = iteration_count = 0
    for e in epochs:
        if not isinstance(e, dict):
            return False
        d, steps, iterations = e.get("device"), e.get("solved_substeps"), e.get("iterations")
        if (e.get("normalization_mode") != mode or e.get("optimizer_domain_order") != order
                or e.get("optimizer_domain_sizes") != sizes or e.get("cpu_fallback") is not False
                or not isinstance(e.get("optimizer_layout_sha256"), str)
                or not _SHA256.fullmatch(e["optimizer_layout_sha256"])
                or type(steps) is not int or steps <= 0 or type(iterations) is not int or iterations <= 0
                or e.get("optimizer_calls") != iterations or e.get("optimizer_accepted") != iterations
                or not isinstance(d, dict) or d.get("cpu_fallback") is not False
                or d.get("inner_transfer") != 0 or d.get("inner_wait") != 0
                or type(d.get("inner_dispatch_count")) is not int or d["inner_dispatch_count"] <= 0):
            return False
        step_count += steps
        iteration_count += iterations
    return payload.get("substeps") == step_count and payload.get("iterations") == iteration_count


def verified_worker_payload(payload: object, expected: OpenCLJob, *, complete: bool = False) -> bool:
    return (
        isinstance(payload, dict)
        and payload.get("schema") == SCHEMA
        and payload.get("job_id") == expected.job_id
        and payload.get("launch_nonce") == expected.nonce
        and payload.get("config_sha256") == expected.config_sha256
        and payload.get("code_manifest_sha256") == expected.code_manifest_sha256
        and payload.get("backend") == BACKEND
        and payload.get("gpu_verified") is True
        and payload.get("fallback") is False
        and _verified_card(payload.get("device_name"))
        and (not complete or (payload.get("status") == "complete"
                              and payload.get("ready_to_solve") is True
                              and payload.get("resident_dispatched") is True
                              and (expected.normalization_mode is None
                                   or _verified_optimizer_receipt(payload, expected.normalization_mode))))
    )


def verified_opencl_manifest(manifest: dict, outbox: Path, expected: OpenCLJob) -> bool:
    if manifest.get("job_id") != expected.job_id or manifest.get("version") != 1:
        return False
    entries = [item for item in manifest.get("files", ()) if item.get("name") == RECEIPT_FILENAME]
    if len(entries) != 1:
        return False
    try:
        receipt_path = (outbox / RECEIPT_FILENAME).resolve()
        if receipt_path.parent != outbox.resolve() or receipt_path.name != RECEIPT_FILENAME:
            return False
        with receipt_path.open("rb") as f:
            payload = f.read(_MAX_RECEIPT_BYTES + 1)
        if (
            len(payload) > _MAX_RECEIPT_BYTES
            or len(payload) != entries[0].get("size")
            or hashlib.sha256(payload).hexdigest() != entries[0].get("sha256")
        ):
            return False
        proof = _strict_json(payload.decode("utf-8"))
    except (OSError, ValueError):
        return False
    return (
        isinstance(proof, dict)
        and proof.get("schema") == SCHEMA
        and proof.get("fallback") is False
        and verified_worker_payload(proof, expected, complete=True)
    )


def verified_opencl_terminal(outbox: Path, expected: OpenCLJob) -> bool:
    """Check the committed job marker and status, not a progress-only claim."""
    try:
        if (expected.inbox / "cancel.flag").exists():
            return False
        done = (outbox / "done.flag").resolve(strict=True)
        status = (outbox / "status.json").resolve(strict=True)
        if done.parent != outbox.resolve() or status.parent != outbox.resolve():
            return False
        with done.open("rb") as marker, status.open("rb") as f:
            marker_bytes = marker.read(129)
            if len(marker_bytes) > 128 or marker_bytes.decode("utf-8").strip() != expected.job_id:
                return False
            raw = f.read(_MAX_RECEIPT_BYTES + 1)
        if len(raw) > _MAX_RECEIPT_BYTES:
            return False
        terminal = _strict_json(raw.decode("utf-8"))
        return (
            terminal.get("job_id") == expected.job_id
            and terminal.get("state") == terminal.get("stage") == "done"
            and type(terminal.get("progress")) in (int, float)
            and terminal["progress"] == 1.0
        )
    except (OSError, ValueError):
        return False
