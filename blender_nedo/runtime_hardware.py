# SPDX-License-Identifier: Apache-2.0
"""Local, read-only hints for the opt-in managed runtime installer.

Hardware discovery does not establish that a particular driver or solver is
operational. Importing this module does not probe hardware, execute commands,
create files, download packages, or modify Blender's Python.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import re
import stat
import subprocess
from typing import Any

PROFILE_NAMES = ("LIVE_PREVIEW", "LOCAL_CUDA", "LOCAL_AMD_OPENCL", "LOCAL_CPU")
_PCI_VENDORS = {"10de": "NVIDIA", "1002": "AMD", "1022": "AMD", "8086": "Intel", "106b": "Apple"}
_MAX_REGISTRY_ADAPTERS = 128
_MAX_RUNTIME_GENERATIONS = 256
_MAX_RECEIPT_BYTES = 64 * 1024
_HEX_GENERATION = re.compile(r"[0-9a-f]{8,64}\Z")
_WIN_MACHINE_ROOT = "\\".join(("", "registry", "machine", ""))
_WIN_REGISTRY_PREFIX = _WIN_MACHINE_ROOT + "\\".join(("system", "currentcontrolset", "control", "video", ""))


def default_managed_runtime_root() -> Path:
    """The isolated base directory; this function does not create it."""
    if platform.system() == "Windows":
        configured = os.environ.get("LOCALAPPDATA", "")
        local = Path(configured) if configured else Path.home() / "AppData" / "Local"
        if not local.is_absolute() or str(local).startswith("\\\\"):
            local = Path.home() / "AppData" / "Local"
        return local / "nedo_runtime"
    return Path.home() / ".local" / "share" / "nedo_runtime"


def _absolute_local_path(path: Path) -> bool:
    return path.is_absolute() and not str(path).startswith(("\\\\", "//"))


def _is_reparse(path: Path) -> bool:
    """False for regular paths, True for links/junctions."""
    info = path.lstat()
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    )


def _within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _known_uv_dirs(windows: bool) -> list[Path]:
    """Conventional trusted tool install locations, never arbitrary PATH roots."""
    home = Path.home()
    common = [home / ".local" / "bin", home / ".cargo" / "bin"]
    if windows:
        local_appdata = default_managed_runtime_root().parent
        directories = common + [
            local_appdata / "Microsoft" / "WinGet" / "Links",
        ]
        for base in [local_appdata, *(Path(p) for p in (os.environ.get("ProgramFiles"), os.environ.get("ProgramW6432")) if p)]:
            if not _absolute_local_path(base) or ".." in base.parts:
                continue
            packages = base / "Microsoft" / "WinGet" / "Packages" if base == local_appdata else base / "WinGet" / "Packages"
            try:
                if _unlinked_directory_chain(packages):
                    import itertools
                    directories.extend(sorted(itertools.islice(packages.glob("astral-sh.uv_*"), 16)))
            except OSError:
                pass
            if base != local_appdata:
                directories.append(base / "uv")
        return directories
    return [*common, Path("/usr/bin"), Path("/usr/local/bin"), Path("/opt/homebrew/bin")]


def _known_uv_target(path: Path, directories: list[Path], windows: bool) -> bool:
    if path.parent in directories:
        return True
    # Conventional package-manager link destinations (Homebrew/Scoop).
    roots = (
        [Path.home() / "scoop" / "apps" / "uv"] if windows else
        [Path("/opt/homebrew/Cellar/uv"), Path("/usr/local/Cellar/uv")]
    )
    for root in roots:
        try:
            relative = path.relative_to(root)
        except ValueError:
            continue
        if windows and len(relative.parts) == 2:
            return True
        if not windows and len(relative.parts) == 3 and relative.parts[1] == "bin":
            return True
    return False


def _disallowed_uv_location(path: Path, *, windows: bool) -> bool:
    if not _absolute_local_path(path) or ".." in path.parts:
        return True
    if path.parent == Path.cwd() or _within(path, default_managed_runtime_root()):
        return True
    # Avoid tempfile.gettempdir(), which can create a probe file. No execution
    # from temporary locations even when PATH or a link names them explicitly.
    temporary = [Path(s) for key in ("TMPDIR", "TEMP", "TMP") if (s := os.environ.get(key))]
    if windows:
        temporary.append(default_managed_runtime_root().parent / "Temp")
    else:
        temporary.extend((Path("/tmp"), Path("/var/tmp")))
    if any(_absolute_local_path(t) and _within(path, t) for t in temporary):
        return True
    if not windows:
        try:
            # lstat avoids following a malicious leaf link. Unix symlink
            # permission bits are not meaningful; the real target is checked
            # separately after lexical validation.
            if any(
                bool(info.st_mode & stat.S_IWOTH) and not stat.S_ISLNK(info.st_mode)
                for info in (p.lstat() for p in (path, *path.parents))
            ):
                return True
        except OSError:
            return True
    return False


def trusted_uv_path() -> str | None:
    """Return a candidate from conventional tool-install locations only.

    The public resolver never searches arbitrary PATH entries, cwd, temp or
    managed targets. It does not run uv. Resolved targets must also be in a
    conventional tool installation; callers still use shell=False.
    """
    windows = platform.system() == "Windows"
    name = "uv.exe" if windows else "uv"
    directories = [p for p in _known_uv_dirs(windows) if _absolute_local_path(p)]
    for directory in directories:
        try:
            candidate = directory / name
            if not _unlinked_directory_chain(directory) or _disallowed_uv_location(candidate, windows=windows):
                continue
            target = _safe_leaf_target(candidate)
            if target is None or not _known_uv_target(target, directories, windows):
                continue
            if not _unlinked_directory_chain(target.parent) or _disallowed_uv_location(target, windows=windows):
                continue
            if _is_reparse(target):
                continue
            path = target.resolve(strict=True)
            if _disallowed_uv_location(path, windows=windows) or not _known_uv_target(path, directories, windows):
                continue
            if not path.is_file() or path.name.lower() != name or not os.access(path, os.X_OK):
                continue
            return str(path)
        except (OSError, RuntimeError, ValueError):
            continue
    return None


def _safe_leaf_target(path: Path) -> Path | None:
    """Read a single link lexically before any filesystem access of its target.

    A malformed link or UNC/device path must not trigger a remote lookup.
    """
    if not _is_reparse(path):
        return path
    target = path.readlink()
    # Windows UNC/device paths are not local. Also reject drive-relative
    # links such as C:foo, which depend on hidden shell state.
    if str(target).startswith(("\\\\", "//")) or (target.drive and not target.is_absolute()):
        return None
    if not target.is_absolute():
        target = path.parent / target
    target = Path(os.path.normpath(target))
    return target if _absolute_local_path(target) and ".." not in target.parts else None


def _unlinked_directory_chain(path: Path) -> bool:
    """Check an existing absolute path from its root without following links."""
    if not _absolute_local_path(path) or ".." in path.parts:
        return False
    for component in (*reversed(path.parents), path):
        try:
            if _is_reparse(component) or not component.is_dir():
                return False
        except OSError:
            return False
    return True


def _vendor(name: str, pci_id: str = "") -> str:
    text = pci_id.lower()
    match = re.search(r"ven_([0-9a-f]{4})|(?:0x)?([0-9a-f]{4}):[0-9a-f]{4}", text)
    if match:
        found = _PCI_VENDORS.get(match.group(1) or match.group(2))
        if found:
            return found
    elif text.removeprefix("0x") in _PCI_VENDORS:
        return _PCI_VENDORS[text.removeprefix("0x")]
    text = name.lower()
    if "nvidia" in text:
        return "NVIDIA"
    if any(token in text for token in ("radeon", "advanced micro devices", "amd ", "ati ")):
        return "AMD"
    if "intel" in text:
        return "Intel"
    if "apple" in text:
        return "Apple"
    return "Unknown"


def _windows_adapters() -> list[dict[str, str]]:
    # Use the active device map, not Enum\\PCI (which contains disconnected,
    # stale installations). One installed adapter may have several outputs.
    try:
        import winreg
    except ImportError:
        return []
    records: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DEVICEMAP\VIDEO") as mapping:
            for index in range(_MAX_REGISTRY_ADAPTERS):
                try:
                    name, value, _kind = winreg.EnumValue(mapping, index)
                except OSError:
                    break
                if not name.lower().startswith("\\".join(("", "device", "video"))) or not isinstance(value, str):
                    continue
                if not value.lower().startswith(_WIN_REGISTRY_PREFIX):
                    continue
                # Only the active video registry subtree, not arbitrary
                # paths advertised by registry string data.
                key = value[len(_WIN_MACHINE_ROOT):]
                try:
                    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as adapter:
                        def read(field: str) -> str:
                            try:
                                raw, _ = winreg.QueryValueEx(adapter, field)
                            except OSError:
                                return ""
                            if isinstance(raw, bytes):
                                return raw.decode("utf-16-le", errors="replace").rstrip("\x00").strip()
                            return raw.strip() if isinstance(raw, str) else ""
                        model = read("DriverDesc") or read("HardwareInformation.AdapterString")
                        device = read("MatchingDeviceId")
                except OSError:
                    continue
                if not model:
                    continue
                vendor = _vendor(model, device)
                signature = (model.lower(), device.lower())
                if signature in seen:
                    continue
                seen.add(signature)
                records.append({"name": model, "vendor": vendor, "source": "windows_display_registry", "device_id": device})
    except (OSError, ValueError):
        pass
    return records


def _linux_adapters(sysfs: Path = Path("/sys/class/drm")) -> list[dict[str, str]]:
    """Enumerate DRM adapters from sysfs without invoking external programs."""
    records: list[dict[str, str]] = []
    try:
        cards = sorted(card for card in sysfs.iterdir() if re.fullmatch(r"card[0-9]+", card.name))
    except OSError:
        return []
    for card in cards[:_MAX_REGISTRY_ADAPTERS]:
        try:
            device = card / "device"
            vendor_id = (device / "vendor").read_text(encoding="ascii").strip()
            device_id = (device / "device").read_text(encoding="ascii").strip()
        except (OSError, UnicodeError):
            continue
        vendor = _vendor("", vendor_id)
        pci_id = f"{vendor_id.removeprefix('0x')}:{device_id.removeprefix('0x')}"
        records.append({"name": f"{vendor} PCI {pci_id}", "vendor": vendor,
                        "source": "linux_drm_sysfs", "device_id": pci_id})
    return records


def _mac_adapters(machine: str) -> list[dict[str, str]]:
    # system_profiler diagnoses Apple Silicon, Rosetta, Intel iGPUs and eGPUs.
    # A fixed absolute system binary and argument vector avoid PATH/shell use.
    try:
        completed = subprocess.run(
            ["/usr/sbin/system_profiler", "-json", "SPDisplaysDataType"],
            shell=False, capture_output=True, check=False, text=True, timeout=4,
        )
        if completed.returncode == 0:
            obj = json.loads(completed.stdout)
            display = obj.get("SPDisplaysDataType", [])
            records = []
            for record in display:
                name = record.get("sppci_model") or record.get("_name") or ""
                if isinstance(name, str) and name:
                    vendor = _vendor(name + " " + str(record.get("spdisplays_vendor", "")))
                    records.append({"name": name, "vendor": vendor, "source": "macos_system_profiler", "device_id": ""})
            if records:
                return records
    except (OSError, subprocess.SubprocessError, ValueError, AttributeError, TypeError):
        pass
    if machine.lower() in {"arm64", "aarch64"}:
        return [{"name": "Apple Silicon (architectural hint)", "vendor": "Apple",
                 "source": "macos_architecture", "device_id": ""}]
    return []


def _managed_candidates(root: Path) -> dict[str, dict[str, Any]]:
    """Bounded, read-only receipt discovery; existence is not qualification."""
    result: dict[str, dict[str, Any]] = {}
    for profile in PROFILE_NAMES:
        found: list[str] = []
        profile_dir = root / profile
        if not _unlinked_directory_chain(root):
            result[profile] = {"present": False, "python_path": "", "candidates": [], "verified": False}
            continue
        try:
            # Never follow linked profile/generation/receipt directories; these
            # are hints only, even if a receipt says a self-test passed.
            if _unlinked_directory_chain(profile_dir):
                # Isolated generation names are installer-created hex IDs.
                # Stop after a finite number of entries even for a malformed root.
                import itertools
                generations = list(itertools.islice(profile_dir.iterdir(), _MAX_RUNTIME_GENERATIONS + 1))
                if len(generations) > _MAX_RUNTIME_GENERATIONS:
                    generations = []
                for generation in sorted(generations, reverse=True):
                    if not _HEX_GENERATION.fullmatch(generation.name) or not _unlinked_directory_chain(generation):
                        continue
                    receipt = generation / "managed-runtime.json"
                    if _is_reparse(receipt) or not receipt.is_file():
                        continue
                    try:
                        with receipt.open("rb") as file:
                            raw = file.read(_MAX_RECEIPT_BYTES + 1)
                        if len(raw) > _MAX_RECEIPT_BYTES:
                            continue
                        meta = json.loads(raw)
                        if not isinstance(meta, dict) or meta.get("schema") != 1 or meta.get("profile") != profile:
                            continue
                        raw_path = meta.get("python_path")
                        if not isinstance(raw_path, str):
                            continue
                        path = Path(raw_path)
                        if not _absolute_local_path(path):
                            continue
                        relative = path.relative_to(generation)
                        if relative.as_posix() not in {"venv/Scripts/python.exe", "venv/bin/python", "venv/bin/python3"}:
                            continue
                        # venv/bin/python can be a valid symlink to the
                        # managed interpreter. Report candidacy, not trust.
                        if not _unlinked_directory_chain(path.parent):
                            continue
                        target = _safe_leaf_target(path)
                        if (target is not None and _within(target, generation)
                                and _unlinked_directory_chain(target.parent)
                                and not _is_reparse(target) and target.is_file()):
                            found.append(str(path))
                    except (OSError, TypeError, ValueError, UnicodeError):
                        continue
        except (OSError, RuntimeError, ValueError):
            pass
        result[profile] = {"present": bool(found), "python_path": found[0] if found else "",
                           "candidates": found, "verified": False}
    return result


def _recommendations(system: str, adapters: list[dict[str, str]]) -> tuple[str, list[str], list[str]]:
    vendors = {a["vendor"] for a in adapters}
    if system == "Darwin" and "Apple" in vendors:
        return "APPLE_SILICON", ["LIVE_PREVIEW", "LOCAL_CPU", "COLAB"], ["LIVE_PREVIEW", "LOCAL_CPU"]
    if "NVIDIA" in vendors and system in {"Windows", "Linux"}:
        return "NVIDIA", ["LOCAL_CUDA", "LIVE_PREVIEW", "LOCAL_CPU", "COLAB"], ["LOCAL_CUDA", "LIVE_PREVIEW", "LOCAL_CPU"]
    if "AMD" in vendors and system == "Windows":
        return "AMD", ["LIVE_PREVIEW", "LOCAL_AMD_OPENCL", "LOCAL_CPU", "COLAB"], ["LIVE_PREVIEW", "LOCAL_AMD_OPENCL", "LOCAL_CPU"]
    if vendors - {"Unknown"}:
        return "OTHER_GPU", ["LIVE_PREVIEW", "LOCAL_CPU", "COLAB"], ["LIVE_PREVIEW", "LOCAL_CPU"]
    return "CPU_OR_UNKNOWN", ["LOCAL_CPU", "COLAB", "LIVE_PREVIEW"], ["LOCAL_CPU", "LIVE_PREVIEW"]


def offline_guidance(profile: str | None = None, install_root: str | os.PathLike[str] | None = None) -> list[str]:
    """Human-executable manual recovery hints; never runs the commands.

    `install_root` is accepted for callers' context but no path is echoed into
    a shell command. Replace placeholders manually with local absolute paths.
    """
    if profile is not None and profile not in PROFILE_NAMES:
        raise ValueError("Unknown managed runtime profile")
    requirements = {
        "LIVE_PREVIEW": "numpy scipy wgpu",
        "LOCAL_CPU": "numpy scipy",
        "LOCAL_CUDA": "numpy scipy warp-lang",
        "LOCAL_AMD_OPENCL": "numpy scipy pyopencl",
    }
    guidance = [
        "If uv is missing, obtain a trusted platform-specific uv binary on a connected computer and place it on an absolute local PATH directory; then rerun the explicit install.",
        "Offline: prepare a local Python 3.12 interpreter and all compatible wheels on a connected computer, or use an existing reviewed environment. No automatic network fallback.",
        "Create an isolated venv manually: uv venv --offline --python <absolute reviewed Python 3.12> <new empty venv directory>",
    ]
    for selected in ([profile] if profile else PROFILE_NAMES):
        guidance.append(
            f"{selected}: uv pip install --offline --no-index --find-links <local wheelhouse> "
            f"--python <absolute venv interpreter> {requirements[selected]}"
        )
    guidance += [
        "For LOCAL_CUDA, also provision a compatible CUDA-enabled PyTorch build and reviewed NeDO weights/upstream.",
        "For LOCAL_AMD_OPENCL, a wheelhouse alone is insufficient: follow the reviewed native runtime guide for exact host/LUT/Warp/model locks.",
        "Check proxy/DNS/certificate settings if downloads fail; the installer never changes those settings. Never paste tokens into task logs.",
        "A manually provisioned interpreter can be selected in the matching NeDO preference once its environment self-check passes.",
    ]
    return guidance


def detect_gpu_hardware(base_dir: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Return deterministic JSON-compatible local discovery and offline guidance.

    Driver/API support, package installation and model qualification remain
    separate checks. No downloads, user preferences, or external state changes.
    """
    system = platform.system()
    machine = platform.machine()
    if system == "Windows":
        adapters = _windows_adapters()
    elif system == "Linux":
        adapters = _linux_adapters()
    elif system == "Darwin":
        adapters = _mac_adapters(machine)
    else:
        adapters = []
    hardware_class, backends, profiles = _recommendations(system, adapters)
    root = Path(base_dir) if base_dir is not None else default_managed_runtime_root()
    uv_path = trusted_uv_path()
    guidance = offline_guidance()
    notes = [
        "Detected hardware is a recommendation only; driver availability, CUDA/Metal/WebGPU/OpenCL and model readiness require separate self-checks.",
        "LOCAL_CUDA requires operational CUDA PyTorch plus reviewed NeDO upstream code and weights. LOCAL_CPU full NeDO also requires the relevant solver dependencies.",
        "LOCAL_AMD_OPENCL is optional, Windows-only and restricted to the reviewed reference runtime. A pyopencl import alone is not native worker qualification: exact dependency/DLL/model/LUT validation is required.",
    ]
    if not adapters:
        notes.append("No supported GPU adapter was identified; this does not prove that the computer has no GPU.")
    return {
        "platform": system, "machine": machine, "gpus": adapters, "hardware_class": hardware_class,
        "uv_path": uv_path, "managed_runtime_root": str(root),
        "managed_runtimes": _managed_candidates(root),
        "recommended_backends": backends, "recommended_profiles": profiles,
        "notes": notes, "offline_guidance": guidance,
    }
