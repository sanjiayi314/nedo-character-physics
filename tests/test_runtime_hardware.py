"""Read-only managed runtime discovery, including isolated mock OS fixtures."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest


_spec = importlib.util.spec_from_file_location(
    "nedo_runtime_hardware_test",
    Path(__file__).resolve().parents[1] / "blender_nedo" / "runtime_hardware.py",
)
hw = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hw)


@pytest.mark.parametrize(
    ("system", "vendor", "klass", "recommended"),
    [
        ("Windows", "AMD", "AMD", "LIVE_PREVIEW"),
        ("Windows", "NVIDIA", "NVIDIA", "LOCAL_CUDA"),
        ("Linux", "AMD", "OTHER_GPU", "LIVE_PREVIEW"),
        ("Linux", "NVIDIA", "NVIDIA", "LOCAL_CUDA"),
        ("Darwin", "Apple", "APPLE_SILICON", "LIVE_PREVIEW"),
        ("Darwin", "Intel", "OTHER_GPU", "LIVE_PREVIEW"),
        ("Windows", None, "CPU_OR_UNKNOWN", "LOCAL_CPU"),
        ("Linux", "Unknown", "CPU_OR_UNKNOWN", "LOCAL_CPU"),
    ],
)
def test_discovery_platform_recommendations_without_network(monkeypatch, tmp_path, system, vendor, klass, recommended):
    records = [] if vendor is None else [{"vendor": vendor, "name": f"{vendor} fake", "source": "mock"}]
    monkeypatch.setattr(hw.platform, "system", lambda: system)
    monkeypatch.setattr(hw.platform, "machine", lambda: "arm64" if system == "Darwin" else "x86_64")
    monkeypatch.setattr(hw, "_windows_adapters", lambda: records)
    monkeypatch.setattr(hw, "_linux_adapters", lambda: records)
    monkeypatch.setattr(hw, "_mac_adapters", lambda _machine: records)
    monkeypatch.setattr(hw, "trusted_uv_path", lambda: None)
    path = tmp_path / "never_created"
    report = hw.detect_gpu_hardware(path)
    assert report["hardware_class"] == klass
    assert report["recommended_backends"][0] == recommended
    assert "COLAB" in report["recommended_backends"]
    assert ("LOCAL_AMD_OPENCL" in report["recommended_backends"]) == (system == "Windows" and vendor == "AMD")
    assert not any(v["verified"] for v in report["managed_runtimes"].values())
    assert report["uv_path"] is None
    assert json.loads(json.dumps(report)) == report
    assert not path.exists()


def test_windows_registry_detects_active_adapter_dedup_and_ignores_stale_subtrees(monkeypatch):
    prefix = r"\Registry\Machine\System\CurrentControlSet\Control\Video"
    # Three registry outputs from the same adapter and an arbitrary subtree.
    adapters = [
        (r"\Device\Video0", prefix + r"\{id}\0000", 1),
        (r"\Device\Video1", prefix + r"\{id}\0001", 1),
        (r"\Device\Video2", r"\Registry\Machine\Other\Untrusted", 1),
        (r"\Device\Video3", prefix + r"\{id2}\0000", 1),
        ("NotVideo", prefix + r"\{id2}\0000", 1),
    ]
    keys_opened = []

    class Key:
        def __init__(self, name):
            self.name = name
        def __enter__(self):
            return self
        def __exit__(self, *_args):
            return False

    def openkey(root, key):
        keys_opened.append(key)
        return Key(key)

    def enumvalue(key, index):
        assert key.name == r"HARDWARE\DEVICEMAP\VIDEO"
        try:
            return adapters[index]
        except IndexError:
            raise OSError

    def query(key, field):
        if "{id2}" in key.name:
            if field == "DriverDesc":
                raise OSError
            if field == "HardwareInformation.AdapterString":
                return "NVIDIA RTX mock\x00".encode("utf-16-le"), 3
            return r"PCI\VEN_10DE&DEV_1234", 1
        return ("AMD Radeon RX 6650 XT" if field == "DriverDesc" else r"PCI\VEN_1002&DEV_73EF"), 1

    module = SimpleNamespace(
        HKEY_LOCAL_MACHINE=object(), OpenKey=openkey, EnumValue=enumvalue, QueryValueEx=query,
    )
    monkeypatch.setitem(sys.modules, "winreg", module)
    report = hw._windows_adapters()
    assert [adapter["vendor"] for adapter in report] == ["AMD", "NVIDIA"]
    assert report[0]["name"] == "AMD Radeon RX 6650 XT"
    assert "Other\\Untrusted" not in keys_opened


def test_linux_sysfs_ignores_connectors_and_missing_devices(tmp_path):
    for name, vendor, dev in (("card0", "0x1002", "0x73ef"), ("card2", "0x10de", "0x9999"), ("card0-DP-1", "0x8086", "0x0001")):
        root = tmp_path / name / "device"
        root.mkdir(parents=True)
        (root / "vendor").write_text(vendor, encoding="ascii")
        (root / "device").write_text(dev, encoding="ascii")
    (tmp_path / "card1").mkdir()
    records = hw._linux_adapters(tmp_path)
    assert [record["vendor"] for record in records] == ["AMD", "NVIDIA"]
    assert records[0]["device_id"] == "1002:73ef"


def test_mac_sys_profiler_fixed_executable_and_timeout(monkeypatch):
    def run(args, **kwargs):
        assert args == ["/usr/sbin/system_profiler", "-json", "SPDisplaysDataType"]
        assert kwargs["shell"] is False and kwargs["timeout"] == 4
        return SimpleNamespace(returncode=0, stdout=json.dumps({"SPDisplaysDataType": [
            {"sppci_model": "Apple M2"},
        ]}))

    monkeypatch.setattr(hw.subprocess, "run", run)
    assert hw._mac_adapters("arm64")[0]["vendor"] == "Apple"

    def timed_out(*args, **kwargs):
        raise subprocess.TimeoutExpired(args, 4)

    monkeypatch.setattr(hw.subprocess, "run", timed_out)
    assert hw._mac_adapters("arm64")[0]["source"] == "macos_architecture"
    assert hw._mac_adapters("x86_64") == []


def test_uv_candidate_rejects_arbitrary_path_even_if_absolute(monkeypatch, tmp_path):
    windows = sys.platform == "win32"
    monkeypatch.setattr(hw.platform, "system", lambda: "Windows" if windows else "Linux")
    monkeypatch.setattr(hw, "_known_uv_dirs", lambda _win: [])
    monkeypatch.chdir(tmp_path)
    name = "uv.exe" if windows else "uv"
    decoy = tmp_path / name
    decoy.write_bytes(b"not executed")
    decoy.chmod(0o755)
    arbitrary = tmp_path / "candidate"
    arbitrary.mkdir()
    (arbitrary / name).write_bytes(b"not executed")
    monkeypatch.setenv("PATH", "." + os.pathsep + str(tmp_path) + os.pathsep + str(arbitrary))
    assert hw.trusted_uv_path() is None
    monkeypatch.setattr(hw, "_known_uv_dirs", lambda _win: [tmp_path])
    assert hw.trusted_uv_path() is None  # cwd denied even when listed
    monkeypatch.setenv("TEMP", str(arbitrary))
    monkeypatch.setattr(hw, "_known_uv_dirs", lambda _win: [arbitrary])
    assert hw.trusted_uv_path() is None  # temp denied even when listed


def test_uv_candidate_known_install_layout_and_rejects_off_layout_link(monkeypatch, tmp_path):
    # Model a real conventional user tool installation without writing outside
    # the repository. Mock only filesystem identity/existence, not the policy.
    windows = sys.platform == "win32"
    monkeypatch.setattr(hw.platform, "system", lambda: "Windows" if windows else "Linux")
    home = Path("C:/Users/Example") if windows else Path("/home/example")
    directory = home / ".local" / "bin"
    name = "uv.exe" if windows else "uv"
    candidate = directory / name
    bad = Path("C:/Untrusted/uv.exe") if windows else Path("/untrusted/uv")
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setattr(hw, "_known_uv_dirs", lambda _windows: [directory])
    monkeypatch.setattr(type(candidate), "is_file", lambda _self: True)
    monkeypatch.setattr(type(candidate), "lstat", lambda _self: SimpleNamespace(st_mode=0o100755))
    monkeypatch.setattr(hw, "_unlinked_directory_chain", lambda _p: True)
    monkeypatch.setattr(hw.os, "access", lambda _path, _mode: True)
    monkeypatch.setattr(type(candidate), "resolve", lambda self, strict=False: self)
    assert hw.trusted_uv_path() == str(candidate)
    monkeypatch.setattr(type(candidate), "resolve", lambda self, strict=False: bad)
    assert hw.trusted_uv_path() is None


def test_managed_candidates_require_committed_generation_and_local_layout(tmp_path):
    root = tmp_path / "managed"
    generation = root / "LIVE_PREVIEW" / ("a" * 32)
    rel = Path("venv/Scripts/python.exe" if sys.platform == "win32" else "venv/bin/python")
    python = generation / rel
    python.parent.mkdir(parents=True)
    python.write_bytes(b"never executed")
    receipt = generation / "managed-runtime.json"
    assert not hw._managed_candidates(root)["LIVE_PREVIEW"]["present"]
    receipt.write_text(json.dumps({"schema": 1, "profile": "LIVE_PREVIEW", "python_path": str(python)}), encoding="utf-8")
    result = hw._managed_candidates(root)["LIVE_PREVIEW"]
    assert result["present"] and str(python) == result["python_path"]
    assert result["verified"] is False
    receipt.write_text(json.dumps({"schema": 1, "profile": "LIVE_PREVIEW", "python_path": sys.executable}), encoding="utf-8")
    assert not hw._managed_candidates(root)["LIVE_PREVIEW"]["present"]
    receipt.write_bytes(b"x" * (hw._MAX_RECEIPT_BYTES + 1))
    assert not hw._managed_candidates(root)["LIVE_PREVIEW"]["present"]


def test_offline_guidance_is_profile_specific_and_no_command_injection():
    guidance = hw.offline_guidance("LOCAL_AMD_OPENCL", "<not interpolated>")
    assert any("uv pip install --offline --no-index" in line and "pyopencl" in line for line in guidance)
    assert any("reviewed native runtime" in line for line in guidance)
    assert not any("<not interpolated>" in line for line in guidance)
    with pytest.raises(ValueError):
        hw.offline_guidance("LOCAL_CPU;echo unsafe")


def test_default_managed_root_platform_no_create(monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    monkeypatch.setattr(hw.platform, "system", lambda: "Windows")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))
    assert hw.default_managed_runtime_root() == tmp_path / "appdata" / "nedo_runtime"
    monkeypatch.setenv("LOCALAPPDATA", ".")
    assert hw.default_managed_runtime_root() == tmp_path / "home" / "AppData" / "Local" / "nedo_runtime"
    monkeypatch.setattr(hw.platform, "system", lambda: "Darwin")
    assert hw.default_managed_runtime_root() == tmp_path / "home" / ".local" / "share" / "nedo_runtime"
    assert not (tmp_path / "home").exists()


def test_managed_candidates_reject_noncanonical_base(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    assert not hw._unlinked_directory_chain(root / ".." / "root")
    assert not hw._unlinked_directory_chain(Path("relative"))


def test_unsafe_unc_leaf_target_rejected_without_resolution(monkeypatch, tmp_path):
    leaf = tmp_path / "tool"
    monkeypatch.setattr(hw, "_is_reparse", lambda _path: True)
    monkeypatch.setattr(type(leaf), "readlink", lambda _self: Path("//remote/unsafe/tool"))
    monkeypatch.setattr(type(leaf), "resolve", lambda *_a, **_kw: pytest.fail("UNC target must never be resolved"))
    assert hw._safe_leaf_target(leaf) is None
