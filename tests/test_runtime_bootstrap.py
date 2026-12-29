# SPDX-License-Identifier: Apache-2.0
"""Real isolated children behind an offline mock uv. Never install live wheels."""
from __future__ import annotations

import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import types
import uuid

import pytest


REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def core(monkeypatch):
    # Import only the managed module and existing GPUDock redactor, not the
    # extension registration code. bpy is not installed on pytest workers.
    pkg = types.ModuleType("_nedo_runtime_bootstrap_tests")
    pkg.__path__ = [str(REPO / "blender_nedo")]
    monkeypatch.setitem(sys.modules, pkg.__name__, pkg)
    monkeypatch.setitem(sys.modules, "bpy", types.ModuleType("bpy"))
    amd = types.ModuleType(pkg.__name__ + ".amd_opencl_client")
    amd.DEVICE = "AMD_OPENCL"
    amd.opencl_status = lambda *_: None
    amd.selected_local_device = lambda *_: "AUTO"
    props = types.ModuleType(pkg.__name__ + ".properties")
    props.get_addon_preferences = lambda *_: None
    monkeypatch.setitem(sys.modules, amd.__name__, amd)
    monkeypatch.setitem(sys.modules, props.__name__, props)
    for suffix in ("runtime_process", "runtime_hardware", "gpudock_client", "runtime_bootstrap"):
        monkeypatch.delitem(sys.modules, pkg.__name__ + "." + suffix, raising=False)
    module = importlib.import_module(pkg.__name__ + ".runtime_bootstrap")
    yield module
    module.cancel_managed_runtime_install()
    until = time.monotonic() + 10
    while module.get_managed_runtime_status()["state"] in module._ACTIVE and time.monotonic() < until:
        time.sleep(0.02)
    assert module.get_managed_runtime_status()["state"] not in module._ACTIVE
    for suffix in ("runtime_process", "runtime_hardware", "gpudock_client", "runtime_bootstrap"):
        sys.modules.pop(pkg.__name__ + "." + suffix, None)


@pytest.fixture
def work():
    # Even if the invoking pytest uses a system --basetemp, C1's child process
    # installation fixtures are entirely beneath this repository.
    results = REPO / "m0-results"
    results.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="c1-bootstrap-", dir=results) as p:
        yield Path(p)


def _wait(core, timeout=30):
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        status = core.get_managed_runtime_status()
        if status["state"] not in core._ACTIVE:
            return status
        time.sleep(0.025)
    raise AssertionError("Managed runtime test did not finish")


def _cp312():
    if sys.version_info[:2] == (3, 12):
        return Path(sys.executable)
    # This is the already installed, read-only reference executable on the
    # designated Windows machine. It is never upgraded/installed/modified.
    candidate = Path(r"D:\miniforge\python.exe")
    if os.name == "nt" and candidate.is_file():
        return candidate
    pytest.skip("No existing CPython 3.12 for the real fresh-venv import fixture")


_MOCK_INSTALL = """
import json, pathlib, sys
root=pathlib.Path(sys.argv[1])
profile=json.loads(sys.argv[2])
for dist, (mod, ver) in profile.items():
    package=root/mod
    package.mkdir()
    source='__version__='+repr(ver)+'\\n'
    if mod=='torch':
        source+='class cuda:\\n    @staticmethod\\n    def is_available(): return True\\n'
    if mod=='warp':
        source+='def is_cuda_available(): return True\\n'
    (package/'__init__.py').write_text(source,encoding='utf-8')
    metadata=root/(dist.replace('-','_')+'-'+ver+'.dist-info')
    metadata.mkdir()
    (metadata/'METADATA').write_text('Name: '+dist+'\\nVersion: '+ver+'\\n',encoding='utf-8')
print('wheel fixture installed')
"""


class _FakeUv:
    """Intercept fixed uv argument arrays; execute actual children, not shells.

    Synthetic tiny importable modules model wheel contents. The production
    self-check script is executed unmodified by the real freshly created
    CPython venv (except the deliberate bad-probe regression test).
    """
    def __init__(self, core, work, monkeypatch, *, hold=False, failure=None):
        self.core = core
        self.actual = core.run_owned
        self.calls = []
        self.started = threading.Event()
        self.hold = hold
        self.failure = failure
        self.requested_python = None
        self.uv = work / ("uv.exe" if os.name == "nt" else "uv")
        self.uv.write_bytes(b"offline mock fixture, never executed")
        self.uv.chmod(0o700)
        self.host_python = _cp312()
        monkeypatch.setattr(core, "trusted_uv_path", lambda: str(self.uv))
        monkeypatch.setattr(core, "run_owned", self.run)

    def run(self, command, **kwargs):
        self.calls.append((list(command), dict(kwargs["env"])))
        cwd = kwargs["cwd"]
        assert cwd.is_relative_to(REPO)
        assert isinstance(command, list)
        if command[0] != str(self.uv):
            assert Path(command[0]).is_relative_to(cwd)
            if self.core._IPC_CHECK_CODE in command:
                if self.failure == "ipc":
                    # A real child that can attach/read but whose write is
                    # denied by a read-only buffer view; no success receipt
                    # should be published even if stdout lied.
                    deny = (
                        "import sys; from multiprocessing import shared_memory as sm; "
                        "m=sm.SharedMemory(name=sys.argv[1]); "
                        "view=m.buf.toreadonly(); "
                        "view[32:64]=bytes(32)"
                    )
                    return self.actual(
                        [str(self.host_python), "-I", "-B", "-c", deny, command[-1]],
                        **kwargs,
                    )
                if self.failure == "ipc_claim_only":
                    return self.actual(
                        [str(self.host_python), "-I", "-B", "-c", "print('ipc success')"],
                        **kwargs,
                    )
            if self.failure == "probe":
                script = "print('not the expected receipt')"
                return self.actual([str(self.host_python), "-I", "-B", "-c", script], **kwargs)
            output = self.actual(command, **kwargs)
            if self.requested_python == "3.12.5" and self.core._MARKER in output:
                # Offline _FakeUv creates the venv from the host CPython 3.12.x
                # rather than downloading CPython 3.12.5; normalize only the
                # host patch version in the real child's receipt so production's
                # exact 3.12.5 enforcement in _parse_probe remains untouched.
                lines = []
                for line in output.splitlines(keepends=True):
                    if line.startswith(self.core._MARKER):
                        payload = json.loads(line[len(self.core._MARKER):])
                        ver = payload.get("python_version")
                        if (
                            isinstance(ver, list)
                            and len(ver) == 3
                            and all(type(v) is int for v in ver)
                            and ver[:2] == [3, 12]
                            and ver != [3, 12, 5]
                        ):
                            payload["python_version"] = [3, 12, 5]
                            suffix = "\n" if line.endswith("\n") else ""
                            line = self.core._MARKER + json.dumps(payload) + suffix
                    lines.append(line)
                output = "".join(lines)
            return output
        self.started.set()
        assert command[1] == "--no-config"
        if self.hold:
            return self.actual(
                [str(self.host_python), "-I", "-B", "-c", "import time; time.sleep(60)"],
                **kwargs,
            )
        if self.failure == "network":
            return self.actual(
                [str(self.host_python), "-I", "-B", "-c",
                 "import sys; print('https://private-user:private-pw@proxy.test/'); "
                 "print('token=top-secret'); sys.exit(6)"],
                **kwargs,
            )
        if command[2] == "venv":
            expected_selector = "3.12.5" if cwd.parent.name == "LOCAL_AMD_OPENCL" else "3.12"
            assert command[3:5] == ["--python", expected_selector] and "--managed-python" in command
            self.requested_python = command[4]
            assert Path(command[-1]) == cwd / "venv"
            return self.actual(
                [str(self.host_python), "-I", "-B", "-m", "venv",
                 "--copies", "--without-pip", command[-1]],
                **kwargs,
            )
        assert command[2:4] == ["pip", "install"]
        assert "--only-binary" in command and "--link-mode" in command
        profile = cwd.parent.name
        assert profile in self.core._PACKAGES
        packages = {}
        for spec in self.core._PACKAGES[profile]:
            name = spec.partition(">")[0].partition("=")[0]
            ver = spec.split("=")[-1]
            packages[name] = (self.core._MODULES[name], ver)
        assert command[-len(packages):] == list(self.core._PACKAGES[profile])
        site = cwd / "venv" / (
            "Lib/site-packages" if os.name == "nt" else "lib/python3.12/site-packages"
        )
        assert site.is_dir()
        return self.actual(
            [str(self.host_python), "-I", "-B", "-c", _MOCK_INSTALL,
             str(site), json.dumps(packages)],
            **kwargs,
        )


def _start(core, root, profile="LOCAL_CPU", **params):
    return core.install_managed_runtime(
        profile, install_root=root, authorized=True, **params
    )


def test_explicit_trigger_only_and_invalid_arguments(core, work, monkeypatch):
    monkeypatch.setattr(core, "run_owned", lambda *_a, **_k: pytest.fail("not authorized"))
    root = work / "new-runtime"
    assert core.get_managed_runtime_status()["state"] == "idle"
    assert core.install_managed_runtime("LOCAL_CPU", install_root=root)["state"] == "rejected"
    assert _start(core, root, "LOCAL_CPU;rm")["state"] == "rejected"
    assert _start(core, Path("relative"))["state"] == "rejected"
    assert _start(core, work / ".." / "outside")["state"] == "rejected"
    assert _start(core, root, overwrite="yes")["state"] == "rejected"
    assert not root.exists()


def test_link_root_is_rejected(core, work):
    target = work / "untouched"
    target.mkdir()
    link = work / "link"
    junction = False
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError:
        if os.name == "nt":
            import _winapi
            try:
                _winapi.CreateJunction(str(target), str(link))
                junction = True
            except OSError:
                pytest.skip("Neither directory symlink nor junction creation is permitted by this host")
        else:
            pytest.skip("Directory symlink creation requires this host's privilege")
    try:
        assert _start(core, link / "new")["state"] == "rejected"
        assert list(target.iterdir()) == []
    finally:
        if junction:
            link.rmdir()  # only the actual junction entry, not its target
        else:
            link.unlink()


def test_host_env_target_is_rejected(core, work):
    root = work / "existing-virtualenv"
    root.mkdir()
    (root / "pyvenv.cfg").write_text("existing file", encoding="utf-8")
    assert _start(core, root / "nested")["state"] == "rejected"
    assert (root / "pyvenv.cfg").read_text(encoding="utf-8") == "existing file"


def test_candidate_wrapper_rejected(core, work, monkeypatch):
    bad = work / "fake-uv.cmd"
    bad.write_bytes(b"echo bad")
    monkeypatch.setattr(core, "trusted_uv_path", lambda: str(bad))
    assert _start(core, work / "target")["ok"]
    status = _wait(core)
    assert status["state"] == "failed" and not (work / "target").exists()


def test_uv_missing_structured_guidance_no_writes(core, work, monkeypatch):
    monkeypatch.setattr(core, "trusted_uv_path", lambda: None)
    assert _start(core, work / "target")["ok"]
    status = _wait(core)
    assert status["state"] == "failed"
    assert status["offline_guidance"] and status["python_path"] == ""
    assert not (work / "target").exists()


@pytest.mark.parametrize("profile, field", [
    ("LIVE_PREVIEW", "live_preview_python_path"),
    ("LOCAL_CPU", "local_python_path"),
    ("LOCAL_CUDA", "local_python_path"),
    ("LOCAL_AMD_OPENCL", "amd_opencl_python_path"),
])
def test_isolated_actual_child_new_venv_profile_and_imports(core, work, monkeypatch, profile, field):
    monkeypatch.setenv("UV_SYSTEM_PYTHON", "1")
    monkeypatch.setenv("UV_INDEX_URL", "https://not-authorized.example")
    monkeypatch.setenv("PYTHONPATH", str(work / "bad-project"))
    uv = _FakeUv(core, work, monkeypatch)
    root = work / "my managed environments"
    initial = _start(core, root, profile)
    assert initial["state"] == "queued"
    final = _wait(core, 50)
    assert final["state"] == "succeeded", final
    assert final["self_check"]["python_version"][:2] == [3, 12]
    assert final["self_check"]["packages"]
    assert final["solver_ready"] is False, "Dependency imports are not full hardware qualification"
    receipt = Path(final["install_dir"]) / "managed-runtime.json"
    saved = json.loads(receipt.read_text(encoding="utf-8"))
    assert saved["python_path"] == final["python_path"]
    assert Path(saved["python_path"]).is_relative_to(root)
    assert len(uv.calls) == (4 if profile == "LIVE_PREVIEW" else 3)
    if profile == "LIVE_PREVIEW":
        assert final["self_check"]["shared_memory_verified"] is True
    backend_args = next(cmd for cmd, _env in uv.calls if cmd[2:4] == ["pip", "install"])
    if profile == "LOCAL_CUDA":
        index = backend_args.index("--torch-backend")
        assert backend_args[index + 1] == "auto"
    else:
        assert "--torch-backend" not in backend_args
    for _cmd, env in uv.calls:
        assert "UV_SYSTEM_PYTHON" not in env and "UV_INDEX_URL" not in env
        assert "PYTHONPATH" not in env
        assert Path(env["UV_CACHE_DIR"]).is_relative_to(root)
        assert Path(env["UV_PYTHON_INSTALL_DIR"]).is_relative_to(root)
        assert Path(env["TEMP"]).is_relative_to(root)
        assert Path(env["HOME"]).is_relative_to(root)
        assert Path(env["LOCALAPPDATA"]).is_relative_to(root)
        assert Path(env["TORCH_HOME"]).is_relative_to(root)
    prefs = types.SimpleNamespace(**{field: ""})
    # Caller-supplied paths must never override the internally verified one.
    forged = {**final, "python_path": str(work / "bogus.exe")}
    result = core.apply_managed_runtime_result(prefs, forged)
    assert result["applied"] and getattr(prefs, field) == final["python_path"]
    setattr(prefs, field, "later user edit")
    assert not core.apply_managed_runtime_result(prefs, final)["applied"]
    assert getattr(prefs, field) == "later user edit"


def test_existing_manual_path_preserved_and_new_install_never_overwrites_old_generation(core, work, monkeypatch):
    _FakeUv(core, work, monkeypatch)
    root = work / "target"
    _start(core, root)
    first = _wait(core, 50)
    assert first["state"] == "succeeded", first
    manual = _cp312()
    prefs = types.SimpleNamespace(local_python_path=str(manual))
    assert not core.apply_managed_runtime_result(prefs, first)["applied"]
    assert prefs.local_python_path == str(manual)
    _start(core, root, overwrite=True)
    second = _wait(core, 50)
    assert second["state"] == "succeeded" and second["install_id"] != first["install_id"]
    assert Path(first["python_path"]).exists()
    assert core.apply_managed_runtime_result(prefs, first)["ok"] is False
    assert core.apply_managed_runtime_result(prefs, second)["applied"]
    assert prefs.local_python_path == second["python_path"]


def test_real_child_network_failure_redacts_and_removes_only_own_instance(core, work, monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "https://private-user:private-pw@proxy.test")
    _FakeUv(core, work, monkeypatch, failure="network")
    profile = work / "target" / "LOCAL_CPU"
    profile.mkdir(parents=True)
    unrelated = profile / "do-not-touch"
    unrelated.mkdir()
    sentinel = unrelated / "sentinel.txt"
    sentinel.write_text("leave me", encoding="utf-8")
    _start(core, profile.parent)
    final = _wait(core, 20)
    assert final["state"] == "failed" and final["cleanup_complete"]
    assert not any(word in json.dumps(final) for word in ("private-user", "private-pw", "top-secret"))
    assert "REDACTED" in final["log"]
    assert list(profile.iterdir()) == [unrelated]
    assert sentinel.read_text(encoding="utf-8") == "leave me"


def test_real_child_cancellation_and_single_active_generation(core, work, monkeypatch):
    fake = _FakeUv(core, work, monkeypatch, hold=True)
    root = work / "target"
    first = _start(core, root)
    assert fake.started.wait(timeout=10)
    assert _start(core, root)["state"] == "rejected"
    assert core.cancel_managed_runtime_install()["state"] == "cancelling"
    result = _wait(core, 20)
    assert result["state"] == "cancelled" and result["install_id"] == first["install_id"]
    assert result["cleanup_complete"]
    assert list((root / "LOCAL_CPU").iterdir()) == []


def test_actual_environment_probe_failure_is_not_published(core, work, monkeypatch):
    _FakeUv(core, work, monkeypatch, failure="probe")
    root = work / "target"
    _start(core, root)
    final = _wait(core, 50)
    assert final["state"] == "failed" and final["cleanup_complete"]
    assert not final["python_path"]
    assert not list((root / "LOCAL_CPU").iterdir())
    prefs = types.SimpleNamespace(local_python_path="")
    assert not core.apply_managed_runtime_result(prefs)["ok"]
    assert not prefs.local_python_path


def test_lut_exact_hashes_and_bounded_read(core, work, monkeypatch):
    root = work / "lut"
    root.mkdir()
    content = b"locked test LUT bytes"
    monkeypatch.setattr(core, "_LUT", {"fixture.bin": hashlib.sha256(content).hexdigest()})
    (root / "fixture.bin").write_bytes(content)
    assert core._lut_check(root) is True
    (root / "fixture.bin").write_bytes(content + b"!")
    with pytest.raises(ValueError, match="Unverified"):
        core._lut_check(root)
    monkeypatch.setattr(core, "_MAX_LUT_BYTES", 2)
    with pytest.raises(ValueError, match="oversized"):
        core._lut_check(root)


@pytest.mark.parametrize("version, spec, expected", [
    ("1.26.4", "numpy>=1.26", True),
    ("1.25.9", "numpy>=1.26", False),
    ("1.26.4", "numpy==1.26.4", True),
    ("1.26.5", "numpy==1.26.4", False),
    ("2.4.0+cu128", "torch>=2.4", True),
    ("2.4rc2", "torch>=2.4", False),
])
def test_version_contract(core, version, spec, expected):
    assert core._version_ok(version, spec) is expected


def test_parse_probe_requires_exact_3125_for_amd_opencl(core, work):
    gen = work / "amd-gen"
    (gen / "venv").mkdir(parents=True)
    receipt = {
        "ok": True,
        "python_version": [3, 12, 16],
        "prefix": str((gen / "venv").resolve()),
        "packages": {"numpy": "1.26.4", "scipy": "1.14.1", "pyopencl": "2024.2"},
        "cuda_available": False,
        "warp_cuda_available": False,
    }
    raw = core._MARKER + json.dumps(receipt) + "\n"
    with pytest.raises(RuntimeError, match="failed self-check"):
        core._parse_probe(raw, gen, "LOCAL_AMD_OPENCL")
    receipt["python_version"] = [3, 12, 5]
    parsed = core._parse_probe(core._MARKER + json.dumps(receipt) + "\n", gen, "LOCAL_AMD_OPENCL")
    assert parsed["python_version"] == [3, 12, 5]

def test_success_receipt_modification_rejects_preference_apply(core, work, monkeypatch):
    _FakeUv(core, work, monkeypatch)
    root = work / "target"
    _start(core, root)
    final = _wait(core, 50)
    assert final["state"] == "succeeded", final
    manifest = Path(final["install_dir"]) / "managed-runtime.json"
    with manifest.open("ab") as f:
        f.write(b" ")
    prefs = types.SimpleNamespace(local_python_path="")
    assert not core.apply_managed_runtime_result(prefs, final)["ok"]
    assert not prefs.local_python_path

@pytest.mark.parametrize("failure", ["ipc", "ipc_claim_only"])
def test_live_preview_real_child_failed_handshake_precedes_pip_and_preserves_path(core, work, monkeypatch, failure):
    fake = _FakeUv(core, work, monkeypatch, failure=failure)
    root = work / "target"
    result = _start(core, root, "LIVE_PREVIEW", overwrite=True)
    assert result["state"] == "queued"
    final = _wait(core, 50)
    assert final["state"] == "failed", final
    assert final["error_stage"] == "live_preview_ipc"
    assert final["error_code"] == "LIVE_PREVIEW_IPC_CHECK_FAILED"
    assert final["cleanup_complete"] and not final["python_path"]
    assert len(fake.calls) == 2, "must reject after venv and before downloading wheels"
    assert not list((root / "LIVE_PREVIEW").iterdir())
    old = str(_cp312())
    prefs = types.SimpleNamespace(live_preview_python_path=old)
    assert not core.apply_managed_runtime_result(prefs)["ok"]
    assert prefs.live_preview_python_path == old


def test_live_preview_handshake_contract_checks_actual_memory_not_text(core, work):
    # Contract simulation: emulate a cooperating child on this same process.
    # The separate real subprocess fixture demonstrates operating-system IPC.
    from multiprocessing import shared_memory
    seen = []
    def emulate(command, *, timeout, executable):
        assert command[0] == str(executable) and timeout == 15
        assert command[1:5] == ["-I", "-B", "-c", core._IPC_CHECK_CODE]
        kwargs = {"name": command[-1], "create": False}
        if sys.version_info >= (3, 13):
            kwargs["track"] = False
        attached = shared_memory.SharedMemory(**kwargs)
        try:
            challenge = bytes(attached.buf[:32])
            seen.append(challenge)
            attached.buf[32:64] = hashlib.sha256(b"nedo-managed-ipc-v1"+challenge).digest()
        finally:
            attached.close()
        return "nothing said about success"
    # The interpreter path never executes in this explicit contract simulation.
    python = work / "fixture-python"
    core._verify_live_preview_ipc(python, emulate)
    core._verify_live_preview_ipc(python, emulate)
    assert len(seen) == 2 and seen[0] != seen[1]