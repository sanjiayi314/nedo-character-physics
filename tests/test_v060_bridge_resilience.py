# SPDX-License-Identifier: Apache-2.0
"""Offline coverage of detached solving, warm runtime reuse, and draft staging."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import re
import stat
import struct
import threading
import tracemalloc
from types import SimpleNamespace
import warnings
import zipfile

import numpy as np
import pytest

from nedo_hybrid import runner
from nedo_hybrid.manifest import load_job_npz, save_job_npz, write_manifest
from test_gpudock_bridge import _create_minimal_inbox_job, _make_fake_gpudock
from worker import gpudock_bridge as bridge


@pytest.fixture(autouse=True)
def _reset_abort():
    bridge._ABORT_EVENT.clear()
    yield
    bridge._ABORT_EVENT.clear()


def _ok():
    return SimpleNamespace(ok=True, error_text=lambda: "")


@pytest.fixture
def colab(tmp_path, monkeypatch):
    inbox, outbox = _create_minimal_inbox_job(tmp_path)
    gd, events = _make_fake_gpudock(tmp_path, inbox.name)
    fake = SimpleNamespace(
        inbox=inbox, outbox=outbox, events=events, runtime_reads=[], runtime_probes=[],
        connections=[], sessions=[], closed=[], closed_sessions=[], commands=[],
        backoffs=[], statuses=[], tail=None, python_exists=False, repo_exists=False, specs_calls=0,
    )

    class Api(gd["ColabApi"]):
        def get_runtime(self, name):
            fake.runtime_reads.append(name)
            rt = super().get_runtime(name)
            rt.connection.token = name
            return rt

        def list_runtimes(self):
            runtimes = super().list_runtimes()
            fake.runtime_probes.append({rt.name for rt in runtimes})
            return runtimes

        def create_runtime(self, *args, **kwargs):
            rt = super().create_runtime(*args, **kwargs)
            rt.connection.token = rt.name
            return rt

        def list_specs(self):
            fake.specs_calls += 1
            return super().list_specs()

    class Conn(gd["RuntimeConnection"]):
        def __init__(self, _url, token, **kwargs):
            self.runtime = token
            fake.connections.append(self)

        def create_session(self, name="nedo"):
            assert name not in fake.sessions
            fake.sessions.append(name)
            return f"session-{len(fake.sessions)}", f"kernel-{len(fake.sessions)}"

        def delete_session(self, session_id):
            fake.closed_sessions.append(session_id)

        def close(self):
            fake.closed.append(self)

    class Kernel(gd["Kernel"]):
        def execute(self, py_code, on_output=None, **kwargs):
            line = next(line for line in py_code.splitlines() if line.startswith("_script = "))
            script = ast.literal_eval(line.split(" = ", 1)[1])
            fake.commands.append((self.kernel_id, script))
            if "__NEDO_WARM_ENV__" in script:
                repo_ready = "[ -d /content/nedo ]" not in script or fake.repo_exists
                if fake.python_exists and repo_ready:
                    on_output("stdout", "__NEDO_WARM_ENV__\n")
                return _ok()
            if "NEDO_LOG_TAIL" in script and fake.tail is not None:
                return fake.tail(script, on_output)
            return super().execute(py_code, on_output=on_output, **kwargs)

    real_write_status = bridge.write_bridge_status

    def status(*args, **kwargs):
        result = real_write_status(*args, **kwargs)
        fake.statuses.append(json.loads(result.read_text(encoding="utf-8")))
        return result

    def run(**kwargs):
        return bridge.run_solve_bridge(
            inbox_dir=inbox, outbox_dir=outbox, repo_dir=tmp_path, gpu_order="L4", **kwargs
        )

    gd.update(ColabApi=Api, RuntimeConnection=Conn, Kernel=Kernel)
    monkeypatch.setattr(bridge, "_load_gpudock_core", lambda: gd)
    monkeypatch.setattr(bridge, "write_bridge_status", status)
    fake.run = run
    fake.gd = gd
    return fake


def _backoff_without_sleep(colab, monkeypatch):
    def backoff(delay, _deadline, cancel_flag):
        colab.backoffs.append(delay)
        bridge._check_cancelled(cancel_flag)

    monkeypatch.setattr(bridge, "_wait_reconnect_backoff", backoff)


def _runtime_record(colab):
    return json.loads((colab.outbox / "runtime.json").read_text(encoding="utf-8"))


def _assert_released(colab, state, reconnect_count=0):
    assert colab.events["deleted"] == colab.events["created"]
    assert len(colab.events["deleted"]) == 1
    record = _runtime_record(colab)
    assert record["released"] is True
    assert not record.get("kept_for_reuse")
    assert colab.statuses[-1]["state"] == state
    assert colab.statuses[-1]["reconnect_count"] == reconnect_count
    assert "Colab GPU released" in colab.statuses[-1]["message"]
    assert (colab.outbox / "done.flag").is_file() == (state == "done")


def _run_tail_locally(script, root, on_output):
    """Execute the bridge's real remote log reader against an offline fake solve directory."""
    code = script.split("python3 - <<'NEDO_LOG_TAIL'\n", 1)[1].split("\nNEDO_LOG_TAIL", 1)[0]
    code = re.sub(r"^root = .*", lambda _match: f"root = pathlib.Path({str(root)!r})", code, flags=re.M)

    def kernel_print(line, *, flush):
        assert flush
        on_output("stdout", line + "\n")

    try:
        exec(compile(code, "<remote tail>", "exec"), {"print": kernel_print})
    except SystemExit as exc:
        exit_code = exc.code
        return SimpleNamespace(ok=exit_code == 0, error_text=lambda: f"SystemExit: {exit_code}")
    pytest.fail("The log tail returned without the solver's exit code")


def test_reconnect_resumes_at_complete_byte_offset_on_same_runtime(tmp_path, colab, monkeypatch):
    _backoff_without_sleep(colab, monkeypatch)
    first = '__NEDO_STATUS__:{"state":"solving","frame":1,"message":"Préparation"}\n'.encode()
    second = '__NEDO_STATUS__:{"state":"solving","frame":2,"message":"Frame two"}\n'.encode()
    last = b'__NEDO_STATUS__:{"state":"done","frame":3,"message":"Final frame"}'
    log = tmp_path / "_nedo_solve.log"
    log.write_bytes(first + second)
    attempts = []

    def tail(script, on_output):
        attempts.append(script)
        if len(attempts) == 1:
            output_count = 0

            def drop_in_second_line(kind, content):
                nonlocal output_count
                output_count += 1
                assert content.startswith("__NEDO_LOG__:")
                if output_count == 2:
                    on_output(kind, content[: len(content) // 2])
                    raise EOFError("unexpected end of stream")
                on_output(kind, content[:10])
                on_output(kind, content[10:])

            return _run_tail_locally(script, tmp_path, drop_in_second_line)
        assert f"log.seek({len(first)})" in script
        assert "_nedo_run.sh" not in script
        with log.open("ab") as handle:
            handle.write(last)
        (tmp_path / "_nedo_solve.exit").write_text("0", encoding="utf-8")
        return _run_tail_locally(script, tmp_path, on_output)

    colab.tail = tail
    download = colab.gd["download"]

    def download_via_new_connection(conn, *args, **kwargs):
        assert conn is colab.connections[-1]
        return download(conn, *args, **kwargs)

    colab.gd["download"] = download_via_new_connection
    assert colab.run() == 0
    _assert_released(colab, "done", reconnect_count=1)
    runtime = colab.events["created"][0]
    assert [conn.runtime for conn in colab.connections] == [runtime, runtime]
    assert colab.runtime_reads == [runtime]
    assert runtime in colab.runtime_probes[0]
    assert colab.backoffs == [3.0]
    assert colab.closed == colab.connections
    assert len(attempts) == 2
    assert [kernel for kernel, script in colab.commands if "NEDO_LOG_TAIL" in script] == [
        "kernel-1", "kernel-2",
    ]
    assert [status["frame"] for status in colab.statuses
            if status["message"].startswith("[L4]")] == [1, 2, 3]


@pytest.mark.parametrize("case", ["exhausted", "disabled", "gone", "cancel", "timeout"])
def test_interrupted_solve_releases_even_with_keep_runtime(colab, monkeypatch, case):
    if case != "timeout":
        _backoff_without_sleep(colab, monkeypatch)

    def tail(_script, _on_output):
        if case == "gone":
            colab.events["active_runtimes"].remove(colab.events["created"][0])
        raise TimeoutError("内核 12.0s 没有任何输出")

    if case == "cancel":
        def cancel_in_backoff(_delay, deadline, cancel_flag):
            cancel_flag.touch()
            bridge._solve_remaining(deadline, cancel_flag)

        monkeypatch.setattr(bridge, "_wait_reconnect_backoff", cancel_in_backoff)

    colab.tail = tail
    max_reconnects = {"disabled": 0, "exhausted": 2}.get(case, 5)
    timeout = 0.25 if case == "timeout" else 30
    assert colab.run(keep_runtime=True, max_reconnects=max_reconnects, total_timeout=timeout) == (
        0 if case == "cancel" else 1
    )
    count = 2 if case == "exhausted" else 0
    _assert_released(colab, "cancelled" if case == "cancel" else "failed", reconnect_count=count)
    assert len(colab.connections) == 1 + count
    assertions = {
        "exhausted": "reconnect limit reached (2)",
        "disabled": "reconnect limit reached (0)",
        "gone": "disappeared",
        "cancel": "cancel.flag detected",
        "timeout": "Total timeout expired",
    }
    assert assertions[case] in colab.statuses[-1]["message"]
    if case == "exhausted":
        assert colab.backoffs == [3.0, 6.0]
        launches = [command for _, command in colab.commands if "NEDO_SOLVE_SCRIPT" in command]
        assert len(launches) == 3 and len(set(launches)) == 1
        assert "flock -x" in launches[0] and "_nedo_solve.pid" in launches[0]


def test_cancellation_while_reconnect_api_is_blocked(colab, monkeypatch):
    _backoff_without_sleep(colab, monkeypatch)
    original_get = colab.gd["ColabApi"].get_runtime
    entered = threading.Event()
    unblock = threading.Event()
    settled = threading.Event()
    cancel = colab.inbox / "cancel.flag"

    def get_runtime(api, name):
        entered.set()
        try:
            assert unblock.wait(5)
            return original_get(api, name)
        finally:
            settled.set()

    def drop(_script, _on_output):
        raise ConnectionResetError("connection reset by peer")

    def cancel_after_request_starts():
        if entered.wait(5):
            cancel.touch()

    monkeypatch.setattr(colab.gd["ColabApi"], "get_runtime", get_runtime)
    colab.tail = drop
    canceller = threading.Thread(target=cancel_after_request_starts, daemon=True)
    canceller.start()
    try:
        assert colab.run(keep_runtime=True) == 0
        assert not unblock.is_set()
        _assert_released(colab, "cancelled", reconnect_count=1)
    finally:
        unblock.set()
        canceller.join(5)
    assert settled.wait(5)


def test_reconnect_retries_failed_session_when_runtime_probe_is_inconclusive(colab, monkeypatch):
    _backoff_without_sleep(colab, monkeypatch)
    original = colab.gd["RuntimeConnection"].create_session
    attempts = []

    def create_session(conn, name):
        attempts.append(name)
        if len(attempts) == 2:
            raise BrokenPipeError("transient session creation failure")
        return original(conn, name)

    def tail(_script, _on_output):
        if len(attempts) == 1:
            raise RuntimeError("no close frame received or sent")
        return _ok()

    monkeypatch.setattr(bridge, "_probe_runtime_exists", lambda _api, _runtime: None)
    monkeypatch.setattr(colab.gd["RuntimeConnection"], "create_session", create_session)
    colab.tail = tail
    assert colab.run() == 0
    _assert_released(colab, "done", reconnect_count=2)
    assert colab.backoffs == [3.0, 6.0]
    assert colab.runtime_reads == colab.events["created"] * 2
    assert set(colab.closed) == set(colab.connections)


def test_cli_max_reconnects_defaults_to_five_and_accepts_zero(tmp_path, colab, monkeypatch):
    _backoff_without_sleep(colab, monkeypatch)
    assert bridge.build_arg_parser().parse_args([]).max_reconnects == 5

    def tail(_script, _on_output):
        raise ConnectionResetError("connection reset by peer")

    colab.tail = tail
    assert bridge.main([
        "--inbox-dir", str(colab.inbox), "--outbox-dir", str(colab.outbox),
        "--repo-dir", str(tmp_path), "--max-reconnects", "0",
    ]) == 1
    _assert_released(colab, "failed")
    assert colab.backoffs == []


@pytest.mark.parametrize("outcome", ["success", "remote_failure", "late_cancel"])
def test_keep_runtime_requires_committed_success(tmp_path, colab, monkeypatch, capsys, outcome):
    if outcome == "remote_failure":
        (tmp_path / "_nedo_solve.log").write_text("CUDA solver failed\n", encoding="utf-8")
        (tmp_path / "_nedo_solve.exit").write_text("17", encoding="utf-8")
        colab.tail = lambda script, stream: _run_tail_locally(script, tmp_path, stream)
    elif outcome == "late_cancel":
        download = colab.gd["download"]

        def cancel_during_download(*args, **kwargs):
            download(*args, **kwargs)
            (colab.inbox / "cancel.flag").touch()

        colab.gd["download"] = cancel_during_download
    result = colab.run(keep_runtime=True)
    stdout = capsys.readouterr().out
    if outcome == "success":
        assert result == 0
        record = _runtime_record(colab)
        runtime = colab.events["created"][0]
        assert record["kept_for_reuse"] is True and record["released"] is False
        assert record["runtime_name"] == runtime and colab.events["deleted"] == []
        assert colab.closed_sessions == ["session-1"]
        assert colab.statuses[-1]["state"] == "done"
        assert (colab.outbox / "done.flag").is_file()
        assert f"Runtime kept warm for reuse: {runtime}" in stdout
        assert "release with --release-runtime <name> or --release-all" in stdout
    elif outcome == "late_cancel":
        assert result == 0
        _assert_released(colab, "cancelled")
    else:
        assert result == 1
        _assert_released(colab, "failed")
        if outcome == "remote_failure":
            assert "SystemExit: 17" in colab.statuses[-1]["error"]
            assert not colab.runtime_probes
    assert ("Runtime kept warm for reuse" in stdout) == (outcome == "success")


@pytest.mark.parametrize("keep_runtime", [False, True])
def test_done_flag_write_failure_marks_job_failed(colab, monkeypatch, keep_runtime):
    def fail_commit(*_args, **_kwargs):
        raise OSError("simulated done.flag write failure")

    monkeypatch.setattr(bridge, "_write_done_flag", fail_commit)
    assert colab.run(keep_runtime=keep_runtime) == 1
    _assert_released(colab, "failed")
    assert "simulated done.flag write failure" in colab.statuses[-1]["error"]


@pytest.mark.parametrize("outcome", ["oserror", "missing", "wrong_runtime"])
def test_failed_cli_reuse_lookup_does_not_release_runtime(tmp_path, colab, monkeypatch, outcome):
    runtime = "runtimes/rt-existing-1"

    def fail_lookup(_api, name):
        assert name == runtime
        assert not (colab.outbox / "runtime.json").exists()
        if outcome == "oserror":
            raise OSError("simulated reuse lookup failure")
        if outcome == "wrong_runtime":
            return SimpleNamespace(name="runtimes/other", connection=object())
        return None

    monkeypatch.setattr(colab.gd["ColabApi"], "get_runtime", fail_lookup)
    result = bridge.main([
        "--inbox-dir", str(colab.inbox), "--outbox-dir", str(colab.outbox),
        "--repo-dir", str(tmp_path), "--reuse-runtime", runtime,
    ])
    assert result != 0 and colab.statuses[-1]["state"] == "failed"
    assert colab.events["deleted"] == [] and runtime in colab.events["active_runtimes"]
    assert not (colab.outbox / "runtime.json").exists()


@pytest.mark.parametrize("python_exists,repo_exists", [(True, True), (False, True), (True, False)])
def test_cli_reuse_skips_allocation_and_bootstraps_only_when_cold(tmp_path, colab, python_exists, repo_exists):
    colab.python_exists = python_exists
    colab.repo_exists = repo_exists
    warm = python_exists and repo_exists
    runtime = "runtimes/rt-existing-1"
    args = [
        "--inbox-dir", str(colab.inbox), "--outbox-dir", str(colab.outbox),
        "--repo-dir", str(tmp_path), "--reuse-runtime", "rt-existing-1",
    ]
    if warm:
        args.append("--keep-runtime")
    assert bridge.main(args) == 0
    assert colab.events["created"] == []
    assert colab.specs_calls == 0
    assert colab.runtime_reads == [runtime]
    scripts = [command for _, command in colab.commands]
    assert any("[ -x /content/micromamba/envs/nedo/bin/python ] && [ -d /content/nedo ]" in script
               for script in scripts)
    assert (bridge._BOOTSTRAP_SH in scripts) == (not warm)
    assert colab.events["uploads"] == ["content/nedo_blender.zip", "content/nedo_job_inbox.zip"]
    assert colab.events["deleted"] == ([] if warm else [runtime])
    runtime_record = _runtime_record(colab)
    assert runtime_record["runtime_name"] == runtime
    assert runtime_record["released"] == (not warm)
    assert runtime_record.get("kept_for_reuse", False) == warm


@pytest.mark.parametrize(("mock_bridge", "substeps", "iterations"), [(False, 9, 80), (True, 2, 20)])
def test_draft_cli_stages_verified_archive_and_preserves_source(
    tmp_path, colab, monkeypatch, mock_bridge, substeps, iterations,
):
    src = colab.inbox / "job.npz"
    config, arrays = load_job_npz(src)
    config["solver"].update(substeps=substeps, iterations=iterations)
    save_job_npz(src, config=config, arrays=arrays)
    asset = colab.inbox / "assets" / "data.bin"
    asset.parent.mkdir()
    asset.write_bytes(b"extra manifest payload")
    manifest_path = write_manifest(colab.inbox, ["job.npz", "assets/data.bin"], colab.inbox.name, version=2)
    original_bytes = src.read_bytes()
    original_manifest = manifest_path.read_bytes()
    seen = []

    def inspect_inbox(staged):
        assert staged != colab.inbox
        assert staged.name == colab.inbox.name
        assert (staged / "ready.flag").is_file()
        seen.append(staged)
        manifest = bridge.verify_manifest(staged)
        staged_job = staged / "job.npz"
        assert manifest["version"] == 2 and manifest["job_id"] == colab.inbox.name
        assert manifest["files"][0]["sha256"] == hashlib.sha256(staged_job.read_bytes()).hexdigest()
        assert (staged / "assets" / "data.bin").read_bytes() == asset.read_bytes()
        draft, staged_arrays = load_job_npz(staged_job)
        expected = config["solver"] | {
            "substeps": min(substeps, 3), "iterations": min(iterations, 24), "draft_mode": True,
        }
        assert draft == config | {"solver": expected}
        assert set(staged_arrays) == set(arrays)
        for key, value in arrays.items():
            np.testing.assert_array_equal(staged_arrays[key], value)

    if mock_bridge:
        run_job_dir = runner.run_job_dir

        def inspect_mock(inbox, outbox, **kwargs):
            inspect_inbox(inbox)
            assert kwargs["cancel_flag_path"] == colab.inbox / "cancel.flag"
            return run_job_dir(inbox, outbox, **kwargs)

        monkeypatch.setattr(runner, "run_job_dir", inspect_mock)
    else:
        upload = colab.gd["upload"]

        def inspect_upload(conn, local, remote, **kwargs):
            if remote == "content/nedo_job_inbox.zip":
                with zipfile.ZipFile(local) as archive:
                    staged = tmp_path / "uploaded" / colab.inbox.name
                    archive.extractall(staged)
                inspect_inbox(staged)
            return upload(conn, local, remote, **kwargs)

        colab.gd["upload"] = inspect_upload

    args = ["--inbox-dir", str(colab.inbox), "--outbox-dir", str(colab.outbox),
            "--repo-dir", str(tmp_path), "--draft"]
    if mock_bridge:
        args.append("--mock-bridge")
    assert bridge.main(args) == 0
    assert len(seen) == 1
    assert src.read_bytes() == original_bytes
    assert manifest_path.read_bytes() == original_manifest
    assert (colab.outbox / "done.flag").is_file()
    if mock_bridge:
        assert colab.events["created"] == []
        assert not seen[0].exists()


@pytest.mark.parametrize("error", [
    EOFError(), ConnectionResetError(), BrokenPipeError(), OSError(), TimeoutError(),
    RuntimeError("no close frame received or sent"), RuntimeError("socket is closed"),
    RuntimeError("unexpected end of stream"), RuntimeError("内核 12.0s 没有任何输出"),
    type("ConnectionClosedError", (type("ConnectionClosed", (Exception,), {}),), {})(),
])
def test_transient_websocket_errors(error):
    assert bridge._is_transient_ws_error(error)


@pytest.mark.parametrize("error", [
    bridge.BridgeCancelled("socket closed"),
    bridge._RemoteCommandError("Remote Colab command failed: no close frame"),
    bridge._SolveDeadlineExceeded("total timeout"),
    RuntimeError("Solver rejected inverted tet"),
])
def test_non_transient_errors(error):
    assert not bridge._is_transient_ws_error(error)


def _make_npy_u1(payload: bytes) -> bytes:
    header = repr(
        {"descr": "|u1", "fortran_order": False, "shape": (len(payload),)}
    ).encode("ascii")
    header += b" " * (-(10 + len(header) + 1) % 64) + b"\n"
    return b"\x93NUMPY\x01\x00" + len(header).to_bytes(2, "little") + header + payload


def _patch_zip_member_uncompressed_size(zip_path: Path, member_name: str, fake_size: int) -> None:
    """Forge both local and central directory uncompressed file_size for a member."""
    raw = bytearray(zip_path.read_bytes())
    name_bytes = member_name.encode("utf-8")

    with zipfile.ZipFile(zip_path, "r") as zf:
        info = zf.getinfo(member_name)
        local_off = info.header_offset
        cd_start = zf.start_dir

    # Patch local file header (PK\x03\x04): uncompressed size is at offset +22 (<I)
    assert raw[local_off : local_off + 4] == b"PK\x03\x04"
    struct.pack_into("<I", raw, local_off + 22, fake_size)

    # Patch matching central directory record (PK\x01\x02): uncompressed size at offset +24 (<I)
    pos = cd_start
    patched_cd = False
    while pos < len(raw) and raw[pos : pos + 4] == b"PK\x01\x02":
        nlen, xlen, clen = struct.unpack_from("<HHH", raw, pos + 28)
        entry_name = bytes(raw[pos + 46 : pos + 46 + nlen])
        if entry_name == name_bytes:
            struct.pack_into("<I", raw, pos + 24, fake_size)
            patched_cd = True
            break
        pos += 46 + nlen + xlen + clen
    assert patched_cd
    zip_path.write_bytes(raw)


def test_draft_stage_rejects_oversized_high_ratio_config_without_large_allocation(tmp_path):
    inbox_dir = tmp_path / "inbox" / "job_zip_bomb_cfg"
    outbox_dir = tmp_path / "outbox" / "job_zip_bomb_cfg"
    inbox_dir.mkdir(parents=True)

    base_cfg = b'{"solver":{"substeps":8,"iterations":40}}'
    padded_cfg = base_cfg + (b" " * (16 * 1024 * 1024 - len(base_cfg)))
    job_npz = inbox_dir / "job.npz"
    with zipfile.ZipFile(job_npz, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        zf.writestr("config_json.npy", _make_npy_u1(padded_cfg))
        zf.writestr("extra_zeros.npy", _make_npy_u1(b"\x00" * (16 * 1024 * 1024)))

    # Confirm the archive is genuinely high-compression (~33 KiB on disk)
    assert job_npz.stat().st_size < 128 * 1024
    write_manifest(inbox_dir, ["job.npz"], inbox_dir.name)
    manifest = bridge.verify_manifest(inbox_dir)

    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match="config_json\\.npy"):
            bridge._stage_draft_inbox(inbox_dir, manifest, tmp_path / "stage_direct")
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak_bytes < 2 * 1024 * 1024
    assert not (tmp_path / "stage_direct" / "draft" / inbox_dir.name / "job.npz").exists()

    rc = bridge.run_solve_bridge(
        inbox_dir=inbox_dir,
        outbox_dir=outbox_dir,
        repo_dir=tmp_path,
        mock_bridge=True,
        draft_mode=True,
    )
    assert rc == 1
    assert not (outbox_dir / "done.flag").exists()
    status = json.loads((outbox_dir / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "failed"
    assert "config_json.npy" in status["error"]


@pytest.mark.parametrize("forged_member", ["config_json.npy", "extra_zeros.npy"])
def test_draft_stage_rejects_forged_file_size_during_streaming(tmp_path, forged_member):
    inbox_dir = tmp_path / "inbox" / f"job_forged_{forged_member.replace('.', '_')}"
    inbox_dir.mkdir(parents=True)

    small_cfg = b'{"solver":{"substeps":8,"iterations":40}}'
    if forged_member == "config_json.npy":
        cfg_payload = small_cfg + (b" " * (8 * 1024 * 1024 - len(small_cfg)))
        extra_payload = b"\x00" * 64
    else:
        cfg_payload = small_cfg
        extra_payload = b"\x00" * (8 * 1024 * 1024)

    job_npz = inbox_dir / "job.npz"
    with zipfile.ZipFile(job_npz, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        zf.writestr("config_json.npy", _make_npy_u1(cfg_payload))
        zf.writestr("extra_zeros.npy", _make_npy_u1(extra_payload))

    # Forge declared uncompressed size to 128 bytes so preflight passes, forcing streaming guard to catch it.
    _patch_zip_member_uncompressed_size(job_npz, forged_member, fake_size=128)
    write_manifest(inbox_dir, ["job.npz"], inbox_dir.name)
    manifest = bridge.verify_manifest(inbox_dir)

    stage_tmp = tmp_path / "stage_forged"
    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match="exceed declared file_size|Bad CRC-32"):
            bridge._stage_draft_inbox(inbox_dir, manifest, stage_tmp)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak_bytes < 2 * 1024 * 1024
    assert not (stage_tmp / "draft" / inbox_dir.name / "job.npz").exists()


def test_bounded_zip_helpers_abort_mid_stream_when_budget_exceeded(tmp_path):
    zip_path = tmp_path / "stream_cap.npz"
    payload = _make_npy_u1(b"\x00" * (256 * 1024))
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        zf.writestr("big.npy", payload)

    with zipfile.ZipFile(zip_path, "r") as zf:
        member = zf.getinfo("big.npy")
        with pytest.raises(ValueError, match="exceeds limit="):
            bridge._read_bounded_zip_member(
                zf, member, max_bytes=4096, total_budget_remaining=1024 * 1024
            )
        out_path = tmp_path / "out.bin"
        with out_path.open("wb") as dst, pytest.raises(ValueError, match="exceed limit="):
            bridge._copy_bounded_zip_member(zf, member, dst, total_budget_remaining=4096)


def test_draft_stage_rejects_total_uncompressed_limit_and_member_count_limit(tmp_path, monkeypatch):
    # 1. Exceed total uncompressed byte limit across members
    inbox_total = tmp_path / "inbox" / "job_over_total"
    inbox_total.mkdir(parents=True)
    with zipfile.ZipFile(inbox_total / "job.npz", "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("config_json.npy", _make_npy_u1(b'{"solver":{"substeps":5,"iterations":30}}'))
        zf.writestr("a.npy", _make_npy_u1(b"\x00" * (128 * 1024)))
        zf.writestr("b.npy", _make_npy_u1(b"\x00" * (128 * 1024)))
    write_manifest(inbox_total, ["job.npz"], inbox_total.name)
    manifest_total = bridge.verify_manifest(inbox_total)

    monkeypatch.setattr(bridge, "_DRAFT_JOB_MAX_UNCOMPRESSED_BYTES", 200 * 1024)
    with pytest.raises(ValueError, match="exceeds limit="):
        bridge._stage_draft_inbox(inbox_total, manifest_total, tmp_path / "stage_total")

    # 2. Exceed member count limit
    monkeypatch.setattr(bridge, "_DRAFT_JOB_MAX_UNCOMPRESSED_BYTES", 2_000_000_000)
    monkeypatch.setattr(bridge, "_DRAFT_JOB_MAX_MEMBERS", 2)
    with pytest.raises(ValueError, match="member count"):
        bridge._stage_draft_inbox(inbox_total, manifest_total, tmp_path / "stage_members")


@pytest.mark.parametrize(
    ("case", "match"),
    [
        ("duplicate", "Duplicate job\\.npz member"),
        ("traversal", "Unsafe path component"),
        ("non_npy", "Unexpected non-\\.npy"),
        ("symlink_attr", "Non-regular job\\.npz member"),
        ("encrypted", "Encrypted job\\.npz member"),
        ("unsupported_compress", "Unsupported compression type"),
    ],
)
def test_draft_stage_preflight_rejects_malformed_zip_entries(tmp_path, case, match):
    inbox_dir = tmp_path / "inbox" / f"job_bad_{case}"
    inbox_dir.mkdir(parents=True)
    job_npz = inbox_dir / "job.npz"
    cfg_bytes = _make_npy_u1(b'{"solver":{"substeps":5,"iterations":30}}')

    with zipfile.ZipFile(job_npz, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("config_json.npy", cfg_bytes)
        if case == "duplicate":
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                zf.writestr("extra.npy", _make_npy_u1(b"1"))
                zf.writestr("extra.npy", _make_npy_u1(b"2"))
        elif case == "traversal":
            zf.writestr("../escape.npy", _make_npy_u1(b"1"))
        elif case == "non_npy":
            zf.writestr("readme.txt", b"hello")
        elif case == "symlink_attr":
            info = zipfile.ZipInfo("link.npy")
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            zf.writestr(info, _make_npy_u1(b"1"))
        elif case == "encrypted":
            zf.writestr("secret.npy", _make_npy_u1(b"1"))
        elif case == "unsupported_compress":
            zf.writestr("other.npy", _make_npy_u1(b"1"), compress_type=zipfile.ZIP_BZIP2)

    if case == "encrypted":
        raw = bytearray(job_npz.read_bytes())
        # Set encryption bit (bit 0) on central directory record for secret.npy
        cd_pos = raw.rfind(b"PK\x01\x02")
        assert cd_pos >= 0
        flags = struct.unpack_from("<H", raw, cd_pos + 8)[0]
        struct.pack_into("<H", raw, cd_pos + 8, flags | 1)
        job_npz.write_bytes(raw)

    write_manifest(inbox_dir, ["job.npz"], inbox_dir.name)
    manifest = bridge.verify_manifest(inbox_dir)
    with pytest.raises(ValueError, match=match):
        bridge._stage_draft_inbox(inbox_dir, manifest, tmp_path / f"stage_{case}")

