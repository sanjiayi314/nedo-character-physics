# SPDX-License-Identifier: Apache-2.0
"""Offline regression tests for GPUDock client & operator credential redaction."""

from __future__ import annotations

import contextlib
import importlib
import json
from pathlib import Path
import subprocess
import sys
import types
from types import SimpleNamespace
from unittest import mock

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PKG_DIR = REPO_ROOT / "blender_nedo"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


_STDERR_PAYLOAD = (
    "HTTPError: Authorization: Bearer DUMMY_BEARER_TOKEN_998877 "
    "https://alice:DUMMY_PROXY_PASS_4455@proxy.example.invalid/api"
)
_STDOUT_JSON = (
    '{"ok": false, "error": "Auth failed: Bearer DUMMY_STDOUT_TOKEN_112233", '
    '"access_token": "DUMMY_SECRET_KEY_667788"}\n'
)
_EXC_MSG = "Proxy tunnel error via https://bob:DUMMY_EXC_PASS_3344@proxy.example.invalid"

_DUMMY_SECRETS = (
    "DUMMY_BEARER_TOKEN_998877",
    "DUMMY_PROXY_PASS_4455",
    "DUMMY_STDOUT_TOKEN_112233",
    "DUMMY_SECRET_KEY_667788",
    "DUMMY_EXC_PASS_3344",
)


@contextlib.contextmanager
def _mock_blender_pkg(pkg_name: str = "_nedo_gpudock_redact_test"):
    """Import blender_nedo.gpudock_client and operators with stubbed bpy (and optional numpy)."""
    stub_names = ["bpy", "bpy.props", "bmesh", "mathutils", "mathutils.bvhtree"]
    try:
        import numpy  # noqa: F401
    except ImportError:
        stub_names.append("numpy")

    saved_modules = {n: sys.modules.get(n) for n in (*stub_names, pkg_name)}
    saved_sub = {n: m for n, m in sys.modules.items() if n.startswith(pkg_name + ".")}

    bpy_mock = mock.MagicMock(name="bpy")
    bpy_mock.types = SimpleNamespace(
        **{n: type(n, (), {}) for n in ("Operator", "PropertyGroup", "AddonPreferences", "UIList", "Panel")}
    )
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(PKG_DIR)]
    sys.modules[pkg_name] = pkg
    sys.modules["bpy"] = bpy_mock
    for n in stub_names:
        if n != "bpy":
            sys.modules[n] = mock.MagicMock(name=n)
    try:
        yield SimpleNamespace(
            gpudock_client=importlib.import_module(f"{pkg_name}.gpudock_client"),
            operators=importlib.import_module(f"{pkg_name}.operators"),
        )
    finally:
        for n in list(sys.modules):
            if n == pkg_name or n.startswith(pkg_name + "."):
                sys.modules.pop(n, None)
        for n, m in saved_modules.items():
            if m is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = m
        for n, m in saved_sub.items():
            sys.modules[n] = m


def _make_settings() -> SimpleNamespace:
    return SimpleNamespace(
        gpudock_status_text="",
        last_report_json="",
        reuse_remote_runtime="runtimes/nedo-warm-1",
        is_running=False,
        status_text="Idle",
    )


def _assert_no_dummy_secrets(blob: str) -> None:
    for secret in _DUMMY_SECRETS:
        assert secret not in blob, f"Leaked credential marker {secret!r} in: {blob!r}"


@pytest.mark.parametrize("client_fn_name", ["check_gpudock_status", "release_gpudock_runtimes"])
def test_gpudock_client_redacts_stderr_stdout_and_exception(client_fn_name: str) -> None:
    with _mock_blender_pkg() as m:
        gd = m.gpudock_client
        client_fn = getattr(gd, client_fn_name)

        with (
            mock.patch.object(gd, "resolve_gpudock_python", return_value="/fake/python"),
            mock.patch.object(gd, "resolve_nedo_repo_dir", return_value="/fake/repo"),
        ):
            # 1. stderr with Bearer token and proxy URL credentials
            stderr_proc = subprocess.CompletedProcess(
                args=["/fake/python", "bridge.py"],
                returncode=1,
                stdout="",
                stderr=_STDERR_PAYLOAD,
            )
            with mock.patch.object(gd.subprocess, "run", return_value=stderr_proc):
                res_stderr = client_fn(None)
            assert isinstance(res_stderr, dict)
            assert res_stderr.get("ok") is False
            _assert_no_dummy_secrets(json.dumps(res_stderr))

            # 2. stdout JSON with Bearer token in error and sensitive access_token key
            stdout_proc = subprocess.CompletedProcess(
                args=["/fake/python", "bridge.py"],
                returncode=0,
                stdout=_STDOUT_JSON,
                stderr="",
            )
            with mock.patch.object(gd.subprocess, "run", return_value=stdout_proc):
                res_stdout = client_fn(None)
            assert isinstance(res_stdout, dict)
            assert res_stdout.get("ok") is False
            assert "access_token" not in res_stdout
            _assert_no_dummy_secrets(json.dumps(res_stdout))

            # 3. subprocess.run raising RuntimeError with URL userinfo
            with mock.patch.object(gd.subprocess, "run", side_effect=RuntimeError(_EXC_MSG)):
                res_exc = client_fn(None)
            assert isinstance(res_exc, dict)
            assert res_exc.get("ok") is False
            _assert_no_dummy_secrets(json.dumps(res_exc))


def test_gpudock_client_redacts_before_truncation_and_handles_non_dict_fallback() -> None:
    with _mock_blender_pkg() as m:
        gd = m.gpudock_client
        with (
            mock.patch.object(gd, "resolve_gpudock_python", return_value="/fake/python"),
            mock.patch.object(gd, "resolve_nedo_repo_dir", return_value="/fake/repo"),
        ):
            # Long stderr where secret starts near char 385 (truncating before redacting would break matching)
            prefix = "x" * 385 + " "
            long_stderr = prefix + "https://alice:DUMMY_PROXY_PASS_4455@proxy.example.invalid/api"
            proc = subprocess.CompletedProcess(args=[], returncode=1, stdout="", stderr=long_stderr)
            with mock.patch.object(gd.subprocess, "run", return_value=proc):
                res = gd.check_gpudock_status(None)
            assert res.get("ok") is False
            assert len(str(res.get("error", ""))) <= 400
            _assert_no_dummy_secrets(json.dumps(res))

            # Non-dict fallback if _sanitize_env_payload returns a non-dict object
            stdout_proc = subprocess.CompletedProcess(
                args=[], returncode=0, stdout='{"ok": true}\n', stderr=""
            )
            with (
                mock.patch.object(gd.subprocess, "run", return_value=stdout_proc),
                mock.patch.object(
                    gd,
                    "_sanitize_env_payload",
                    return_value="unexpected https://bob:DUMMY_EXC_PASS_3344@proxy.example.invalid",
                ),
            ):
                res_fallback = gd.check_gpudock_status(None)
            assert isinstance(res_fallback, dict)
            assert res_fallback.get("ok") is False
            _assert_no_dummy_secrets(json.dumps(res_fallback))


@pytest.mark.parametrize("op_cls_name", ["NEDO_OT_check_gpudock", "NEDO_OT_release_gpudock"])
def test_gpudock_operators_redact_persisted_properties_and_reports(op_cls_name: str) -> None:
    with _mock_blender_pkg() as m:
        gd = m.gpudock_client
        ops = m.operators
        op_cls = getattr(ops, op_cls_name)

        scenarios = [
            subprocess.CompletedProcess(args=[], returncode=1, stdout="", stderr=_STDERR_PAYLOAD),
            subprocess.CompletedProcess(args=[], returncode=0, stdout=_STDOUT_JSON, stderr=""),
            RuntimeError(_EXC_MSG),
        ]

        with (
            mock.patch.object(gd, "resolve_gpudock_python", return_value="/fake/python"),
            mock.patch.object(gd, "resolve_nedo_repo_dir", return_value="/fake/repo"),
        ):
            for outcome in scenarios:
                settings = _make_settings()
                ctx = SimpleNamespace(scene=SimpleNamespace(nedo_settings=settings))
                op = op_cls()
                reports: list[tuple[set[str], str]] = []
                op.report = lambda level, msg: reports.append((level, msg))

                if isinstance(outcome, Exception):
                    run_patch = mock.patch.object(gd.subprocess, "run", side_effect=outcome)
                else:
                    run_patch = mock.patch.object(gd.subprocess, "run", return_value=outcome)

                with run_patch:
                    result = op.execute(ctx)

                assert result == {"CANCELLED"}
                assert settings.last_report_json
                parsed = json.loads(settings.last_report_json)
                assert parsed["ok"] is False
                assert "access_token" not in json.dumps(parsed)

                combined = " ".join(
                    [
                        settings.last_report_json,
                        settings.gpudock_status_text,
                        *(msg for _, msg in reports),
                    ]
                )
                _assert_no_dummy_secrets(combined)


def test_gpudock_operators_defense_in_depth_and_clean_payloads_preserved() -> None:
    with _mock_blender_pkg() as m:
        ops = m.operators

        # Defense-in-depth: even if client function returns unsanitized dict directly,
        # operators and _store_report_json still redact before persisting/reporting.
        dirty_ok_payload = {
            "ok": True,
            "message": "Connected via https://alice:DUMMY_PROXY_PASS_4455@proxy.example.invalid/api",
            "access_token": "DUMMY_SECRET_KEY_667788",
            "gpus": ["L4", "T4"],
        }
        for op_cls_name, helper_name in (
            ("NEDO_OT_check_gpudock", "check_gpudock_status"),
            ("NEDO_OT_release_gpudock", "release_gpudock_runtimes"),
        ):
            settings = _make_settings()
            ctx = SimpleNamespace(scene=SimpleNamespace(nedo_settings=settings))
            op = getattr(ops, op_cls_name)()
            reports: list[tuple[set[str], str]] = []
            op.report = lambda level, msg: reports.append((level, msg))

            with mock.patch.object(ops, helper_name, return_value=dirty_ok_payload):
                res = op.execute(ctx)
            assert res == {"FINISHED"}
            parsed = json.loads(settings.last_report_json)
            assert parsed["ok"] is True
            assert parsed["info"]["gpus"] == ["L4", "T4"]
            assert "access_token" not in parsed["info"]
            combined = " ".join(
                [settings.last_report_json, settings.gpudock_status_text, *(msg for _, msg in reports)]
            )
            _assert_no_dummy_secrets(combined)

        # Normal benign GPUDock status response remains intact
        clean_payload = {
            "ok": True,
            "message": "Colab ready (L4, T4 available; 0 active runtimes)",
            "gpus": ["L4", "T4"],
            "runtimes": [],
        }
        settings = _make_settings()
        ctx = SimpleNamespace(scene=SimpleNamespace(nedo_settings=settings))
        op = ops.NEDO_OT_check_gpudock()
        op.report = mock.Mock()
        with mock.patch.object(ops, "check_gpudock_status", return_value=clean_payload):
            res = op.execute(ctx)
        assert res == {"FINISHED"}
        assert settings.gpudock_status_text == clean_payload["message"]
        parsed = json.loads(settings.last_report_json)
        assert parsed["ok"] is True
        assert parsed["message"] == clean_payload["message"]
        assert parsed["info"] == clean_payload
