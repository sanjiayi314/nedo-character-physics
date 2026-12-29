# SPDX-License-Identifier: Apache-2.0
"""Regression tests for UTF-8 subprocess text encoding and AST static coverage."""

from __future__ import annotations

import ast
import importlib
import json
from pathlib import Path
import sys
import types
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from nedo_hybrid import live_protocol as real_live_protocol

REPO_ROOT = Path(__file__).resolve().parent.parent
ADDON_DIR = REPO_ROOT / "blender_nedo"
HYBRID_DIR = REPO_ROOT / "nedo_hybrid"
PKG = "_nedo_subprocess_utf8_mocked_blender"


@pytest.fixture
def addon_modules(monkeypatch):
    """Import ``blender_nedo`` submodules with mocked Blender runtime modules."""
    pkg = types.ModuleType(PKG)
    pkg.__path__ = [str(ADDON_DIR)]
    monkeypatch.setitem(sys.modules, PKG, pkg)

    bpy = mock.MagicMock(name="bpy")
    bpy.types = SimpleNamespace(
        **{
            name: type(name, (), {})
            for name in ("Operator", "PropertyGroup", "AddonPreferences", "UIList", "Panel", "Context", "Object")
        }
    )
    monkeypatch.setitem(sys.modules, "bpy", bpy)
    for mod_name in ("bpy.props", "bmesh", "mathutils", "mathutils.bvhtree", "mathutils.kdtree"):
        monkeypatch.setitem(sys.modules, mod_name, mock.MagicMock(name=mod_name))

    gpudock_client = importlib.import_module(f"{PKG}.gpudock_client")
    live_preview = importlib.import_module(f"{PKG}.live_preview")
    yield gpudock_client, live_preview

    for name in tuple(sys.modules):
        if name == PKG or name.startswith(PKG + "."):
            sys.modules.pop(name, None)


def test_probe_local_env_uses_utf8_encoding_and_parses_chinese_paths(addon_modules, monkeypatch):
    gpudock_client, _ = addon_modules
    chinese_py = r"C:\用户\测试用户\nedo_venv\Scripts\python.exe"
    chinese_repo = r"C:\用户\测试用户\nedo-character-physics"
    chinese_weights = r"C:\用户\测试用户\模型权重\nedo.pt"

    monkeypatch.setattr(gpudock_client, "get_addon_preferences", lambda _ctx=None: SimpleNamespace(local_device="CUDA"))
    monkeypatch.setattr(gpudock_client, "selected_local_device", lambda _prefs: "CUDA")
    monkeypatch.setattr(gpudock_client, "resolve_local_python", lambda _ctx=None: chinese_py)
    monkeypatch.setattr(gpudock_client, "resolve_nedo_repo_dir", lambda _ctx=None: chinese_repo)

    captured: list[tuple[list[str], dict]] = []
    payload = {
        "python": chinese_py,
        "python_version": "3.12.16",
        "numpy": True,
        "scipy": True,
        "torch": True,
        "torch_version": "2.6.0+cu124",
        "cuda_available": True,
        "gpu_name": "NVIDIA RTX 测试显卡",
        "nedo": True,
        "warp": True,
        "has_weights": True,
        "weights_path": chinese_weights,
    }

    def fake_run(cmd, **kwargs):
        captured.append((list(cmd), dict(kwargs)))
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps(payload, ensure_ascii=False) + "\n",
            stderr="",
        )

    monkeypatch.setattr(gpudock_client.subprocess, "run", fake_run)

    ok, _msg, info = gpudock_client.probe_local_env(None, timeout=9.0)

    assert ok is True
    assert len(captured) == 1
    _cmd, kwargs = captured[0]
    assert kwargs["text"] is True
    assert kwargs["encoding"] == "utf-8"
    assert kwargs["errors"] == "replace"
    assert kwargs["env"]["PYTHONIOENCODING"] == "utf-8"
    assert kwargs["env"]["PYTHONUTF8"] == "1"
    assert kwargs["env"]["PYTHONUNBUFFERED"] == "1"
    assert info["python"] == chinese_py
    assert info["weights_path"] == chinese_weights
    assert info["gpu_name"] == "NVIDIA RTX 测试显卡"


@pytest.mark.parametrize("func_name,expected_flag", [
    ("check_gpudock_status", "--check"),
    ("release_gpudock_runtimes", "--release-all"),
])
def test_bridge_json_commands_set_utf8_env_encoding_and_preserve_environ(
    addon_modules, monkeypatch, func_name, expected_flag
):
    gpudock_client, _ = addon_modules
    chinese_py = r"C:\用户\测试用户\gpudock\python.exe"
    chinese_repo = r"C:\用户\测试用户\nedo-character-physics"

    monkeypatch.setenv("NEDO_TEST_PRESERVE_VAR", "keep_me_utf8_测试")
    monkeypatch.setattr(gpudock_client, "resolve_gpudock_python", lambda _ctx=None: chinese_py)
    monkeypatch.setattr(gpudock_client, "resolve_nedo_repo_dir", lambda _ctx=None: chinese_repo)

    captured: list[tuple[list[str], dict]] = []
    payload = {
        "ok": True,
        "status": "已连接",
        "runtime_path": r"C:\用户\测试用户\缓存\runtime.json",
    }

    def fake_run(cmd, **kwargs):
        captured.append((list(cmd), dict(kwargs)))
        return SimpleNamespace(
            returncode=0,
            stdout="警告: 非致命日志\n" + json.dumps(payload, ensure_ascii=False) + "\n",
            stderr="",
        )

    monkeypatch.setattr(gpudock_client.subprocess, "run", fake_run)

    result = getattr(gpudock_client, func_name)(None, timeout=12.0)

    assert result == payload
    assert len(captured) == 1
    cmd, kwargs = captured[0]
    assert cmd[0] == chinese_py
    assert cmd[2] == expected_flag
    assert kwargs["text"] is True
    assert kwargs["encoding"] == "utf-8"
    assert kwargs["errors"] == "replace"
    assert kwargs["env"]["PYTHONIOENCODING"] == "utf-8"
    assert kwargs["env"]["PYTHONUTF8"] == "1"
    assert kwargs["env"]["NEDO_TEST_PRESERVE_VAR"] == "keep_me_utf8_测试"


def test_probe_python_imports_uses_utf8_on_primary_and_fallback_calls(addon_modules, monkeypatch):
    _, live_preview = addon_modules
    chinese_py = r"C:\用户\测试用户\venv\python.exe"
    env = live_preview._build_sanitized_subprocess_env()
    assert env["PYTHONIOENCODING"] == "utf-8"
    assert env["PYTHONUTF8"] == "1"

    # Case 1: primary (-s) call succeeds with Chinese executable path in stdout.
    primary_calls: list[tuple[list[str], dict]] = []

    def fake_run_primary(cmd, **kwargs):
        primary_calls.append((list(cmd), dict(kwargs)))
        return SimpleNamespace(returncode=0, stdout=f"NEDO_PY_OK:{chinese_py}\n", stderr="")

    monkeypatch.setattr(live_preview.subprocess, "run", fake_run_primary)
    ok, detail = live_preview._probe_python_imports(chinese_py, require_wgpu=True, env=env)
    assert ok is True
    assert detail == ""
    assert len(primary_calls) == 1
    assert primary_calls[0][1]["text"] is True
    assert primary_calls[0][1]["encoding"] == "utf-8"
    assert primary_calls[0][1]["errors"] == "replace"
    assert primary_calls[0][1]["env"]["PYTHONIOENCODING"] == "utf-8"
    assert primary_calls[0][1]["env"]["PYTHONUTF8"] == "1"

    # Case 2: primary (-s) fails, fallback without -s succeeds with Chinese stdout.
    retry_calls: list[tuple[list[str], dict]] = []

    def fake_run_retry(cmd, **kwargs):
        retry_calls.append((list(cmd), dict(kwargs)))
        if "-s" in cmd:
            return SimpleNamespace(returncode=1, stdout="", stderr="ModuleNotFoundError: wgpu")
        return SimpleNamespace(returncode=0, stdout=f"NEDO_PY_OK:{chinese_py}\n", stderr="")

    monkeypatch.setattr(live_preview.subprocess, "run", fake_run_retry)
    ok2, detail2 = live_preview._probe_python_imports(chinese_py, require_wgpu=True, env=env)
    assert ok2 is True
    assert detail2 == ""
    assert len(retry_calls) == 2
    for _cmd, kwargs in retry_calls:
        assert kwargs["text"] is True
        assert kwargs["encoding"] == "utf-8"
        assert kwargs["errors"] == "replace"
        assert kwargs["env"]["PYTHONIOENCODING"] == "utf-8"
        assert kwargs["env"]["PYTHONUTF8"] == "1"


def test_resolve_py_launcher_exe_uses_utf8_and_validates_chinese_path(addon_modules, monkeypatch, tmp_path):
    _, live_preview = addon_modules
    cn_dir = tmp_path / "用户_中文目录"
    cn_dir.mkdir()
    fake_launcher = cn_dir / "py.exe"
    fake_python = cn_dir / "python.exe"
    fake_launcher.write_bytes(b"fake launcher")
    fake_python.write_bytes(b"fake python")
    fake_launcher.chmod(0o755)
    fake_python.chmod(0o755)

    captured: list[tuple[list[str], dict]] = []

    def fake_check_output(cmd, **kwargs):
        captured.append((list(cmd), dict(kwargs)))
        return f"{fake_python}\n"

    monkeypatch.setattr(live_preview.subprocess, "check_output", fake_check_output)

    resolved = live_preview._resolve_py_launcher_exe(fake_launcher)

    assert Path(resolved) == fake_python.resolve()
    assert len(captured) == 1
    _cmd, kwargs = captured[0]
    assert kwargs["text"] is True
    assert kwargs["encoding"] == "utf-8"
    assert kwargs["errors"] == "replace"
    assert kwargs["env"]["PYTHONIOENCODING"] == "utf-8"
    assert kwargs["env"]["PYTHONUTF8"] == "1"


def test_prepare_scene_live_model_uses_utf8_encoding_and_env(addon_modules, monkeypatch, tmp_path):
    _, live_preview = addon_modules
    cn_root = tmp_path / "中文运行目录"
    cn_cache = tmp_path / "中文缓存目录"
    cn_root.mkdir()
    cn_cache.mkdir()
    chinese_worker_py = str(cn_root / "python.exe")

    class _FakeObj:
        def __init__(self, name: str, ptr: int):
            self.name = name
            self._ptr = ptr
            self.hide_viewport = False
            self.data = SimpleNamespace(as_pointer=lambda: ptr + 1000)

        def as_pointer(self) -> int:
            return self._ptr

    body_obj = _FakeObj("Body_中文", 101)
    collider_obj = _FakeObj("Collider_中文", 102)
    scene = SimpleNamespace(
        name="Scene_中文",
        frame_current=1,
        frame_subframe=0.0,
        view_layers=[],
        render=SimpleNamespace(fps=24, fps_base=1.0),
        as_pointer=lambda: 201,
        frame_set=lambda _frame, subframe=0.0: None,
    )
    context = SimpleNamespace(
        scene=scene,
        view_layer=None,
        evaluated_depsgraph_get=lambda: object(),
    )
    settings = SimpleNamespace(frame_start=1, body_contact_radius=0.002)

    monkeypatch.setattr(live_preview, "_collect_valid_soft_items", lambda _s: (body_obj, []))
    monkeypatch.setattr(live_preview, "_find_body_armature", lambda _b: None)
    monkeypatch.setattr(live_preview, "_resolve_verified_proxy_collider", lambda _s, _b, _a, _e: (collider_obj, False))
    monkeypatch.setattr(live_preview, "ensure_object_mode", lambda _ctx, _objs: None)
    monkeypatch.setattr(live_preview, "disable_export_modifiers", lambda _objs: [])
    monkeypatch.setattr(live_preview, "_resilient_restore_export_modifiers", lambda *_a, **_kw: [])
    monkeypatch.setattr(live_preview, "_find_scene_by_ptr_or_name", lambda _ptr, _name: scene)
    monkeypatch.setattr(
        live_preview,
        "_eval_object_world_nedo",
        lambda _obj, _dg, **_kw: (
            np.zeros((3, 3), dtype=np.float32),
            np.eye(4, dtype=np.float32),
            np.array([[0, 1, 2]], dtype=np.int64),
        ),
    )
    monkeypatch.setattr(live_preview, "_derive_spine_up_axis_nedo", lambda _b, **_kw: [0.0, 1.0, 0.0])
    monkeypatch.setattr(live_preview, "_auto_fit_body_capsules", lambda *_a, **_kw: [])
    monkeypatch.setattr(live_preview, "_mesh_topology_fingerprint", lambda _d: (3, 3, 1, 3))
    monkeypatch.setattr(live_preview, "_mesh_connectivity_hash", lambda _d: "deadbeef")
    monkeypatch.setattr(live_preview, "_runtime_builder_digest", lambda _r: "digest123")
    monkeypatch.setattr(live_preview, "_resolve_live_cache_dir", lambda _ctx, _s: cn_cache)

    fake_model = SimpleNamespace(tag="prepared_model")
    fake_lp = SimpleNamespace(
        CapsuleRestDef=real_live_protocol.CapsuleRestDef,
        build_isolated_worker_env=real_live_protocol.build_isolated_worker_env,
        load_live_model_npz=lambda _path: fake_model,
    )

    captured: list[tuple[list[str], dict]] = []

    def fake_run(cmd, **kwargs):
        captured.append((list(cmd), dict(kwargs)))
        out_npz = Path(cmd[-1])
        out_npz.write_bytes(b"mock npz")
        return SimpleNamespace(returncode=0, stdout="准备完成: 中文路径正常\n", stderr="")

    monkeypatch.setattr(live_preview.subprocess, "run", fake_run)

    bindings = live_preview._prepare_scene_live_model(
        context,
        settings,
        worker_python=chinese_worker_py,
        runtime_root=cn_root,
        lp=fake_lp,
    )

    assert bindings.model is fake_model
    assert len(captured) == 1
    cmd, kwargs = captured[0]
    assert cmd[0] == chinese_worker_py
    assert kwargs["text"] is True
    assert kwargs["encoding"] == "utf-8"
    assert kwargs["errors"] == "replace"
    assert kwargs["env"]["PYTHONIOENCODING"] == "utf-8"
    assert kwargs["env"]["PYTHONUTF8"] == "1"


def test_probe_worker_env_uses_utf8_encoding_and_parses_chinese_json(monkeypatch):
    chinese_py = r"C:\用户\测试用户\worker_venv\python.exe"
    chinese_script = r"C:\用户\测试用户\nedo\worker\live_preview_worker.py"
    payload = {
        "ok": True,
        "backend": "wgpu",
        "adapter": "AMD Radeon 测试显卡",
        "features": ["shader-f16"],
        "worker_path": chinese_script,
    }
    captured: list[tuple[list[str], dict]] = []

    def fake_run(cmd, **kwargs):
        captured.append((list(cmd), dict(kwargs)))
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps(payload, ensure_ascii=False) + "\n",
            stderr="",
        )

    monkeypatch.setattr(real_live_protocol.subprocess, "run", fake_run)

    result = real_live_protocol.probe_worker_env(
        worker_python=chinese_py,
        worker_script=chinese_script,
        backend="wgpu",
        timeout_s=7.0,
    )

    assert result == payload
    assert len(captured) == 1
    cmd, kwargs = captured[0]
    assert cmd[0] == chinese_py
    assert cmd[2] == chinese_script
    assert kwargs["text"] is True
    assert kwargs["encoding"] == "utf-8"
    assert kwargs["errors"] == "replace"
    assert kwargs["env"]["PYTHONIOENCODING"] == "utf-8"
    assert kwargs["env"]["PYTHONUTF8"] == "1"


def test_ast_all_text_subprocess_calls_in_addon_and_hybrid_specify_utf8():
    """Static regression audit: every ``text=True`` subprocess call must specify UTF-8 + replace."""
    target_funcs = {"run", "check_output", "Popen", "call", "check_call"}
    checked_calls = 0
    violations: list[str] = []

    for root in (ADDON_DIR, HYBRID_DIR):
        for py_file in sorted(root.rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                func = node.func
                if not (
                    isinstance(func, ast.Attribute)
                    and isinstance(func.value, ast.Name)
                    and func.value.id == "subprocess"
                    and func.attr in target_funcs
                ):
                    continue

                kw = {k.arg: k.value for k in node.keywords if k.arg is not None}
                text_mode = (
                    (isinstance(kw.get("text"), ast.Constant) and kw["text"].value is True)
                    or (
                        isinstance(kw.get("universal_newlines"), ast.Constant)
                        and kw["universal_newlines"].value is True
                    )
                )
                if not text_mode:
                    continue

                checked_calls += 1
                rel = py_file.relative_to(REPO_ROOT).as_posix()
                enc = kw.get("encoding")
                err = kw.get("errors")
                if not (isinstance(enc, ast.Constant) and isinstance(enc.value, str) and enc.value.lower() == "utf-8"):
                    violations.append(f"{rel}:{node.lineno} subprocess.{func.attr} missing encoding='utf-8'")
                if not (isinstance(err, ast.Constant) and err.value == "replace"):
                    violations.append(f"{rel}:{node.lineno} subprocess.{func.attr} missing errors='replace'")

    assert checked_calls >= 8, f"Expected at least 8 text-mode subprocess calls, found {checked_calls}"
    assert not violations, "Subprocess calls missing explicit UTF-8 decoding:\n" + "\n".join(violations)
