# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for unified managed-runtime path resolution and unsaved .blend warnings."""
from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import sys
import threading
import time
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_DIR = REPO_ROOT / "blender_nedo"


class _RecordingLayout:
    """Minimal UILayout recorder for verifying draw_managed_runtime labels without Blender."""

    def __init__(self, labels: list[tuple[str, str]] | None = None):
        self.labels = labels if labels is not None else []
        self.enabled = True
        self.operator_context = "EXEC_DEFAULT"

    def box(self):
        return _RecordingLayout(self.labels)

    def row(self):
        return _RecordingLayout(self.labels)

    def column(self):
        return _RecordingLayout(self.labels)

    def label(self, *, text="", icon="NONE"):
        self.labels.append((str(text), str(icon)))

    def prop(self, *_args, **_kwargs):
        return None

    def operator(self, *_args, **_kwargs):
        return SimpleNamespace()


@pytest.fixture
def panel_env(monkeypatch):
    """Load runtime_panel + i18n + runtime_hardware + runtime_bootstrap with a clean bpy stub."""
    pkg = types.ModuleType("_nedo_runtime_panel_path_tests")
    pkg.__path__ = [str(PKG_DIR)]
    monkeypatch.setitem(sys.modules, pkg.__name__, pkg)

    bpy_mod = types.ModuleType("bpy")
    bpy_mod.types = SimpleNamespace(
        Operator=type("Operator", (), {}),
        Context=type("Context", (), {}),
    )
    bpy_mod.utils = SimpleNamespace(
        register_class=lambda _cls: None,
        unregister_class=lambda _cls: None,
    )
    bpy_mod.app = SimpleNamespace(
        background=True,
        online_access=True,
        timers=SimpleNamespace(
            register=lambda *_a, **_kw: None,
            unregister=lambda *_a, **_kw: None,
            is_registered=lambda *_a, **_kw: False,
        ),
    )
    bpy_mod.context = SimpleNamespace(window_manager=None)
    bpy_mod.data = SimpleNamespace(filepath="")

    def _abspath(value: str) -> str:
        if value.startswith("//"):
            blend_path = bpy_mod.data.filepath
            if not blend_path:
                return value
            return os.path.join(os.path.dirname(blend_path), value[2:])
        return value

    bpy_mod.path = SimpleNamespace(abspath=MagicMock(side_effect=_abspath))
    monkeypatch.setitem(sys.modules, "bpy", bpy_mod)

    amd = types.ModuleType(f"{pkg.__name__}.amd_opencl_client")
    amd.DEVICE = "AMD_OPENCL"
    amd.opencl_status = lambda *_: None
    amd.selected_local_device = lambda *_: "AUTO"
    monkeypatch.setitem(sys.modules, amd.__name__, amd)

    props = types.ModuleType(f"{pkg.__name__}.properties")
    props.get_addon_preferences = lambda *_a, **_kw: None
    monkeypatch.setitem(sys.modules, props.__name__, props)

    i18n = importlib.import_module(f"{pkg.__name__}.i18n")
    hw = importlib.import_module(f"{pkg.__name__}.runtime_hardware")
    core = importlib.import_module(f"{pkg.__name__}.runtime_bootstrap")
    panel = importlib.import_module(f"{pkg.__name__}.runtime_panel")

    yield SimpleNamespace(bpy=bpy_mod, i18n=i18n, hw=hw, core=core, panel=panel)

    core.cancel_managed_runtime_install()
    until = time.monotonic() + 5
    while core.get_managed_runtime_status()["state"] in core._ACTIVE and time.monotonic() < until:
        time.sleep(0.02)
    for name in list(sys.modules):
        if name == pkg.__name__ or name.startswith(pkg.__name__ + "."):
            sys.modules.pop(name, None)


def _ctx(lang: str = "EN"):
    return SimpleNamespace(scene=SimpleNamespace(nedo_settings=SimpleNamespace(ui_language=lang)))


def _prefs(
    *,
    profile: str = "LIVE_PREVIEW",
    root: str = "",
    lut: str = "",
    overwrite: bool = False,
):
    return SimpleNamespace(
        managed_runtime_profile=profile,
        managed_runtime_root=root,
        managed_runtime_lut_path=lut,
        managed_runtime_overwrite=overwrite,
    )


def test_resolve_preference_path_behaviors_and_main_thread_guard(panel_env, tmp_path):
    panel = panel_env.panel
    bpy_mod = panel_env.bpy

    # Empty / whitespace values resolve to None without unsaved flag.
    for empty in (None, "", "   "):
        assert panel._resolve_preference_path(empty) == (None, False)

    # Regular absolute path is returned trimmed without invoking bpy.path.abspath.
    abs_dir = str(tmp_path / "custom_root")
    assert panel._resolve_preference_path(f"  {abs_dir}  ") == (abs_dir, False)
    bpy_mod.path.abspath.assert_not_called()

    # Unsaved .blend with // relative path returns structured unsaved status.
    bpy_mod.data.filepath = ""
    assert panel._resolve_preference_path("//runtimes") == (None, True)
    bpy_mod.path.abspath.assert_not_called()

    # Saved .blend expands // on main thread and normalizes redundant separators and '..'.
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    bpy_mod.data.filepath = str(project_dir / "scene.blend")
    resolved = panel._resolve_preference_path("//runtimes//sub/../nedo/")
    assert resolved == (os.path.normpath(str(project_dir / "runtimes" / "nedo")), False)
    bpy_mod.path.abspath.assert_called_once_with("//runtimes//sub/../nedo/")

    # Main-thread guard rejects calls from worker threads.
    err_holder: list[Exception] = []

    def _worker():
        try:
            panel._resolve_preference_path("//runtimes")
        except Exception as exc:
            err_holder.append(exc)

    t = threading.Thread(target=_worker)
    t.start()
    t.join(timeout=5)
    assert len(err_holder) == 1 and isinstance(err_holder[0], RuntimeError)


@pytest.mark.parametrize("profile", ["LIVE_PREVIEW", "LOCAL_CUDA", "LOCAL_CPU"])
def test_install_operator_omits_residual_lut_for_non_amd_profiles_and_preserves_pref(panel_env, monkeypatch, profile):
    panel = panel_env.panel
    panel_env.bpy.data.filepath = ""  # Even unsaved // LUT must not block non-AMD profiles!
    prefs = _prefs(profile=profile, root="", lut="//stale_amd_lut")
    monkeypatch.setattr(panel, "_preferences", lambda _ctx=None: prefs)
    install_mock = MagicMock(return_value={"ok": True, "state": "queued"})
    monkeypatch.setattr(panel, "install", install_mock)

    op = panel.NEDO_OT_install_managed_runtime()
    op.report = MagicMock()
    assert op.execute(_ctx("EN")) == {"FINISHED"}
    install_mock.assert_called_once_with(
        profile,
        install_root=None,
        overwrite=False,
        authorized=True,
        lut_path=None,
    )
    # Original preference value is preserved so switching back to AMD reuses it.
    assert prefs.managed_runtime_lut_path == "//stale_amd_lut"
    op.report.assert_not_called()


def test_install_operator_expands_relative_root_and_lut_for_amd_in_saved_blend(panel_env, monkeypatch, tmp_path):
    panel = panel_env.panel
    core = panel_env.core
    project = tmp_path / "proj"
    project.mkdir()
    panel_env.bpy.data.filepath = str(project / "char.blend")

    prefs = _prefs(
        profile="LOCAL_AMD_OPENCL",
        root="//managed//./sub/../root/",
        lut="//luts//amd/../reviewed_lut/",
        overwrite=True,
    )
    monkeypatch.setattr(panel, "_preferences", lambda _ctx=None: prefs)
    install_mock = MagicMock(return_value={"ok": True, "state": "queued"})
    monkeypatch.setattr(panel, "install", install_mock)

    op = panel.NEDO_OT_install_managed_runtime()
    op.report = MagicMock()
    assert op.execute(_ctx("EN")) == {"FINISHED"}

    expected_root = os.path.normpath(str(project / "managed" / "root"))
    expected_lut = os.path.normpath(str(project / "luts" / "reviewed_lut"))
    install_mock.assert_called_once_with(
        "LOCAL_AMD_OPENCL",
        install_root=expected_root,
        overwrite=True,
        authorized=True,
        lut_path=expected_lut,
    )
    # Expanded root also passes runtime_bootstrap._validate_root (no longer rejected as network path).
    assert core._validate_root(expected_root) == Path(expected_root)
    assert prefs.managed_runtime_root == "//managed//./sub/../root/"
    assert prefs.managed_runtime_lut_path == "//luts//amd/../reviewed_lut/"


def test_detect_operator_expands_relative_root_on_main_thread_and_finds_existing_runtime(panel_env, monkeypatch, tmp_path):
    panel = panel_env.panel
    hw = panel_env.hw
    project = tmp_path / "proj"
    runtime_root = project / "managed_root"
    gen = runtime_root / "LIVE_PREVIEW" / "abcdef12"
    py_exe = gen / "venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    py_exe.parent.mkdir(parents=True)
    py_exe.write_text("#!/bin/sh\n", encoding="utf-8")
    (gen / "managed-runtime.json").write_text(
        json.dumps({"schema": 1, "profile": "LIVE_PREVIEW", "python_path": str(py_exe)}),
        encoding="utf-8",
    )

    panel_env.bpy.data.filepath = str(project / "scene.blend")
    prefs = _prefs(root="//managed_root//sub/..")
    monkeypatch.setattr(panel, "_preferences", lambda _ctx=None: prefs)

    # Stub OS GPU discovery to keep the probe fast and deterministic while running real _managed_candidates.
    monkeypatch.setattr(hw, "_windows_adapters", lambda: [])
    monkeypatch.setattr(hw, "_linux_adapters", lambda: [])
    monkeypatch.setattr(hw, "_mac_adapters", lambda _m: [])
    monkeypatch.setattr(hw, "trusted_uv_path", lambda: None)

    received_args: list[tuple[str | None, bool]] = []
    orig_detect = panel.detect_gpu_hardware

    def _spy_detect(*, base_dir=None):
        received_args.append((base_dir, threading.current_thread() is threading.main_thread()))
        return orig_detect(base_dir=base_dir)

    monkeypatch.setattr(panel, "detect_gpu_hardware", _spy_detect)

    op = panel.NEDO_OT_detect_gpu_hardware()
    op.report = MagicMock()
    assert op.execute(_ctx("EN")) == {"FINISHED"}

    until = time.monotonic() + 5
    while panel._detecting and time.monotonic() < until:
        time.sleep(0.02)
    assert not panel._detecting
    assert len(received_args) == 1
    assert received_args[0] == (os.path.normpath(str(runtime_root)), False)
    assert panel._hardware["managed_runtimes"]["LIVE_PREVIEW"]["present"] is True
    op.report.assert_not_called()


@pytest.mark.parametrize("lang", ["ZH", "EN"])
def test_unsaved_blend_relative_paths_warn_in_draw_and_block_operators_without_side_effects(panel_env, monkeypatch, lang):
    panel = panel_env.panel
    core = panel_env.core
    i18n = panel_env.i18n
    panel_env.bpy.data.filepath = ""

    monkeypatch.setattr(core, "get_managed_runtime_status", lambda: {"state": "idle"})
    install_mock = MagicMock(side_effect=AssertionError("Unexpected install"))
    detect_mock = MagicMock(side_effect=AssertionError("Unexpected probe"))
    monkeypatch.setattr(panel, "install", install_mock)
    monkeypatch.setattr(panel, "detect_gpu_hardware", detect_mock)

    ctx = _ctx(lang)
    expected_root_msg = i18n.tr(ctx, "managed_unsaved_root_path")
    expected_lut_msg = i18n.tr(ctx, "managed_unsaved_lut_path")

    # 1) draw_managed_runtime under LOCAL_AMD_OPENCL shows both root and LUT warnings with zero side effects.
    amd_prefs = _prefs(profile="LOCAL_AMD_OPENCL", root="//my_root", lut="//my_lut")
    layout_amd = _RecordingLayout()
    panel.draw_managed_runtime(layout_amd, ctx, amd_prefs)
    joined_amd = " ".join(text for text, _icon in layout_amd.labels)
    assert expected_root_msg[:18] in joined_amd
    assert expected_lut_msg[:18] in joined_amd
    assert any(icon == "ERROR" for _text, icon in layout_amd.labels)

    # 2) draw_managed_runtime under LOCAL_CUDA with only // LUT shows NO LUT warning (field is hidden).
    cuda_prefs = _prefs(profile="LOCAL_CUDA", root="", lut="//my_lut")
    layout_cuda = _RecordingLayout()
    panel.draw_managed_runtime(layout_cuda, ctx, cuda_prefs)
    joined_cuda = " ".join(text for text, _icon in layout_cuda.labels)
    assert expected_lut_msg[:18] not in joined_cuda
    assert expected_root_msg[:18] not in joined_cuda

    # Pure in-memory check during draw never called bpy.path.abspath, install, or detect.
    panel_env.bpy.path.abspath.assert_not_called()
    install_mock.assert_not_called()
    detect_mock.assert_not_called()

    # 3) NEDO_OT_detect_gpu_hardware rejects unsaved // root without spawning background detection.
    monkeypatch.setattr(panel, "_preferences", lambda _c=None: amd_prefs)
    detect_op = panel.NEDO_OT_detect_gpu_hardware()
    detect_op.report = MagicMock()
    assert detect_op.execute(ctx) == {"CANCELLED"}
    assert not panel._detecting
    detect_op.report.assert_called_once_with({"ERROR"}, expected_root_msg)

    # 4) NEDO_OT_install_managed_runtime rejects unsaved // root before calling install().
    install_op = panel.NEDO_OT_install_managed_runtime()
    install_op.report = MagicMock()
    assert install_op.execute(ctx) == {"CANCELLED"}
    install_op.report.assert_called_once_with({"ERROR"}, expected_root_msg)

    # 5) NEDO_OT_install_managed_runtime rejects unsaved // LUT under LOCAL_AMD_OPENCL.
    amd_lut_only = _prefs(profile="LOCAL_AMD_OPENCL", root="", lut="//my_lut")
    monkeypatch.setattr(panel, "_preferences", lambda _c=None: amd_lut_only)
    install_op2 = panel.NEDO_OT_install_managed_runtime()
    install_op2.report = MagicMock()
    assert install_op2.execute(ctx) == {"CANCELLED"}
    install_op2.report.assert_called_once_with({"ERROR"}, expected_lut_msg)

    install_mock.assert_not_called()
    detect_mock.assert_not_called()


def test_backend_strict_contracts_remain_unchanged(panel_env, monkeypatch, tmp_path):
    core = panel_env.core
    hw = panel_env.hw

    # Direct runtime_bootstrap call still rejects raw // network/device paths.
    receipt = core.install_managed_runtime("LOCAL_CUDA", install_root="//server/share", authorized=True)
    assert receipt["ok"] is False and receipt["state"] == "rejected"
    assert "Invalid or unsafe managed runtime root" in receipt["message"]

    with pytest.raises(ValueError, match="Network or device paths"):
        core._local_absolute("//server/share")

    # Direct runtime_hardware check still rejects raw // paths.
    assert hw._absolute_local_path(Path("//server/share")) is False

    # Direct runtime_bootstrap call for non-AMD profile with explicit lut_path still fails strictly.
    fake_uv = tmp_path / ("uv.exe" if os.name == "nt" else "uv")
    fake_uv.write_bytes(b"mock")
    monkeypatch.setattr(core, "_trusted_uv", lambda: fake_uv)
    started = core.install_managed_runtime(
        "LOCAL_CUDA",
        install_root=str(tmp_path / "root"),
        authorized=True,
        lut_path=str(tmp_path / "lut"),
    )
    assert started["state"] in {"queued", "installing", "failed"}
    until = time.monotonic() + 10
    while core.get_managed_runtime_status()["state"] in core._ACTIVE and time.monotonic() < until:
        time.sleep(0.02)
    final = core.get_managed_runtime_status()
    assert final["state"] == "failed"
    assert "LUT path is only valid for LOCAL_AMD_OPENCL" in final["message"]
