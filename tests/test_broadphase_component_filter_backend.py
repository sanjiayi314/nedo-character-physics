# SPDX-License-Identifier: Apache-2.0
"""Preflight, 1-click fix, UI backend hints, i18n, and runner fast-fail for broadphase_component_filter."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest import mock

import numpy as np
import pytest


PKG = "_nedo_broadphase_filter_backend_ui"
ADDON = Path(__file__).resolve().parents[1] / "blender_nedo"


@pytest.fixture
def addon(monkeypatch):
    pkg = ModuleType(PKG)
    pkg.__path__ = [str(ADDON)]
    monkeypatch.setitem(sys.modules, PKG, pkg)
    bpy = mock.MagicMock(name="bpy")
    bpy.types = SimpleNamespace(**{
        n: type(n, (), {}) for n in ("Operator", "PropertyGroup", "AddonPreferences", "UIList", "Panel")
    })
    monkeypatch.setitem(sys.modules, "bpy", bpy)
    for n in ("bpy.props", "bmesh", "mathutils", "mathutils.bvhtree"):
        monkeypatch.setitem(sys.modules, n, mock.MagicMock(name=n))
    names = ("properties", "exporter", "express_tools", "i18n", "ui", "amd_opencl_client")
    try:
        yield SimpleNamespace(bpy=bpy, **{n: importlib.import_module(f"{PKG}.{n}") for n in names})
    finally:
        for n in tuple(sys.modules):
            if n.startswith(PKG + "."):
                sys.modules.pop(n, None)


def _scene(*, mode="GPUDOCK_DIRECT", device="AUTO", component_filter=False, lang="EN"):
    prefs = SimpleNamespace(local_device=device, amd_opencl_enabled=True)
    settings = SimpleNamespace(
        ui_language=lang,
        execution_mode=mode,
        normalization_mode="DUAL_DOMAIN",
        broadphase_component_filter=component_filter,
        broadphase_pair_capacity=524288,
        soft_pinch_recovery=False,
        body_object=None,
        proxy_collider=None,
        cloth_items=[],
        soft_items=[],
        frame_start=1,
        frame_end=2,
        body_contact_radius=0.002,
        cloth_contact_radius=0.0015,
        iterations=30,
        progress=0.0,
        is_running=False,
        live_preview_active=False,
        status_text="",
        last_report_json="",
    )
    ctx = SimpleNamespace(
        scene=SimpleNamespace(nedo_settings=settings, name="Mock", objects={}),
        preferences=SimpleNamespace(addons={PKG: SimpleNamespace(preferences=prefs)}),
    )
    ctx.scene.as_pointer = lambda: id(ctx.scene)
    return ctx, settings, prefs


@pytest.mark.parametrize(
    "mode,device,component_filter,expected_code,expected_severity",
    [
        ("GPUDOCK_DIRECT", "AUTO", True, "BROADPHASE_COMPONENT_FILTER_UNSUPPORTED", "error"),
        ("GPUDOCK_DIRECT", "AMD_OPENCL", True, "BROADPHASE_COMPONENT_FILTER_UNSUPPORTED", "error"),
        ("LOCAL_SOLVE", "AUTO", True, "BROADPHASE_COMPONENT_FILTER_UNSUPPORTED", "error"),
        ("LOCAL_SOLVE", "CUDA", True, "BROADPHASE_COMPONENT_FILTER_UNSUPPORTED", "error"),
        ("LOCAL_SOLVE", "CPU", True, "BROADPHASE_COMPONENT_FILTER_UNSUPPORTED", "error"),
        ("LOCAL_SOLVE", "AMD_OPENCL", True, None, None),
        ("FOLDER_SYNC", "CUDA", True, "BROADPHASE_COMPONENT_FILTER_CPU_AMD_ONLY", "warning"),
        ("FOLDER_SYNC", "AUTO", True, "BROADPHASE_COMPONENT_FILTER_CPU_AMD_ONLY", "warning"),
        ("GPUDOCK_DIRECT", "AUTO", False, None, None),
        ("LOCAL_SOLVE", "CUDA", False, None, None),
        ("FOLDER_SYNC", "CUDA", False, None, None),
    ],
)
def test_preflight_matrix_and_one_click_fix(
    addon, mode, device, component_filter, expected_code, expected_severity
):
    ctx, settings, _ = _scene(mode=mode, device=device, component_filter=component_filter)
    issues = addon.exporter.run_preflight_structured(ctx, settings, deep=False)
    filter_issues = [
        it
        for it in issues
        if it.code in {"BROADPHASE_COMPONENT_FILTER_UNSUPPORTED", "BROADPHASE_COMPONENT_FILTER_CPU_AMD_ONLY"}
    ]

    if expected_code is None:
        assert not filter_issues
    else:
        assert len(filter_issues) == 1
        issue = filter_issues[0]
        assert issue.code == expected_code
        assert issue.severity == expected_severity
        if expected_code == "BROADPHASE_COMPONENT_FILTER_UNSUPPORTED":
            assert issue.fix_op == "nedo.fix_preflight_issue"
            assert issue.fix_label_key == "fix_disable_component_filter"
        else:
            assert issue.fix_op == ""

    fix_out = addon.express_tools.apply_preflight_fix(ctx, settings, "BROADPHASE_COMPONENT_FILTER_UNSUPPORTED")
    if expected_code == "BROADPHASE_COMPONENT_FILTER_UNSUPPORTED":
        assert fix_out["ok"] is True
        assert fix_out["broadphase_component_filter"] is False
        assert settings.broadphase_component_filter is False
        recheck = addon.exporter.run_preflight_structured(ctx, settings, deep=False)
        assert not any(
            it.code in {"BROADPHASE_COMPONENT_FILTER_UNSUPPORTED", "BROADPHASE_COMPONENT_FILTER_CPU_AMD_ONLY"}
            for it in recheck
        )
    else:
        assert fix_out["ok"] is False
        assert settings.broadphase_component_filter is component_filter


class _FakeLayout:
    def __init__(self):
        self.enabled = True
        self.children: list[_FakeLayout] = []
        self.props: list[tuple[str, str]] = []
        self.labels: list[tuple[str, str]] = []

    def column(self):
        child = _FakeLayout()
        self.children.append(child)
        return child

    def row(self):
        child = _FakeLayout()
        self.children.append(child)
        return child

    def prop(self, _obj, attr, *, text=""):
        self.props.append((attr, text))

    def operator(self, _op_id, *, text=""):
        return SimpleNamespace(text=text, data_path="", value=0)

    def label(self, *, text="", icon="NONE"):
        self.labels.append((text, icon))


@pytest.mark.parametrize(
    "mode,device,component_filter,row_enabled,hint_key,hint_icon",
    [
        ("GPUDOCK_DIRECT", "AUTO", False, False, "hint_component_filter_cpu_amd_only", "INFO"),
        ("GPUDOCK_DIRECT", "AUTO", True, True, "hint_component_filter_cpu_amd_only", "ERROR"),
        ("LOCAL_SOLVE", "AUTO", False, False, "hint_component_filter_cpu_amd_only", "INFO"),
        ("LOCAL_SOLVE", "CUDA", False, False, "hint_component_filter_cpu_amd_only", "INFO"),
        ("LOCAL_SOLVE", "CPU", False, False, "hint_component_filter_cpu_amd_only", "INFO"),
        ("LOCAL_SOLVE", "CUDA", True, True, "hint_component_filter_cpu_amd_only", "ERROR"),
        ("LOCAL_SOLVE", "AMD_OPENCL", False, True, None, None),
        ("LOCAL_SOLVE", "AMD_OPENCL", True, True, None, None),
        ("FOLDER_SYNC", "CUDA", False, True, None, None),
        ("FOLDER_SYNC", "CUDA", True, True, "hint_component_filter_folder_sync", "INFO"),
    ],
)
def test_ui_long_dance_controls_backend_gating_and_hints(
    addon, mode, device, component_filter, row_enabled, hint_key, hint_icon
):
    ctx, settings, _ = _scene(mode=mode, device=device, component_filter=component_filter, lang="EN")
    parent = _FakeLayout()
    addon.ui._draw_long_dance_controls(parent, ctx, settings)
    assert len(parent.children) == 1
    col = parent.children[0]
    assert len(col.children) == 1
    filter_row = col.children[0]
    assert filter_row.enabled is row_enabled
    assert [attr for attr, _ in filter_row.props] == ["broadphase_component_filter"]
    if hint_key is None:
        assert col.labels == []
    else:
        assert col.labels == [(addon.i18n.tr(ctx, hint_key), hint_icon)]


def test_properties_and_i18n_document_cpu_amd_backend_requirement(addon):
    source = ast.parse((ADDON / "properties.py").read_text(encoding="utf-8"))
    decls = [
        node.annotation
        for cls in source.body
        if isinstance(cls, ast.ClassDef)
        for node in cls.body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == "broadphase_component_filter"
    ]
    assert len(decls) == 1
    kw = {k.arg: ast.literal_eval(k.value) for k in decls[0].keywords}
    assert "CPU" in kw["name"] and "AMD OpenCL" in kw["name"]
    assert "CPU" in kw["description"] and "AMD OpenCL" in kw["description"]

    for key in (
        "broadphase_component_filter",
        "fix_disable_component_filter",
        "fix_disable_component_filter_stale",
        "issue_BROADPHASE_COMPONENT_FILTER_UNSUPPORTED",
        "issue_BROADPHASE_COMPONENT_FILTER_CPU_AMD_ONLY",
        "hint_component_filter_cpu_amd_only",
        "hint_component_filter_folder_sync",
    ):
        assert key in addon.i18n._STRINGS, f"Missing i18n key: {key}"
        zh, en = addon.i18n._STRINGS[key]
        assert zh.strip() and en.strip()


def test_runner_fast_fails_before_model_build_or_weight_load(monkeypatch, tmp_path):
    from nedo_hybrid import hybrid_model, runner

    nedo_pkg = ModuleType("nedo")
    nedo_cfg = ModuleType("nedo.config")
    nedo_nn = ModuleType("nedo.nn")
    nedo_net = ModuleType("nedo.nn.network")
    nedo_scene = ModuleType("nedo.scene")
    nedo_state = ModuleType("nedo.state")

    load_weights_mock = mock.Mock(side_effect=AssertionError("weights must not be loaded before fast-fail"))
    model_builder_mock = mock.Mock(side_effect=AssertionError("HybridModelBuilder must not run before fast-fail"))

    nedo_cfg.Material = object
    nedo_cfg.PhysicsConfig = object
    nedo_cfg.TetMaterial = object
    nedo_cfg.inference_weights = lambda x: x
    nedo_cfg.load_checkpoint = load_weights_mock
    nedo_cfg.resolve_device = lambda: "cpu"
    nedo_net.LearnedOptimizer = object
    nedo_scene.attachment_targets = lambda *a, **kw: None
    nedo_state.Control = object

    for mod_name, mod in (
        ("nedo", nedo_pkg),
        ("nedo.config", nedo_cfg),
        ("nedo.nn", nedo_nn),
        ("nedo.nn.network", nedo_net),
        ("nedo.scene", nedo_scene),
        ("nedo.state", nedo_state),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod)
    monkeypatch.setattr(hybrid_model, "HybridModelBuilder", model_builder_mock)

    config = {
        "num_frames": 2,
        "fps": 30.0,
        "solver": {
            "broadphase_component_filter": True,
            "iterations": 30,
            "substeps": 5,
        },
    }
    with pytest.raises(ValueError, match="Component broadphase filter currently requires CPU or AMD OpenCL backend"):
        runner._run_neural_solve(
            config=config,
            body_frames_np=np.zeros((2, 3, 3), dtype=np.float32),
            body_faces_np=np.array([[0, 1, 2]], dtype=np.int64),
            cloths=[],
            softs=[],
            nc=0,
            nt=0,
            weights_path=tmp_path / "missing_weights.pt",
            checkpoint_dir=None,
            outbox_dir=tmp_path,
            job_id="fast-fail-job",
            cancel_flag=None,
            cpu_checkout=None,
        )

    load_weights_mock.assert_not_called()
    model_builder_mock.assert_not_called()
