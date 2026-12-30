# SPDX-License-Identifier: Apache-2.0
"""Tests for single-pass concurrent Live Preview probing, caching, and async env-check / model prep."""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import types

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_probe_mod():
    spec = importlib.util.spec_from_file_location(
        "live_preview_probe_standalone",
        _REPO_ROOT / "blender_nedo" / "live_preview_probe.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


probe_mod = _load_probe_mod()


# ---------------------------------------------------------------------------
# Minimal thread-safe stub bpy harness for headless testing of live_preview.py
# ---------------------------------------------------------------------------

class _FakeTimers:
    def __init__(self) -> None:
        self._registered: list[object] = []

    def register(self, fn, first_interval: float = 0.0, persistent: bool = False) -> None:
        if fn not in self._registered:
            self._registered.append(fn)

    def unregister(self, fn) -> None:
        if fn in self._registered:
            self._registered.remove(fn)

    def is_registered(self, fn) -> bool:
        return fn in self._registered

    def run_pending(self, max_steps: int = 200, sleep_s: float = 0.01) -> int:
        steps = 0
        while self._registered and steps < max_steps:
            steps += 1
            for fn in list(self._registered):
                ret = fn()
                if ret is None:
                    self.unregister(fn)
            if self._registered:
                time.sleep(sleep_s)
        return steps


def _load_live_preview_with_stub_bpy(monkeypatch: pytest.MonkeyPatch, *, guard_main_thread: bool = False):
    main_tid = threading.get_ident()
    bpy_access_violations: list[str] = []

    def _check_thread(where: str) -> None:
        if guard_main_thread and threading.get_ident() != main_tid:
            bpy_access_violations.append(where)
            raise AssertionError(f"Illegal bpy access from worker thread in {where}")

    class _GuardedNamespace(types.SimpleNamespace):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            object.__setattr__(self, "_idprops", {})

        def __getattribute__(self, name: str):
            if not name.startswith("__") and name != "_idprops":
                _check_thread(f"getattr({name})")
            return super().__getattribute__(name)

        def __setattr__(self, name: str, value):
            if not name.startswith("__") and name != "_idprops":
                _check_thread(f"setattr({name})")
            super().__setattr__(name, value)

        def __contains__(self, key):
            _check_thread(f"contains({key})")
            return key in object.__getattribute__(self, "_idprops")

        def __getitem__(self, key):
            _check_thread(f"getitem({key})")
            return object.__getattribute__(self, "_idprops")[key]

        def __setitem__(self, key, val):
            _check_thread(f"setitem({key})")
            object.__getattribute__(self, "_idprops")[key] = val

        def __delitem__(self, key):
            _check_thread(f"delitem({key})")
            del object.__getattribute__(self, "_idprops")[key]

        def get(self, key, default=None):
            _check_thread(f"get({key})")
            return object.__getattribute__(self, "_idprops").get(key, default)

    timers = _FakeTimers()
    handlers = types.SimpleNamespace(
        depsgraph_update_post=[],
        frame_change_post=[],
        load_pre=[],
        load_post=[],
        undo_pre=[],
        undo_post=[],
        redo_post=[],
        render_pre=[],
        save_pre=[],
        save_post=[],
        persistent=lambda fn: fn,
    )
    app = types.SimpleNamespace(
        binary_path=sys.executable,
        background=False,
        timers=timers,
        handlers=handlers,
    )
    scene = _GuardedNamespace(
        name="Scene",
        as_pointer=lambda: 1001,
        nedo_settings=_GuardedNamespace(
            is_running=False,
            body_object=None,
            proxy_collider=None,
            soft_items=[types.SimpleNamespace(obj=types.SimpleNamespace(name="Cage_A", as_pointer=lambda: 201))],
            live_preview_active=False,
            live_preview_state="IDLE",
            live_preview_status="",
            live_preview_fps=0.0,
            live_preview_worker_ms=0.0,
            live_preview_min_j=1.0,
            live_preview_param_rev=0,
            live_preview_env_ready=False,
            live_preview_env_status="",
            live_preview_normals_status="",
            live_preview_transport_normals=False,
            last_report_json="",
        ),
    )
    class _BpyCollection(list):
        def get(self, name: str, default=None):
            for item in self:
                if getattr(item, "name", None) == name:
                    return item
            return default

    fake_context = _GuardedNamespace(
        scene=scene,
        view_layer=None,
        preferences=types.SimpleNamespace(addons={}),
        window_manager=types.SimpleNamespace(windows=[]),
        window=types.SimpleNamespace(),
    )
    fake_data = _GuardedNamespace(
        scenes=_BpyCollection([scene]),
        objects=_BpyCollection([]),
        meshes=_BpyCollection([]),
        collections=_BpyCollection([]),
        materials=_BpyCollection([]),
    )
    fake_bpy = types.ModuleType("bpy")
    fake_bpy.__path__ = []
    fake_bpy.app = app
    fake_bpy.context = fake_context
    fake_bpy.data = fake_data
    fake_bpy.types = types.SimpleNamespace(
        Context=object,
        Scene=object,
        Object=object,
        Mesh=object,
        Operator=object,
        Panel=object,
        PropertyGroup=object,
        AddonPreferences=object,
        UILayout=object,
        UIList=object,
        Timer=object,
        Event=object,
    )
    fake_bpy.ops = types.SimpleNamespace(
        nedo=types.SimpleNamespace(live_preview_modal=lambda *_a, **_kw: {"RUNNING_MODAL"})
    )
    fake_bpy_props = types.ModuleType("bpy.props")
    for _pname in (
        "BoolProperty",
        "CollectionProperty",
        "EnumProperty",
        "FloatProperty",
        "FloatVectorProperty",
        "IntProperty",
        "PointerProperty",
        "StringProperty",
    ):
        setattr(fake_bpy_props, _pname, lambda *_a, **_kw: None)
    fake_bpy.props = fake_bpy_props
    fake_bpy_utils = types.ModuleType("bpy.utils")
    fake_bpy_utils.register_class = lambda *_a, **_kw: None
    fake_bpy_utils.unregister_class = lambda *_a, **_kw: None
    fake_bpy.utils = fake_bpy_utils
    fake_bpy.path = types.SimpleNamespace(abspath=lambda p: str(p))

    class _FakeVector:
        def __init__(self, coords=(0.0, 0.0, 0.0)):
            self._c = tuple(coords)

        def normalized(self):
            return self

    fake_bmesh = types.ModuleType("bmesh")
    fake_mathutils = types.ModuleType("mathutils")
    fake_mathutils.Matrix = object
    fake_mathutils.Vector = _FakeVector
    fake_mathutils.kdtree = types.SimpleNamespace(KDTree=object)
    fake_mathutils.bvhtree = types.SimpleNamespace(BVHTree=object)
    fake_bvhtree_mod = types.ModuleType("mathutils.bvhtree")
    fake_bvhtree_mod.BVHTree = object
    fake_kdtree_mod = types.ModuleType("mathutils.kdtree")
    fake_kdtree_mod.KDTree = object

    fake_pkg = types.ModuleType("blender_nedo")
    fake_pkg.__path__ = [str(_REPO_ROOT / "blender_nedo")]

    for mod_name in (
        "bpy",
        "bpy.props",
        "bpy.utils",
        "bmesh",
        "mathutils",
        "mathutils.bvhtree",
        "mathutils.kdtree",
        "blender_nedo",
        "blender_nedo.live_preview",
        "blender_nedo.live_preview_probe",
        "blender_nedo.properties",
        "blender_nedo.gpudock_client",
        "blender_nedo.ui",
        "blender_nedo.i18n",
    ):
        monkeypatch.delitem(sys.modules, mod_name, raising=False)
    monkeypatch.setitem(sys.modules, "bpy", fake_bpy)
    monkeypatch.setitem(sys.modules, "bpy.props", fake_bpy_props)
    monkeypatch.setitem(sys.modules, "bpy.utils", fake_bpy_utils)
    monkeypatch.setitem(sys.modules, "bmesh", fake_bmesh)
    monkeypatch.setitem(sys.modules, "mathutils", fake_mathutils)
    monkeypatch.setitem(sys.modules, "mathutils.bvhtree", fake_bvhtree_mod)
    monkeypatch.setitem(sys.modules, "mathutils.kdtree", fake_kdtree_mod)
    monkeypatch.setitem(sys.modules, "blender_nedo", fake_pkg)

    lp_mod = importlib.import_module("blender_nedo.live_preview")
    lp_mod.clear_live_preview_probe_caches()
    lp_mod.cancel_live_preview_env_check()
    return lp_mod, fake_bpy, scene, timers, bpy_access_violations


# ---------------------------------------------------------------------------
# 1. Single-pass merged capability probe
# ---------------------------------------------------------------------------

def test_single_pass_capability_probe_isolated_and_usersite_fallback(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    probe_mod.clear_live_preview_probe_caches()
    fake_py = tmp_path / "python3"
    fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
    env = probe_mod._build_sanitized_subprocess_env()

    calls: list[list[str]] = []

    def _fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        assert kwargs.get("text") is True
        assert kwargs.get("encoding") == "utf-8"
        assert kwargs.get("errors") == "replace"
        # Single subprocess reports user-site fallback found both numpy and wgpu.
        payload = {"has_numpy": True, "has_wgpu": True, "used_user_site": True, "executable": str(fake_py)}
        return subprocess.CompletedProcess(cmd, 0, stdout="NEDO_PY_PROBE:" + json.dumps(payload) + "\n", stderr="")

    monkeypatch.setattr(probe_mod.subprocess, "run", _fake_run)

    res = probe_mod._probe_python_capabilities(str(fake_py), env=env)
    assert len(calls) == 1
    assert res.has_numpy is True
    assert res.has_wgpu is True
    assert res.ok is True
    assert res.used_user_site is True

    # Calling _probe_python_imports hits the cache -> still 1 subprocess total!
    ok_both, missing_both = probe_mod._probe_python_imports(str(fake_py), require_wgpu=True, env=env)
    ok_np, missing_np = probe_mod._probe_python_imports(str(fake_py), require_wgpu=False, env=env)
    assert (ok_both, missing_both) == (True, "")
    assert (ok_np, missing_np) == (True, "")
    assert len(calls) == 1


def test_single_pass_capability_probe_missing_wgpu_reports_exact_missing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    probe_mod.clear_live_preview_probe_caches()
    fake_py = tmp_path / "python3"
    fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
    env = probe_mod._build_sanitized_subprocess_env()

    def _fake_run(cmd, **kwargs):
        payload = {"has_numpy": True, "has_wgpu": False, "used_user_site": False, "executable": str(fake_py)}
        return subprocess.CompletedProcess(cmd, 0, stdout="NEDO_PY_PROBE:" + json.dumps(payload) + "\n", stderr="")

    monkeypatch.setattr(probe_mod.subprocess, "run", _fake_run)

    ok, missing = probe_mod._probe_python_imports(str(fake_py), require_wgpu=True, env=env)
    assert ok is False
    assert "wgpu" in missing


def test_single_pass_probe_real_subprocess_current_python():
    probe_mod.clear_live_preview_probe_caches()
    env = probe_mod._build_sanitized_subprocess_env()
    res = probe_mod._probe_python_capabilities(sys.executable, env=env, timeout_s=8.0)
    assert res.ok is True
    assert res.has_numpy is True


# ---------------------------------------------------------------------------
# 2. Bounded concurrent candidate probing & deterministic priority + benchmark
# ---------------------------------------------------------------------------

def test_concurrent_candidate_probing_preserves_deterministic_priority(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    probe_mod.clear_live_preview_probe_caches()
    env = probe_mod._build_sanitized_subprocess_env()
    cands = []
    for idx in range(6):
        p = tmp_path / f"py_{idx}"
        p.write_text("#!/bin/sh\n", encoding="utf-8")
        cands.append(str(p))

    # Candidate 2 is slower than candidate 3, but candidate 2 has higher priority and MUST win.
    delays = {0: 0.08, 1: 0.01, 2: 0.09, 3: 0.01, 4: 0.01, 5: 0.01}
    valid = {2, 3, 4}

    def _fake_probe(py_exe: str, *, env, timeout_s: float = 6.0, use_cache: bool = True):
        idx = int(Path(py_exe).name.split("_")[1])
        time.sleep(delays[idx])
        has_wgpu = idx in valid
        return probe_mod._PythonProbeResult(
            ok=True,
            has_numpy=True,
            has_wgpu=has_wgpu,
            executable=py_exe,
            error="" if has_wgpu else "ModuleNotFoundError: No module named 'wgpu'",
        )

    monkeypatch.setattr(probe_mod, "_probe_python_capabilities", _fake_probe)

    chosen = probe_mod._resolve_live_preview_python_from_candidates(
        cands,
        eff_backend="vulkan",
        sanitized_env=env,
        explicit_present=False,
    )
    assert chosen == cands[2]


def test_concurrent_six_candidate_benchmark_vs_serial_baseline(tmp_path: Path):
    """Real subprocess benchmark: 6 candidates probed concurrently in <= 6 subprocesses vs 24-subprocess serial baseline."""
    probe_mod.clear_live_preview_probe_caches()
    env = probe_mod._build_sanitized_subprocess_env()

    # Create 6 real executable wrapper scripts that sleep 0.06s before delegating to sys.executable
    # to simulate real interpreter startup + import probe latency cleanly without external dependencies.
    cands: list[str] = []
    for idx in range(6):
        script = tmp_path / f"cand_py_{idx}.sh"
        script.write_text(
            f"#!/bin/sh\n"
            f"sleep 0.06\n"
            f"exec \"{sys.executable}\" \"$@\"\n",
            encoding="utf-8",
        )
        script.chmod(0o755)
        cands.append(str(script))

    # Measure new concurrent single-pass path (<= 6 subprocesses).
    orig_run = probe_mod.subprocess.run
    spawn_count = 0
    lock = threading.Lock()

    def _counting_run(*args, **kwargs):
        nonlocal spawn_count
        with lock:
            spawn_count += 1
        return orig_run(*args, **kwargs)

    probe_mod.subprocess.run = _counting_run
    try:
        t0 = time.perf_counter()
        with pytest.raises(RuntimeError, match="wgpu|No Python with"):
            probe_mod._resolve_live_preview_python_from_candidates(
                cands,
                eff_backend="vulkan",
                sanitized_env=env,
                explicit_present=False,
            )
        t_concurrent = time.perf_counter() - t0
    finally:
        probe_mod.subprocess.run = orig_run

    assert spawn_count <= 6, f"Expected <= 6 subprocesses, got {spawn_count}"

    # Measure 24-subprocess serial baseline (4 probes per candidate x 6 candidates).
    t1 = time.perf_counter()
    for cand in cands:
        for _ in range(4):
            subprocess.run(
                [cand, "-c", "import importlib.util; importlib.util.find_spec('wgpu')"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=8.0,
            )
    t_serial = time.perf_counter() - t1

    speedup = t_serial / max(t_concurrent, 1e-6)
    assert speedup >= 5.0, (
        f"Expected >= 5x speedup over 24-subprocess serial baseline; "
        f"concurrent={t_concurrent:.3f}s ({spawn_count} procs), serial={t_serial:.3f}s (24 procs), speedup={speedup:.2f}x"
    )


# ---------------------------------------------------------------------------
# 3. Probe cache & py.exe launcher cache invalidation
# ---------------------------------------------------------------------------

def test_probe_cache_hit_and_invalidation_on_mtime_env_ttl(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    probe_mod.clear_live_preview_probe_caches()
    fake_py = tmp_path / "python3"
    fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
    env = probe_mod._build_sanitized_subprocess_env()

    now = [1000.0]
    monkeypatch.setattr(probe_mod.time, "monotonic", lambda: now[0])

    calls = 0

    def _fake_run(cmd, **kwargs):
        nonlocal calls
        calls += 1
        payload = {"has_numpy": True, "has_wgpu": True, "used_user_site": False, "executable": str(fake_py)}
        return subprocess.CompletedProcess(cmd, 0, stdout="NEDO_PY_PROBE:" + json.dumps(payload) + "\n", stderr="")

    monkeypatch.setattr(probe_mod.subprocess, "run", _fake_run)

    # First call -> miss (1 subprocess)
    probe_mod._probe_python_capabilities(str(fake_py), env=env)
    assert calls == 1

    # Second call -> hit (0 subprocesses)
    probe_mod._probe_python_capabilities(str(fake_py), env=env)
    assert calls == 1

    # File mtime/size change -> miss (2 subprocesses)
    fake_py.write_text("#!/bin/sh\n# updated\n", encoding="utf-8")
    os.utime(fake_py, (time.time() + 5, time.time() + 5))
    probe_mod._probe_python_capabilities(str(fake_py), env=env)
    assert calls == 2

    # Env fingerprint change -> miss (3 subprocesses)
    env2 = dict(env)
    env2["PYTHONPATH"] = str(tmp_path / "extra_pkgs")
    probe_mod._probe_python_capabilities(str(fake_py), env=env2)
    assert calls == 3

    # TTL expiry -> miss (4 subprocesses)
    now[0] += probe_mod._PYTHON_PROBE_CACHE_TTL_S + 1.0
    probe_mod._probe_python_capabilities(str(fake_py), env=env2)
    assert calls == 4


def test_py_launcher_cache_hit_and_invalidation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    probe_mod.clear_live_preview_probe_caches()
    fake_launcher = tmp_path / "py"
    fake_launcher.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_launcher.chmod(0o755)
    fake_py = tmp_path / "python3"
    fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_py.chmod(0o755)
    env = probe_mod._build_sanitized_subprocess_env()

    now = [2000.0]
    monkeypatch.setattr(probe_mod.time, "monotonic", lambda: now[0])

    calls = 0

    def _fake_run(cmd, **kwargs):
        nonlocal calls
        calls += 1
        return subprocess.CompletedProcess(cmd, 0, stdout=str(fake_py) + "\n", stderr="")

    monkeypatch.setattr(probe_mod.subprocess, "run", _fake_run)

    r1 = probe_mod._resolve_py_launcher_exe(fake_launcher, env=env)
    r2 = probe_mod._resolve_py_launcher_exe(fake_launcher, env=env)
    assert r1 == str(fake_py.resolve())
    assert r2 == str(fake_py.resolve())
    assert calls == 1

    # Env change invalidates launcher cache
    env2 = dict(env)
    env2["PATH"] = env.get("PATH", "") + os.pathsep + str(tmp_path)
    probe_mod._resolve_py_launcher_exe(fake_launcher, env=env2)
    assert calls == 2

    # TTL expiry invalidates launcher cache
    now[0] += probe_mod._PY_LAUNCHER_CACHE_TTL_S + 1.0
    probe_mod._resolve_py_launcher_exe(fake_launcher, env=env2)
    assert calls == 3


def test_monkeypatch_probe_python_imports_hook_preserved(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    lp_mod, fake_bpy, _scene, _timers, _violations = _load_live_preview_with_stub_bpy(monkeypatch)
    fake_py = tmp_path / "python3"
    fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_py.chmod(0o755)

    seen: list[tuple[str, bool]] = []

    def _custom_probe(py_exe: str, *, require_wgpu: bool, env, timeout_s: float = 6.0):
        seen.append((py_exe, bool(require_wgpu)))
        return (True, "")

    monkeypatch.setattr(lp_mod, "_probe_python_imports", _custom_probe)

    chosen = lp_mod.resolve_live_preview_python(
        fake_bpy.context,
        explicit_python=str(fake_py),
        backend="vulkan",
    )
    assert chosen == str(fake_py.resolve())
    assert len(seen) == 1
    assert seen[0][1] is True


# ---------------------------------------------------------------------------
# 4. Async environment check (non-blocking, re-entry guard, zero bpy on thread, cancel)
# ---------------------------------------------------------------------------

def test_async_env_check_non_blocking_zero_bpy_on_thread_and_reentry_guard(monkeypatch: pytest.MonkeyPatch):
    lp_mod, fake_bpy, scene, timers, violations = _load_live_preview_with_stub_bpy(
        monkeypatch, guard_main_thread=True
    )

    gate = threading.Event()
    started = threading.Event()
    redraw_count = [0]
    monkeypatch.setattr(lp_mod, "_tag_view3d_redraw", lambda: redraw_count.__setitem__(0, redraw_count[0] + 1))

    fake_lp = types.SimpleNamespace(
        build_isolated_worker_env=lambda isolated=True: dict(os.environ),
        probe_worker_env=lambda *a, **kw: {
            "ok": True,
            "backend": "vulkan",
            "adapter": "Mock GPU",
            "worker_python": sys.executable,
            "message": "Live Preview Ready: Mock GPU (VULKAN)",
        },
    )
    monkeypatch.setattr(lp_mod, "_import_live_protocol", lambda *_a, **_kw: (fake_lp, Path(".")))

    def _slow_resolve(snap):
        started.set()
        gate.wait(timeout=3.0)
        return sys.executable

    monkeypatch.setattr(lp_mod, "_resolve_live_preview_python_from_snapshot", _slow_resolve)

    # Start async check -> returns immediately without blocking!
    t0 = time.perf_counter()
    res1 = lp_mod.start_live_preview_env_check_async(fake_bpy.context, backend="vulkan")
    elapsed = time.perf_counter() - t0
    assert res1["ok"] is True
    assert res1["started"] is True
    assert elapsed < 0.2
    assert lp_mod.is_live_preview_env_check_running() is True

    # Re-entry guard blocks duplicate click while running
    res2 = lp_mod.start_live_preview_env_check_async(fake_bpy.context, backend="vulkan")
    assert res2.get("already_running") is True

    assert started.wait(timeout=2.0)
    gate.set()

    # Drive fake timer loop on main thread until completion
    timers.run_pending(max_steps=200, sleep_s=0.01)

    assert lp_mod.is_live_preview_env_check_running() is False
    assert scene.nedo_settings.live_preview_env_ready is True
    assert "Mock GPU" in scene.nedo_settings.live_preview_env_status
    assert redraw_count[0] >= 2
    assert violations == [], f"Background thread accessed bpy: {violations}"


def test_async_env_check_cancel_discards_stale_result(monkeypatch: pytest.MonkeyPatch):
    lp_mod, fake_bpy, scene, timers, _violations = _load_live_preview_with_stub_bpy(monkeypatch)
    gate = threading.Event()
    started = threading.Event()

    fake_lp = types.SimpleNamespace(
        build_isolated_worker_env=lambda isolated=True: dict(os.environ),
        probe_worker_env=lambda *a, **kw: {"ok": True, "message": "STALE_RESULT"},
    )
    monkeypatch.setattr(lp_mod, "_import_live_protocol", lambda *_a, **_kw: (fake_lp, Path(".")))

    def _slow_resolve(snap):
        started.set()
        gate.wait(timeout=3.0)
        return sys.executable

    monkeypatch.setattr(lp_mod, "_resolve_live_preview_python_from_snapshot", _slow_resolve)
    lp_mod.start_live_preview_env_check_async(fake_bpy.context)
    assert started.wait(timeout=2.0)

    # Cancel (simulating load_pre / unregister)
    lp_mod.cancel_live_preview_env_check()
    assert lp_mod.is_live_preview_env_check_running() is False
    assert len(timers._registered) == 0

    gate.set()
    time.sleep(0.05)
    assert "STALE_RESULT" not in scene.nedo_settings.live_preview_env_status


# ---------------------------------------------------------------------------
# 5. Async model prep: fast-fail missing wgpu, cancel in-flight subprocess, scene switch
# ---------------------------------------------------------------------------

def _make_fake_prep_snap(lp_mod, tmp_path: Path, name: str = "model.npz"):
    return lp_mod._SceneLivePrepSnapshot(
        body_ptr=1,
        body_name="Body",
        body_mesh_ptr=11,
        collider_ptr=1,
        collider_name="Body",
        collider_mesh_ptr=11,
        arm_ptr=0,
        arm_name="",
        arm_data_ptr=0,
        soft_item_indices=[0],
        cage_obj_names=["Cage_A"],
        cage_bindings=[],
        pin_attachment_modes=["RIGID"],
        tracked_capsules=[],
        has_proxy_collider=False,
        body_topo_fp=(0, 0, 0, 0),
        body_conn_hash="h0",
        collider_topo_fp=(0, 0, 0, 0),
        collider_conn_hash="h0",
        skin_patches=(),
        runtime_root=tmp_path,
        cache_path=tmp_path / name,
        cage_arrays={},
        cage_metas=[],
        updates_list=[],
        capsules_rest_nedo=[],
        physics_dt=1.0 / 60.0,
        substeps_per_frame=2,
        iterations=4,
        n_target_verts=10,
        n_collider_verts=10,
    )


def test_async_start_fast_fails_missing_wgpu_before_prepare_worker(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    lp_mod, fake_bpy, scene, timers, violations = _load_live_preview_with_stub_bpy(
        monkeypatch, guard_main_thread=True
    )
    session = lp_mod.get_live_preview_session()
    fake_lp = types.SimpleNamespace(build_isolated_worker_env=lambda isolated=True: dict(os.environ))
    monkeypatch.setattr(lp_mod, "_import_live_protocol", lambda *_a, **_kw: (fake_lp, tmp_path))
    monkeypatch.setattr(lp_mod, "_tag_view3d_redraw", lambda: None)

    fake_snap = _make_fake_prep_snap(lp_mod, tmp_path, "model.npz")
    monkeypatch.setattr(lp_mod, "_snapshot_scene_live_model", lambda *a, **kw: fake_snap)

    worker_called = [False]

    def _forbid_worker(*a, **kw):
        worker_called[0] = True
        raise AssertionError("_run_prepare_worker_subprocess must NOT run when wgpu is missing")

    monkeypatch.setattr(lp_mod, "_run_prepare_worker_subprocess", _forbid_worker)
    monkeypatch.setattr(
        lp_mod,
        "_resolve_live_preview_python_from_snapshot",
        lambda snap: (_ for _ in ()).throw(
            RuntimeError("No Python with 'wgpu' found. Checked: [py: missing 'wgpu'].")
        ),
    )

    completed: list[tuple[bool, dict]] = []
    res = session.start_async(
        fake_bpy.context,
        on_complete=lambda ok, payload, _ctx, _st: completed.append((ok, payload)),
    )
    assert res["ok"] is True
    assert res["state"] == lp_mod.STATE_PREPARING

    timers.run_pending(max_steps=200, sleep_s=0.01)

    assert worker_called[0] is False
    assert session.state == lp_mod.STATE_IDLE
    assert len(completed) == 1
    assert completed[0][0] is False
    assert "wgpu" in str(completed[0][1].get("error", "")).lower()
    assert violations == [], f"Background thread accessed bpy: {violations}"


def test_async_start_cancel_during_preparing_kills_subprocess_and_discards_stale(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    lp_mod, fake_bpy, scene, timers, _violations = _load_live_preview_with_stub_bpy(monkeypatch)
    session = lp_mod.get_live_preview_session()
    fake_lp = types.SimpleNamespace(
        build_isolated_worker_env=lambda isolated=True: dict(os.environ),
        compute_live_model_hash=lambda *a, **kw: "hash_cancel",
        load_live_model_npz=lambda *a, **kw: None,
    )
    monkeypatch.setattr(lp_mod, "_import_live_protocol", lambda *_a, **_kw: (fake_lp, tmp_path))
    monkeypatch.setattr(lp_mod, "_tag_view3d_redraw", lambda: None)
    monkeypatch.setattr(lp_mod, "_PREPARE_WORKER_CODE", "import time\ntime.sleep(30)\n")

    fake_snap = _make_fake_prep_snap(lp_mod, tmp_path, "model_cancel.npz")
    monkeypatch.setattr(lp_mod, "_snapshot_scene_live_model", lambda *a, **kw: fake_snap)
    monkeypatch.setattr(lp_mod, "_resolve_live_preview_python_from_snapshot", lambda snap: sys.executable)

    completed: list[tuple[bool, dict]] = []
    res = session.start_async(
        fake_bpy.context,
        on_complete=lambda ok, payload, _ctx, _st: completed.append((ok, payload)),
    )
    assert res["state"] == lp_mod.STATE_PREPARING
    gen_before = session.session_generation

    # Wait until the sleeping child subprocess is spawned and registered
    deadline = time.monotonic() + 3.0
    spawned_proc = None
    while time.monotonic() < deadline:
        with session._prep_lock:
            spawned_proc = session._prep_proc
        if spawned_proc is not None:
            break
        time.sleep(0.02)
    assert spawned_proc is not None, "Expected in-flight prepare subprocess to be registered"
    assert spawned_proc.poll() is None

    # User clicks Cancel Prep / Stop (or load_pre / undo_pre / unregister)
    stop_res = session.stop(reason="stop_button")
    assert stop_res["ok"] is True
    assert session.state == lp_mod.STATE_IDLE
    assert session.session_generation > gen_before
    assert len(timers._registered) == 0

    # Child process must be terminated promptly!
    spawned_proc.wait(timeout=3.0)
    assert spawned_proc.poll() is not None
    # Stale completion callback must never fire
    assert completed == []


def test_async_start_scene_switch_during_preparing_aborts_cleanly(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    lp_mod, fake_bpy, scene, timers, _violations = _load_live_preview_with_stub_bpy(monkeypatch)
    session = lp_mod.get_live_preview_session()
    fake_lp = types.SimpleNamespace(build_isolated_worker_env=lambda isolated=True: dict(os.environ))
    monkeypatch.setattr(lp_mod, "_import_live_protocol", lambda *_a, **_kw: (fake_lp, tmp_path))
    monkeypatch.setattr(lp_mod, "_tag_view3d_redraw", lambda: None)

    gate = threading.Event()
    fake_snap = _make_fake_prep_snap(lp_mod, tmp_path, "model_sc.npz")
    monkeypatch.setattr(lp_mod, "_snapshot_scene_live_model", lambda *a, **kw: fake_snap)
    monkeypatch.setattr(
        lp_mod,
        "_resolve_live_preview_python_from_snapshot",
        lambda snap: (gate.wait(timeout=3.0), sys.executable)[1],
    )

    session.start_async(fake_bpy.context)
    assert session.state == lp_mod.STATE_PREPARING

    # Switch active scene on bpy.context
    other_scene = types.SimpleNamespace(name="OtherScene", as_pointer=lambda: 2002)
    fake_bpy.context.scene = other_scene

    # Next timer tick detects scene switch and aborts cleanly
    timers.run_pending(max_steps=5, sleep_s=0.01)
    gate.set()
    assert session.state == lp_mod.STATE_IDLE
    assert session.stop_reason == "scene_switched"


# ---------------------------------------------------------------------------
# 6. UI draw states (idle, checking, preparing, running, missing-wgpu GPU Setup)
# ---------------------------------------------------------------------------

class _FakeLayout:
    def __init__(self) -> None:
        self.enabled = True
        self.scale_y = 1.0
        self.labels: list[tuple[str, str]] = []
        self.operators: list[tuple[str, str, str, bool]] = []
        self.children: list[_FakeLayout] = []

    def box(self) -> _FakeLayout:
        child = _FakeLayout()
        self.children.append(child)
        return child

    def row(self, align: bool = False) -> _FakeLayout:
        child = _FakeLayout()
        self.children.append(child)
        return child

    def prop(self, *_a, **_kw) -> None:
        pass

    def label(self, text: str = "", icon: str = "") -> None:
        self.labels.append((text, icon))

    def operator(self, op_id: str, text: str = "", icon: str = ""):
        self.operators.append((op_id, text, icon, self.enabled))
        return types.SimpleNamespace(module="")

    def all_operators(self) -> list[tuple[str, str, str, bool]]:
        out = list(self.operators)
        for ch in self.children:
            out.extend(ch.all_operators())
        return out

    def all_labels(self) -> list[tuple[str, str]]:
        out = list(self.labels)
        for ch in self.children:
            out.extend(ch.all_labels())
        return out


def test_ui_live_preview_controls_states(monkeypatch: pytest.MonkeyPatch):
    lp_mod, fake_bpy, scene, _timers, _violations = _load_live_preview_with_stub_bpy(monkeypatch)
    ui_mod = importlib.import_module("blender_nedo.ui")

    ctx = fake_bpy.context
    st = scene.nedo_settings

    # State 1: Idle with missing wgpu -> GPU Setup button rendered
    st.live_preview_active = False
    st.live_preview_state = "IDLE"
    st.live_preview_env_ready = False
    st.live_preview_env_status = "Live Preview unavailable: missing `wgpu`"
    lay = _FakeLayout()
    ui_mod._draw_live_preview_controls(lay, ctx, st)
    ops = lay.all_operators()
    assert any(op[0] == "nedo.start_live_preview" and op[3] is True for op in ops)
    assert any(op[0] == "nedo.check_live_preview_env" and op[3] is True for op in ops)
    assert any(op[0] == "preferences.addon_show" for op in ops)

    # State 2: Env check running -> Start & Check disabled, checking label shown
    monkeypatch.setattr(lp_mod, "is_live_preview_env_check_running", lambda: True)
    lay_chk = _FakeLayout()
    ui_mod._draw_live_preview_controls(lay_chk, ctx, st)
    ops_chk = lay_chk.all_operators()
    assert any(op[0] == "nedo.start_live_preview" and op[3] is False for op in ops_chk)
    assert any(op[0] == "nedo.check_live_preview_env" and op[3] is False for op in ops_chk)
    assert any(lbl[1] == "TIME" for lbl in lay_chk.all_labels())

    # State 3: Preparing -> Cancel Prep button shown, no Reset button
    monkeypatch.setattr(lp_mod, "is_live_preview_env_check_running", lambda: False)
    st.live_preview_active = True
    st.live_preview_state = "PREPARING"
    lay_prep = _FakeLayout()
    ui_mod._draw_live_preview_controls(lay_prep, ctx, st)
    ops_prep = lay_prep.all_operators()
    assert any(op[0] == "nedo.stop_live_preview" and op[2] == "CANCEL" for op in ops_prep)
    assert not any(op[0] == "nedo.reset_live_preview" for op in ops_prep)
    assert any(lbl[1] == "TIME" for lbl in lay_prep.all_labels())

    # State 4: Running -> Stop + Reset buttons shown
    st.live_preview_state = "RUNNING"
    lay_run = _FakeLayout()
    ui_mod._draw_live_preview_controls(lay_run, ctx, st)
    ops_run = lay_run.all_operators()
    assert any(op[0] == "nedo.stop_live_preview" and op[2] == "PAUSE" for op in ops_run)
    assert any(op[0] == "nedo.reset_live_preview" for op in ops_run)
