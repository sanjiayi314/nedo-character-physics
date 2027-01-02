# SPDX-License-Identifier: Apache-2.0
"""Security and functional tests for user-private cache and fallback directory resolution."""

from __future__ import annotations

import getpass
import hashlib
import importlib
import os
from pathlib import Path
import stat
import sys
import tempfile
import types
from types import SimpleNamespace
from unittest import mock

import pytest

ADDON_DIR = Path(__file__).resolve().parents[1] / "blender_nedo"
PKG_NAME = "_nedo_private_cache_test_pkg"


@pytest.fixture
def addon_mods(monkeypatch):
    """Import real blender_nedo modules with minimal mocked bpy/mathutils stubs."""
    pkg = types.ModuleType(PKG_NAME)
    pkg.__path__ = [str(ADDON_DIR)]
    monkeypatch.setitem(sys.modules, PKG_NAME, pkg)

    bpy = mock.MagicMock(name="bpy")
    bpy.data = SimpleNamespace(filepath="")
    bpy.path = SimpleNamespace(abspath=lambda raw: raw)
    bpy.types = SimpleNamespace(**{
        name: type(name, (), {})
        for name in ("Context", "Object", "Operator", "PropertyGroup", "AddonPreferences", "UIList", "Panel")
    })
    bpy.app = SimpleNamespace(
        handlers=SimpleNamespace(
            persistent=lambda fn: fn,
            render_pre=[],
            save_pre=[],
            save_post=[],
            load_pre=[],
            undo_pre=[],
            undo_post=[],
            depsgraph_update_post=[],
        )
    )
    monkeypatch.setitem(sys.modules, "bpy", bpy)
    for mod_name in ("bpy.props", "bmesh", "mathutils", "mathutils.bvhtree", "mathutils.kdtree"):
        monkeypatch.setitem(sys.modules, mod_name, mock.MagicMock(name=mod_name))

    private_paths = importlib.import_module(f"{PKG_NAME}.private_paths")
    gpudock_client = importlib.import_module(f"{PKG_NAME}.gpudock_client")
    importer = importlib.import_module(f"{PKG_NAME}.importer")
    live_preview = importlib.import_module(f"{PKG_NAME}.live_preview")

    yield SimpleNamespace(
        bpy=bpy,
        private_paths=private_paths,
        gpudock_client=gpudock_client,
        importer=importer,
        live_preview=live_preview,
    )

    private_paths.cleanup_session_fallback_dir()
    for name in tuple(sys.modules):
        if name == PKG_NAME or name.startswith(PKG_NAME + "."):
            sys.modules.pop(name, None)


def _assert_private_dir(path: Path) -> None:
    st = os.lstat(path)
    assert not stat.S_ISLNK(st.st_mode), f"Expected non-symlink dir: {path}"
    assert stat.S_ISDIR(st.st_mode), f"Expected directory: {path}"
    if os.name != "nt":
        assert st.st_uid == os.getuid(), f"Expected current uid on {path}"
        assert stat.S_IMODE(st.st_mode) == 0o700, f"Expected 0o700 on {path}, got {oct(stat.S_IMODE(st.st_mode))}"


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions and symlink attack model")
def test_four_resolvers_use_xdg_cache_home_and_ignore_tmp_squatting(addon_mods, monkeypatch, tmp_path):
    """Acceptance test: squatted /tmp dirs and symlinks are completely ignored by all four resolvers."""
    shared_tmp = tmp_path / "shared_tmp"
    shared_tmp.mkdir(mode=0o777)
    xdg_cache = tmp_path / "xdg_cache"
    home_dir = tmp_path / "home"
    home_dir.mkdir()
    decoy_local = tmp_path / "decoy_local"
    decoy_gpudock = tmp_path / "decoy_gpudock"
    decoy_cache = tmp_path / "decoy_cache"
    run_dir = tmp_path / "run_dir"
    for d in (decoy_local, decoy_gpudock, decoy_cache, run_dir):
        d.mkdir()

    monkeypatch.setenv("TMPDIR", str(shared_tmp))
    monkeypatch.setattr(tempfile, "tempdir", None)
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg_cache))
    monkeypatch.setenv("HOME", str(home_dir))

    user_raw = getpass.getuser()
    user_hash = hashlib.sha256(user_raw.encode("utf-8", errors="replace")).hexdigest()[:12]

    squatted_live = shared_tmp / f"nedo_live_preview_cache_{user_hash}"
    squatted_live.mkdir(mode=0o777, exist_ok=True)
    os.symlink(decoy_local, shared_tmp / "nedo_local_work")
    os.symlink(decoy_gpudock, shared_tmp / "nedo_gpudock_work")
    os.symlink(decoy_cache, shared_tmp / "nedo_cache")

    expected_root = xdg_cache / "nedo_character_physics"

    live_dir = addon_mods.live_preview._resolve_live_cache_dir(None, SimpleNamespace(cache_dir=""))
    local_dir = Path(addon_mods.gpudock_client.resolve_local_work_dir(None, SimpleNamespace(cache_dir="//nedo_cache")))
    gpudock_dir = Path(addon_mods.gpudock_client.resolve_gpudock_work_dir(None, SimpleNamespace(cache_dir="//nedo_cache")))
    cache_dir = addon_mods.importer._resolve_local_cache_root(SimpleNamespace(cache_dir="//nedo_cache"), run_dir / "job_123")

    assert live_dir == expected_root / "live_preview_cache"
    assert local_dir == expected_root / "local_work"
    assert gpudock_dir == expected_root / "gpudock_work"
    assert cache_dir == (expected_root / "nedo_cache").resolve()

    forbidden = {squatted_live.resolve(), decoy_local.resolve(), decoy_gpudock.resolve(), decoy_cache.resolve()}
    for resolved in (live_dir, local_dir, gpudock_dir, cache_dir):
        _assert_private_dir(resolved)
        assert resolved.resolve() not in forbidden
        assert not str(resolved.resolve()).startswith(str(shared_tmp.resolve()))
    _assert_private_dir(expected_root)


@pytest.mark.skipif(os.name == "nt", reason="POSIX home cache layout and permissions")
def test_falls_back_to_home_dot_cache_when_xdg_unset_or_relative(addon_mods, monkeypatch, tmp_path):
    home_dir = tmp_path / "home"
    home_dir.mkdir()
    monkeypatch.setenv("HOME", str(home_dir))
    monkeypatch.setenv("XDG_CACHE_HOME", "relative/should_be_ignored")

    expected_root = home_dir / ".cache" / "nedo_character_physics"
    live_dir = addon_mods.live_preview._resolve_live_cache_dir(None, SimpleNamespace(cache_dir=""))
    local_dir = Path(addon_mods.gpudock_client.resolve_local_work_dir(None, SimpleNamespace(cache_dir="")))
    gpudock_dir = Path(addon_mods.gpudock_client.resolve_gpudock_work_dir(None, SimpleNamespace(cache_dir="")))
    cache_dir = addon_mods.importer._local_cache_candidate(SimpleNamespace(cache_dir="//nedo_cache"), tmp_path / "job_1")

    assert live_dir == expected_root / "live_preview_cache"
    assert local_dir == expected_root / "local_work"
    assert gpudock_dir == expected_root / "gpudock_work"
    assert cache_dir == expected_root / "nedo_cache"
    for d in (expected_root, live_dir, local_dir, gpudock_dir, cache_dir):
        _assert_private_dir(d)


@pytest.mark.skipif(os.name == "nt", reason="POSIX chmod 0o500 and symlink fallback semantics")
def test_readonly_or_symlinked_user_cache_falls_back_to_session_mkdtemp_and_cleans_up(
    addon_mods, monkeypatch, tmp_path
):
    shared_tmp = tmp_path / "shared_tmp"
    shared_tmp.mkdir(mode=0o777)
    monkeypatch.setenv("TMPDIR", str(shared_tmp))
    monkeypatch.setattr(tempfile, "tempdir", None)

    # XDG target is a symlink (must be rejected)
    xdg_cache = tmp_path / "xdg_cache"
    xdg_cache.mkdir()
    decoy = tmp_path / "decoy"
    decoy.mkdir()
    os.symlink(decoy, xdg_cache / "nedo_character_physics")
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg_cache))

    # HOME is read-only (cannot create .cache)
    ro_home = tmp_path / "ro_home"
    ro_home.mkdir()
    os.chmod(ro_home, 0o500)
    monkeypatch.setenv("HOME", str(ro_home))

    try:
        live_dir = addon_mods.live_preview._resolve_live_cache_dir(None, SimpleNamespace(cache_dir=""))
        local_dir = Path(addon_mods.gpudock_client.resolve_local_work_dir(None, SimpleNamespace(cache_dir="")))
        gpudock_dir = Path(addon_mods.gpudock_client.resolve_gpudock_work_dir(None, SimpleNamespace(cache_dir="")))
        cache_dir = addon_mods.importer._local_cache_candidate(SimpleNamespace(cache_dir=""), tmp_path / "job_2")

        # All four share the same process-cached nedo_session_* root
        session_root = live_dir.parent
        assert session_root.name.startswith("nedo_session_")
        assert session_root.parent == shared_tmp
        assert local_dir.parent == session_root
        assert gpudock_dir.parent == session_root
        assert cache_dir.parent == session_root
        assert live_dir.name == "live_preview_cache"
        assert local_dir.name == "local_work"
        assert gpudock_dir.name == "gpudock_work"
        assert cache_dir.name == "nedo_cache"

        for d in (session_root, live_dir, local_dir, gpudock_dir, cache_dir):
            _assert_private_dir(d)
        assert not list(decoy.iterdir())

        addon_mods.private_paths.cleanup_session_fallback_dir()
        assert not session_root.exists()
    finally:
        os.chmod(ro_home, 0o700)


@pytest.mark.skipif(os.name == "nt", reason="POSIX uid and mode defense-in-depth validation")
def test_validate_private_dir_rejects_wrong_uid_and_tightens_mode(addon_mods, monkeypatch, tmp_path):
    pp = addon_mods.private_paths
    target = tmp_path / "dir_loose"
    target.mkdir(mode=0o755)

    # Owned by current user with loose mode -> tightened to 0o700
    pp._validate_private_dir(target)
    assert stat.S_IMODE(os.lstat(target).st_mode) == 0o700

    # Wrong owner uid -> rejected without chmod
    real_lstat = os.lstat

    def fake_lstat(p):
        st = real_lstat(p)
        return SimpleNamespace(st_mode=st.st_mode, st_uid=os.getuid() + 1)

    monkeypatch.setattr(os, "lstat", fake_lstat)
    with pytest.raises(PermissionError, match="not owned by current user"):
        pp._validate_private_dir(target)


def test_saved_blend_and_explicit_cache_dir_behavior_preserved(addon_mods, tmp_path):
    explicit_cache = tmp_path / "project_cache"
    addon_mods.bpy.data.filepath = str(tmp_path / "scene.blend")
    addon_mods.bpy.path.abspath = lambda raw: (
        str(tmp_path / raw[2:]) if raw.startswith("//") else raw
    )

    s_rel = SimpleNamespace(cache_dir="//my_cache")
    assert addon_mods.live_preview._resolve_live_cache_dir(None, s_rel) == (tmp_path / "my_cache").resolve() / "live_preview_cache"
    assert Path(addon_mods.gpudock_client.resolve_local_work_dir(None, s_rel)) == (tmp_path / "my_cache").resolve() / "_local_work"
    assert Path(addon_mods.gpudock_client.resolve_gpudock_work_dir(None, s_rel)) == (tmp_path / "my_cache").resolve() / "_gpudock_work"
    assert addon_mods.importer._local_cache_candidate(s_rel, tmp_path / "job_1") == tmp_path / "my_cache"

    # Unsaved .blend with adjacent outbox preserves <sync>/<rel_suffix>
    addon_mods.bpy.data.filepath = ""
    outbox_job = tmp_path / "sync_root" / "outbox" / "job_99"
    assert addon_mods.importer._local_cache_candidate(SimpleNamespace(cache_dir="//nedo_cache"), outbox_job) == (
        tmp_path / "sync_root" / "nedo_cache"
    )

    # Explicit absolute cache_dir on unsaved .blend still works
    s_abs = SimpleNamespace(cache_dir=str(explicit_cache))
    assert addon_mods.importer._local_cache_candidate(s_abs, tmp_path / "job_1") == explicit_cache


def test_importer_rejects_traversal_suffix_on_unsaved_blend(addon_mods, monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    for bad in ("//../escape", "//sub/../../escape", "//C:/escape"):
        with pytest.raises(ValueError, match="Unsafe relative cache path"):
            addon_mods.importer._local_cache_candidate(SimpleNamespace(cache_dir=bad), tmp_path / "job_1")


def test_windows_candidate_uses_localappdata(addon_mods, monkeypatch):
    from pathlib import PureWindowsPath

    pp = addon_mods.private_paths

    class _FakeWinPath(PureWindowsPath):
        @classmethod
        def home(cls):
            return cls(r"C:\Users\Tester")

    monkeypatch.setattr(pp, "Path", _FakeWinPath)
    monkeypatch.setattr(os, "name", "nt")
    fake_local = r"C:\Users\Tester\AppData\Local"
    monkeypatch.setenv("LOCALAPPDATA", fake_local)
    candidates = pp._candidate_private_roots()
    assert candidates[0] == _FakeWinPath(fake_local) / "nedo_character_physics"
    assert len(candidates) == 1  # deduplicated with home/AppData/Local
