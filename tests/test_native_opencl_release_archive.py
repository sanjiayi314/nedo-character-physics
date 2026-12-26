# SPDX-License-Identifier: Apache-2.0
"""Offline packaging and archive verification for the opt-in OpenCL source closure."""
from pathlib import Path
import json
import os
import runpy
import shutil
import subprocess
import sys
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "build_release.py"
P = runpy.run_path(str(SCRIPT))
BUNDLE = "_bundled_runtime/"
NATIVE = BUNDLE + "amd_opencl/runtime/"


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content.encode("utf-8") if isinstance(content, str) else content)


def fake_tree(tmp):
    root = tmp / "source"
    for group, names in P["_SOURCE_GROUPS"].items():
        for filename in names:
            p = root / group / filename
            if p.name == "source_manifest.json":
                continue
            if p.name == "blender_manifest.toml":
                content = 'id = "blender_nedo"\nversion = "0.6.1"\n'
            elif p.suffix == ".py":
                content = "# Offline-test source fixture\nx = 1\n"
            elif p.suffix == ".cl":
                content = "// Offline-test source fixture\n"
            elif p.suffix == ".json":
                content = "{}\n"
            else:
                content = "Documentation fixture.\n"
            write(p, content)
    write(root / "pyproject.toml", '[project]\nversion = "0.6.1"\n')
    write(root / "LICENSE", "Apache-2.0 fixture.\n")
    write(root / "THIRD_PARTY_NOTICES.md", "Notices fixture.\n")
    refresh_manifest(root)
    return root


def refresh_manifest(repo):
    manifest = P["opencl_source_manifest"](repo)
    write(repo / "amd_opencl/runtime/source_manifest.json", json.dumps(manifest, sort_keys=True, indent=2) + "\n")


def test_source_only_archive_preserves_standard_workers_and_excludes_legacy_preview(tmp_path):
    root = fake_tree(tmp_path)
    # Non-release development siblings and disposable Python cache are never traversed/captured.
    write(root / "amd_preview/runtime/launch.py", "# old preview sibling\n")
    write(root / "amd_opencl/cpu_oracle/regenerate.py", "# source checkout only\n")
    write(root / "amd_opencl/cpu_oracle/locally_generated.u32", b"not extension data")
    write(root / "outside/weights.pt", b"local weights")
    write(root / "worker/__pycache__/cached.pyc", b"junk")
    payload = P["build_release"](root, tmp_path / "dist")
    archive = Path(payload["zip_path"])
    expected_products = {BUNDLE + q for q in (
        "worker/local_runner.py", "worker/gpudock_bridge.py", "worker/folder_watcher.py",
        "worker/opencl_runner.py", "nedo_hybrid/runner.py",
    )}
    with zipfile.ZipFile(archive) as z:
        names = set(z.namelist())
        assert z.testzip() is None
        assert expected_products <= names
        assert {name.removeprefix(NATIVE) for name in names if name.startswith(NATIVE)} == (
            set(P["_OPENCL_RUNTIME_SOURCES"]) | {"source_manifest.json"}
        )
        assert not any(s in name for s in ("amd_preview", "cpu_oracle", "cached.pyc", "weights.pt") for name in names)
        manifest = json.loads(z.read(NATIVE + "source_manifest.json"))
        assert manifest == P["opencl_source_manifest"](root)
    assert P["verify_release"](root, archive)["sha256"] == payload["sha256"]
    assert P["build_release"](root, tmp_path / "again")["sha256"] == payload["sha256"]


@pytest.mark.parametrize("extra", [
    "amd_opencl/runtime/runtime.dll",
    "amd_opencl/runtime/runtime.exe",
    "amd_opencl/runtime/backend.ptx",
    "amd_opencl/runtime/rocm.whl",
    "amd_opencl/runtime/checkpoint.pt",
    "amd_opencl/runtime/local_config.json",
    "amd_opencl/runtime/source_fixture.npz",
    "amd_opencl/runtime/atan2f_public_table.json",
    "amd_opencl/runtime/extra_authored.cl",
    "amd_opencl/runtime/demo_cache/compile.bin",
    "worker/amd_preview.py",
    "blender_nedo/amd_preview_client.py",
])
def test_rejects_unknown_assets_or_legacy_code(tmp_path, extra):
    root = fake_tree(tmp_path)
    write(root / extra, "unapproved")
    with pytest.raises(P["ReleasePolicyError"], match="Unapproved release source"):
        P["build_release"](root, tmp_path / "dist")
    assert not (tmp_path / "dist").exists()


@pytest.mark.parametrize("content,error", [
    (b"MZ\x90\0", "Binary data"),
    (b"\x7fELF", "Binary data"),
    (b"\x93NUMPY", "Binary data"),
    (br'// path "D:\\Owner\\weights.bin"', "Machine-specific path"),
    (b'// path "/home/sample/project"', "Machine-specific path"),
    (b'// dot_nedo_release_private_fixture', "Machine-specific path"),
])
def test_rejects_disguised_assets_or_machine_paths(tmp_path, content, error):
    root = fake_tree(tmp_path)
    write(root / "amd_opencl/runtime/vt_port/vt_dat_active.cl", content)
    with pytest.raises(P["ReleasePolicyError"], match=error):
        P["build_release"](root, tmp_path / "dist")


def test_detects_changed_native_source_after_manifest_and_missing_dependency(tmp_path):
    root = fake_tree(tmp_path)
    p = root / "amd_opencl/runtime/vt_port/vt_dat_active.cl"
    p.write_bytes(b"// changed after source identity review\n")
    with pytest.raises(P["ReleasePolicyError"], match="does not match reviewed manifest"):
        P["build_release"](root, tmp_path / "dist")
    p.unlink()
    with pytest.raises(P["ReleasePolicyError"], match="Required release source missing"):
        P["build_release"](root, tmp_path / "dist")


def test_rejects_duplicate_manifest_key(tmp_path):
    root = fake_tree(tmp_path)
    p = root / "amd_opencl/runtime/source_manifest.json"
    p.write_text('{"schema":"wrong","schema":"nedo-opencl-runtime-sources-1","files":{}}', encoding="utf-8")
    with pytest.raises(P["ReleasePolicyError"], match="Duplicate key"):
        P["build_release"](root, tmp_path / "dist")


def test_rejects_archive_replacement_without_extraction(tmp_path):
    root = fake_tree(tmp_path)
    verified = P["build_release"](root, tmp_path / "dist")
    source = tmp_path / "source.zip"
    shutil.copy2(verified["zip_path"], source)
    bad = tmp_path / "tampered.zip"
    chosen = NATIVE + "optimizer_port/terminal/legacy_vml_221.cl"
    with zipfile.ZipFile(source, "r") as zis, zipfile.ZipFile(bad, "x") as zos:
        for name in zis.namelist():
            content = zis.read(name)
            zos.writestr(name, (b"#" + content[1:]) if name == chosen else content)
    with pytest.raises(P["ReleasePolicyError"], match="Archive source bytes differ"):
        P["verify_release"](root, bad)

    with zipfile.ZipFile(source, "a") as z:
        z.writestr(NATIVE + "assets/extra.dll", b"fake")
    with pytest.raises(P["ReleasePolicyError"], match="Unapproved release archive member"):
        P["verify_release"](root, source)


def test_fresh_archive_cli_offline_and_verify_cli(tmp_path):
    root = fake_tree(tmp_path)
    launcher = [sys.executable, "-I", "-B", str(SCRIPT), "--repo-root", str(root)]
    env = {k: v for k, v in os.environ.items() if k.upper() != "BLENDER_BIN"}
    dest = tmp_path / "package"
    process = subprocess.run(launcher + ["--output-dir", str(dest)], env=env,
                             check=True, capture_output=True, text=True, timeout=10)
    assert "method=zipfile" in process.stdout
    check = subprocess.run(launcher + ["--verify-archive", str(dest / "blender_nedo-0.6.1.zip")],
                           env=env, check=True, capture_output=True, text=True, timeout=10)
    assert "method=verify_only" in check.stdout


def test_refresh_is_explicit_deterministic_and_accepts_lf_equivalent_checkout(tmp_path):
    root = fake_tree(tmp_path)
    manifest = root / "amd_opencl/runtime/source_manifest.json"
    expected = manifest.read_bytes()
    p = root / "amd_opencl/runtime/vt_port/vt_dat_active.cl"
    p.write_bytes(p.read_bytes().replace(b"\n", b"\r\n"))
    assert P["refresh_opencl_source_manifest"](root) == manifest
    assert manifest.read_bytes() == expected
    P["build_release"](root, tmp_path / "dist")
    manifest.unlink()
    env = {k: v for k, v in os.environ.items() if k.upper() != "BLENDER_BIN"}
    subprocess.run([sys.executable, "-I", "-B", str(SCRIPT), "--repo-root", str(root),
                    "--refresh-opencl-source-manifest"], env=env, check=True, timeout=10,
                   capture_output=True, text=True)
    assert manifest.read_bytes() == expected
    write(root / "amd_opencl/runtime/weights.dat", b"unknown input")
    with pytest.raises(P["ReleasePolicyError"], match="Unapproved release source"):
        P["refresh_opencl_source_manifest"](root)
    assert manifest.read_bytes() == expected


def test_never_packages_link_to_source_outside_checkout(tmp_path):
    root = fake_tree(tmp_path)
    src = root / "amd_opencl/runtime/vt_port/vt_dat_active.cl"
    data = src.read_bytes()
    src.unlink()
    outside = tmp_path / "elsewhere.cl"
    outside.write_bytes(data)
    try:
        os.link(outside, src)
    except OSError:
        pytest.skip("This test filesystem cannot create hardlinks")
    with pytest.raises(P["ReleasePolicyError"], match="Hardlinked release source forbidden"):
        P["build_release"](root, tmp_path / "dist")



def test_rejects_symlinked_runtime_ancestor(tmp_path):
    root = fake_tree(tmp_path)
    source = root / "amd_opencl"
    elsewhere = tmp_path / "external-opencl"
    source.rename(elsewhere)
    try:
        source.symlink_to(elsewhere, target_is_directory=True)
    except OSError:
        pytest.skip("This test filesystem cannot create directory symlinks")
    with pytest.raises(P["ReleasePolicyError"], match="Linked release source forbidden"):
        P["refresh_opencl_source_manifest"](root)
    with pytest.raises(P["ReleasePolicyError"], match="Linked release source forbidden"):
        P["build_release"](root, tmp_path / "dist")



def test_extracted_real_worker_matches_bundled_source_identity(tmp_path, monkeypatch):
    """Smoke the installed layout without local settings, GPU discovery, or Blender."""
    monkeypatch.delenv("BLENDER_BIN", raising=False)
    pack = P["build_release"](ROOT, tmp_path / "archive")
    installed = tmp_path / "installed"
    with zipfile.ZipFile(pack["zip_path"]) as z:
        z.extractall(installed)  # build_release has already validated every path and byte.
    runtime = installed / BUNDLE
    worker = runtime / "worker" / "opencl_runner.py"
    local = runtime / "worker" / "local_runner.py"
    verify = """import ctypes, hashlib, pathlib, runpy, sys
def reject(*args, **kwargs):
    raise RuntimeError('Source-only check may not activate dynamic libraries')
ctypes.CDLL = ctypes.WinDLL = reject
worker = pathlib.Path(sys.argv[1])
raw = (worker.parents[1]/'amd_opencl/runtime/source_manifest.json').read_bytes()
entry = runpy.run_path(str(worker))
assert entry['code_identity']() == hashlib.sha256(raw).hexdigest()
assert not {'opencl_resident_fp32', 'torch', 'warp'} & set(sys.modules)
"""
    proc = subprocess.run([sys.executable, "-I", "-B", "-c", verify, str(worker)],
                          cwd=tmp_path, capture_output=True, text=True, timeout=10)
    assert proc.returncode == 0, proc.stderr
    for script in (worker, local):
        proc = subprocess.run([sys.executable, "-I", "-B", str(script), "--help"],
                              cwd=tmp_path, capture_output=True, text=True, timeout=10)
        assert proc.returncode == 0 and "usage:" in proc.stdout, proc.stderr



def test_reviewed_api_only_has_bounded_member_allowance(tmp_path):
    root = fake_tree(tmp_path)
    api = root / "blender_nedo/api.py"
    payload = b"#" + b"a" * (320 * 1024 - 2) + b"\n"
    write(api, payload)
    assert P["_read_source"](root, "blender_nedo/api.py", "api.py") == payload
    write(api, payload + b"#")
    with pytest.raises(P["ReleasePolicyError"], match="Invalid release source size"):
        P["_read_source"](root, "blender_nedo/api.py", "api.py")
    payload_small = b"#" + b"a" * (256 * 1024) + b"\n"
    write(api, payload_small)
    with pytest.raises(P["ReleasePolicyError"], match="Invalid release source size"):
        P["_read_source"](root, "blender_nedo/api.py", "_bundled_runtime/api.py")
    write(root / "blender_nedo/operators.py", payload_small)
    with pytest.raises(P["ReleasePolicyError"], match="Invalid release source size"):
        P["_read_source"](root, "blender_nedo/operators.py", "api.py")
    assert P["_MAX_MEMBER_BYTES"] == 256 * 1024
    assert P["_MAX_TOTAL_BYTES"] == 4 * 1024 * 1024
