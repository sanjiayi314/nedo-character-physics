# SPDX-License-Identifier: Apache-2.0
"""Pure-Python release verification unit tests for nedo_blender v0.4.1.

Covers:
- Manifest (`blender_manifest.toml`) and `pyproject.toml` version / compatibility parity.
- Static cross-module contract audit (`ui.py` <-> `operators.py` <-> `properties.py` <-> `i18n.py`).
- Standalone single-zip build (`scripts/build_release.py`) into `tmp_path` with zero cache leaks.
- `worker/local_runner.py` CLI help, pure-stdlib import invariant, missing-deps guard,
  unavailable CUDA guard, `cancel.flag` cooperative cancellation, and bundled runtime launch.
- Repository hygiene audit ensuring zero hardcoded personal paths or third-party asset leaks.
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tomllib
import zipfile

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
BUILD_SCRIPT = REPO_ROOT / "scripts" / "build_release.py"
LOCAL_RUNNER = REPO_ROOT / "worker" / "local_runner.py"
RELEASE_VERSION = tomllib.loads((REPO_ROOT / "blender_nedo" / "blender_manifest.toml").read_text(encoding="utf-8"))["version"]
RELEASE_ZIP = f"blender_nedo-{RELEASE_VERSION}.zip"


def _run_py(args: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    run_env = os.environ.copy() if env is None else env.copy()
    run_env["PYTHONIOENCODING"] = "utf-8"
    if args and args[0] == str(BUILD_SCRIPT):
        run_env.pop("BLENDER_BIN", None)
    return subprocess.run(
        [sys.executable, *args],
        cwd=str(cwd or REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
        env=run_env,
    )


# ---------------------------------------------------------------------------
# 1. Version, manifest & release metadata parity
# ---------------------------------------------------------------------------


def test_manifest_and_pyproject_v030_consistency() -> None:
    manifest_path = REPO_ROOT / "blender_nedo" / "blender_manifest.toml"
    pyproject_path = REPO_ROOT / "pyproject.toml"
    assert manifest_path.is_file()
    assert pyproject_path.is_file()

    with open(manifest_path, "rb") as fh:
        manifest = tomllib.load(fh)
    with open(pyproject_path, "rb") as fh:
        pyproject = tomllib.load(fh)

    assert manifest["id"] == "blender_nedo"
    assert manifest["name"] == "NeDO Character Physics"
    assert re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", manifest["version"])
    assert manifest["blender_version_min"] == "4.2.0"
    assert manifest["type"] == "add-on"
    assert manifest["license"] == ["SPDX:Apache-2.0"]
    assert str(manifest.get("website", "")).startswith("https://")
    assert "nedo-character-physics" in str(manifest.get("website", ""))

    project = pyproject["project"]
    assert project["name"] == "nedo-character-physics"
    assert project["version"] == manifest["version"]
    assert project["license"]["text"] == "Apache-2.0"

    # Required open-source release documents & showcase media
    required_files = [
        "LICENSE",
        "THIRD_PARTY_NOTICES.md",
        "CHANGELOG.md",
        "CONTRIBUTING.md",
        "README.md",
        "README_CN.md",
        ".gitignore",
        ".github/workflows/ci.yml",
        "docs/images/showcase_pipeline.png",
        "docs/images/showcase_motion.gif",
        "docs/images/demo_double_ring.gif",
        "docs/images/stiffness_comparison.png",
        "docs/images/webgl_studio_preview.png",
        "docs/AI_AGENT_GUIDE.md",
        "blender_nedo/api.py",
        "scripts/build_release.py",
        "scripts/generate_demo_character.py",
        "worker/local_runner.py",
    ]
    for rel in required_files:
        assert (REPO_ROOT / rel).is_file(), f"Missing release file: {rel}"


# ---------------------------------------------------------------------------
# 2. Cross-module static contract audit (UI <-> Operators <-> Properties <-> i18n)
# ---------------------------------------------------------------------------


def test_addon_ui_operator_property_i18n_contracts() -> None:
    addon_dir = REPO_ROOT / "blender_nedo"
    ui_src = (addon_dir / "ui.py").read_text(encoding="utf-8")
    ops_src = (addon_dir / "operators.py").read_text(encoding="utf-8")
    props_src = (addon_dir / "properties.py").read_text(encoding="utf-8")
    i18n_src = (addon_dir / "i18n.py").read_text(encoding="utf-8")

    # All operators referenced by ui.py must be registered in operators.py _CLASSES
    ui_ops = set(re.findall(r"\.operator\(\s*['\"](nedo\.[a-zA-Z0-9_]+)['\"]", ui_src))
    assert ui_ops, "Expected UI operators in ui.py"

    ops_tree = ast.parse(ops_src)
    op_class_to_id: dict[str, str] = {}
    registered_classes: set[str] = set()
    # Registration remains centralized; follow only the explicit, reviewed
    # sibling import. Do not count unimported classes, wildcard imports or
    # coincidental matching strings as registered Blender operators.
    split_module = "bake_preset_ops"
    declarations = []
    for item in ops_tree.body:
        if isinstance(item, ast.ImportFrom) and item.level == 1 and item.module == split_module:
            declarations.extend(item.names)
    names = {alias.name for alias in declarations}
    assert names and all(a.asname is None and a.name.startswith("NEDO_OT_") for a in declarations)
    split = ast.parse((addon_dir / (split_module + ".py")).read_text(encoding="utf-8"))
    split_classes = [n for n in split.body if isinstance(n, ast.ClassDef)]
    assert names == {n.name for n in split_classes}, "Unimported, missing or renamed preset operator"
    for node in [*ops_tree.body, *split_classes]:
        if isinstance(node, ast.ClassDef):
            for stmt in node.body:
                if isinstance(stmt, ast.Assign):
                    for target in stmt.targets:
                        if (
                            isinstance(target, ast.Name)
                            and target.id == "bl_idname"
                            and isinstance(stmt.value, ast.Constant)
                            and isinstance(stmt.value.value, str)
                        ):
                            op_class_to_id[node.name] = stmt.value.value
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if (
                    isinstance(target, ast.Name)
                    and target.id == "_CLASSES"
                    and isinstance(node.value, ast.Tuple)
                ):
                    registered_classes = {
                        elt.id for elt in node.value.elts if isinstance(elt, ast.Name)
                    }

    assert set(op_class_to_id.keys()) == registered_classes
    registered_idnames = {op_class_to_id[name] for name in registered_classes}
    assert ui_ops.issubset(registered_idnames), f"Missing operators: {sorted(ui_ops - registered_idnames)}"
    assert "nedo.toggle_helpers" in registered_idnames
    assert "nedo.check_local_env" in registered_idnames
    assert "nedo.export_alembic" in registered_idnames
    assert "nedo.export_usd" in registered_idnames

    # All PropertyGroup & AddonPreferences fields
    props_tree = ast.parse(props_src)
    prop_fields: dict[str, set[str]] = {}
    for node in props_tree.body:
        if isinstance(node, ast.ClassDef):
            prop_fields[node.name] = {
                stmt.target.id
                for stmt in node.body
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name)
            }

    for fname in ("ui.py", "properties.py"):
        src = (addon_dir / fname).read_text(encoding="utf-8")
        refs = re.findall(
            r"\.(?:prop|prop_search)\(\s*([a-zA-Z0-9_]+)\s*,\s*['\"]([a-zA-Z0-9_]+)['\"]",
            src,
        )
        for var_name, prop_name in refs:
            cls_name = {
                "self": "NedoAddonPreferences",
                "settings": "NedoSceneSettings",
                "s_item": "NedoSoftItem",
                "c_item": "NedoClothItem",
                "x_item": "NedoCrossStitchItem",
            }[var_name]
            assert prop_name in prop_fields[cls_name], f"{fname}: {var_name}.{prop_name} missing from {cls_name}"

    for fname in ("operators.py", "gpudock_client.py", "importer.py", "exporter.py", "bake_exporter.py"):
        src = (addon_dir / fname).read_text(encoding="utf-8")
        s_attrs = set(re.findall(r"\bsettings\.([a-zA-Z_][a-zA-Z0-9_]*)", src))
        s_attrs |= set(re.findall(r"getattr\(\s*settings\s*,\s*['\"]([a-zA-Z_][a-zA-Z0-9_]*)['\"]", src))
        p_attrs = set(re.findall(r"\bprefs\.([a-zA-Z_][a-zA-Z0-9_]*)", src))
        p_attrs |= set(re.findall(r"getattr\(\s*prefs\s*,\s*['\"]([a-zA-Z_][a-zA-Z0-9_]*)['\"]", src))
        assert s_attrs.issubset(prop_fields["NedoSceneSettings"]), (
            f"{fname}: unknown settings attrs {sorted(s_attrs - prop_fields['NedoSceneSettings'])}"
        )
        assert p_attrs.issubset(prop_fields["NedoAddonPreferences"]), (
            f"{fname}: unknown prefs attrs {sorted(p_attrs - prop_fields['NedoAddonPreferences'])}"
        )

    # Bilingual enum parity & tr() key coverage
    i18n_tree = ast.parse(i18n_src)
    enums_zh: dict[str, tuple[tuple[str, str, str], ...]] = {}
    enums_en: dict[str, tuple[tuple[str, str, str], ...]] = {}
    strings_map: dict[str, tuple[str, str]] = {}
    for node in i18n_tree.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id == "_ENUMS_ZH":
                enums_zh = ast.literal_eval(node.value)
            elif node.target.id == "_ENUMS_EN":
                enums_en = ast.literal_eval(node.value)
            elif node.target.id == "_STRINGS":
                strings_map = ast.literal_eval(node.value)

    assert set(enums_zh.keys()) == set(enums_en.keys())
    for key in enums_zh:
        assert [x[0] for x in enums_zh[key]] == [x[0] for x in enums_en[key]], f"Enum mismatch: {key}"
    assert "LOCAL_SOLVE" in [x[0] for x in enums_en["execution_mode"]]
    # Append-only: historical Blender enum indexes stay stable.
    assert [x[0] for x in enums_en["local_device"]] == ["AUTO", "CUDA", "CPU", "AMD_OPENCL"]
    assert "CUSTOM" in [x[0] for x in enums_en["auto_cage_preset"]]
    region_ids = [x[0] for x in enums_en["auto_cage_region"]]
    for expected_reg in ("BUST_AUTO", "AUTO_ALL", "GLUTES_AUTO", "ABDOMEN_AUTO", "THIGHS_AUTO", "ARMS_AUTO", "FROM_SELECTION", "CUSTOM"):
        assert expected_reg in region_ids, f"Missing auto_cage_region: {expected_reg}"

    for fname in ("ui.py", "properties.py"):
        src = (addon_dir / fname).read_text(encoding="utf-8")
        keys = set(re.findall(r"\btr\(\s*(?:context|ctx)\s*,\s*['\"]([a-zA-Z0-9_]+)['\"]\s*\)", src))
        missing_keys = keys - set(strings_map.keys())
        assert not missing_keys, f"{fname}: missing i18n keys {sorted(missing_keys)}"


# ---------------------------------------------------------------------------
# 3. Standalone single-zip packager (`scripts/build_release.py`)
# ---------------------------------------------------------------------------


def test_build_release_pure_python_zip(tmp_path: Path) -> None:
    proc = _run_py([str(BUILD_SCRIPT), "--output-dir", str(tmp_path)])
    assert proc.returncode == 0, f"build_release failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    zip_path = tmp_path / RELEASE_ZIP
    assert zip_path.is_file()
    assert zip_path.stat().st_size > 20_000

    with zipfile.ZipFile(zip_path, "r") as zf:
        assert zf.testzip() is None
        names = [info.filename for info in zf.infolist() if not info.is_dir()]

        required = [
            "blender_manifest.toml",
            "__init__.py",
            "bake_exporter.py",
            "deep_preflight.py",
            "garment_transfer.py",
            "gpudock_client.py",
            "operators.py",
            "properties.py",
            "ui.py",
            "_bundled_runtime/nedo_hybrid/runner.py",
            "_bundled_runtime/nedo_hybrid/soft_gravity.py",
            "_bundled_runtime/worker/local_runner.py",
            "_bundled_runtime/worker/gpudock_bridge.py",
            "_bundled_runtime/worker/opencl_runner.py",
            "_bundled_runtime/amd_opencl/runtime/source_manifest.json",
            "_bundled_runtime/worker/folder_watcher.py",
            "_bundled_runtime/pyproject.toml",
        ]
        for member in required:
            assert member in names, f"Missing required archive member: {member}"

        for member in names:
            assert "\\" not in member, f"Non-POSIX separator in archive: {member}"
            parts = member.split("/")
            assert "__pycache__" not in parts, f"__pycache__ leaked into archive: {member}"
            assert not member.endswith((".pyc", ".pyo", ".blend", ".glb", ".pc2", ".DS_Store")), (
                f"Forbidden artifact leaked into archive: {member}"
            )

        manifest_data = tomllib.loads(zf.read("blender_manifest.toml").decode("utf-8"))
        assert manifest_data["id"] == "blender_nedo"
        assert manifest_data["version"] == RELEASE_VERSION
        assert manifest_data["blender_version_min"] == "4.2.0"


# ---------------------------------------------------------------------------
# 4. `worker/local_runner.py` CLI, dependency guard, and cancellation tests
# ---------------------------------------------------------------------------


def test_local_runner_cli_help_and_stdlib_import() -> None:
    proc = _run_py([str(LOCAL_RUNNER), "--help"])
    assert proc.returncode == 0, proc.stderr
    for flag in ("--job-dir", "--outbox-dir", "--device", "--weights", "--cancel-flag", "--mock-solve"):
        assert flag in proc.stdout

    # Importing local_runner must stay pure-stdlib (no eager torch/scipy import)
    probe_code = (
        "import sys; "
        f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
        "import worker.local_runner as lr; "
        "assert 'torch' not in sys.modules, 'torch eagerly imported'; "
        "assert 'scipy' not in sys.modules, 'scipy eagerly imported'; "
        "print('STDLIB_IMPORT_OK')"
    )
    proc_imp = _run_py(["-c", probe_code])
    assert proc_imp.returncode == 0, proc_imp.stderr
    assert "STDLIB_IMPORT_OK" in proc_imp.stdout


def test_local_runner_missing_deps_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from worker import local_runner

    inbox_dir = tmp_path / "inbox" / "job_missing_deps"
    outbox_dir = tmp_path / "outbox" / "job_missing_deps"
    inbox_dir.mkdir(parents=True)

    monkeypatch.setattr(local_runner, "_check_missing_packages", lambda _req: ["torch", "scipy"])
    local_runner._ABORT_EVENT.clear()

    rc = local_runner.run_local_job(inbox_dir, outbox_dir, device="auto", mock_solve=False)
    assert rc == 1
    assert not (outbox_dir / "done.flag").exists()

    status = json.loads((outbox_dir / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "failed"
    assert status["stage"] == "preflight"
    assert "torch" in status["message"]
    assert "pip install" in status["message"]


def test_local_runner_fails_fast_without_cuda_no_silent_mock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify local_runner refuses to silently downgrade to mock solve when CUDA is unavailable."""
    from types import SimpleNamespace
    from worker import local_runner

    inbox_dir = tmp_path / "inbox" / "job_no_cuda"
    outbox_dir = tmp_path / "outbox" / "job_no_cuda"
    inbox_dir.mkdir(parents=True)

    monkeypatch.setattr(local_runner, "_check_missing_packages", lambda _req: [])
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False, get_device_name=lambda _idx: "None")
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    local_runner._ABORT_EVENT.clear()

    # Both --device auto and --device cpu must fail fast without --mock-solve
    for req_dev in ("auto", "cpu", "cuda"):
        ob = tmp_path / f"outbox_{req_dev}"
        rc = local_runner.run_local_job(inbox_dir, ob, device=req_dev, mock_solve=False)
        assert rc == 1, f"Expected rc=1 for device={req_dev} without CUDA"
        assert not (ob / "done.flag").exists(), f"Mock done.flag must not be written for {req_dev}"
        st = json.loads((ob / "status.json").read_text(encoding="utf-8"))
        assert st["state"] == "failed"
        assert st["stage"] == "preflight"
        assert "Colab Direct" in st["message"]


def test_local_runner_fails_fast_when_cuda_missing_nedo_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify local_runner fails fast on CUDA machines missing upstream nedo/warp/.pt weights."""
    from types import SimpleNamespace
    from worker import local_runner

    inbox_dir = tmp_path / "inbox" / "job_missing_weights"
    outbox_dir = tmp_path / "outbox" / "job_missing_weights"
    inbox_dir.mkdir(parents=True)

    monkeypatch.setattr(local_runner, "_check_missing_packages", lambda _req: [])
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True, get_device_name=lambda _idx: "RTX 4090")
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(local_runner.importlib.util, "find_spec", lambda _name: None)
    monkeypatch.setattr(local_runner, "_discover_local_weights", lambda _explicit: None)
    local_runner._ABORT_EVENT.clear()

    rc = local_runner.run_local_job(inbox_dir, outbox_dir, device="auto", mock_solve=False)
    assert rc == 1
    assert not (outbox_dir / "done.flag").exists()
    st = json.loads((outbox_dir / "status.json").read_text(encoding="utf-8"))
    assert st["state"] == "failed"
    assert "RTX 4090" in st["message"]
    assert "Colab Direct" in st["message"]


def test_local_runner_cancel_flag_before_start(tmp_path: Path) -> None:
    inbox_dir = tmp_path / "inbox" / "job_cancelled"
    outbox_dir = tmp_path / "outbox" / "job_cancelled"
    inbox_dir.mkdir(parents=True)
    cancel_flag = inbox_dir / "cancel.flag"
    cancel_flag.write_text("cancelled test\n", encoding="utf-8")

    proc = _run_py(
        [
            str(LOCAL_RUNNER),
            "--job-dir",
            str(inbox_dir),
            "--outbox-dir",
            str(outbox_dir),
            "--device",
            "cpu",
            "--cancel-flag",
            str(cancel_flag),
        ]
    )
    assert proc.returncode == 0, f"Expected exit 0 on cancel, got {proc.returncode}: {proc.stderr}"
    assert not (outbox_dir / "done.flag").exists()

    status = json.loads((outbox_dir / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "cancelled"
    assert status["stage"] == "cancelled"


def test_bundled_runtime_local_runner_standalone_from_extracted_zip(tmp_path: Path) -> None:
    """Verify `_bundled_runtime/worker/local_runner.py` runs outside the git repo cleanly."""
    dist_dir = tmp_path / "dist"
    proc_build = _run_py([str(BUILD_SCRIPT), "--output-dir", str(dist_dir)])
    assert proc_build.returncode == 0, proc_build.stderr

    extract_dir = tmp_path / "installed_addon"
    with zipfile.ZipFile(dist_dir / RELEASE_ZIP, "r") as zf:
        zf.extractall(extract_dir)

    bundled_runner = extract_dir / "_bundled_runtime" / "worker" / "local_runner.py"
    assert bundled_runner.is_file()

    # Run from neutral temp directory with empty PYTHONPATH and verify --help + cancel.flag
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("NEDO_REPO_DIR", None)
    proc_help = _run_py([str(bundled_runner), "--help"], cwd=tmp_path, env=env)
    assert proc_help.returncode == 0, proc_help.stderr

    inbox_dir = tmp_path / "standalone_inbox" / "job_standalone_cancel"
    outbox_dir = tmp_path / "standalone_outbox" / "job_standalone_cancel"
    inbox_dir.mkdir(parents=True)
    (inbox_dir / "cancel.flag").write_text("cancel\n", encoding="utf-8")

    proc_can = _run_py(
        [
            str(bundled_runner),
            "--job-dir",
            str(inbox_dir),
            "--outbox-dir",
            str(outbox_dir),
            "--device",
            "cpu",
        ],
        cwd=tmp_path,
        env=env,
    )
    assert proc_can.returncode == 0, proc_can.stderr
    status = json.loads((outbox_dir / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "cancelled"


# ---------------------------------------------------------------------------
# 5. Repository hygiene audit (zero personal paths or third-party asset leaks)
# ---------------------------------------------------------------------------


def test_repo_hygiene_no_personal_paths() -> None:
    # Construct forbidden patterns dynamically so this test file contains zero raw matches
    user_tok = "".join(("z", "j", "y"))
    forbidden_tokens = [
        "D:" + "\\CC",
        "d:" + "\\CC",
        "D:" + "/CC",
        "d:" + "/CC",
        "C:" + "\\Users\\" + user_tok,
        "C:" + "/Users/" + user_tok,
        "D:" + "\\Blender",
        "d:" + "/Blender",
    ]
    scan_dirs = ("blender_nedo", "worker", "nedo_hybrid", "amd_opencl", "scripts")
    scan_files = (
        "README.md",
        "README_CN.md",
        "CHANGELOG.md",
        "CONTRIBUTING.md",
        "THIRD_PARTY_NOTICES.md",
        ".github/workflows/ci.yml",
        "notebooks/nedo_colab_worker.ipynb",
    )
    text_suffixes = {".py", ".cl", ".toml", ".txt", ".md", ".yml", ".yaml", ".json", ".ipynb"}

    candidates: list[Path] = []
    for rel_dir in scan_dirs:
        base = REPO_ROOT / rel_dir
        assert base.is_dir(), f"Missing directory: {rel_dir}"
        for path in sorted(base.rglob("*")):
            if not path.is_file():
                continue
            if "__pycache__" in path.parts or "_bundled_runtime" in path.parts:
                continue
            if path.suffix.lower() in text_suffixes:
                candidates.append(path)
    for rel_file in scan_files:
        fp = REPO_ROOT / rel_file
        assert fp.is_file(), f"Missing file: {rel_file}"
        candidates.append(fp)

    hits: list[str] = []
    for fp in candidates:
        content = fp.read_text(encoding="utf-8", errors="replace")
        low = content.lower()
        for tok in forbidden_tokens:
            if tok.lower() in low:
                rel = fp.relative_to(REPO_ROOT).as_posix()
                hits.append(f"{rel} contains {tok!r}")

    assert not hits, "Personal paths leaked in release files:\n" + "\n".join(hits)


def test_ci_workflow_actions_pinned_to_commit_sha() -> None:
    workflows_dir = REPO_ROOT / ".github" / "workflows"
    workflow_files = sorted(workflows_dir.glob("*.yml")) + sorted(workflows_dir.glob("*.yaml"))
    assert workflow_files, "Expected at least one GitHub Actions workflow file"

    sha_pin_re = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*@[0-9a-f]{40}$")
    uses_line_re = re.compile(r"^\s*(?:-\s*)?uses:\s*([^\s#]+)")

    unpinned: list[str] = []
    total_uses = 0
    for wf in workflow_files:
        text = wf.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            m = uses_line_re.match(line)
            if not m:
                continue
            ref = m.group(1).strip("\"'")
            total_uses += 1
            if not sha_pin_re.match(ref):
                rel = wf.relative_to(REPO_ROOT).as_posix()
                unpinned.append(f"{rel}:{lineno}: {ref}")

    assert total_uses > 0, "Expected at least one `uses:` action reference in workflows"
    assert not unpinned, "Unpinned GitHub Actions references found:\n" + "\n".join(unpinned)

    ci_text = (workflows_dir / "ci.yml").read_text(encoding="utf-8")
    release_section = ci_text.split("\n  release:\n", maxsplit=1)[1]
    assert "persist-credentials: false" in release_section, (
        "jobs.release checkout must set `persist-credentials: false`"
    )

    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError:
        yaml = None
    if yaml is not None:
        ci_data = yaml.safe_load(ci_text)
        assert isinstance(ci_data, dict) and "jobs" in ci_data
        release_steps = ci_data["jobs"]["release"]["steps"]
        checkout_steps = [
            step for step in release_steps if str(step.get("uses", "")).startswith("actions/checkout@")
        ]
        assert checkout_steps, "Expected actions/checkout step in jobs.release"
        for step in checkout_steps:
            assert step.get("with", {}).get("persist-credentials") is False
        dependabot_path = REPO_ROOT / ".github" / "dependabot.yml"
        if dependabot_path.is_file():
            dep_data = yaml.safe_load(dependabot_path.read_text(encoding="utf-8"))
            assert isinstance(dep_data, dict) and dep_data.get("version") == 2

