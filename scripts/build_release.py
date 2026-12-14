# SPDX-License-Identifier: Apache-2.0
"""Self-contained single-zip release packager for the `blender_nedo` Blender Extension.

Builds a standalone `dist/blender_nedo-<version>.zip` that bundles a clean whitelist copy
of `nedo_hybrid/`, `worker/`, and `pyproject.toml` inside `_bundled_runtime/` so users
can install the GitHub Release zip directly into Blender 4.2+ / 5.x without cloning the
repository.

Usage:
    python scripts/build_release.py --output-dir dist
    python scripts/build_release.py --output-dir dist --blender /path/to/blender
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import tomllib
import zipfile

_EXCLUDED_DIR_NAMES = frozenset(
    {
        "__pycache__",
        ".pytest_cache",
        "_bundled_runtime",
        ".git",
        ".vscode",
        ".idea",
    }
)
_EXCLUDED_FILE_NAMES = frozenset({".DS_Store", "Thumbs.db"})
_EXCLUDED_SUFFIXES = frozenset({".pyc", ".pyo", ".pyd"})

_RUNTIME_WHITELIST_DIRS = ("nedo_hybrid", "worker")
_RUNTIME_WHITELIST_FILES = ("pyproject.toml",)

_REQUIRED_ARCHIVE_MEMBERS = (
    "blender_manifest.toml",
    "__init__.py",
    "deep_preflight.py",
    "garment_transfer.py",
    "_bundled_runtime/worker/gpudock_bridge.py",
    "_bundled_runtime/worker/local_runner.py",
    "_bundled_runtime/worker/folder_watcher.py",
    "_bundled_runtime/worker/requirements-extra.txt",
    "_bundled_runtime/nedo_hybrid/runner.py",
    "_bundled_runtime/nedo_hybrid/soft_gravity.py",
    "_bundled_runtime/pyproject.toml",
)


def _should_skip_path(rel_path: Path) -> bool:
    if any(part in _EXCLUDED_DIR_NAMES for part in rel_path.parts):
        return True
    if rel_path.name in _EXCLUDED_FILE_NAMES:
        return True
    if rel_path.suffix.lower() in _EXCLUDED_SUFFIXES:
        return True
    return False


def _copy_clean_tree(src_dir: Path, dst_dir: Path) -> int:
    """Copy files from `src_dir` to `dst_dir`, strictly excluding caches and OS junk."""
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Expected source directory not found: {src_dir}")
    copied = 0
    for item in sorted(src_dir.rglob("*")):
        if not item.is_file():
            continue
        rel = item.relative_to(src_dir)
        if _should_skip_path(rel):
            continue
        target = dst_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item, target)
        copied += 1
    return copied


def _load_manifest_meta(manifest_path: Path) -> tuple[str, str]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing blender_manifest.toml: {manifest_path}")
    with open(manifest_path, "rb") as handle:
        data = tomllib.load(handle)
    ext_id = str(data.get("id") or "").strip()
    version = str(data.get("version") or "").strip()
    if not ext_id or not version:
        raise ValueError(f"Invalid id/version in {manifest_path}: id={ext_id!r}, version={version!r}")
    return ext_id, version


def _resolve_blender_executable(cli_blender: str) -> str:
    raw = (cli_blender or os.environ.get("BLENDER_BIN", "")).strip()
    if not raw:
        return ""
    cand = Path(raw)
    if cand.is_file():
        return str(cand.resolve())
    found = shutil.which(raw)
    if found:
        return str(Path(found).resolve())
    raise FileNotFoundError(f"Specified Blender executable not found: {raw!r}")


def _build_zip_pure_python(stage_addon_dir: Path, output_zip: Path) -> int:
    """Create a Blender-Extension-spec-compliant zip with forward-slash relative paths."""
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = output_zip.with_suffix(".zip.tmp")
    file_count = 0
    try:
        with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
            for item in sorted(stage_addon_dir.rglob("*")):
                if not item.is_file():
                    continue
                rel = item.relative_to(stage_addon_dir)
                if any(part == "__pycache__" for part in rel.parts):
                    continue
                if item.name in _EXCLUDED_FILE_NAMES or item.suffix.lower() in _EXCLUDED_SUFFIXES:
                    continue
                arcname = rel.as_posix()
                zf.write(item, arcname=arcname)
                file_count += 1
        os.replace(tmp_zip, output_zip)
    except Exception:
        if tmp_zip.exists():
            try:
                tmp_zip.unlink()
            except OSError:
                pass
        raise
    return file_count


def _build_zip_with_blender(blender_exe: str, stage_addon_dir: Path, output_zip: Path) -> None:
    """Validate and build the extension zip using Blender's official extension CLI."""
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    if output_zip.exists():
        output_zip.unlink()

    validate_src_cmd = [
        blender_exe,
        "--command",
        "extension",
        "validate",
        str(stage_addon_dir),
    ]
    print(f"[build_release] Validating source tree via Blender: {' '.join(validate_src_cmd)}", flush=True)
    subprocess.run(validate_src_cmd, check=True)

    build_cmd = [
        blender_exe,
        "--command",
        "extension",
        "build",
        "--source-dir",
        str(stage_addon_dir),
        "--output-filepath",
        str(output_zip),
    ]
    print(f"[build_release] Building extension zip via Blender: {' '.join(build_cmd)}", flush=True)
    subprocess.run(build_cmd, check=True)

    validate_zip_cmd = [
        blender_exe,
        "--command",
        "extension",
        "validate",
        str(output_zip),
    ]
    print(f"[build_release] Validating built zip via Blender: {' '.join(validate_zip_cmd)}", flush=True)
    subprocess.run(validate_zip_cmd, check=True)


def _verify_archive(output_zip: Path) -> tuple[int, int]:
    """Verify archive integrity, required bundled runtime entries, and zero cache/backslash leaks."""
    if not output_zip.is_file():
        raise FileNotFoundError(f"Expected output zip was not created: {output_zip}")

    with zipfile.ZipFile(output_zip, "r") as zf:
        bad_member = zf.testzip()
        if bad_member is not None:
            raise RuntimeError(f"Corrupt zip member detected: {bad_member}")
        names = [info.filename for info in zf.infolist() if not info.is_dir()]

    name_set = set(names)
    for req in _REQUIRED_ARCHIVE_MEMBERS:
        if req not in name_set:
            raise RuntimeError(f"Built zip missing required member: {req}")

    for member in names:
        if "\\" in member:
            raise RuntimeError(f"Archive member uses non-POSIX backslash path: {member!r}")
        parts = member.split("/")
        if "__pycache__" in parts or member.endswith((".pyc", ".pyo", ".DS_Store", "Thumbs.db")):
            raise RuntimeError(f"Forbidden cache/OS file leaked into archive: {member!r}")

    bundled_count = sum(1 for m in names if m.startswith("_bundled_runtime/"))
    return len(names), bundled_count


def build_release(
    repo_root: Path,
    output_dir: Path,
    *,
    blender_exe: str = "",
) -> dict[str, object]:
    """Stage `blender_nedo/` + `_bundled_runtime/` and emit `<output_dir>/blender_nedo-<ver>.zip`."""
    repo = Path(repo_root).resolve()
    addon_src = repo / "blender_nedo"
    ext_id, version = _load_manifest_meta(addon_src / "blender_manifest.toml")
    out_dir = Path(output_dir).resolve()
    output_zip = out_dir / f"{ext_id}-{version}.zip"
    resolved_blender = _resolve_blender_executable(blender_exe)

    with tempfile.TemporaryDirectory(prefix="nedo_release_stage_") as stage_str:
        stage_addon = Path(stage_str) / ext_id
        stage_addon.mkdir(parents=True, exist_ok=True)

        addon_files = _copy_clean_tree(addon_src, stage_addon)

        runtime_dst = stage_addon / "_bundled_runtime"
        runtime_dst.mkdir(parents=True, exist_ok=True)
        runtime_files = 0
        for rel_dir in _RUNTIME_WHITELIST_DIRS:
            runtime_files += _copy_clean_tree(repo / rel_dir, runtime_dst / rel_dir)
        for rel_file in _RUNTIME_WHITELIST_FILES:
            src_fp = repo / rel_file
            if not src_fp.is_file():
                raise FileNotFoundError(f"Required runtime whitelist file missing: {src_fp}")
            shutil.copy2(src_fp, runtime_dst / rel_file)
            runtime_files += 1

        if resolved_blender:
            _build_zip_with_blender(resolved_blender, stage_addon, output_zip)
            build_method = "blender_cli"
        else:
            _build_zip_pure_python(stage_addon, output_zip)
            build_method = "zipfile"

    total_files, bundled_files = _verify_archive(output_zip)
    size_bytes = int(output_zip.stat().st_size)

    print(
        f"[build_release] Built {output_zip} "
        f"({size_bytes:,} bytes, {total_files} files total, "
        f"{bundled_files} bundled runtime files, method={build_method})",
        flush=True,
    )
    return {
        "zip_path": str(output_zip),
        "version": version,
        "size_bytes": size_bytes,
        "total_files": total_files,
        "addon_files": addon_files,
        "bundled_files": bundled_files,
        "method": build_method,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python scripts/build_release.py",
        description="Build self-contained blender_nedo-<version>.zip extension release.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("dist"),
        help="Destination directory for blender_nedo-<version>.zip (default: dist).",
    )
    parser.add_argument(
        "--blender",
        type=str,
        default="",
        help=(
            "Optional path to Blender 4.2+/5.x executable to run official "
            "'extension validate' & 'extension build' (also honors BLENDER_BIN env var)."
        ),
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Path to nedo-character-physics repository root (auto-detected by default).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        build_release(
            repo_root=args.repo_root,
            output_dir=args.output_dir,
            blender_exe=str(args.blender or ""),
        )
        return 0
    except Exception as exc:
        print(f"[build_release] ERROR: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
