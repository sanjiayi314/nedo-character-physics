# SPDX-License-Identifier: Apache-2.0
"""Build or verify the source-only NeDO Blender extension (Python 3.11+).

Keep the ordinary CPU/CUDA/GPUDock workers and the opt-in native OpenCL entry point. Never ship external dependencies, fixtures, checkpoints, or lookup tables. Changing the inventory requires source review.

    python -B scripts/build_release.py --output-dir dist
    python -B scripts/build_release.py --refresh-opencl-source-manifest
    python -B scripts/build_release.py --verify-archive dist/blender_nedo-0.9.1.zip
    python -B scripts/build_release.py --output-dir dist --blender /path/to/blender
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import tomllib
import zipfile


# Exact, case-sensitive inventories; no globs, suffix-only allowances, untracked
# assets, vendor runtime directories, dynamic Git inventory, or local config.
_ADDON = """
__init__.py amd_opencl_client.py amd_rebind.py api.py bake_exporter.py bake_preset_ops.py bake_presets.py blender_manifest.toml
cloth_controls.py deep_preflight.py exporter.py express_tools.py garment_transfer.py
_amd_budget_sanitize.py amd_broadphase_preflight.py garment_roles.py cloth_proxy.py cloth_proxy_effects.py ring_centerline.py soft_tie_transport.py
gpudock_client.py i18n.py importer.py live_preview.py operators.py properties.py
proxy_collider.py proxy_motion.py safe_npz.py soft_cage_builder.py sparse_transport.py ui.py
normal_transport.py preview_normal_adapter.py preroll.py proxy_preprocess.py
capsule_anatomy.py runtime_bootstrap.py runtime_hardware.py runtime_panel.py runtime_process.py
""".split()
_HYBRID = """
__init__.py baseline.py body_surface_contact.py broadphase_budget.py cage_volume.py cloth_controls.py closeup_metrics.py coords.py cpu_reference.py dynamic_pins.py
hybrid_model.py hybrid_solver.py initial_overlap.py lab_frame_state.py live_protocol.py manifest.py
native_attachment_input.py native_checkpoint.py pc2.py pinch_recovery.py relative_damping.py runner.py
safe_npz.py sanitizer.py skin_transfer.py soft_gravity.py sparse_transport.py stability.py tet_builder.py tissue_field.py
live_assets/NOTICE live_assets/physics_grad.wgsl live_assets/planar_dat.wgsl
live_assets/relative_damping.wgsl live_assets/tet_grad.wgsl live_assets/tiny_nedo_v2.wgsl
live_assets/volume_guard.wgsl
live_assets/tiny_nedo_v2_w32.f32.bin live_assets/tiny_nedo_v2_w32.manifest.json
""".split()
_WORKER = """
__init__.py folder_watcher.py gpudock_bridge.py live_preview_worker.py local_runner.py
opencl_runner.py requirements-extra.txt
""".split()
# Relative to amd_opencl/runtime. Keep this exact, not a git/directory glob.
_OPENCL_RUNTIME_SOURCES = tuple("""
opencl_resident_fp32.py
upstream_source.json
broadphase_port/ordered_broadphase.cl
broadphase_port/resident_catalog_glue.py
broadphase_port/resident_catalog_unzip.cl
cloth_angle_port/atan2_ref221.cl
contact_grad_port/ee_contact_gradient.cl
contact_grad_port/resident_contact_glue.py
contact_grad_port/vt_contact_gradient.cl
dat_pipeline_port/project_boundary.cl
ee_port/ee_dat_active.cl
optimizer_port/optimizer_fp64_silu.cl
optimizer_port/optimizer_layers.cl
optimizer_port/dense/optimizer_dense_221.cl
optimizer_port/graph_pool/optimizer_graph_pool_221.cl
optimizer_port/terminal/legacy_vml_221.cl
optimizer_port/terminal/legacy_vml_tables_221.py
optimizer_port/terminal/optimizer_terminal_221.cl
resident_host/arena.py
resident_host/cage_volume_221.cl
resident_host/body_surface_contact_221.cl
resident_host/nodal_volume_221.cl
resident_host/native_volume.py
resident_host/cloth_elastic.cl
resident_host/features_221.cl
resident_host/free_rms.cl
resident_host/force_amendments.py
resident_host/force_amendments_221.cl
resident_host/ground_221.cl
resident_host/native_dat.py
resident_host/native_epoch.py
resident_host/native_force.py
resident_host/native_ground.py
resident_host/native_optimizer.py
resident_host/solver_bridge.py
resident_host/tet_grad_221.cl
resident_host/vertex_grad_221.cl
stitch_port/ordered_stitch.cl
stitch_port/resident_stitch.py
vt_port/vt_dat_active.cl
""".split())
_OPENCL_RUNTIME = "amd_opencl/runtime/"
_OPENCL_ARCHIVE = "_bundled_runtime/" + _OPENCL_RUNTIME
_OPENCL_MANIFEST = _OPENCL_ARCHIVE + "source_manifest.json"
_SOURCE_GROUPS = {
    "blender_nedo": tuple(_ADDON),
    "nedo_hybrid": tuple(_HYBRID),
    "worker": tuple(_WORKER),
    "amd_opencl/runtime": (*_OPENCL_RUNTIME_SOURCES, "source_manifest.json"),
}
_TOP = {
    "LICENSE": "LICENSE",
    "THIRD_PARTY_NOTICES.md": "THIRD_PARTY_NOTICES.md",
    "pyproject.toml": "_bundled_runtime/pyproject.toml",
}
_MAX_MEMBER_BYTES = 256 * 1024
# The reviewed API catalog grew past 256 KiB. Only this exact source/archive
# mapping receives the bounded allowance; all other members retain 256 KiB.
_MAX_REVIEWED_API_BYTES = 320 * 1024
_MAX_TOTAL_BYTES = 4 * 1024 * 1024
_EXT_ID = "blender_nedo"
_HEX_SHA256 = re.compile(r"[0-9a-f]{64}")
_VERSION = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+")
_SOURCE_TEXT_SUFFIXES = {".py", ".cl", ".wgsl", ".toml", ".txt", ".md", ".json"}
_ALLOWED_BINARY_MEMBERS = frozenset({
    "_bundled_runtime/nedo_hybrid/live_assets/tiny_nedo_v2_w32.f32.bin",
})
_CONTROL_BYTES = re.compile(rb"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_BINARY_MAGIC = (b"MZ\x90", b"\x7fELF", b"PK\x03\x04", b"\x93NUMPY",
                 b"\x1f\x8b", b"\x89PNG", b"\xd0\xcf\x11\xe0",
                 b"\xfe\xed\xfa", b"\xcf\xfa\xed\xfe", b"BLENDER",
                 b"POINTCACHE2", b"glTF", b"BC\xc0\xde", b"\xfa\xde\xca\xda")
# Match actual machine-local absolute paths, not URLs, environment variable
# references, or Blender's relative "//" syntax. Escape depth does not hide
# private Windows paths in JSON, Python or Markdown.
_DRIVE_PATH = re.compile(r"(?i)(?<![\w/])[a-z]:[\\/]+(?P<tail>[^\s\"'<>|:{}\[\]()*?;]+)")
_OTHER_PRIVATE_PATH = re.compile(
    r"(?i)(?:file://(?:[A-Za-z]:|/|[^/\s]+/)"
    r"|(?<![\w/])/(?:home|users|mnt|volumes|private/(?:var|tmp))/(?![<>{}$])[^/\s\"'<>]+"
    r"|(?<![\\\w])(?:\\{2,4})[A-Za-z0-9_.-]+(?:\\{1,4})[A-Za-z0-9_.-]+)"
)
_GENERIC_SYSTEM_PATHS = {"windows", "windows/system32", "windows/syswow64"}
_SCRATCH_REFERENCE = re.compile(r"(?i)\bdot_nedo_(?:resident|release|061)_[a-z0-9_]+")
_INERT_CACHE_DIRS = {"__pycache__", ".pytest_cache"}
_GENERIC_PYTHON_FRAGMENTS = {"\\microsoft\\windowsapps", "\\r\\n"}
# Both hard-coded development paths and embedded data under approved source
# names are errors. This is an inventory/content sanity check, not a reviewer
# for the semantics of arbitrary code deliberately embedded into approved files.


class ReleasePolicyError(ValueError):
    """The source or archive is not eligible for this release."""


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ReleasePolicyError(message)


def _parents(paths) -> set[str]:
    return {
        part.as_posix()
        for name in paths
        for part in PurePosixPath(name).parents
        if part != PurePosixPath(".")
    }


def _regular(path: Path, rel: str, *, directory: bool = False) -> os.stat_result:
    try:
        info = path.lstat()
    except FileNotFoundError as exc:
        raise ReleasePolicyError(f"Required release source missing: {rel}") from exc
    flags = getattr(info, "st_file_attributes", 0)
    reparse = bool(flags & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400))
    _require(not reparse and not stat.S_ISLNK(info.st_mode), f"Linked release source forbidden: {rel}")
    _require(
        (stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode)),
        f"Expected regular release {'directory' if directory else 'file'}: {rel}",
    )
    if not directory:
        _require(info.st_nlink == 1, f"Hardlinked release source forbidden: {rel}")
    return info


def _audit_source_tree(repo: Path, group: str, approved: tuple[str, ...], *, optional: tuple[str, ...] = ()) -> None:
    prefix = PurePosixPath(group)
    for parent in reversed(prefix.parents):
        if parent != PurePosixPath("."):
            _regular(repo / parent, parent.as_posix(), directory=True)
    base = repo / group
    needed = set(approved)
    needed_dirs = _parents(needed | set(optional))

    def walk(current: Path, prefix: str = "") -> None:
        _regular(current, f"{group}/{prefix}".rstrip("/"), directory=True)
        for entry in sorted(current.iterdir(), key=lambda p: p.name):
            rel = prefix + entry.name
            if entry.name in _INERT_CACHE_DIRS:
                _regular(entry, group + "/" + rel, directory=True)
                continue
            if rel in needed_dirs:
                walk(entry, rel + "/")
            elif rel in needed:
                _regular(entry, group + "/" + rel)
                needed.remove(rel)
            elif rel in optional:
                _regular(entry, group + "/" + rel)
            else:
                # Do not inspect unknown file contents, walk a link, or silently
                # overlook unknown source or data under a package directory.
                raise ReleasePolicyError(f"Unapproved release source: {group}/{rel}")

    walk(base)
    _require(not needed, "Required release source missing: " + ", ".join(
        f"{group}/{name}" for name in sorted(needed)
    ))


def _source_text(source: bytes, member: str, *, limit: int = _MAX_MEMBER_BYTES) -> str:
    spelling = PurePosixPath(member)
    _require(
        spelling.name in {"LICENSE", "NOTICE"} or spelling.suffix in _SOURCE_TEXT_SUFFIXES,
        f"Non-source release member: {member}",
    )
    _require(0 < len(source) <= limit, f"Invalid release source size: {member}")
    _require(
        not _CONTROL_BYTES.search(source) and not source.startswith(_BINARY_MAGIC),
        f"Binary data forbidden in release source: {member}",
    )
    try:
        text = source.decode("utf-8-sig", errors="strict")
    except UnicodeDecodeError as exc:
        raise ReleasePolicyError(f"Non-UTF-8 release source: {member}") from exc
    private = next((
        match for match in _OTHER_PRIVATE_PATH.finditer(text)
        if not (
            spelling.suffix == ".py"
            and re.sub(r"\\+", r"\\", match[0]).casefold() in _GENERIC_PYTHON_FRAGMENTS
        )
    ), None)
    if private is None:
        for match in _DRIVE_PATH.finditer(text):
            tail = re.sub(r"[\\/]+", "/", match["tail"]).casefold().rstrip("/")
            if tail not in _GENERIC_SYSTEM_PATHS:
                private = match
                break
    if private is None:
        private = _SCRATCH_REFERENCE.search(text)
    if private:
        line = text.count("\n", 0, private.start()) + 1
        raise ReleasePolicyError(f"Machine-specific path forbidden in release source: {member}:{line}")
    if spelling.suffix == ".py":
        try:
            ast.parse(text, filename=member)
        except (SyntaxError, ValueError) as exc:
            raise ReleasePolicyError(f"Invalid Python release source: {member}") from exc
    return text


def _read_source(repo: Path, rel: str, archive_path: str) -> bytes:
    for parent in reversed(PurePosixPath(rel).parents):
        if parent != PurePosixPath("."):
            _regular(repo / parent, parent.as_posix(), directory=True)
    path = repo / rel
    info = _regular(path, rel)
    limit = (_MAX_REVIEWED_API_BYTES if (rel, archive_path) ==
             ("blender_nedo/api.py", "api.py") else _MAX_MEMBER_BYTES)
    _require(0 < info.st_size <= limit, f"Invalid release source size: {rel}")
    # Size capped independently of the stat, including across a concurrent edit.
    with path.open("rb") as fp:
        source = fp.read(limit + 1)
    if archive_path in _ALLOWED_BINARY_MEMBERS:
        _require(0 < len(source) <= _MAX_MEMBER_BYTES, f"Invalid release asset size: {archive_path}")
        _require(not source.startswith(_BINARY_MAGIC), f"Disguised binary forbidden in release asset: {archive_path}")
    else:
        _source_text(source, archive_path, limit=limit)
    return source


def _load_source_members(repo: Path) -> dict[str, bytes]:
    files = dict(_TOP)
    for group, names in _SOURCE_GROUPS.items():
        _audit_source_tree(repo, group, names)
        for name in names:
            rel = group + "/" + name
            files[rel] = name if group == "blender_nedo" else "_bundled_runtime/" + rel
    _require(len(set(f.casefold() for f in files.values())) == len(files), "Archive path collision")
    output = {archive: _read_source(repo, source, archive) for source, archive in files.items()}
    _require(output["safe_npz.py"] == output["_bundled_runtime/nedo_hybrid/safe_npz.py"], "Standalone and runtime safe NPZ implementation differ")
    # Bound content, not checkout line endings (as the manifest hashes do), so
    # a CRLF Windows checkout and the LF CI checkout reach the same verdict.
    total = sum(len(data if name in _ALLOWED_BINARY_MEMBERS else data.replace(b"\r\n", b"\n"))
                for name, data in output.items())
    _require(total <= _MAX_TOTAL_BYTES, "Release source exceeds ceiling")
    return output


def _unique_json_object(pairs: list) -> dict:
    value = {}
    for key, field in pairs:
        _require(key not in value, "Duplicate key in OpenCL source manifest")
        value[key] = field
    return value


def _sha256_lf(source: bytes) -> str:
    return hashlib.sha256(source.replace(b"\r\n", b"\n")).hexdigest()


def opencl_source_manifest(repo_root: Path) -> dict[str, object]:
    """Build the deterministic digest map for explicitly reviewed native sources."""
    repo = Path(repo_root).resolve()
    files = {name: _sha256_lf(_read_source(repo, _OPENCL_RUNTIME + name, _OPENCL_ARCHIVE + name))
             for name in sorted(_OPENCL_RUNTIME_SOURCES)}
    return {"schema": "nedo-opencl-runtime-sources-1", "files": files}


def refresh_opencl_source_manifest(repo_root: Path) -> Path:
    """Explicit maintainer action; ordinary builds never regenerate identity."""
    repo = Path(repo_root).resolve()
    _audit_source_tree(repo, "amd_opencl/runtime", _OPENCL_RUNTIME_SOURCES, optional=("source_manifest.json",))
    manifest = repo / _OPENCL_RUNTIME / "source_manifest.json"
    raw = (json.dumps(opencl_source_manifest(repo), sort_keys=True, indent=2) + "\n").encode("utf-8")
    if manifest.is_file() and manifest.stat().st_size == len(raw) and manifest.read_bytes() == raw:
        return manifest
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(prefix=".source_manifest.", suffix=".tmp",
                                         dir=manifest.parent, delete=False) as fp:
            tmp_path = Path(fp.name)
            fp.write(raw)
        os.replace(tmp_path, manifest)
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()
    return manifest

def _opencl_provenance(members: dict[str, bytes]) -> None:
    """Bind every allowlisted native source to its manifest without executing it."""
    manifest = json.loads(members[_OPENCL_MANIFEST].decode("utf-8-sig"),
                          object_pairs_hook=_unique_json_object)
    _require(isinstance(manifest, dict) and set(manifest) == {"schema", "files"}
             and manifest.get("schema") == "nedo-opencl-runtime-sources-1",
             "Unknown OpenCL source manifest")
    pin = manifest["files"]
    _require(isinstance(pin, dict) and set(pin) == set(_OPENCL_RUNTIME_SOURCES),
             "OpenCL source manifest does not cover the exact reviewed closure")
    for name in sorted(pin):
        _require(isinstance(pin[name], str) and bool(_HEX_SHA256.fullmatch(pin[name]))
                 and _sha256_lf(members[_OPENCL_ARCHIVE + name]) == pin[name],
                 f"OpenCL source does not match reviewed manifest: {name}")


def _manifest_meta(members: dict[str, bytes]) -> tuple[str, str]:
    manifest = tomllib.loads(members["blender_manifest.toml"].decode("utf-8-sig"))
    project = tomllib.loads(members["_bundled_runtime/pyproject.toml"].decode("utf-8-sig"))
    ext_id = manifest.get("id")
    version = manifest.get("version")
    _require(ext_id == _EXT_ID, "Unexpected Blender extension id")
    _require(isinstance(version, str) and bool(_VERSION.fullmatch(version)), "Invalid release version")
    _require(project.get("project", {}).get("version") == version, "Manifest and worker version differ")
    _require("wheels" not in manifest, "The source-only extension must not reference wheels")
    return ext_id, version


def _resolve_blender_executable(cli_blender: str) -> str:
    raw = (cli_blender or os.environ.get("BLENDER_BIN", "")).strip()
    if not raw:
        return ""
    path = Path(raw)
    if path.is_file():
        return str(path.resolve())
    lookup = shutil.which(raw)
    if lookup:
        return str(Path(lookup).resolve())
    raise FileNotFoundError("Specified Blender executable not found")


def _build_zip_pure_python(members: dict[str, bytes], output_zip: Path) -> None:
    with zipfile.ZipFile(output_zip, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zipped:
        for name, content in sorted(members.items()):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = (stat.S_IFREG | 0o644) << 16
            zipped.writestr(info, content, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)


def _build_zip_with_blender(blender_exe: str, stage_addon: Path, output_zip: Path) -> None:
    args = [blender_exe, "--command", "extension"]
    subprocess.run([*args, "validate", str(stage_addon)], check=True)
    subprocess.run([*args, "build", "--source-dir", str(stage_addon),
                    "--output-filepath", str(output_zip)], check=True)
    subprocess.run([*args, "validate", str(output_zip)], check=True)


def _verify_archive(output_zip: Path, expected: dict[str, bytes]) -> tuple[int, int]:
    """Verify canonical inventory, sizes and actual uncompressed bytes."""
    required_dirs = _parents(expected)
    found: set[str] = set()
    seen: set[str] = set()
    with zipfile.ZipFile(output_zip, "r") as zipf:
        for entry in zipf.infolist():
            name = entry.filename
            clean = name[:-1] if entry.is_dir() else name
            _require(
                name == entry.orig_filename and bool(clean)
                and all(p and p not in (".", "..") for p in clean.split("/"))
                and "\\" not in clean and ":" not in clean,
                "Invalid release archive path",
            )
            key = clean.casefold()
            _require(key not in seen, f"Duplicate/colliding release archive member: {name!r}")
            seen.add(key)
            mode = stat.S_IFMT(entry.external_attr >> 16)
            _require(
                not stat.S_ISLNK(mode) and not entry.flag_bits & 1,
                f"Linked/encrypted release archive member forbidden: {name!r}",
            )
            if entry.is_dir():
                _require(
                    clean in required_dirs and entry.file_size == 0 and mode in (0, stat.S_IFDIR),
                    f"Unapproved release archive directory: {name!r}",
                )
                continue
            _require(name in expected, f"Unapproved release archive member: {name!r}")
            _require(mode in (0, stat.S_IFREG), f"Irregular release archive member: {name!r}")
            _require(entry.file_size == len(expected[name]), f"Archive source size differs: {name}")
            found.add(name)
        _require(found == expected.keys(), "Archive missing source: " + ", ".join(sorted(expected.keys() - found)))
        for name in sorted(found):
            _require(zipf.read(name) == expected[name], f"Archive source bytes differ: {name}")
    return len(found), sum(name.startswith("_bundled_runtime/") for name in found)


def _summary(output_zip: Path, version: str, total: int, bundled: int, method: str) -> dict[str, object]:
    size_bytes = output_zip.stat().st_size
    with output_zip.open("rb") as fp:
        digest = hashlib.file_digest(fp, "sha256").hexdigest()
    print(
        f"[build_release] {output_zip} ({size_bytes:,} bytes, {total} allowlisted source files, "
        f"{bundled} bundled runtime files, method={method}, sha256={digest})",
        flush=True,
    )
    return {
        "zip_path": str(output_zip),
        "version": version,
        "size_bytes": size_bytes,
        "sha256": digest,
        "total_files": total,
        "addon_files": len(_ADDON),
        "bundled_files": bundled,
        "method": method,
        "native_opencl_source_files": len(_OPENCL_RUNTIME_SOURCES),
    }


def verify_release(repo_root: Path, archive: Path) -> dict[str, object]:
    """Check an existing ZIP against the exact checked source without extracting it."""
    sources = _load_source_members(Path(repo_root).resolve())
    _opencl_provenance(sources)
    _, version = _manifest_meta(sources)
    archive = Path(archive).resolve()
    total, bundled = _verify_archive(archive, sources)
    return _summary(archive, version, total, bundled, "verify_only")


def build_release(repo_root: Path, output_dir: Path, *, blender_exe: str = "") -> dict[str, object]:
    """Build a verified archive, then atomically replace only the requested output."""
    sources = _load_source_members(Path(repo_root).resolve())
    _opencl_provenance(sources)
    ext_id, version = _manifest_meta(sources)
    resolved_blender = _resolve_blender_executable(blender_exe)
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    output_zip = out_dir / f"{ext_id}-{version}.zip"
    with tempfile.TemporaryDirectory(prefix=".nedo_release_", dir=out_dir) as temp:
        temp = Path(temp)
        candidate = temp / output_zip.name
        if resolved_blender:
            stage = temp / ext_id
            for name, source in sources.items():
                fp = stage / name
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_bytes(source)
            _build_zip_with_blender(resolved_blender, stage, candidate)
            method = "blender_cli"
        else:
            _build_zip_pure_python(sources, candidate)
            method = "zipfile"
        total, bundled = _verify_archive(candidate, sources)
        os.replace(candidate, output_zip)
    return _summary(output_zip, version, total, bundled, method)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--output-dir", type=Path, default=Path("dist"),
                        help="Destination directory for the source-only Blender extension (default: dist).")
    action.add_argument("--verify-archive", type=Path, metavar="ZIP",
                        help="Verify a ZIP against the exact checked source without running Blender.")
    action.add_argument("--refresh-opencl-source-manifest", action="store_true",
                        help="Refresh the checked exact native source digest map (maintainer only).")
    parser.add_argument("--blender", default="",
                        help="Optional Blender 4.2+/5.x extension CLI (or set BLENDER_BIN).")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parent.parent,
                        help="Path to the release source tree (auto-detected by default).")
    args = parser.parse_args(argv)
    if (args.verify_archive or args.refresh_opencl_source_manifest) and args.blender:
        parser.error("An offline verification or manifest refresh cannot be combined with --blender")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.verify_archive:
            verify_release(args.repo_root, args.verify_archive)
        elif args.refresh_opencl_source_manifest:
            path = refresh_opencl_source_manifest(args.repo_root)
            print(f"[build_release] Reviewed native source manifest: {path}", flush=True)
        else:
            build_release(args.repo_root, args.output_dir, blender_exe=args.blender)
    except Exception as exc:
        print(f"[build_release] ERROR: {exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
