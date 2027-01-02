# SPDX-License-Identifier: Apache-2.0
"""User-private cache and fallback directory resolution with defense-in-depth validation."""

from __future__ import annotations

import atexit
import os
from pathlib import Path
import shutil
import stat
import tempfile
import threading

_APP_CACHE_DIR_NAME = "nedo_character_physics"
_SESSION_PREFIX = "nedo_session_"
_REPARSE_FLAG = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)

_SESSION_LOCK = threading.Lock()
_SESSION_FALLBACK_ROOT: Path | None = None
_ATEXIT_REGISTERED = False


def _validate_private_dir(path: Path) -> Path:
    """Verify via lstat that ``path`` is a real, user-owned, 0o700 writable directory."""
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise PermissionError(f"Refusing symlink or non-directory private cache path: {path}")
    if os.name == "nt" and (getattr(st, "st_file_attributes", 0) & _REPARSE_FLAG):
        raise PermissionError(f"Refusing reparse-point private cache path: {path}")
    if os.name != "nt":
        uid = os.getuid()
        if st.st_uid != uid:
            raise PermissionError(
                f"Refusing private cache directory not owned by current user (uid={uid}): {path}"
            )
        if stat.S_IMODE(st.st_mode) != 0o700:
            os.chmod(path, 0o700)
            st2 = os.lstat(path)
            if (
                stat.S_ISLNK(st2.st_mode)
                or not stat.S_ISDIR(st2.st_mode)
                or st2.st_uid != uid
                or stat.S_IMODE(st2.st_mode) != 0o700
            ):
                raise PermissionError(
                    f"Private cache directory failed post-chmod 0o700 verification: {path}"
                )
    if not os.access(path, os.R_OK | os.W_OK | os.X_OK):
        raise PermissionError(f"Private cache directory is not accessible/writable: {path}")
    return path


def _ensure_private_dir(path: Path, *, create_parents: bool = False) -> Path:
    """Create ``path`` with 0o700 permissions if absent and verify ownership/mode."""
    if create_parents:
        path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.mkdir(path, 0o700)
    except FileExistsError:
        pass
    return _validate_private_dir(path)


def _candidate_private_roots() -> list[Path]:
    """Return ordered user-private root directory candidates for the current platform."""
    raw_candidates: list[Path] = []
    if os.name == "nt":
        local_app = (os.environ.get("LOCALAPPDATA") or "").strip()
        if local_app:
            p = Path(local_app)
            if p.is_absolute():
                raw_candidates.append(p / _APP_CACHE_DIR_NAME)
        try:
            home = Path.home()
            if home.is_absolute():
                raw_candidates.append(home / "AppData" / "Local" / _APP_CACHE_DIR_NAME)
        except (RuntimeError, OSError):
            pass
    else:
        xdg = (os.environ.get("XDG_CACHE_HOME") or "").strip()
        if xdg:
            p = Path(xdg)
            if p.is_absolute():
                raw_candidates.append(p / _APP_CACHE_DIR_NAME)
        try:
            home = Path.home()
            if home.is_absolute():
                raw_candidates.append(home / ".cache" / _APP_CACHE_DIR_NAME)
        except (RuntimeError, OSError):
            pass

    deduped: list[Path] = []
    seen: set[str] = set()
    for cand in raw_candidates:
        key = str(cand)
        if key not in seen:
            seen.add(key)
            deduped.append(cand)
    return deduped


def _get_or_create_session_fallback_root() -> Path:
    """Return a process-cached randomized 0o700 fallback root under temp."""
    global _SESSION_FALLBACK_ROOT, _ATEXIT_REGISTERED
    with _SESSION_LOCK:
        if _SESSION_FALLBACK_ROOT is not None:
            try:
                return _validate_private_dir(_SESSION_FALLBACK_ROOT)
            except OSError:
                _SESSION_FALLBACK_ROOT = None
        root = Path(tempfile.mkdtemp(prefix=_SESSION_PREFIX))
        _validate_private_dir(root)
        _SESSION_FALLBACK_ROOT = root
        if not _ATEXIT_REGISTERED:
            atexit.register(cleanup_session_fallback_dir)
            _ATEXIT_REGISTERED = True
        return root


def cleanup_session_fallback_dir() -> None:
    """Remove the process-scoped randomized fallback root if one was created."""
    global _SESSION_FALLBACK_ROOT
    with _SESSION_LOCK:
        root = _SESSION_FALLBACK_ROOT
        _SESSION_FALLBACK_ROOT = None
    if root is None:
        return
    try:
        st = os.lstat(root)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            return
        if os.name == "nt" and (getattr(st, "st_file_attributes", 0) & _REPARSE_FLAG):
            return
        if os.name != "nt" and st.st_uid != os.getuid():
            return
        shutil.rmtree(root, ignore_errors=True)
    except OSError:
        pass


def _split_relative_parts(parts: tuple[str, ...]) -> list[str]:
    segments: list[str] = []
    for raw in parts:
        text = str(raw or "").strip()
        if not text:
            continue
        if ":" in text or text.startswith(("/", "\\")):
            raise ValueError(f"Unsafe relative cache path segment: {raw!r}")
        for seg in text.replace("\\", "/").split("/"):
            if not seg:
                continue
            if seg in (".", ".."):
                raise ValueError(f"Unsafe relative cache path segment: {raw!r}")
            segments.append(seg)
    return segments


def _ensure_dir_chain(root: Path, segments: list[str], *, create_root_parents: bool) -> Path:
    cur = _ensure_private_dir(root, create_parents=create_root_parents)
    for seg in segments:
        cur = _ensure_private_dir(cur / seg, create_parents=False)
    return cur


def resolve_private_root() -> Path:
    """Resolve and validate the user-private cache root (or session mkdtemp fallback)."""
    for cand in _candidate_private_roots():
        try:
            return _ensure_private_dir(cand, create_parents=True)
        except OSError:
            continue
    return _get_or_create_session_fallback_root()


def resolve_private_subdir(*parts: str) -> Path:
    """Resolve, create (0o700), and validate a subdirectory under the user-private cache root."""
    segments = _split_relative_parts(parts)
    for cand in _candidate_private_roots():
        try:
            return _ensure_dir_chain(cand, segments, create_root_parents=True)
        except OSError:
            continue
    session_root = _get_or_create_session_fallback_root()
    return _ensure_dir_chain(session_root, segments, create_root_parents=False)
