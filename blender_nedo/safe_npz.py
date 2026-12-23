# SPDX-License-Identifier: Apache-2.0
"""Safe ``.npz`` loader wrapper for ``blender_nedo``.

Re-exports ``nedo_hybrid.safe_npz`` when the runtime package is importable, and
falls back to an identical pure-stdlib + NumPy implementation so ``blender_nedo``
remains fully self-contained inside Blender when ``nedo_hybrid`` is not on
``sys.path``.
"""

from __future__ import annotations

try:
    from nedo_hybrid.safe_npz import (
        DEFAULT_JOB_MAX_BYTES,
        DEFAULT_JOB_MAX_MEMBERS,
        DEFAULT_LIVE_MODEL_MAX_MEMBERS,
        DEFAULT_MAX_HEADER_SIZE,
        DEFAULT_MAX_META_JSON_BYTES,
        SafeNpzArchive,
        open_safe_npz,
        validate_npz_archive,
        validate_relative_member_name,
    )
except ImportError:
    import math
    import os
    from pathlib import Path, PurePosixPath, PureWindowsPath
    import stat
    from typing import Any, Mapping
    import zipfile
    import zlib

    import numpy as np

    DEFAULT_MAX_HEADER_SIZE: int = 4096
    DEFAULT_MAX_META_JSON_BYTES: int = 4 * 1024 * 1024
    DEFAULT_LIVE_MODEL_MAX_MEMBERS: int = 512
    DEFAULT_JOB_MAX_MEMBERS: int = 1024
    DEFAULT_JOB_MAX_BYTES: int = 2_000_000_000

    _ALLOWED_COMPRESS_TYPES: frozenset[int] = frozenset(
        {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}
    )
    _READ_CHUNK_BYTES: int = 64 * 1024

    def _require_positive_int(value: int, name: str) -> int:
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
        return value

    def validate_relative_member_name(name: str) -> PurePosixPath:
        """Validate that a ZIP/NPZ member name is strictly relative with no traversal."""
        if not isinstance(name, str) or not name or "\x00" in name:
            raise ValueError(f"Invalid NPZ member filename: {name!r}")
        if "\\" in name:
            raise ValueError(f"Backslashes not permitted in NPZ member filename: {name!r}")
        if name.startswith("/") or name.startswith("~") or name.endswith("/"):
            raise ValueError(f"Unsafe NPZ member filename: {name!r}")

        win_path = PureWindowsPath(name)
        if win_path.is_absolute() or win_path.drive or win_path.root:
            raise ValueError(
                f"Absolute or drive-qualified NPZ member path not permitted: {name!r}"
            )

        posix = PurePosixPath(name)
        if posix.is_absolute() or not posix.parts:
            raise ValueError(f"Invalid relative NPZ member path: {name!r}")

        for part in posix.parts:
            if part in {"", ".", ".."} or ":" in part:
                raise ValueError(
                    f"Unsafe path component {part!r} in NPZ member filename {name!r}"
                )

        return posix

    def _normalize_max_member_bytes(
        max_member_bytes: int | Mapping[str, int] | None,
    ) -> tuple[int | None, dict[str, int]]:
        if max_member_bytes is None:
            return None, {}
        if isinstance(max_member_bytes, int) and not isinstance(max_member_bytes, bool):
            return _require_positive_int(max_member_bytes, "max_member_bytes"), {}
        if isinstance(max_member_bytes, Mapping):
            per_key: dict[str, int] = {}
            for raw_key, raw_limit in max_member_bytes.items():
                if not isinstance(raw_key, str) or not raw_key:
                    raise ValueError(f"Invalid max_member_bytes key: {raw_key!r}")
                limit = _require_positive_int(raw_limit, f"max_member_bytes[{raw_key!r}]")
                norm_key = raw_key[:-4] if raw_key.endswith(".npy") else raw_key
                per_key[norm_key] = limit
            return None, per_key
        raise ValueError(
            f"max_member_bytes must be None, int, or Mapping[str, int], got {type(max_member_bytes).__name__}"
        )

    def validate_npz_archive(
        path: str | os.PathLike[str],
        *,
        max_compressed_bytes: int,
        max_uncompressed_bytes: int,
        max_members: int,
        max_member_bytes: int | Mapping[str, int] | None = None,
    ) -> dict[str, int]:
        """Pre-screen an ``.npz`` ZIP directory before any decompression occurs."""
        max_comp = _require_positive_int(max_compressed_bytes, "max_compressed_bytes")
        max_uncomp = _require_positive_int(max_uncompressed_bytes, "max_uncompressed_bytes")
        max_mem = _require_positive_int(max_members, "max_members")
        global_member_cap, per_key_caps = _normalize_max_member_bytes(max_member_bytes)

        in_path = Path(path)
        if not in_path.is_file():
            raise FileNotFoundError(f"NPZ file not found: {in_path}")

        compressed_size = int(in_path.stat().st_size)
        if compressed_size <= 0 or compressed_size > max_comp:
            raise ValueError(
                f"NPZ compressed size {compressed_size} bytes outside valid bounds "
                f"(0, {max_comp}] (max_bytes={max_comp}): {in_path}"
            )

        declared_sizes: dict[str, int] = {}
        seen_names: set[str] = set()
        total_uncompressed = 0

        try:
            with zipfile.ZipFile(in_path, "r") as zf:
                infos = zf.infolist()
                if not infos:
                    raise ValueError(f"NPZ archive is empty: {in_path}")
                if len(infos) > max_mem:
                    raise ValueError(
                        f"NPZ archive has {len(infos)} members, exceeding max_members={max_mem}: {in_path}"
                    )

                for info in infos:
                    name = info.filename
                    validate_relative_member_name(name)
                    if not name.endswith(".npy"):
                        raise ValueError(f"Unexpected non-.npy archive member: {name!r}")
                    if name in seen_names:
                        raise ValueError(f"Duplicate NPZ archive member: {name!r}")
                    seen_names.add(name)

                    if info.flag_bits & 1:
                        raise ValueError(f"Encrypted NPZ archive member is forbidden: {name!r}")
                    if info.compress_type not in _ALLOWED_COMPRESS_TYPES:
                        raise ValueError(
                            f"Unsupported ZIP compression type {info.compress_type} for member {name!r}"
                        )
                    mode = stat.S_IFMT(info.external_attr >> 16)
                    if mode not in (0, stat.S_IFREG):
                        raise ValueError(
                            f"Non-regular file attribute (0o{mode:o}) in NPZ member {name!r}"
                        )

                    member_size = int(info.file_size)
                    if member_size < 0:
                        raise ValueError(f"Negative declared file_size for NPZ member {name!r}")

                    key = name[:-4]
                    member_cap = per_key_caps.get(key, global_member_cap)
                    if member_cap is not None and member_size > member_cap:
                        raise ValueError(
                            f"NPZ member {name!r} declared size {member_size} bytes exceeds "
                            f"max_member_bytes={member_cap}: {in_path}"
                        )

                    total_uncompressed += member_size
                    if total_uncompressed > max_uncomp:
                        raise ValueError(
                            f"Uncompressed NPZ payload ({total_uncompressed} bytes) exceeds "
                            f"max_uncompressed_bytes={max_uncomp} (max_bytes={max_uncomp}): {in_path}"
                        )

                    declared_sizes[key] = member_size
        except zipfile.BadZipFile as exc:
            raise ValueError(f"Invalid NPZ/ZIP archive {in_path}: {exc}") from exc

        return declared_sizes

    class _ByteBudget:
        __slots__ = ("max_total", "total_read")

        def __init__(self, max_total: int) -> None:
            self.max_total = int(max_total)
            self.total_read = 0

        @property
        def remaining(self) -> int:
            return max(0, self.max_total - self.total_read)

        def consume(self, nbytes: int, member_name: str) -> None:
            self.total_read += nbytes
            if self.total_read > self.max_total:
                raise ValueError(
                    f"Decompressed NPZ bytes ({self.total_read}) exceed "
                    f"max_uncompressed_bytes={self.max_total} while reading {member_name!r}"
                )

    class _BoundedZipMemberStream:
        def __init__(
            self,
            raw: Any,
            *,
            member_limit: int,
            budget: _ByteBudget,
            member_name: str,
        ) -> None:
            self._raw = raw
            self._member_limit = int(member_limit)
            self._budget = budget
            self._member_name = member_name
            self._bytes_read = 0

        def _read_bounded_chunk(self, max_bytes: int) -> bytes:
            rem_member = self._member_limit - self._bytes_read
            rem_total = self._budget.max_total - self._budget.total_read
            allowed = min(rem_member, rem_total) + 1
            if allowed <= 0:
                raise ValueError(
                    f"NPZ member {self._member_name!r} exceeded decompressed byte budget"
                )
            to_read = min(max_bytes, allowed)
            data = self._raw.read(to_read)
            if not data:
                return b""
            n = len(data)
            self._bytes_read += n
            if self._bytes_read > self._member_limit:
                raise ValueError(
                    f"Actual decompressed bytes ({self._bytes_read}) for NPZ member "
                    f"{self._member_name!r} exceed declared file_size={self._member_limit}"
                )
            self._budget.consume(n, self._member_name)
            return data

        def read(self, size: int = -1) -> bytes:
            if size == 0:
                return b""
            if size is not None and size > 0:
                return self._read_bounded_chunk(int(size))
            chunks: list[bytes] = []
            while True:
                chunk = self._read_bounded_chunk(_READ_CHUNK_BYTES)
                if not chunk:
                    break
                chunks.append(chunk)
            return b"".join(chunks)

    class _RecordingStream:
        def __init__(self, inner: _BoundedZipMemberStream, max_record_bytes: int) -> None:
            self._inner = inner
            self._max_record_bytes = int(max_record_bytes)
            self.recorded = bytearray()

        def read(self, size: int = -1) -> bytes:
            if size == 0:
                return b""
            rem = self._max_record_bytes - len(self.recorded)
            if rem <= 0:
                raise ValueError("NPY header exceeds maximum allowed header size")
            req = rem if (size is None or size < 0) else min(int(size), rem)
            data = self._inner.read(req)
            self.recorded.extend(data)
            return data

    class _PrefixStream:
        def __init__(self, prefix: bytes, inner: _BoundedZipMemberStream) -> None:
            self._prefix = memoryview(prefix)
            self._pos = 0
            self._inner = inner

        def read(self, size: int = -1) -> bytes:
            if size == 0:
                return b""
            if self._pos < len(self._prefix):
                if size is None or size < 0:
                    head = bytes(self._prefix[self._pos :])
                    self._pos = len(self._prefix)
                    return head + self._inner.read(-1)
                take = min(int(size), len(self._prefix) - self._pos)
                head = bytes(self._prefix[self._pos : self._pos + take])
                self._pos += take
                rem = int(size) - take
                if rem > 0:
                    return head + self._inner.read(rem)
                return head
            return self._inner.read(size)

    def _read_npy_header(
        stream: _RecordingStream,
        *,
        max_header_size: int,
    ) -> tuple[tuple[int, ...], bool, np.dtype[Any]]:
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            return np.lib.format.read_array_header_1_0(stream, max_header_size=max_header_size)
        if version == (2, 0):
            return np.lib.format.read_array_header_2_0(stream, max_header_size=max_header_size)
        if version == (3, 0):
            return np.lib.format._read_array_header(stream, version, max_header_size=max_header_size)
        raise ValueError(f"Unsupported NPY format version {version!r}")

    def _read_bounded_npy_member(
        zf: zipfile.ZipFile,
        info: zipfile.ZipInfo,
        *,
        declared_size: int,
        budget: _ByteBudget,
        max_header_size: int,
    ) -> np.ndarray:
        name = info.filename
        try:
            with zf.open(info, "r") as raw:
                bounded = _BoundedZipMemberStream(
                    raw,
                    member_limit=declared_size,
                    budget=budget,
                    member_name=name,
                )
                rec = _RecordingStream(bounded, max_record_bytes=max_header_size + 64)
                shape, _fortran_order, dtype = _read_npy_header(
                    rec, max_header_size=max_header_size
                )

                if dtype == object or dtype.hasobject:
                    raise ValueError(
                        f"Forbidden object-dtype array in NPZ member {name!r} (allow_pickle=False)"
                    )
                if not isinstance(shape, tuple) or any(
                    not isinstance(dim, int) or isinstance(dim, bool) or dim < 0 for dim in shape
                ):
                    raise ValueError(f"Invalid NPY array shape {shape!r} in member {name!r}")

                header_bytes = bytes(rec.recorded)
                header_len = len(header_bytes)
                expected_data_bytes = math.prod(shape) * int(dtype.itemsize)

                if header_len + expected_data_bytes > declared_size:
                    raise ValueError(
                        f"NPY payload size ({header_len + expected_data_bytes} bytes) in {name!r} "
                        f"exceeds declared ZIP file_size={declared_size}"
                    )
                if budget.total_read + expected_data_bytes > budget.max_total:
                    raise ValueError(
                        f"NPY payload size ({expected_data_bytes} bytes) in {name!r} "
                        f"exceeds remaining uncompressed budget ({budget.remaining} bytes)"
                    )

                arr = np.lib.format.read_array(
                    _PrefixStream(header_bytes, bounded),
                    allow_pickle=False,
                    max_header_size=max_header_size,
                )
                if arr.dtype == object or arr.dtype.hasobject:
                    raise ValueError(
                        f"Forbidden object-dtype array in NPZ member {name!r} (allow_pickle=False)"
                    )

                if bounded.read(1):
                    raise ValueError(
                        f"Unexpected trailing bytes after NPY payload in NPZ member {name!r}"
                    )
                return arr
        except (zipfile.BadZipFile, zlib.error, EOFError, OverflowError) as exc:
            raise ValueError(f"Invalid or corrupted NPZ member {name!r}: {exc}") from exc

    class SafeNpzArchive:
        """Context manager providing validated, bounded streaming access to an ``.npz`` archive."""

        def __init__(
            self,
            path: str | os.PathLike[str],
            *,
            max_compressed_bytes: int,
            max_uncompressed_bytes: int,
            max_members: int,
            max_member_bytes: int | Mapping[str, int] | None = None,
            max_header_size: int = DEFAULT_MAX_HEADER_SIZE,
        ) -> None:
            self._path = Path(path)
            self._max_header_size = _require_positive_int(max_header_size, "max_header_size")
            self._declared_sizes = validate_npz_archive(
                self._path,
                max_compressed_bytes=max_compressed_bytes,
                max_uncompressed_bytes=max_uncompressed_bytes,
                max_members=max_members,
                max_member_bytes=max_member_bytes,
            )
            self._budget = _ByteBudget(max_uncompressed_bytes)
            self._zf: zipfile.ZipFile | None = zipfile.ZipFile(self._path, "r")
            self._infos: dict[str, zipfile.ZipInfo] = {
                info.filename[:-4]: info for info in self._zf.infolist()
            }
            self._files: list[str] = list(self._declared_sizes.keys())

        @property
        def files(self) -> list[str]:
            return list(self._files)

        def __contains__(self, key: object) -> bool:
            return isinstance(key, str) and key in self._infos

        def __getitem__(self, key: str) -> np.ndarray:
            if self._zf is None:
                raise ValueError("SafeNpzArchive is closed")
            if key not in self._infos:
                raise KeyError(f"{key!r} is not a file in the archive")
            return _read_bounded_npy_member(
                self._zf,
                self._infos[key],
                declared_size=self._declared_sizes[key],
                budget=self._budget,
                max_header_size=self._max_header_size,
            )

        def get(self, key: str, default: Any = None) -> Any:
            if key not in self._infos:
                return default
            return self[key]

        def close(self) -> None:
            if self._zf is not None:
                self._zf.close()
                self._zf = None

        def __enter__(self) -> SafeNpzArchive:
            return self

        def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
            self.close()

    def open_safe_npz(
        path: str | os.PathLike[str],
        *,
        max_compressed_bytes: int,
        max_uncompressed_bytes: int,
        max_members: int,
        max_member_bytes: int | Mapping[str, int] | None = None,
        max_header_size: int = DEFAULT_MAX_HEADER_SIZE,
    ) -> SafeNpzArchive:
        """Validate and open an ``.npz`` archive with bounded streaming decompression."""
        return SafeNpzArchive(
            path,
            max_compressed_bytes=max_compressed_bytes,
            max_uncompressed_bytes=max_uncompressed_bytes,
            max_members=max_members,
            max_member_bytes=max_member_bytes,
            max_header_size=max_header_size,
        )


__all__ = [
    "DEFAULT_JOB_MAX_BYTES",
    "DEFAULT_JOB_MAX_MEMBERS",
    "DEFAULT_LIVE_MODEL_MAX_MEMBERS",
    "DEFAULT_MAX_HEADER_SIZE",
    "DEFAULT_MAX_META_JSON_BYTES",
    "SafeNpzArchive",
    "open_safe_npz",
    "validate_npz_archive",
    "validate_relative_member_name",
]
