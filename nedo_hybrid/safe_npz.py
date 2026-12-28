# SPDX-License-Identifier: Apache-2.0
"""Unified safe ``.npz`` archive pre-screening and bounded streaming loader.

Pure stdlib + NumPy ONLY — importable identically inside Blender's embedded
Python and external CPU/GPU worker interpreters.

Defends against CWE-409 decompression bombs and forged ZIP headers using a single file handle and bounded raw ZIP stream:
- Pre-screens bounded EOCD/central records before ``zipfile.ZipFile.infolist()`` before any decompression:
  - compressed file size in ``(0, max_compressed_bytes]``;
  - member count in ``[1, max_members]``;
  - safe relative ``.npy`` filenames with no duplicates;
  - no encrypted entries (``flag_bits & 1``), only ``ZIP_STORED`` / ``ZIP_DEFLATED``;
  - regular file attributes only (``S_IFMT`` is ``0`` or ``S_IFREG``);
  - optional per-member uncompressed byte caps (``max_member_bytes``);
  - total declared uncompressed size ``<= max_uncompressed_bytes``.
- Enforces bounded streaming decompression on every member read:
  - wraps each ``ZipExtFile`` in a byte-counting stream capped by both the
    member's declared ``file_size`` and the remaining archive-wide budget;
  - pre-validates the ``.npy`` header (``max_header_size=4096``), rejecting
    ``object`` dtypes and oversized array shapes *before* NumPy allocates the
    destination array;
  - rejects trailing bytes past the ``.npy`` payload to defeat forged central
    directory ``file_size`` headers.
"""

from __future__ import annotations

import ast
import hashlib
import io
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import stat
import struct
from typing import Any, Callable, Mapping, TYPE_CHECKING
import zipfile
import zlib

if TYPE_CHECKING:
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
_MAX_CENTRAL_BYTES = 8 * 1024 * 1024
_MAX_ZIP64_EXT_BYTES = 1024 * 1024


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
        raise ValueError(f"Absolute or drive-qualified NPZ member path not permitted: {name!r}")

    if any(p in {"", ".", ".."} for p in name.split("/")):
        raise ValueError(f"Unsafe path component in NPZ member filename {name!r}")
    posix = PurePosixPath(name)
    if posix.is_absolute() or not posix.parts:
        raise ValueError(f"Invalid relative NPZ member path: {name!r}")

    for part in posix.parts:
        if part in {"", ".", ".."} or ":" in part:
            raise ValueError(f"Unsafe path component {part!r} in NPZ member filename {name!r}")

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


def _exact_read(fh: Any, count: int, label: str) -> bytes:
    if count < 0:
        raise ValueError(f"Negative byte count for {label}")
    data = fh.read(count)
    if len(data) != count:
        raise ValueError(f"Truncated {label}")
    return data


def _file_seal(fh: Any) -> tuple[int, int, int, int, int]:
    st = os.fstat(fh.fileno())
    if not stat.S_ISREG(st.st_mode):
        raise ValueError("NPZ must be a regular file")
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _bounded_central(fh: Any, size: int, max_members: int) -> tuple[int, int]:
    """Preflight actual central-directory records *before* zipfile allocates objects.

    Single-disk normal ZIP and ZIP64 (including the ordinary NumPy local ZIP64
    extent) supported. Standard ZIP prefix is handled like zipfile. Multi-disk,
    ZIP64 prepended data/unknown extensions are rejected rather than bypassing.
    """
    tail_n = min(size, 22 + 65535)
    fh.seek(size - tail_n)
    tail = _exact_read(fh, tail_n, "ZIP tail")
    i = len(tail)
    while True:
        i = tail.rfind(b"PK\x05\x06", 0, i)
        if i < 0:
            raise ValueError("Missing ZIP end-of-central-directory")
        if i + 22 <= len(tail):
            vals = struct.unpack_from("<4s4H2IH", tail, i)
            if i + 22 + vals[-1] == len(tail):
                break
    _, disk, cd_disk, on_disk, count, cd_size, cd_offset, _ = vals
    eocd = size - tail_n + i
    central_end = eocd
    sentinel = (disk == 0xffff or cd_disk == 0xffff or on_disk == 0xffff or
                count == 0xffff or cd_size == 0xffffffff or cd_offset == 0xffffffff)
    # ZIP64 locator may exist even when EOCD fields are not saturated.
    locator = None
    if eocd >= 20:
        fh.seek(eocd - 20)
        value = _exact_read(fh, 20, "ZIP64 locator candidate")
        if value[:4] == b"PK\x06\x07":
            locator = struct.unpack("<4sIQI", value)
    if locator is not None:
        _, loc_disk, z64_off, disks = locator
        if loc_disk != 0 or disks != 1 or z64_off > eocd - 20 - 56:
            raise ValueError("Invalid/multi-disk ZIP64 locator")
        fh.seek(z64_off)
        rec = struct.unpack("<4sQ2H2I4Q", _exact_read(fh, 56, "ZIP64 record"))
        sig, rec_size, _, _, disk64, cd_disk64, n_disk64, n64, size64, offset64 = rec
        if (sig != b"PK\x06\x06" or rec_size < 44 or rec_size > 44 + _MAX_ZIP64_EXT_BYTES
                or z64_off + 12 + rec_size != eocd - 20
                or disk64 != 0 or cd_disk64 != 0 or n_disk64 != n64):
            raise ValueError("Invalid ZIP64 record/extent")
        if ((disk not in (0, 0xffff)) or (cd_disk not in (0, 0xffff))
                or on_disk not in (0xffff, n_disk64) or count not in (0xffff, n64)
                or cd_size not in (0xffffffff, size64) or cd_offset not in (0xffffffff, offset64)):
            raise ValueError("ZIP64/EOCD disagree")
        # Python zipfile itself assumes the normal 56-byte ZIP64 EOCD layout.
        # Reject unknown extensible data to keep the verified and consumed directories identical.
        if rec_size != 44:
            raise ValueError("Unsupported ZIP64 extensible data")
        count, cd_size, cd_offset, central_end = n64, size64, offset64, z64_off
        if cd_offset + cd_size != central_end:
            raise ValueError("ZIP64 central offset mismatch")
    elif sentinel:
        raise ValueError("ZIP64 sentinel without locator")
    elif disk != 0 or cd_disk != 0 or on_disk != count:
        raise ValueError("Multi-disk ZIP archives are not supported")
    if not 1 <= count <= max_members:
        raise ValueError(f"NPZ archive member count {count} outside max_members={max_members}")
    if cd_size < 46 * count or cd_size > _MAX_CENTRAL_BYTES or cd_size > central_end:
        raise ValueError("NPZ central directory extent exceeds bounded metadata budget")
    start = central_end - cd_size
    if cd_offset > start:
        raise ValueError("Invalid ZIP central directory offset")
    fh.seek(start)
    actual = 0
    while fh.tell() < central_end:
        if actual >= max_members or central_end - fh.tell() < 46:
            raise ValueError("NPZ central directory actual member count/extent exceeds limit")
        raw = _exact_read(fh, 46, "ZIP central record")
        if raw[:4] != b"PK\x01\x02":
            raise ValueError("Malformed ZIP central record")
        flags, method = struct.unpack_from("<HH", raw, 8)
        namelen, extra_len, comment_len, disk_start = struct.unpack_from("<4H", raw, 28)
        if (not namelen or namelen > 4096 or extra_len + comment_len > 131070
                or disk_start not in (0, 0xffff)
                or fh.tell() + namelen + extra_len + comment_len > central_end):
            raise ValueError("Invalid/bounded ZIP central member fields")
        name = _exact_read(fh, namelen, "ZIP central filename")
        try:
            validate_relative_member_name(name.decode("utf-8" if flags & 0x800 else "cp437"))
        except UnicodeError as exc:
            raise ValueError("Invalid ZIP filename encoding") from exc
        if flags & 1:
            raise ValueError("Encrypted ZIP member is forbidden")
        if method not in _ALLOWED_COMPRESS_TYPES:
            raise ValueError(f"Unsupported ZIP compression type {method}")
        fh.seek(extra_len + comment_len, os.SEEK_CUR)
        actual += 1
    if fh.tell() != central_end or actual != count:
        raise ValueError(f"ZIP central record count mismatch: actual={actual}, declared={count}")
    return start, actual


def _screen_open_handle(
    fh: Any, *, max_compressed_bytes: int, max_uncompressed_bytes: int,
    max_members: int, max_member_bytes: int | Mapping[str, int] | None = None,
    payload_name_ok: Callable[[str], bool] | None = None,
) -> tuple[zipfile.ZipFile, dict[str, int], int, tuple[int, int, int, int, int]]:
    max_comp = _require_positive_int(max_compressed_bytes, "max_compressed_bytes")
    max_uncomp = _require_positive_int(max_uncompressed_bytes, "max_uncompressed_bytes")
    max_mem = _require_positive_int(max_members, "max_members")
    global_member_cap, per_key_caps = _normalize_max_member_bytes(max_member_bytes)
    seal = _file_seal(fh)
    size = seal[2]
    if not 0 < size <= max_comp:
        raise ValueError(f"NPZ compressed size {size} bytes exceeds max_bytes={max_comp}")
    central, count = _bounded_central(fh, size, max_mem)
    zf = None
    try:
        zf = zipfile.ZipFile(fh, "r")
        infos = zf.infolist()
        if len(infos) != count or zf.start_dir != central:
            raise ValueError("ZipFile central directory disagrees with bounded preflight")
        declared_sizes: dict[str, int] = {}
        offsets = set()
        total = 0
        for info in infos:
            name = info.orig_filename
            validate_relative_member_name(name)
            if name != info.filename:
                raise ValueError(f"Noncanonical ZIP member name: {name!r}")
            if payload_name_ok is None:
                if not name.endswith(".npy") or PurePosixPath(name).name == ".npy":
                    raise ValueError(f"Unexpected non-.npy archive member: {name!r}")
                key = name[:-4]
            else:
                if not payload_name_ok(name):
                    raise ValueError(f"Unexpected ZIP payload member: {name!r}")
                key = name
            if key in declared_sizes:
                raise ValueError(f"Duplicate NPZ archive member: {name!r}")
            if info.flag_bits & 1 or info.compress_type not in _ALLOWED_COMPRESS_TYPES:
                raise ValueError(f"Encrypted/unsupported ZIP member: {name!r}")
            if stat.S_IFMT(info.external_attr >> 16) not in (0, stat.S_IFREG):
                raise ValueError(f"Non-regular ZIP member: {name!r}")
            if (info.header_offset in offsets or not 0 <= info.header_offset < central
                    or info.file_size < 0 or not 0 <= info.compress_size <= size):
                raise ValueError(f"Invalid ZIP member extent: {name!r}")
            offsets.add(info.header_offset)
            member_cap = per_key_caps.get(key, global_member_cap)
            if member_cap is not None and info.file_size > member_cap:
                raise ValueError(f"NPZ member {name!r} declared size exceeds max_member_bytes={member_cap}")
            total += info.file_size
            if total > max_uncomp:
                raise ValueError(f"Uncompressed NPZ payload exceeds max_uncompressed_bytes={max_uncomp} (max_bytes={max_uncomp})")
            declared_sizes[key] = info.file_size
        if _file_seal(fh) != seal:
            raise ValueError("NPZ file changed during pre-screening")
        return zf, declared_sizes, central, seal
    except BaseException as exc:
        if zf is not None:
            zf.close()
        if isinstance(exc, zipfile.BadZipFile):
            raise ValueError(f"Invalid NPZ/ZIP archive: {exc}") from exc
        raise


def validate_npz_archive(
    path: str | os.PathLike[str], *, max_compressed_bytes: int,
    max_uncompressed_bytes: int, max_members: int,
    max_member_bytes: int | Mapping[str, int] | None = None,
) -> dict[str, int]:
    with open(path, "rb") as fh:
        zf, sizes, _, _seal = _screen_open_handle(
            fh, max_compressed_bytes=max_compressed_bytes, max_uncompressed_bytes=max_uncompressed_bytes,
            max_members=max_members, max_member_bytes=max_member_bytes,
        )
        with zf:
            return sizes


class _ByteBudget:
    """Shared cumulative decompressed byte budget across all reads in an archive."""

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



def _zip64_local_sizes(extra: bytes, uncomp: int, comp: int) -> tuple[int, int]:
    i = 0
    while i < len(extra):
        if i + 4 > len(extra):
            raise ValueError("Truncated ZIP local extra field")
        tag, n = struct.unpack_from("<HH", extra, i)
        i += 4
        if i + n > len(extra):
            raise ValueError("Truncated ZIP local extra payload")
        if tag == 1:
            j = i
            if uncomp == 0xffffffff:
                if j + 8 > i+n: raise ValueError("Missing ZIP64 local uncompressed size")
                uncomp = struct.unpack_from("<Q", extra, j)[0]
                j += 8
            if comp == 0xffffffff:
                if j + 8 > i+n: raise ValueError("Missing ZIP64 local compressed size")
                comp = struct.unpack_from("<Q", extra, j)[0]
        i += n
    return uncomp, comp


def _member_data_extent(fh: Any, info: zipfile.ZipInfo, upper: int) -> tuple[int, int]:
    fh.seek(info.header_offset)
    header = struct.unpack("<4s5H3I2H", _exact_read(fh, 30, "ZIP local header"))
    sig, _, flags, method, _, _, crc, comp, uncomp, nlen, xlen = header
    if (sig != b"PK\x03\x04" or flags != info.flag_bits or method != info.compress_type
            or not nlen or nlen > 4096 or fh.tell()+nlen+xlen > upper):
        raise ValueError(f"ZIP local header mismatch for {info.filename!r}")
    name = _exact_read(fh, nlen, "ZIP local filename").decode("utf-8" if flags & 0x800 else "cp437")
    if name != info.orig_filename:
        raise ValueError(f"ZIP local filename mismatch for {info.filename!r}")
    extra = _exact_read(fh, xlen, "ZIP local extra")
    wide = comp == 0xffffffff or uncomp == 0xffffffff
    start = fh.tell()
    end = start + info.compress_size
    if end > upper:
        raise ValueError(f"ZIP member compressed data overlaps following record: {info.filename!r}")
    if not flags & 8:
        uncomp, comp = _zip64_local_sizes(extra, uncomp, comp)
        if (crc, comp, uncomp) != (info.CRC, info.compress_size, info.file_size):
            raise ValueError(f"ZIP local sizes/CRC mismatch for {info.filename!r}")
    else:
        # Descriptor may be signatureless, or carry the optional PK0708
        # signature. 32-bit and ZIP64 widths supported without reading beyond
        # the next local header/central directory.
        fh.seek(end)
        probe = fh.read(min(24, upper-end))
        matched = False
        for skip in (0, 4):
            if skip and probe[:4] != b"PK\x07\x08": continue
            for fmt in (("<IQQ",) if wide else ("<III", "<IQQ")):
                need = struct.calcsize(fmt)
                if len(probe) >= skip + need and struct.unpack_from(fmt, probe, skip) == (info.CRC, info.compress_size, info.file_size):
                    matched = True
        if not matched:
            raise ValueError(f"Invalid ZIP data descriptor for {info.filename!r}")
    if method == zipfile.ZIP_STORED and info.compress_size != info.file_size:
        raise ValueError("Stored ZIP member size mismatch")
    return start, end


class _RawZipMemberStream:
    """Deflate parser bounded by *actual* produced bytes and exact compressed span.

    ZipExtFile truncates at declared size; this reader verifies raw deflate EOF,
    consumes the precise compressed span, forbids unused_data, and verifies CRC.
    It never emits more than the remaining declared/budget allowance (plus one
    detecting overflow); read requests are internally chunked.
    """
    def __init__(self, fh: Any, info: zipfile.ZipInfo, start: int, end: int, *, compressed_hash=None) -> None:
        self.compressed_hash = compressed_hash
        self.fh, self.info = fh, info
        self.remaining = end-start
        self.pending = b""
        self.count = 0
        self.crc = 0
        self.finished = False
        self.decomp = zlib.decompressobj(-15) if info.compress_type == zipfile.ZIP_DEFLATED else None
        fh.seek(start)

    def _pull(self, limit: int) -> bytes:
        if self.finished: return b""
        if self.decomp is None:
            chunk = _exact_read(self.fh, min(limit, self.remaining), "stored ZIP payload")
            self.remaining -= len(chunk)
            if self.compressed_hash is not None:
                self.compressed_hash.update(chunk)
            done = self.remaining == 0
        else:
            chunk = b""
            while not chunk:
                if not self.pending and self.remaining:
                    n = min(self.remaining, _READ_CHUNK_BYTES)
                    self.pending = _exact_read(self.fh, n, "deflated ZIP payload")
                    if self.compressed_hash is not None:
                        self.compressed_hash.update(self.pending)
                    self.remaining -= n
                if not self.pending and not self.remaining and not self.decomp.eof:
                    # A max-length call may leave internal output even after
                    # the input was exhausted. Drain one bounded call.
                    chunk = self.decomp.decompress(b"", limit)
                    if not chunk and not self.decomp.eof:
                        raise ValueError(f"Truncated deflate stream for {self.info.filename!r}")
                else:
                    chunk = self.decomp.decompress(self.pending, limit)
                self.pending = self.decomp.unconsumed_tail
                if self.decomp.unused_data or (self.decomp.eof and (self.pending or self.remaining)):
                    raise ValueError(f"Trailing bytes after raw deflate EOF in {self.info.filename!r}")
                if self.decomp.eof: break
            done = self.decomp.eof
        self.count += len(chunk)
        if self.count > self.info.file_size:
            raise ValueError(f"Actual decompressed bytes exceed declared file_size for {self.info.filename!r}")
        self.crc = zlib.crc32(chunk, self.crc)
        if done:
            if self.count != self.info.file_size or self.crc != self.info.CRC:
                raise ValueError(f"ZIP raw payload length/CRC mismatch for {self.info.filename!r}")
            self.finished = True
        return chunk

    def read(self, size: int = -1) -> bytes:
        if size == 0: return b""
        if size < 0: size = self.info.file_size-self.count+1
        chunks = []
        left = size
        while left > 0 and not self.finished:
            limit = min(left, _READ_CHUNK_BYTES, self.info.file_size-self.count+1)
            chunk = self._pull(limit)
            if not chunk: break
            chunks.append(chunk)
            left -= len(chunk)
        return b"".join(chunks)


class _BoundedZipMemberStream:
    """Read-only stream wrapper enforcing per-member and archive-wide byte limits."""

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

    @property
    def bytes_read(self) -> int:
        return self._bytes_read

    def _read_bounded_chunk(self, max_bytes: int) -> bytes:
        rem_member = self._member_limit - self._bytes_read
        rem_total = self._budget.max_total - self._budget.total_read
        # Allow reading 1 extra byte past the cap to detect overflow / forged headers.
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
    """Thin wrapper that records bytes read while parsing an NPY header."""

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
    """Prepends already-read NPY header bytes ahead of the remaining bounded stream."""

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
    import numpy as np
    version = np.lib.format.read_magic(stream)
    if version not in {(1, 0), (2, 0), (3, 0)}:
        raise ValueError(f"Unsupported NPY format version {version!r}")
    width = 2 if version == (1, 0) else 4
    size_bytes = _exact_read(stream, width, "NPY header length")
    size = int.from_bytes(size_bytes, "little")
    if size > max_header_size:
        raise ValueError(f"NPY header length {size} exceeds max_header_size={max_header_size}")
    header = io.BytesIO(size_bytes + _exact_read(stream, size, "NPY header"))
    if version == (3, 0):
        # NumPy has no public v3 header-only reader. Reuse its own UTF-8
        # parser, which moved out of the public module in NumPy 2.x.
        try:
            from numpy.lib._format_impl import _read_array_header
        except ImportError:  # NumPy 1.x
            from numpy.lib.format import _read_array_header
        return _read_array_header(header, version, max_header_size=max_header_size)
    reader = (np.lib.format.read_array_header_1_0 if width == 2
              else np.lib.format.read_array_header_2_0)
    return reader(header, max_header_size=max_header_size)


def _read_bounded_npy_member(
    fh: Any,
    info: zipfile.ZipInfo,
    extent: tuple[int, int],
    *,
    declared_size: int,
    budget: _ByteBudget,
    max_header_size: int,
    headers_only: bool = False,
    expected: tuple[np.dtype, int] | None = None,
) -> np.ndarray | None:
    import numpy as np
    name = info.filename
    try:
        raw = _RawZipMemberStream(fh, info, *extent)
        bounded = _BoundedZipMemberStream(
            raw,
            member_limit=declared_size,
            budget=budget,
            member_name=name,
        )
        # NPY header preamble (magic + version + header_len) is <= 12 bytes.
        rec = _RecordingStream(bounded, max_record_bytes=max_header_size + 64)
        shape, _fortran_order, dtype = _read_npy_header(rec, max_header_size=max_header_size)

        if dtype.hasobject or dtype.itemsize <= 0:
            raise ValueError(
                f"Forbidden object-dtype or zero-width array in NPZ member {name!r} (allow_pickle=False)"
            )
        if not isinstance(shape, tuple) or any(
            not isinstance(dim, int) or isinstance(dim, bool) or dim < 0 for dim in shape
        ):
            raise ValueError(f"Invalid NPY array shape {shape!r} in member {name!r}")

        header_bytes = bytes(rec.recorded)
        header_len = len(header_bytes)
        # Bound dimension rank, individual zero-shape axes, element
        # count and dtype itemsize before NumPy's intp/stride arithmetic.
        intp_max = int(np.iinfo(np.intp).max)
        rank_max = int(getattr(np, "MAXDIMS", 64))
        elem_max = min(intp_max, budget.max_total // int(dtype.itemsize))
        if len(shape) > rank_max or any(dim > max(1, elem_max) for dim in shape):
            raise ValueError(f"NPY rank or individual dimension exceeds bounded allocation in {name!r}")
        nonzero_product = math.prod(max(1, dim) for dim in shape)
        if nonzero_product > max(1, elem_max):
            raise ValueError(f"NPY element/stride extent exceeds bounded allocation in {name!r}")
        expected_data_bytes = math.prod(shape) * int(dtype.itemsize)

        if header_len + expected_data_bytes != declared_size:
            raise ValueError(
                f"NPY payload size ({header_len + expected_data_bytes} bytes) in {name!r} "
                f"does not match declared ZIP file_size={declared_size}"
            )
        if budget.total_read + expected_data_bytes > budget.max_total:
            raise ValueError(
                f"NPY payload size ({expected_data_bytes} bytes) in {name!r} "
                f"exceeds remaining uncompressed budget ({budget.remaining} bytes)"
            )

        if expected is not None and (dtype != expected[0] or len(shape) != expected[1]):
            raise ValueError(
                f"{name!r} must be a {expected[1]}-D {expected[0]} array, "
                f"got dtype={dtype}, shape={shape}"
            )
        if headers_only:
            return None

        arr = np.lib.format.read_array(
            _PrefixStream(header_bytes, bounded),
            allow_pickle=False,
            max_header_size=max_header_size,
        )
        if arr.dtype == object or arr.dtype.hasobject:
            raise ValueError(
                f"Forbidden object-dtype or zero-width array in NPZ member {name!r} (allow_pickle=False)"
            )

        # Confirm there is no unconsumed / forged trailing decompressed stream.
        if bounded.read(1):
            raise ValueError(
                f"Unexpected trailing bytes after NPY payload in NPZ member {name!r}"
            )
        return arr
    except (zipfile.BadZipFile, zlib.error, EOFError, OverflowError) as exc:
        raise ValueError(f"Invalid or corrupted NPZ member {name!r}: {exc}") from exc


def _checked_extents(fh, infos, central):
    order = sorted(infos, key=lambda info: info.header_offset)
    return {info.filename: _member_data_extent(
        fh, info, order[i+1].header_offset if i+1 < len(order) else central
    ) for i, info in enumerate(order)}


class BoundedZipPayloads:
    """Index a ZIP of opaque members once and extract each with bounded reads.

    The cache namespace identifies the exact source bytes. The single initial
    pass hashes the complete sealed descriptor and each compressed payload.
    Subsequent reads use only that frozen directory, check file identity, and
    verify the selected compressed span as well as its true output size/CRC.
    No handle remains open between calls and other payloads are not rehashed.
    """
    def __init__(self, path, *, name_ok, max_compressed_bytes, max_uncompressed_bytes,
                 max_members):
        self.path = Path(path)
        with self.path.open("rb") as fh:
            zf, sizes, central, self._seal = _screen_open_handle(
                fh, max_compressed_bytes=max_compressed_bytes,
                max_uncompressed_bytes=max_uncompressed_bytes, max_members=max_members,
                payload_name_ok=name_ok)
            with zf:
                self._infos = {i.filename: i for i in zf.infolist()}
                self._extents = _checked_extents(fh, self._infos.values(), central)
            self._member_digests = {}
            entire = hashlib.sha256()
            fh.seek(0)

            def hash_until(stop, member=None):
                while fh.tell() < stop:
                    buf = _exact_read(fh, min(_READ_CHUNK_BYTES, stop-fh.tell()), "ZIP snapshot")
                    entire.update(buf)
                    if member is not None:
                        member.update(buf)

            for name, (start, end) in self._extents.items():
                hash_until(start)
                part = hashlib.sha256()
                hash_until(end, part)
                self._member_digests[name] = part.digest()
            hash_until(self._seal[2])
            if _file_seal(fh) != self._seal:
                raise ValueError("ZIP changed during snapshot")
            self.sha256 = entire.hexdigest()
            self.names = frozenset(sizes)

    def stream(self, name, sink=None):
        """Return the verified content digest; only write to unpublished sinks."""
        info = self._infos[name]
        compressed, content = hashlib.sha256(), hashlib.sha256()
        with self.path.open("rb") as fh:
            if _file_seal(fh) != self._seal:
                raise ValueError("Baseline archive changed since indexing")
            raw = _RawZipMemberStream(fh, info, *self._extents[name], compressed_hash=compressed)
            try:
                while chunk := raw.read(_READ_CHUNK_BYTES):
                    content.update(chunk)
                    if sink is not None:
                        sink.write(chunk)
            except (zlib.error, EOFError) as exc:
                raise ValueError(f"Invalid ZIP payload: {name!r}") from exc
            if (not raw.finished or compressed.digest() != self._member_digests[name]
                    or _file_seal(fh) != self._seal):
                raise ValueError("Baseline archive changed while reading")
        return content.hexdigest()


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
        self._fh = open(self._path, "rb")
        self._zf: zipfile.ZipFile | None = None
        try:
            self._zf, self._declared_sizes, central, self._seal = _screen_open_handle(
                self._fh, max_compressed_bytes=max_compressed_bytes,
                max_uncompressed_bytes=max_uncompressed_bytes, max_members=max_members,
                max_member_bytes=max_member_bytes,
            )
            self._budget = _ByteBudget(max_uncompressed_bytes)
            self._infos = {info.filename[:-4]: info for info in self._zf.infolist()}
            self._files = list(self._declared_sizes)
            self._extents = {name[:-4]: extent for name, extent in
                             _checked_extents(self._fh, self._infos.values(), central).items()}
            if _file_seal(self._fh) != self._seal:
                raise ValueError("NPZ file changed during local-header verification")
        except BaseException:
            self.close()
            raise

    @property
    def files(self) -> list[str]:
        return list(self._files)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key in self._infos

    def verify_digest(self, expected_sha256: str) -> None:
        """Bind the already screened descriptor to the caller's manifest."""
        if self._zf is None or _file_seal(self._fh) != self._seal:
            raise ValueError("NPZ archive closed or changed")
        self._fh.seek(0)
        h = hashlib.sha256()
        remaining = self._seal[2]
        while remaining:
            n = min(remaining, _READ_CHUNK_BYTES)
            h.update(_exact_read(self._fh, n, "sealed NPZ file"))
            remaining -= n
        if _file_seal(self._fh) != self._seal or h.hexdigest() != expected_sha256.lower():
            raise ValueError("NPZ manifest digest mismatch or archive changed")

    def member_size(self, key: str) -> int:
        return self._declared_sizes[key]

    def compression(self, key: str) -> int:
        return self._infos[key].compress_type

    def copy_member_to(self, key: str, sink: Any) -> None:
        """Stream opaque NPY bytes, sharing the raw EOF, CRC and cumulative budgets."""
        if self._zf is None or _file_seal(self._fh) != self._seal:
            raise ValueError("NPZ archive closed or changed")
        info = self._infos[key]
        raw = _RawZipMemberStream(self._fh, info, *self._extents[key])
        stream = _BoundedZipMemberStream(raw, member_limit=self._declared_sizes[key],
                                         budget=self._budget, member_name=info.filename)
        while True:
            chunk = stream.read(_READ_CHUNK_BYTES)
            if not chunk:
                break
            if sink.write(chunk) != len(chunk):
                raise ValueError("Short write while staging NPZ member")
        if not raw.finished or _file_seal(self._fh) != self._seal:
            raise ValueError("Incomplete member or changed NPZ archive")

    def read_member_bytes(self, key: str, limit: int) -> bytes:
        if key not in self or not 0 < self.member_size(key) <= _require_positive_int(limit, "member limit"):
            raise ValueError(f"Missing, empty or oversized NPZ member {key!r}")
        sink = io.BytesIO()
        self.copy_member_to(key, sink)
        return sink.getvalue()

    def check_headers(self, expected=None) -> None:
        """Check every member before allocating job arrays, on the same descriptor."""
        if self._zf is None or _file_seal(self._fh) != self._seal:
            raise ValueError("NPZ archive closed or changed")
        budget = _ByteBudget(self._budget.max_total)
        for key, info in self._infos.items():
            _read_bounded_npy_member(
                self._fh, info, self._extents[key], declared_size=self._declared_sizes[key],
                budget=budget, max_header_size=self._max_header_size, headers_only=True,
                expected=(expected or {}).get(key))
        if _file_seal(self._fh) != self._seal:
            raise ValueError("NPZ file changed during header checks")

    def __getitem__(self, key: str) -> np.ndarray:
        if self._zf is None:
            raise ValueError("SafeNpzArchive is closed")
        if key not in self._infos:
            raise KeyError(f"{key!r} is not a file in the archive")
        if _file_seal(self._fh) != self._seal:
            raise ValueError("NPZ file changed since pre-screening")
        arr = _read_bounded_npy_member(
            self._fh,
            self._infos[key],
            self._extents[key],
            declared_size=self._declared_sizes[key],
            budget=self._budget,
            max_header_size=self._max_header_size,
        )
        if _file_seal(self._fh) != self._seal:
            raise ValueError("NPZ file changed while reading")
        return arr

    def get(self, key: str, default: Any = None) -> Any:
        if key not in self._infos:
            return default
        return self[key]

    def close(self) -> None:
        if self._zf is not None:
            self._zf.close()
            self._zf = None
        if not self._fh.closed:
            self._fh.close()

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


def open_job_npz_raw(path, config_limit: int) -> SafeNpzArchive:
    """NumPy-free archive access for pre-bootstrap workers and Blender rebind."""
    return open_safe_npz(path, max_compressed_bytes=DEFAULT_JOB_MAX_BYTES,
                         max_uncompressed_bytes=DEFAULT_JOB_MAX_BYTES, max_members=DEFAULT_JOB_MAX_MEMBERS,
                         max_member_bytes={"config_json": config_limit})


def uint8_npy_payload(raw: bytes, *, allow_v3: bool = False) -> bytes:
    """Validate the tiny config schema before decoding JSON; never allocates an array."""
    version = raw[6:8]
    if (raw[:6] != b"\x93NUMPY" or version not in (b"\x01\x00", b"\x02\x00")
            and not (allow_v3 and version == b"\x03\x00")):
        raise ValueError("Invalid job configuration NPY magic or version")
    off = 10 if version[0] == 1 else 12
    end = off + int.from_bytes(raw[8:off], "little")
    if not off < end <= off + DEFAULT_MAX_HEADER_SIZE or end >= len(raw):
        raise ValueError("Invalid job configuration NPY header length")
    try:
        header = ast.literal_eval(raw[off:end].decode("ascii").strip())
    except (ValueError, SyntaxError, UnicodeError, RecursionError) as exc:
        raise ValueError("Invalid job configuration NPY header") from exc
    if (not isinstance(header, dict) or header.keys() != {"descr", "fortran_order", "shape"}
            or header["descr"] != "|u1" or header["fortran_order"] is not False
            or type(header["shape"]) is not tuple or len(header["shape"]) != 1
            or type(header["shape"][0]) is not int or header["shape"][0] != len(raw) - end):
        raise ValueError("Expected C-order one-dimensional uint8 job configuration")
    return raw[end:]
