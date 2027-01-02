# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib fail-closed secret redaction shared by Blender client and GPUDock bridge.

Zero external dependencies (`bpy`, `numpy`, `torch` are never imported).
"""

from __future__ import annotations

import json
from pathlib import Path
import re


_SECRET_KEY_SUBSTRINGS: tuple[str, ...] = (
    "token",
    "secret",
    "password",
    "passwd",
    "cookie",
    "credential",
    "authorization",
    "apikey",
    "privatekey",
    "accesskey",
    "sessionid",
    "bearer",
)
_URL_AUTH_DELIMS: frozenset[str] = frozenset("/\\?# \t\r\n'\"")
_SENSITIVE_FLAG_CORE = (
    r"(?:password|passwd|token|secret|cookie|credential|authorization|bearer"
    r"|api[-_.]?key|private[-_.]?key|access[-_.]?key|session[-_.]?id)"
)
_SENSITIVE_FLAG_SUFFIX = (
    r"(?:[-_.](?:key|id|value|str|string|hash|pass|pwd|token|secret|password|passwd|credential)){0,2}"
)
_STANDALONE_SENSITIVE_CLI_FLAG_RE = re.compile(
    rf"^(?:--(?:[a-z0-9]+[-_.]){{0,4}}{_SENSITIVE_FLAG_CORE}{_SENSITIVE_FLAG_SUFFIX}"
    rf"|-{_SENSITIVE_FLAG_CORE}{_SENSITIVE_FLAG_SUFFIX})\Z"
)
_SENSITIVE_TEXT_MARKER_RE = re.compile(
    r"(?i)"
    r"(?:token|secret|password|passwd|cookie|credential|authorization"
    r"|api[\s_.-]?key|private[\s_.-]?key|access[\s_.-]?key|session[\s_.-]?id"
    r"|\bbearer[\"']?[ \t:=]+"
    r"|\bbasic[ \t]+(?!display\b|render\b)[A-Za-z0-9+/=._-]{4,}"
    r"|\bcommand[ \t]+['\"]?[\[(](?!REDACTED\]))"
)
_FAST_SENSITIVE_NEEDLES: tuple[str, ...] = (
    "token",
    "secret",
    "password",
    "passwd",
    "cookie",
    "credential",
    "authorization",
    "bearer",
    "basic",
    "command",
    "key",
    "session",
)
_ESCAPED_CONTAINER_RE = re.compile(r"(?:\\u[0-9a-fA-F]{4}|\\U[0-9a-fA-F]{8}|\\x[0-9a-fA-F]{2})")


def _is_sensitive_key(key: object) -> bool:
    k_norm = re.sub(r"[^a-z0-9]", "", str(key).lower())
    return any(tok in k_norm for tok in _SECRET_KEY_SUBSTRINGS)


def _unique_sanitized_key(
    dest: dict[str, object],
    safe_k: str,
    collision_counters: dict[str, int] | None = None,
) -> str:
    if safe_k not in dest:
        return safe_k
    if collision_counters is None:
        n = 2
        while f"{safe_k}#{n}" in dest:
            n += 1
        return f"{safe_k}#{n}"
    n = collision_counters.get(safe_k, 2)
    while f"{safe_k}#{n}" in dest:
        n += 1
    collision_counters[safe_k] = n + 1
    return f"{safe_k}#{n}"


def _redact_url_userinfo(text: str) -> str:
    """Linearly redact userinfo before '@' inside every '://...' authority segment."""
    if "://" not in text or "@" not in text:
        return text
    n = len(text)
    parts: list[str] = []
    out_pos = 0
    search_pos = 0
    while search_pos < n:
        idx = text.find("://", search_pos)
        if idx == -1:
            break
        auth_start = idx + 3
        auth_end = auth_start
        while auth_end < n and text[auth_end] not in _URL_AUTH_DELIMS:
            auth_end += 1
        at = text.rfind("@", auth_start, auth_end)
        if at > auth_start:
            parts.append(text[out_pos:auth_start])
            parts.append("[REDACTED]")
            out_pos = at
        search_pos = auth_end
    if not parts:
        return text
    parts.append(text[out_pos:])
    return "".join(parts)


def _decode_flag_candidate(item: object) -> str | None:
    if isinstance(item, str):
        return item
    if isinstance(item, (bytes, bytearray, memoryview)):
        return bytes(item).decode("utf-8", errors="replace")
    return None


def _is_sensitive_cli_flag_arg(item: object) -> bool:
    """Return True if ``item`` is a pure standalone sensitive CLI flag like '--password' or '--oauth2-token'."""
    text = _decode_flag_candidate(item)
    if text is None:
        return False
    return _STANDALONE_SENSITIVE_CLI_FLAG_RE.match(text.strip(" \t").lower()) is not None


def _sanitize_sequence_items(seq, sanitize_elem) -> list[object]:
    """Sanitize a list/tuple sequentially: unconditionally redact the arg after any standalone sensitive CLI flag."""
    items = list(seq)
    out: list[object] = []
    idx = 0
    n = len(items)
    while idx < n:
        elem = items[idx]
        flag_text = _decode_flag_candidate(elem)
        if flag_text is not None and _is_sensitive_cli_flag_arg(flag_text):
            out.append(flag_text)
            if idx + 1 < n:
                j = idx + 1
                out.append("[REDACTED]")
                while _is_sensitive_cli_flag_arg(items[j]) and j + 1 < n:
                    j += 1
                    out.append("[REDACTED]")
                idx = j + 1
                continue
            idx += 1
            continue
        out.append(sanitize_elem(elem))
        idx += 1
    return out


def _sanitize_json_structure(value: object) -> object:
    """Recursively sanitize parsed JSON structures, preserving valid JSON while fail-closing secrets."""
    if isinstance(value, dict):
        out: dict[str, object] = {}
        collision_counters: dict[str, int] = {}
        for k, v in value.items():
            ks = str(k)
            url_clean_k = _redact_url_userinfo(ks)
            redacted_k = _redact_secret_text(url_clean_k)
            safe_k = _unique_sanitized_key(out, redacted_k, collision_counters)
            if _is_sensitive_key(url_clean_k) or _is_sensitive_key(safe_k):
                out[safe_k] = "[REDACTED]"
            else:
                out[safe_k] = _sanitize_json_structure(v)
        return out
    if isinstance(value, list):
        return _sanitize_sequence_items(value, _sanitize_json_structure)
    if isinstance(value, str):
        return _redact_secret_text(value)
    return value


def _redact_secret_text(text: str) -> str:
    """Fail-closed O(N) secret redactor preserving whole-string valid JSON and clean status text."""
    out = str(text)
    stripped = out.strip()
    if (stripped.startswith("{") and stripped.endswith("}")) or (stripped.startswith("[") and stripped.endswith("]")):
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, (dict, list)):
                return json.dumps(_sanitize_json_structure(parsed), ensure_ascii=False, separators=(",", ":"))
        except Exception:
            pass

    out = _redact_url_userinfo(out)

    cut_pos: int | None = None
    low = out.lower()
    if any(tok in low for tok in _FAST_SENSITIVE_NEEDLES):
        m = _SENSITIVE_TEXT_MARKER_RE.search(out)
        if m is not None:
            pos = m.start()
            steps = 0
            while pos > 0 and steps < 128 and (out[pos - 1].isalnum() or out[pos - 1] in "_.-"):
                pos -= 1
                steps += 1
            cut_pos = pos

    if "\\" in out and ("{" in out or "[" in out or '"' in out or "'" in out):
        em = _ESCAPED_CONTAINER_RE.search(out)
        if em is not None and (cut_pos is None or em.start() < cut_pos):
            cut_pos = em.start()

    if cut_pos is not None:
        return f"{out[:cut_pos]}[REDACTED]"
    return out


def _sanitize_env_payload(value: object) -> object:
    """Recursively strip sensitive dict keys, sanitize remaining keys, and fail-close secret strings/JSON."""
    if isinstance(value, dict):
        cleaned: dict[str, object] = {}
        collision_counters: dict[str, int] = {}
        for k, v in value.items():
            ks = str(k)
            url_clean_k = _redact_url_userinfo(ks)
            if _is_sensitive_key(url_clean_k):
                continue
            redacted_k = _redact_secret_text(url_clean_k)
            if _is_sensitive_key(redacted_k):
                continue
            safe_k = _unique_sanitized_key(cleaned, redacted_k, collision_counters)
            cleaned[safe_k] = _sanitize_env_payload(v)
        return cleaned
    if isinstance(value, (list, tuple)):
        return _sanitize_sequence_items(value, _sanitize_env_payload)
    if isinstance(value, (set, frozenset)):
        return [_sanitize_env_payload(v) for v in value]
    if isinstance(value, str):
        return _redact_secret_text(value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return _redact_secret_text(bytes(value).decode("utf-8", errors="replace"))
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if (value == value and abs(value) != float("inf")) else None
    if isinstance(value, Path):
        return _redact_secret_text(str(value))
    item_fn = getattr(value, "item", None)
    if callable(item_fn):
        try:
            scalar = item_fn()
            if scalar is not value:
                return _sanitize_env_payload(scalar)
        except Exception:
            pass
    return _redact_secret_text(str(value))


redact_secret_text = _redact_secret_text
redact_url_userinfo = _redact_url_userinfo
sanitize_json_structure = _sanitize_json_structure
sanitize_env_payload = _sanitize_env_payload

__all__ = [
    "_is_sensitive_key",
    "_unique_sanitized_key",
    "_redact_url_userinfo",
    "_decode_flag_candidate",
    "_is_sensitive_cli_flag_arg",
    "_sanitize_sequence_items",
    "_sanitize_json_structure",
    "_redact_secret_text",
    "_sanitize_env_payload",
    "redact_secret_text",
    "redact_url_userinfo",
    "sanitize_json_structure",
    "sanitize_env_payload",
]
