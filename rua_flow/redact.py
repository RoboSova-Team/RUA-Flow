"""Secret and proxy-credential redaction helpers built on vendored `freefall.redact`."""

from __future__ import annotations

import os
import re
from collections.abc import Iterable
from typing import Any
from urllib.parse import unquote, urlsplit

from ._vendor.freefall.redact import MARK, proxy_passwords, redact as _ff_redact

_URL_SCHEME = r"\b(?:https?|wss?|socks4a?|socks5h?)://"
_URL_SUFFIX_RE = re.compile(rf'({_URL_SCHEME}[^\s"<>?#]*)[?#][^\s"<>]*', re.I)
_URL_USERINFO_RE = re.compile(rf'({_URL_SCHEME})[^/\s"<>]+@', re.I)
_PROXY_ENV_NAMES = (
    "RUA_FLOW_PROXY",
    "RUA_FLOW_DECIDER_PROXY",
    "RUA_FLOW_JEV_PROXY",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
)


def _extract_url_secrets(raw_url: str) -> list[str]:
    url = (raw_url or "").strip()
    if not url:
        return []
    try:
        parts = urlsplit(url if "://" in url else f"//{url}")
    except ValueError:
        return []
    out: list[str] = []
    if parts.password:
        out.extend((parts.password, unquote(parts.password)))
    return out


def redact_url(url: str | None) -> str:
    """Keep only the scheme, host, port and path of an endpoint for display."""
    if not url:
        return ""
    try:
        parts = urlsplit(url.strip())
        if not parts.scheme or not parts.hostname:
            return MARK
        host = parts.netloc.rsplit("@", 1)[-1]
        return parts._replace(netloc=host, query="", fragment="").geturl()
    except ValueError:
        return MARK


def redact_log_urls(value: Any) -> Any:
    """Scrub URLs in JSON log records without changing live session data."""
    if isinstance(value, str) and "://" in value:
        # Signed URLs can use arbitrary parameter names. Remove the entire suffix.
        cleaned = _URL_SUFFIX_RE.sub(r"\1", value)
        return _URL_USERINFO_RE.sub(rf"\1{MARK}@", cleaned)
    if isinstance(value, dict):
        return {redact_log_urls(k): redact_log_urls(v) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_log_urls(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_log_urls(item) for item in value)
    return value


def redact_text(text: str, extra: Iterable[str] = ()) -> str:
    """Scrub keys, proxy passwords, URL userinfo, query strings and fragments."""
    if not text:
        return text
    secrets: list[str] = [*proxy_passwords()]
    for env_name in _PROXY_ENV_NAMES:
        val = os.environ.get(env_name, "")
        if val:
            secrets.extend(_extract_url_secrets(val))
    for item in extra:
        if not item:
            continue
        secrets.append(item)
        secrets.extend(_extract_url_secrets(item))
    return _ff_redact(redact_log_urls(text), extra=secrets)
