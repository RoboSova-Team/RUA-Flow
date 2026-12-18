"""Secret and proxy-credential redaction helpers built on `freefall.redact`."""

from __future__ import annotations

import os
import re
from collections.abc import Iterable
from urllib.parse import unquote, urlsplit

from freefall.redact import MARK, proxy_passwords, redact as _ff_redact

_URL_USERINFO_RE = re.compile(r"(\b(?:https?|socks4a?|socks5h?)://)([^/\s@\"'<>]+)@", re.I)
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


def redact_text(text: str, extra: Iterable[str] = ()) -> str:
    """Scrub API keys, configured proxy passwords, and URL userinfo from `text`."""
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
    cleaned = _URL_USERINFO_RE.sub(rf"\1{MARK}@", text)
    return _ff_redact(cleaned, extra=secrets)
