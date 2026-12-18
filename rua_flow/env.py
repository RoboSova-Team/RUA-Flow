"""Environment variable helpers (`RUA_FLOW_*`)."""

from __future__ import annotations

import os

PRIMARY_PREFIX = "RUA_FLOW_"


def env_raw(suffix: str, *, fallback: tuple[str, ...] = ()) -> str | None:
    """Return raw value of the first present env var (preserving explicit empty strings)."""
    for key in (f"{PRIMARY_PREFIX}{suffix}", *fallback):
        if key in os.environ:
            return os.environ[key]
    return None


def env_str(suffix: str, default: str = "", *, fallback: tuple[str, ...] = ()) -> str:
    """Return the first non-empty env var matching `RUA_FLOW_<suffix>` or fallback names."""
    for key in (f"{PRIMARY_PREFIX}{suffix}", *fallback):
        val = os.environ.get(key)
        if val is not None and val != "":
            return val
    return default


def env_opt(suffix: str, *, fallback: tuple[str, ...] = ()) -> str | None:
    """Return the first non-empty env var matching `RUA_FLOW_<suffix>` or None."""
    val = env_str(suffix, "", fallback=fallback)
    return val if val != "" else None


def env_bool(suffix: str, default: bool, *, fallback: tuple[str, ...] = ()) -> bool:
    """Parse boolean flag from `RUA_FLOW_<suffix>` (or explicit fallback names)."""
    for key in (f"{PRIMARY_PREFIX}{suffix}", *fallback):
        raw = os.environ.get(key)
        if raw is not None and raw.strip() != "":
            return raw.strip().lower() in ("1", "true", "yes", "on")
    return default
