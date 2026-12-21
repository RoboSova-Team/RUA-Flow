"""Pluggable simulator & robot backends for RUA-Flow."""

from __future__ import annotations

from typing import Any

__all__ = ["HexaShellBenchBackend"]


def __getattr__(name: str) -> Any:
    if name == "HexaShellBenchBackend":
        from .hexashell_bench import HexaShellBenchBackend

        return HexaShellBenchBackend
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
