#!/usr/bin/env python3
"""Headless multi-benchmark episode runner for RUA-Flow (LIBERO, LIBERO-Pro 2.0, RoboCasa, RoboTwin)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rua_flow.cli import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main(["bench", *sys.argv[1:]]))
