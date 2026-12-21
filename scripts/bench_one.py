#!/usr/bin/env python3
"""Legacy single-episode RoboDojo runner. New runs can use rua-flow run --dataset robodojo."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rua_flow.backends.robodojo import main, summarize, validate_tag  # noqa: E402,F401

if __name__ == "__main__":
    raise SystemExit(main())
