"""Ensure vendored Freefall and sibling HexaShell checkouts are importable without mutating conda envs."""

from __future__ import annotations

import os
import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent
FREEFALL_ROOT = Path(os.environ.get("FREEFALL_ROOT") or (PACKAGE_ROOT / "_vendor" / "freefall")).expanduser()
FREEFALL_SRC = FREEFALL_ROOT / "src"
HEXASHELL_ROOT = Path(os.environ.get("HEXASHELL_ROOT") or (PROJECT_ROOT.parent / "HexaShell")).expanduser()
ROBODOJO_ROOT = Path(os.environ.get("ROBODOJO_ROOT") or (PROJECT_ROOT.parent / "RoboDojo")).expanduser()


def ensure_paths() -> None:
    for candidate in (PROJECT_ROOT, FREEFALL_SRC, HEXASHELL_ROOT):
        text = str(candidate)
        if candidate.is_dir() and text not in sys.path:
            sys.path.insert(0, text)
