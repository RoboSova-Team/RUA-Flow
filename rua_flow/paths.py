"""Ensure optional sibling checkouts are importable without overriding installed packages."""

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
    """Append local checkout paths without inserting ahead of site-packages or polluting top-level `freefall`."""
    candidates: list[Path] = []
    if (PROJECT_ROOT / "pyproject.toml").is_file():
        candidates.append(PROJECT_ROOT)
    if os.environ.get("FREEFALL_ROOT"):
        candidates.append(FREEFALL_SRC)
    if HEXASHELL_ROOT.is_dir():
        candidates.append(HEXASHELL_ROOT)
    for candidate in candidates:
        text = str(candidate)
        if candidate.is_dir() and text not in sys.path:
            sys.path.append(text)
