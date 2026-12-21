"""Source-checkout namespace bridge for vendored Freefall (`rua_flow._vendor.freefall`).

When installed as a wheel, setuptools maps `rua_flow._vendor.freefall` directly
from `rua_flow/_vendor/freefall/src/freefall`. In a raw source checkout, this
bridge exposes the same submodules under `rua_flow._vendor.freefall.*` without
polluting top-level `sys.path` or `import freefall`.
"""

from __future__ import annotations

from pathlib import Path

__version__ = "0.1.0"

_src = Path(__file__).resolve().parent / "src" / "freefall"
if _src.is_dir():
    __path__ = [str(_src)]
