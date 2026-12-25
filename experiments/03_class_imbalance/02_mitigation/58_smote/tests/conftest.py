"""Pytest path setup, including exp-49's synthetic world.

``LOKY_MAX_CPU_COUNT`` below the core count keeps loky from asking Windows for the physical cores;
that WMI query, triggered by scikit-learn's neighbour search, can block forever.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(max(1, (os.cpu_count() or 1) - 1)))

_CODE = Path(__file__).resolve().parents[1] / "code"
_WORLD = _CODE.parents[1] / "49_intended_mitigation" / "tests"
for _path in (_WORLD, _CODE):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import _bootstrap  # noqa: E402,F401
