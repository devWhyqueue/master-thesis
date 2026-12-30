"""Pytest path setup, including exp-49's synthetic world."""

from __future__ import annotations

import sys
from pathlib import Path

_CODE = Path(__file__).resolve().parents[1] / "code"
_WORLD = _CODE.parents[3] / "02_mitigation" / "49_intended_mitigation" / "tests"
for _path in (_WORLD, _CODE):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import _bootstrap  # noqa: E402,F401
