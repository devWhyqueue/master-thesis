"""Make exp-49's ``intended`` (with the packages it builds on) and this study importable."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

_OWN_CODE = Path(__file__).resolve().parent
_INTENDED_CODE = (
    _OWN_CODE.parents[3] / "02_mitigation" / "49_intended_mitigation" / "code"
)

runpy.run_path(str(_INTENDED_CODE / "_bootstrap.py"))
for _path in (_INTENDED_CODE, _OWN_CODE):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
