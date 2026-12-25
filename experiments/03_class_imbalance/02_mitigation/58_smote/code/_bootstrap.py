"""Make exp-57's ``oko_readout`` (with the packages it builds on) and this study importable."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

_OWN_CODE = Path(__file__).resolve().parent
_OKO_CODE = _OWN_CODE.parents[1] / "57_oko" / "code"

runpy.run_path(str(_OKO_CODE / "_bootstrap.py"))
for _path in (_OKO_CODE, _OWN_CODE):
    if str(_path) in sys.path:
        sys.path.remove(str(_path))
    sys.path.insert(0, str(_path))
