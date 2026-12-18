"""Make exp-52's ``efficient_lora`` (with exp-49's, exp-45's and exp-40's packages) and this study importable."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

_OWN_CODE = Path(__file__).resolve().parent
_EFFICIENT_CODE = _OWN_CODE.parents[1] / "52_efficient_lora" / "code"

runpy.run_path(str(_EFFICIENT_CODE / "_bootstrap.py"))
for _path in (_EFFICIENT_CODE, _OWN_CODE):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
