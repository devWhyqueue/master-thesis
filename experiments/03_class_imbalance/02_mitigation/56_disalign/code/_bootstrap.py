"""Make exp-55's ``gcl_bracs`` (with exp-52's, exp-49's, exp-45's and exp-40's packages) and this study importable."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

_OWN_CODE = Path(__file__).resolve().parent
_GCL_CODE = _OWN_CODE.parents[1] / "55_gcl_bracs" / "code"

runpy.run_path(str(_GCL_CODE / "_bootstrap.py"))
for _path in (_GCL_CODE, _OWN_CODE):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
