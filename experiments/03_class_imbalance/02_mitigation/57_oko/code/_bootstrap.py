"""Make exp-55's ``gcl_bracs`` (with the packages it builds on), exp-46's ``ts_nll`` and this study importable."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

_OWN_CODE = Path(__file__).resolve().parent
_MITIGATION = _OWN_CODE.parents[1]
_GCL_CODE = _MITIGATION / "55_gcl_bracs" / "code"
_NLL_CODE = _MITIGATION / "46_ts_noninferiority" / "code"

runpy.run_path(str(_GCL_CODE / "_bootstrap.py"))
for _path in (_NLL_CODE, _GCL_CODE, _OWN_CODE):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
