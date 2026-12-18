"""Make exp-53's ``lora_tcga`` (with exp-52's ``efficient_lora`` and its sources) and this study importable."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

_OWN_CODE = Path(__file__).resolve().parent
_TCGA_CODE = _OWN_CODE.parents[1] / "53_efficient_lora_tcga_ut" / "code"

runpy.run_path(str(_TCGA_CODE / "_bootstrap.py"))
for _path in (_TCGA_CODE, _OWN_CODE):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
