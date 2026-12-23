"""Make the update-budget diagnostic and its sibling diagnostics importable in pytest."""

import runpy
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_SOURCE = _HERE.parents[2] / "52_efficient_lora" / "code"
runpy.run_path(str(_SOURCE / "_bootstrap.py"))
for _path in (_HERE.parent / "gcl", _HERE.parent / "cuda", _HERE):
    sys.path.insert(0, str(_path))
