"""Make this diagnostic and its experiment dependencies importable in pytest."""

import runpy
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_SOURCE = _HERE.parents[2] / "52_efficient_lora" / "code"
runpy.run_path(str(_SOURCE / "_bootstrap.py"))
sys.path.insert(0, str(_HERE))
