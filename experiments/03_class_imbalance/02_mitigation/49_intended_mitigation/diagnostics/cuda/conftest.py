"""Make exp-49 and the isolated diagnostic importable in pytest."""

import runpy
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
runpy.run_path(str(_HERE.parents[1] / "code" / "_bootstrap.py"))
sys.path.insert(0, str(_HERE))
