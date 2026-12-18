"""Pytest path setup; exp-52's tiny ViT fixture stands in for Virchow2."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_CODE = _HERE.parents[0] / "code"
if str(_CODE) not in sys.path:
    sys.path.insert(0, str(_CODE))

import _bootstrap  # noqa: E402,F401

_SPEC = importlib.util.spec_from_file_location(
    "efficient_lora_conftest", _HERE.parents[1] / "52_efficient_lora" / "tests" / "conftest.py"
)
assert _SPEC is not None and _SPEC.loader is not None
_EXP52 = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_EXP52)
tiny_vit = _EXP52.tiny_vit
