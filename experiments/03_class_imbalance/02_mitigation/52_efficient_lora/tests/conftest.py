"""Pytest path setup and a tiny ViT standing in for Virchow2."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_HERE = Path(__file__).resolve().parent
_CODE = _HERE.parents[0] / "code"
_INTENDED_TESTS = _HERE.parents[1] / "49_intended_mitigation" / "tests"
for _path in (_CODE, _HERE, _INTENDED_TESTS):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import _bootstrap  # noqa: E402,F401
import timm  # noqa: E402

from mitigation import encoder as mitigation_encoder  # noqa: E402


@pytest.fixture
def tiny_vit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace the pinned Virchow2 load with a 2-block ViT on 32x32 inputs (token output, 5+ tokens)."""

    def load(uni2h: bool, device: object, virchow2: object) -> object:
        model = timm.create_model(
            "vit_tiny_patch16_224", pretrained=False, img_size=32, patch_size=8, depth=2, num_classes=0, global_pool=""
        )
        model.pretrained_cfg = {**model.pretrained_cfg, "input_size": (3, 32, 32), "crop_pct": 1.0}
        return model.to(device)

    monkeypatch.setattr(mitigation_encoder, "_load_base", load)
