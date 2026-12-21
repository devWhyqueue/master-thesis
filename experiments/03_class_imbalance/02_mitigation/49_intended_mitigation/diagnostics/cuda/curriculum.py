"""Isolate the level-check correction before changing timing, threshold or augmentation."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import NamedTuple

import _bootstrap  # noqa: F401
import torch
from imbalance_benchmark.common import write_json

from controls import DEVICE, RATES, Allocation, embed, fit, protocol
from lora_ablation import CUDA_MICRO_BATCH
from lora_ablation.frozen_cuda import _load_frozen_encoder
from lora_ablation.heads import extraction_transform
from mitigation import train_hparams
from mitigation.images import decode_images
from mitigation.methods import augment

LOGGER = logging.getLogger(__name__)


class Trial(NamedTuple):
    """Fixed protocol for one CUDA trajectory."""

    name: str
    rate: float
    probability: float
    gamma: float = 0.6
    scale: int = 10
    original_timing: bool = False
    growing: bool = True


def trials(dataset: str, rate: float) -> list[Trial]:
    """The first trial changes only the number of examples in each check."""
    p = 1.0 if dataset == "bracs" else 0.5
    return [
        Trial("growing", RATES[0], p, original_timing=True),
        Trial("corrected", rate, p),
        Trial("threshold", rate, p, gamma=0.4),
        Trial("probability", rate, 1.5 - p),
        Trial("magnitude", rate, p, scale=20),
        Trial("legacy", RATES[0], p, original_timing=True, growing=False),
        Trial("default_rate", RATES[0], p),
    ]


def select_rate(records: list[dict]) -> float:
    """Choose one shared learning rate by average CE validation BA, smaller on ties."""
    if sorted(r["split"] for r in records) != [0, 1, 2]:
        raise ValueError("Expected three splits")
    return max(RATES, key=lambda lr: sum(r["scores"][str(lr)]["ce"] for r in records))


def passes(correct: int, n: int, trial: Trial) -> bool:
    """Use strict acceptance in the authors' code and inclusive in the isolated ablation."""
    return (
        correct >= trial.gamma * n
        if trial.original_timing
        else correct > trial.gamma * n
    )


def check_sizes(level: int, growing: bool = True) -> list[int]:
    """Return T times (strength + 1), including the check at strength zero."""
    return [10 * (s + 1) if growing else 10 for s in range(level + 1)]


class Curriculum:
    """Train with fresh image augmentations and reuse frozen features for untouched rows."""

    def __init__(self, data: Allocation, trial: Trial, batch_size: int):
        self.trial = trial
        self.encoder, self.transform = _load_frozen_encoder(DEVICE)
        self.images = decode_images(
            data.paths, extraction_transform(self.transform)
        ).to(DEVICE)
        self.labels = torch.from_numpy(data.labels).to(DEVICE)
        self.indices = [
            torch.where(self.labels == c)[0] for c in range(len(data.counts))
        ]
        self.levels = torch.zeros(len(data.counts), dtype=torch.long, device=DEVICE)
        self.generator = torch.Generator(device=DEVICE).manual_seed(0)
        self.interval = -(-len(data.labels) // batch_size) * batch_size
        self.offset = batch_size if trial.original_timing else 0
        self.seen = 0
        self.history = []
        self.augmented = 0

    def _augment(self, rows: torch.Tensor, strengths: list[int]) -> torch.Tensor:
        patches = torch.stack(
            [
                augment(image, level, self.trial.scale, self.generator)
                for image, level in zip(
                    self.images[rows].unbind(), strengths, strict=True
                )
            ]
        )
        return embed(self.encoder, self.transform, patches)

    def _passes(self, head: torch.nn.Module, c: int, level: int) -> bool:
        indices = self.indices[c]
        for strength, n in enumerate(check_sizes(level, self.trial.growing)):
            positions = torch.randint(
                len(indices), (n,), generator=self.generator, device=DEVICE
            )
            features = self._augment(indices[positions], [strength] * n)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                correct = int((head(features).argmax(1) == c).sum().item())
            if not passes(correct, n, self.trial):
                return False
        return True

    def _update(self, head: torch.nn.Module) -> None:
        levels = self.levels.tolist()
        for c, level in enumerate(levels):
            delta = 1 if self._passes(head, c, level) else -1
            levels[c] = max(0, min(10, level + delta))
        self.levels = torch.tensor(levels, device=DEVICE)
        self.history.append(levels)
        LOGGER.info("Rows %d, levels %s", self.seen, levels)

    @torch.no_grad()
    def apply(
        self, head: torch.nn.Module, rows: torch.Tensor, batch: torch.Tensor
    ) -> None:
        """Update at epoch boundaries and replace selected batch features in place."""
        if (self.seen + self.offset) % self.interval == 0:
            self._update(head)
        self.seen += len(rows)
        levels = self.levels[self.labels[rows]]
        draws = torch.rand(len(rows), generator=self.generator, device=DEVICE)
        selected = torch.where((draws < self.trial.probability) & (levels > 0))[0]
        if len(selected):
            self.augmented += len(selected)
            batch[selected] = self._augment(
                rows[selected], levels[selected].tolist()
            ).to(batch.dtype)


def _run(output: Path, dataset: str, index: int) -> None:
    candidate, split = divmod(index, 3)
    records = [
        json.loads((output / f"{dataset}-{s}.json").read_text()) for s in range(3)
    ]
    trial = trials(dataset, select_rate(records))[candidate]
    recipe = train_hparams(protocol(dataset), "stage1")._replace(
        lr=trial.rate, micro_batch=CUDA_MICRO_BATCH
    )
    data = Allocation(
        **torch.load(
            output / f"{dataset}-{split}.pt", map_location="cpu", weights_only=False
        )
    )
    LOGGER.info("Split %d, %s", split, trial)
    curriculum = Curriculum(data, trial, recipe.batch_size)
    ba = fit(data, recipe, False, curriculum.apply)
    if curriculum.seen != recipe.steps * recipe.batch_size or not curriculum.augmented:
        raise ValueError("Invalid training exposure")
    result = dict(
        dataset=dataset,
        split=split,
        trial=trial._asdict(),
        ba=ba,
        levels=curriculum.history,
        augmented=curriculum.augmented,
        seen=curriculum.seen,
    )
    write_json(output / f"{dataset}-{split}-{trial.name}.json", result)
    LOGGER.info("Validation BA %.4f", ba)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("dataset", choices=["bracs", "tcga_ut"])
    parser.add_argument("index", type=int, choices=range(21))
    args = parser.parse_args()
    _run(args.output, args.dataset, args.index)
