"""CUDA's per-class levels of learning with the corrected check, and the exposure record.

At strength s a class check draws ``base * (s + 1)`` samples; a class passes only with strictly
more than ``gamma`` of them correct at every strength up to its level (paper, algorithms 1-2, and
the authors' code). Levels update at the start of every nominal epoch, step 0 included.
"""

from __future__ import annotations

import logging
from typing import Any

import torch

from mitigation.encoder import pool_tokens
from mitigation.images import normalize_batch
from mitigation.methods import augment

from lora_ablation.frozen_cuda import CudaTask

logger = logging.getLogger(__name__)

__all__ = ["Curriculum", "check_sizes", "passes"]


def check_sizes(level: int, base: int) -> list[int]:
    """Samples per check at strengths 0..level: base (s + 1), as in the authors' code."""
    return [base * (s + 1) for s in range(level + 1)]


def passes(correct: int, n: int, gamma: float) -> bool:
    """Strictly more than ``gamma`` of ``n`` correct; rounding removes float noise in gamma * n."""
    return correct > round(gamma * n, 9)


class Curriculum:
    """Per-class levels of learning, their update history and per-class augmentation counts."""

    def __init__(self, task: CudaTask, settings: dict[str, Any], device: torch.device):
        self.task, self.device = task, device
        self.gamma, self.base, self.max_strength = settings["cuda"]
        self.interval, self.batch_size = settings["interval"], settings["batch_size"]
        self.labels = torch.from_numpy(task.arm.y).to(device)
        num_classes = task.arm.num_classes
        self.rows = [torch.where(self.labels == c)[0] for c in range(num_classes)]
        self.levels = torch.zeros(num_classes, dtype=torch.long, device=device)
        self.history: list[dict[str, Any]] = []
        self.seen = torch.zeros(num_classes, dtype=torch.long)
        self.augmented = torch.zeros(num_classes, dtype=torch.long)
        self._rows_seen = 0

    @torch.no_grad()
    def _predict(self, raw: torch.Tensor, head: torch.nn.Module) -> torch.Tensor:
        mean, std = self.task.data_config["mean"], self.task.data_config["std"]
        with torch.autocast(
            device_type=self.device.type,
            dtype=torch.bfloat16,
            enabled=self.device.type == "cuda",
        ):
            features = pool_tokens(self.task.encoder(normalize_batch(raw, mean, std)))
            return head(features).argmax(dim=-1)

    def _class_passes(
        self, c: int, head: torch.nn.Module, generator: torch.Generator
    ) -> bool:
        rows = self.rows[c]
        for strength, n in enumerate(check_sizes(int(self.levels[c]), self.base)):
            picks = rows[
                torch.randint(len(rows), (n,), generator=generator, device=self.device)
            ]
            batch = torch.stack(
                [
                    augment(self.task.images[i], strength, self.max_strength, generator)
                    for i in picks
                ]
            )
            correct = int((self._predict(batch, head) == c).sum())
            if not passes(correct, n, self.gamma):
                return False
        return True

    def update(
        self, head: torch.nn.Module, generator: torch.Generator, step: int
    ) -> None:
        """Raise a class's level after a full pass, lower it otherwise, within 0..max_strength."""
        levels = self.levels.tolist()
        for c, rows in enumerate(self.rows):
            if len(rows):
                delta = 1 if self._class_passes(c, head, generator) else -1
                levels[c] = max(0, min(self.max_strength, levels[c] + delta))
        self.levels = torch.tensor(levels, dtype=torch.long, device=self.device)
        self.history.append({"step": step, "levels": levels})
        logger.info("cuda-v2 levels at step %d: %s", step, levels)

    def augment_batch(
        self,
        idx: torch.Tensor,
        head: torch.nn.Module,
        p: float,
        generator: torch.Generator,
    ) -> torch.Tensor:
        """Update at each epoch start, then augment each row at its class level with probability p."""
        step, offset = divmod(self._rows_seen, self.batch_size)
        self._rows_seen += len(idx)
        if offset == 0 and step % self.interval == 0:
            self.update(head, generator, step)
        raw, y = self.task.images[idx], self.labels[idx]
        levels = self.levels[y]
        draws = torch.rand(len(idx), generator=generator, device=self.device)
        chosen = torch.where((draws < p) & (levels > 0))[0]
        self.seen += torch.bincount(y.cpu(), minlength=len(self.rows))
        self.augmented += torch.bincount(y[chosen].cpu(), minlength=len(self.rows))
        if not len(chosen):
            return raw
        out = raw.clone()
        for i in chosen.tolist():
            out[i] = augment(raw[i], int(levels[i]), self.max_strength, generator)
        return out

    def summary(self) -> dict[str, Any]:
        """Level trajectory and per-class rows seen and augmented."""
        return {
            "history": self.history,
            "seen": self.seen.tolist(),
            "augmented": self.augmented.tolist(),
        }
