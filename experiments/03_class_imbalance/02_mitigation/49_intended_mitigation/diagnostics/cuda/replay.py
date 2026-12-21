"""Check BRACS using the original full 64-image forward passes on H100."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import torch
from imbalance_benchmark.common import write_json

from controls import Allocation, fit, protocol, embed
from curriculum import Curriculum, select_rate, trials
from lora_ablation import CUDA_MICRO_BATCH
from mitigation import train_hparams
from mitigation.methods import cuda_batch


class FullBatch(Curriculum):
    """Retain the original batch composition even for unchanged images."""

    @torch.no_grad()
    def apply(
        self, head: torch.nn.Module, rows: torch.Tensor, batch: torch.Tensor
    ) -> None:
        """Recompute every feature using the exp-45 image path."""
        if (self.seen + self.offset) % self.interval == 0:
            self._update(head)
        self.seen += len(rows)
        patches = cuda_batch(
            self.images[rows],
            self.levels[self.labels[rows]],
            self.trial.probability,
            self.trial.scale,
            self.generator,
        )
        batch.copy_(embed(self.encoder, self.transform, patches))


def _run(output: Path, index: int) -> None:
    split, candidate = divmod(index, 6)
    records = [json.loads((output / f"bracs-{s}.json").read_text()) for s in range(3)]
    trial = trials("bracs", select_rate(records))[candidate]
    data = Allocation(
        **torch.load(
            output / f"bracs-{split}.pt", map_location="cpu", weights_only=False
        )
    )
    recipe = train_hparams(protocol("bracs"), "stage1")._replace(
        lr=trial.rate, micro_batch=CUDA_MICRO_BATCH
    )
    state = FullBatch(data, trial, recipe.batch_size)
    ba = fit(data, recipe, False, state.apply)
    prefix = "replay" if split == 0 else f"replay-{split}"
    write_json(
        output / f"{prefix}-{trial.name}.json",
        dict(
            ba=ba,
            trial=trial._asdict(),
            gpu=torch.cuda.get_device_name(),
            levels=state.history,
            seen=state.seen,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("dataset", choices=["bracs"])
    parser.add_argument("index", type=int, choices=[0, 1, 5, 6, 7, 11, 12, 13, 17])
    args = parser.parse_args()
    _run(args.output, args.index)
