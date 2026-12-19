"""Paired BRACS GCL pilot. Run from exp-49 with exp-52/code on PYTHONPATH."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import NamedTuple

import _bootstrap  # noqa: F401
import numpy as np
import torch
import torch.nn.functional as functional

from efficient_lora import Recipe, seeds
from efficient_lora.training.encoder import GradientProbe, seeded_encoder
from efficient_lora.training.recipe import Loop, make_optimizer, train_segments
from intended import load_protocol_config
from mitigation.data import eval_arm, load_shard, train_arm
from mitigation.encoder import pool_tokens
from mitigation.images import decode_images, decode_transform, normalize_batch
from mitigation.methods import CosineHead, gcl_delta, gcl_logits, sample_weights
from mitigation.train import forward_embeddings
from mitigation.train.stage1_step import StepModel
from prevalence import patients_per_class

SIGMA = 0.05
RECIPES = ("original", "slow", "mix", "slow_mix")
STOPS = [25, 75]
LOGGER = logging.getLogger(__name__)


class Trial(NamedTuple):
    """Matched allocation and training settings."""

    split: int
    draw: int
    arm: str
    recipe: str
    output: Path

    @property
    def path(self) -> Path:
        """Directory dedicated to the current trajectory."""
        return self.output / f"{self.arm}-{self.split}-{self.draw}-{self.recipe}"


def paper_logits(
    cosine: torch.Tensor,
    gaps: torch.Tensor,
    generator: torch.Generator,
    raw_sigma: float | None = None,
) -> torch.Tensor:
    """Apply section 4.2's cloud, optionally matching the original pre-clip amplitude."""
    noise = torch.randn(cosine.shape, device=cosine.device, generator=generator)
    span = gaps.max()
    normalized = gaps / torch.where(span > 0, span, 1.0)
    multiplier = 1.0 if raw_sigma is None else 3 * raw_sigma * span
    return 30 * (cosine - multiplier * normalized * (noise / 3).clamp(-1, 1).abs())


def _cloud(cosine, gaps, clouds, recipe):
    if recipe in ("paper_mix", "slow_paper_mix"):
        return paper_logits(cosine, gaps, clouds)
    if recipe == "slow_matched_mix":
        return paper_logits(cosine, gaps, clouds, SIGMA)
    return gcl_logits(cosine, gaps, 30, SIGMA, clouds)


def _training_step(model: StepModel, counts: np.ndarray, trial: Trial):
    device = model.images.device
    gaps = torch.as_tensor(gcl_delta(counts), device=device, dtype=torch.float32)
    clouds = torch.Generator(device=device).manual_seed(trial.draw)
    partners = torch.Generator().manual_seed(17000 + trial.draw)
    mixing = np.random.default_rng(17000 + trial.draw)

    def loss(index: torch.Tensor) -> torch.Tensor:
        """Use one cloud draw per example, including for mixed targets."""
        labels = model.y_t[index]
        batch = normalize_batch(model.images[index], model.mean, model.std)
        if "mix" in trial.recipe:
            order = torch.randperm(len(index), generator=partners)
            fraction = float(mixing.beta(1, 1))
            batch = fraction * batch + (1 - fraction) * batch[order]
            labels = functional.one_hot(labels, len(counts)).float()
            labels = fraction * labels + (1 - fraction) * labels[order]
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            cosine = model.head(pool_tokens(model.encoder(batch)))
            logits = _cloud(cosine, gaps, clouds, trial.recipe)
            return functional.cross_entropy(logits, labels)

    return loss


def _train(model: StepModel, counts: np.ndarray, trial: Trial, export):
    rate = 1e-5 if "slow" in trial.recipe else 1e-4
    recipe = Recipe(trial.recipe, "random", rate, 1e-4)
    optimizer, scheduler = make_optimizer(model.encoder, model.head, recipe, 600)
    probe = GradientProbe(model.encoder, optimizer)
    weights = sample_weights(model.y_t.cpu().numpy(), len(counts), "power")
    sampler = torch.Generator().manual_seed(trial.draw)
    loop = Loop(weights, optimizer, scheduler, sampler)
    if trial.recipe == "original":
        export(0)
    torch.manual_seed(seeds(trial.split, trial.draw).head)
    stops = [25] if trial.recipe in FOLLOW_UP else STOPS
    train_segments(stops, _training_step(model, counts, trial), loop, export)
    if probe.active[-1] != probe.tensors:
        raise RuntimeError("Missing LoRA gradients")


def _exporter(model: StepModel, validation: torch.Tensor, trial: Trial):
    def export(step: int) -> None:
        """Keep validation and training features for matched readouts."""
        context = (model.mean, model.std, model.images.device)
        features = {
            "train": forward_embeddings(model.encoder, model.images, *context),
            "validation": forward_embeddings(model.encoder, validation, *context),
        }
        if not all(torch.isfinite(x).all() for x in features.values()):
            raise ValueError("Nonfinite embeddings")
        torch.save(features, trial.path / f"{step}.pt")
        LOGGER.info("Saved %s at step %d", trial.path, step)

    return export


def _run(trial: Trial) -> None:
    config = load_protocol_config("configs/bracs.yaml")
    shard = load_shard(config, trial.split)
    paths, labels, counts = train_arm(
        shard, trial.split, trial.draw, patients_per_class(config), trial.arm
    )
    val_paths, val_labels = eval_arm(shard.val_df, shard.classes)
    seed = seeds(trial.split, trial.draw)
    device = torch.device("cuda")
    encoder, data, width = seeded_encoder(config, device, seed.adapter)
    torch.manual_seed(seed.head)
    head = CosineHead(width, len(counts)).to(device)
    transform = decode_transform(data)
    images = decode_images(paths, transform).to(device)
    validation = decode_images(val_paths, transform)
    model = StepModel(
        encoder,
        head,
        images,
        torch.from_numpy(labels).to(device),
        tuple(data["mean"]),
        tuple(data["std"]),
    )
    trial.path.mkdir(parents=True, exist_ok=True)
    np.savez(
        trial.path / "rows.npz", train=labels, validation=val_labels, counts=counts
    )
    _train(model, counts, trial, _exporter(model, validation, trial))
    (trial.path / "complete").touch()


FOLLOW_UP = ("slow_confirm", "slow_paper_mix", "slow_matched_mix")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=int, choices=range(30))
    parser.add_argument("output", type=Path)
    parser.add_argument("--draw", type=int, default=0)
    args = parser.parse_args()
    group, split = divmod(args.index, 3)
    settings = [("r100", name) for name in RECIPES]
    settings.extend([("r1", "original"), ("r1", "slow"), ("r100", "paper_mix")])
    settings.extend(("r100", name) for name in FOLLOW_UP)
    arm, recipe = settings[group]
    _run(Trial(split, args.draw, arm, recipe, args.output))
