"""Small CPU checks of matched GCL training and validation-only evaluation."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

import evaluate
import fidelity
import screen
import tcga
from mitigation.methods import CosineHead, gcl_delta, gcl_loss
from mitigation.train import Stage1Artifacts
from mitigation.train.stage1_step import StepModel


def _model() -> StepModel:
    images = torch.arange(24, dtype=torch.uint8).reshape(8, 3, 1, 1)
    return StepModel(
        torch.nn.Flatten(),
        CosineHead(3, 2),
        images,
        torch.tensor([0] * 6 + [1] * 2),
        (0.0,) * 3,
        (1.0,) * 3,
    )


@pytest.mark.parametrize("recipe", (*screen.RECIPES, "paper_mix", *screen.FOLLOW_UP))
def test_step(recipe: str, tmp_path: Path) -> None:
    """Verify deterministic gradients and the exp-40 loss without mixup."""
    model = _model()
    trial = screen.Trial(0, 0, "r100", recipe, tmp_path)
    counts = np.array([6, 2])
    loss = screen._training_step(model, counts, trial)(torch.arange(8))
    repeat = screen._training_step(model, counts, trial)(torch.arange(8))
    torch.testing.assert_close(loss, repeat)
    if "mix" not in recipe:
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            cosine = model.head(model.encoder(model.images.float() / 255))
            gaps = torch.as_tensor(gcl_delta(counts)).float()
            expected = gcl_loss(
                cosine, model.y_t, gaps, 30, 0.05, torch.Generator().manual_seed(0)
            )
        torch.testing.assert_close(loss, expected)
    loss.backward()
    gradient = next(model.head.parameters()).grad
    assert gradient is not None and torch.isfinite(gradient).all()


def _features() -> Stage1Artifacts:
    labels = np.array([0] * 6 + [1] * 2)
    features = torch.eye(2)[labels]
    return Stage1Artifacts(
        features,
        labels,
        features,
        labels,
        torch.empty(0, 2),
        np.empty(0),
        np.array([6, 2]),
        {},
        True,
        30,
        0.05,
    )


def test_matched_readout(tmp_path: Path) -> None:
    """Exercise all readout scales and reject incomplete or misaligned inputs."""
    cached = _features()
    labels = cached.train_y
    trial = screen.Trial(0, 0, "r100", "original", tmp_path)
    config = {
        "mitigation": {
            "train": {"stage2": {"steps": 2, "batch_size": 8}},
            "gcl": {"s": 30, "a": 0.9999, "b": 1e-5},
        }
    }
    cases = np.arange(len(labels))
    data = evaluate.Allocation(cases, cases, cached, config, 1, trial)
    matched = tcga._score(data, cached, 0.01)
    assert matched == tcga._score(data, cached, 0.01)
    assert 0.0 <= matched <= 100.0
    results = evaluate._compare(data, cached)
    assert results == evaluate._compare(data, cached)
    assert np.isfinite(evaluate._score(data, cached, None)["validation"])
    assert results["cosine"] == pytest.approx(1.0)
    assert set(results["scores"]) == {"0.05", "0.0", "0.01", "0.02"}
    with pytest.raises(ValueError, match="Mismatched"):
        evaluate._check_rows(cached, labels, labels[::-1], cached.counts)
    with pytest.raises(FileNotFoundError):
        evaluate._checkpoint(data, trial, 25)


def test_tcga_ce_control(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the matched CE training and validation checkpoint should be needed."""
    monkeypatch.setattr(tcga, "CRT", tmp_path / "records")
    root = tmp_path / "lora/split=1/r100_A/draw_2"
    root.mkdir(parents=True)
    trial = screen.Trial(1, 2, "r100", "slow_matched_mix", tmp_path)
    cache = _features()
    cases = np.arange(len(cache.train_y))
    data = evaluate.Allocation(cases, cases, cache, {}, 1002, trial)
    checkpoint = {
        "step": 150,
        "train_y": cache.train_y,
        "val_y": cache.val_y,
        "counts": cache.counts,
        "train_embeddings": cache.train_embeddings + 1,
        "val_embeddings": cache.val_embeddings + 2,
    }
    torch.save(checkpoint, root / "ckpt_150.pt")
    assert tcga._features(data, "frozen") is cache
    ce = tcga._features(data, "ce150")
    torch.testing.assert_close(ce.val_embeddings, cache.val_embeddings + 2)
    mismatch = data._replace(cached=replace(cache, val_y=cache.val_y[::-1]))
    with pytest.raises(ValueError, match="Mismatched"):
        tcga._features(mismatch, "ce150")


def test_paper_cloud() -> None:
    """Verify count normalization, clipping and the zero-gap limit."""
    cosine = torch.zeros(2000, 3)
    gaps = torch.tensor([0.0, 2.0, 4.0])
    draw = torch.Generator().manual_seed(7)
    logits = screen.paper_logits(cosine, gaps, draw)
    noise = torch.randn(cosine.shape, generator=torch.Generator().manual_seed(7))
    expected = -30 * (noise / 3).clamp(-1, 1).abs() * (gaps / 4)
    torch.testing.assert_close(logits, expected)
    assert logits.min() == -30
    torch.testing.assert_close(screen.paper_logits(cosine, gaps * 0, draw), cosine)


def test_patient_paired_recall() -> None:
    """Two correct patches from one patient count like one miss from another."""
    labels = np.array([0, 0, 0, 1, 2, 3, 4, 5, 6])
    patients = np.array([0, 0, 1, 2, 3, 4, 5, 6, 7])
    predictions = labels.copy()
    predictions[2] = 1
    weights = np.ones((8, 2))
    weights[1, 1] = 3
    design = fidelity.Validation(
        fidelity.PatientWeights(patients, weights),
        fidelity.case_class_divisor(patients, labels),
    )
    actual = fidelity._accuracy(design, labels, predictions)
    np.testing.assert_allclose(actual, np.array([6.5, 6.25]) * 100 / 7)


def test_matched_cloud_strength() -> None:
    """Keep the original amplitude up to three standard deviations and clip beyond."""
    cosine = torch.zeros(2000, 3)
    gaps = torch.tensor([0.0, 1.5, 4.62])
    draw = torch.Generator().manual_seed(7)
    logits = screen.paper_logits(cosine, gaps, draw, raw_sigma=0.01)
    noise = torch.randn(cosine.shape, generator=torch.Generator().manual_seed(7))
    expected = -30 * noise.clamp(-3, 3).abs() * 0.01 * gaps
    torch.testing.assert_close(logits, expected)
