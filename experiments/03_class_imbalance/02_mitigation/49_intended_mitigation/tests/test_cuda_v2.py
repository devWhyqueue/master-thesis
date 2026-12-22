"""Corrected CUDA (cuda-v2): check sizes, strict threshold, epoch timing, level bounds, selection, drivers."""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest
import torch
from imbalance_benchmark.common import write_json

from analyze.paths import shard_keys
from mitigation import TrainHParams
from mitigation.train import ArmBatch

from lora_ablation import frozen_cuda
from lora_ablation.frozen_cuda import CudaTask, encoder_fingerprint

from intended import cuda_paths
from intended import cuda as cuda_v2
from intended.cuda import fit as cuda_fit
from intended.cuda.select import choose, load_selection, lock_selection
from intended.cuda import (
    N_EXTENSION_TASKS,
    N_TASKS,
    PROBABILITIES,
    RATES,
    candidate_dir,
    is_complete,
    matched_dir,
    read_sidecar,
    arm_rates,
    extension_jobs,
    task_jobs,
)
from intended.cuda.curriculum import Curriculum, check_sizes, passes

from intended_world import write_record
from test_frozen_sgd import MEAN, STD, _config, _encoder, _sgd_world

DEVICE = torch.device("cpu")


def _task(n: int = 12, size: int = 32) -> CudaTask:
    images = torch.from_numpy(np.random.default_rng(0).integers(0, 255, (n, 3, size, size), dtype=np.uint8))
    y = np.array([i % 2 for i in range(n)], dtype=np.int64)
    return CudaTask(None, {"mean": MEAN, "std": STD}, ArmBatch([], y, np.bincount(y), 2), images)


def _curriculum(interval: int = 2, batch: int = 4) -> Curriculum:
    settings = {"cuda": (0.6, 10, 10), "interval": interval, "batch_size": batch}
    return Curriculum(_task(), settings, DEVICE)


def _fixed_accuracy(curriculum: Curriculum, monkeypatch, fraction: float) -> list[int]:
    """Predict the checked class on exactly ``fraction`` of each check batch; record batch sizes."""
    sizes: list[int] = []

    def predict(raw: torch.Tensor, head) -> torch.Tensor:
        sizes.append(len(raw))
        hits = round(fraction * len(raw))
        return torch.tensor([predict.c] * hits + [1 - predict.c] * (len(raw) - hits))

    monkeypatch.setattr(curriculum, "_predict", predict)
    real = curriculum._class_passes

    def class_passes(c, head, generator):
        predict.c = c
        return real(c, head, generator)

    monkeypatch.setattr(curriculum, "_class_passes", class_passes)
    return sizes


def test_check_sizes_grow_with_strength() -> None:
    assert check_sizes(0, 10) == [10]
    assert check_sizes(5, 10) == [10, 20, 30, 40, 50, 60]


def test_threshold_is_strict() -> None:
    assert not passes(6, 10, 0.6) and passes(7, 10, 0.6)
    for n in range(10, 120, 10):
        assert not passes(round(0.6 * n), n, 0.6) and passes(round(0.6 * n) + 1, n, 0.6)


def test_growing_checks_and_promotion(monkeypatch) -> None:
    curriculum = _curriculum()
    curriculum.levels = torch.tensor([5, 0])
    sizes = _fixed_accuracy(curriculum, monkeypatch, 1.0)
    curriculum.update(None, torch.Generator().manual_seed(0), 0)
    assert sizes == [10, 20, 30, 40, 50, 60, 10]
    assert curriculum.levels.tolist() == [6, 1]


def test_exact_sixty_percent_demotes_within_bounds(monkeypatch) -> None:
    curriculum = _curriculum()
    curriculum.levels = torch.tensor([3, 0])
    sizes = _fixed_accuracy(curriculum, monkeypatch, 0.6)
    curriculum.update(None, torch.Generator().manual_seed(0), 0)
    assert sizes == [10, 10]  # each class stops at its first failed strength
    assert curriculum.levels.tolist() == [2, 0]


def test_level_capped_at_max(monkeypatch) -> None:
    curriculum = _curriculum()
    curriculum.levels = torch.tensor([10, 10])
    _fixed_accuracy(curriculum, monkeypatch, 1.0)
    curriculum.update(None, torch.Generator().manual_seed(0), 0)
    assert curriculum.levels.tolist() == [10, 10]


def test_update_at_each_epoch_start_and_exposure(monkeypatch) -> None:
    curriculum = _curriculum(interval=2, batch=4)
    steps: list[int] = []

    def update(head, generator, step):
        steps.append(step)
        curriculum.levels = torch.tensor([1, 0])

    monkeypatch.setattr(curriculum, "update", update)
    generator = torch.Generator().manual_seed(0)
    for _ in range(5):  # five optimizer steps, two micro-batches of two rows each
        for idx in (torch.tensor([0, 1]), torch.tensor([2, 3])):
            curriculum.augment_batch(idx, None, 1.0, generator)
    assert steps == [0, 2, 4]
    summary = curriculum.summary()
    assert summary["seen"] == [10, 10] and summary["augmented"] == [10, 0]


def test_task_index_covers_every_job_once() -> None:
    jobs = [task_jobs(i) for i in range(N_TASKS)]
    assert len(set(jobs)) == N_TASKS == 240
    assert jobs[0] == ("r1", 0, 0, RATES[0]) and jobs[-1] == ("r100", 2, 9, RATES[-1])
    with pytest.raises(ValueError):
        task_jobs(N_TASKS)


def test_extension_adds_one_lower_rate_at_r1_only() -> None:
    assert arm_rates("r1") == (3e-5, *RATES) and arm_rates("r100") == RATES
    jobs = [extension_jobs(i) for i in range(N_EXTENSION_TASKS)]
    assert len(set(jobs)) == N_EXTENSION_TASKS == 30
    assert jobs[0] == ("r1", 0, 0, 3e-5) and jobs[-1] == ("r1", 2, 9, 3e-5)
    with pytest.raises(ValueError):
        extension_jobs(N_EXTENSION_TASKS)


def test_choose_breaks_ties_low_probability_then_low_rate() -> None:
    scores = {(r, p): 0.5 for r in RATES for p in PROBABILITIES}
    assert choose(scores) == (RATES[0], 0.25)
    scores[(0.003, 1.0)] = 0.6
    assert choose(scores) == (0.003, 1.0)
    scores[(0.001, 0.5)] = scores[(0.0003, 0.5)] = 0.7
    assert choose(scores) == (0.0003, 0.5)


def test_matched_ce_uses_rate_and_no_augmentation(monkeypatch) -> None:
    config = _config()
    original = copy.deepcopy(config)
    calls: list[tuple] = []

    def run(cfg, device, task, param, seeds, method):
        calls.append((cfg["mitigation"]["train"]["stage1"]["lr"], param, method, seeds))

    monkeypatch.setattr(frozen_cuda, "run_frozen_cuda", run)
    cuda_v2.train_matched_ce(config, DEVICE, None, 0.003, (1, 2))
    assert calls == [(0.003, 0.0, "ce", (1, 2))] and config == original


def test_train_cuda_updates_head_only() -> None:
    encoder = _encoder()
    before = encoder_fingerprint(encoder)
    images = torch.from_numpy(np.random.default_rng(0).integers(0, 255, (16, 3, 224, 224), dtype=np.uint8))
    y = np.array([i % 2 for i in range(16)], dtype=np.int64)
    task = CudaTask(encoder, {"mean": MEAN, "std": STD}, ArmBatch([], y, np.bincount(y), 2), images)
    head, curriculum = cuda_v2.train_cuda(_config(), DEVICE, task, (1e-2, 1.0), (0, 1))
    assert encoder_fingerprint(encoder) == before
    assert [h["step"] for h in curriculum.history] == [0, 2]
    assert sum(curriculum.summary()["seen"]) == 4 * 8


def _patch_recipe(monkeypatch) -> None:
    recipe = lambda cfg, stage: TrainHParams(8, 4, 1e-2, 0.0)  # noqa: E731
    for module in (cuda_v2, cuda_fit):
        monkeypatch.setattr(module, "train_hparams", recipe)


def test_fit_task_writes_three_resumable_runs(tmp_path, monkeypatch) -> None:
    config, calls = _sgd_world(tmp_path, monkeypatch)
    _patch_recipe(monkeypatch)
    cuda_fit.fit_cuda_task(config, 121)  # r100, split 0, draw 0, second rate
    paths = cuda_paths(config)[0]
    for p in PROBABILITIES:
        directory = candidate_dir(paths, "r100", RATES[1], p, 0)
        sidecar = read_sidecar(directory)
        assert is_complete(directory) and sidecar["lr"] == RATES[1] and sidecar["p"] == p
        assert sidecar["protocol"] == "cuda-v2" and sidecar["seeds"] == [0, 10000]
        assert sidecar["curriculum"]["history"][0]["step"] == 0
    calls["encoder"] = 0
    cuda_fit.fit_cuda_task(config, 121)
    assert calls["encoder"] == 0


def _selection_world(tmp_path, monkeypatch) -> tuple[dict, object]:
    config, calls = _sgd_world(tmp_path, monkeypatch)
    paths = cuda_paths(config)
    labels = np.zeros(3, dtype=np.int64)
    for arm in ("r1", "r100"):
        for s, d in shard_keys():
            for rate in arm_rates(arm):
                for p in PROBABILITIES:
                    directory = candidate_dir(paths[s], arm, rate, p, d)
                    write_record(directory, labels, labels, validation_ba=0.5 + (rate == 0.001) * 0.1)
                    (directory / "eval_arrays.npz").touch()
                    write_json(directory / "cuda.json", {})
    return config, calls


def test_lock_and_matched_ce(tmp_path, monkeypatch) -> None:
    config, _ = _selection_world(tmp_path, monkeypatch)
    _patch_recipe(monkeypatch)
    report = tmp_path / "report"
    lock = lock_selection(config, report)
    assert json.loads(lock.read_text())["selection"]["r100"]["0-0"]["lr"] == 0.001
    assert load_selection(config, report)["r1"][(2, 9)] == (0.001, 0.25)
    cuda_fit.fit_matched_shard(config, 1, 4, report)
    for arm in ("r1", "r100"):
        sidecar = read_sidecar(matched_dir(cuda_paths(config)[1], arm, 4))
        assert sidecar["lr"] == 0.001 and sidecar["method"] == "ce" and sidecar["p"] == 0.0
    stale = candidate_dir(cuda_paths(config)[0], "r1", 0.003, 1.0, 0)
    write_record(stale, np.zeros(3, dtype=np.int64), np.zeros(3, dtype=np.int64), validation_ba=0.9)
    with pytest.raises(ValueError, match="differs from the lock"):
        load_selection(config, report)


def test_matched_refits_when_the_lock_moves_and_keeps_the_old_run(tmp_path, monkeypatch) -> None:
    config, _ = _selection_world(tmp_path, monkeypatch)
    _patch_recipe(monkeypatch)
    report = tmp_path / "report"
    lock = lock_selection(config, report)
    cuda_fit.fit_matched_shard(config, 1, 4, report)
    paths = cuda_paths(config)[1]
    better = candidate_dir(paths, "r1", 3e-5, 0.25, 4)
    write_record(better, np.zeros(3, dtype=np.int64), np.zeros(3, dtype=np.int64), validation_ba=0.9)
    lock.unlink()
    lock_selection(config, report)
    cuda_fit.fit_matched_shard(config, 1, 4, report)
    assert read_sidecar(matched_dir(paths, "r1", 4))["lr"] == 3e-5
    assert read_sidecar(matched_dir(paths, "r100", 4))["lr"] == 0.001
    old = matched_dir(paths, "r1", 4).with_name("draw_4_superseded_lr0.001")
    assert read_sidecar(old)["lr"] == 0.001
