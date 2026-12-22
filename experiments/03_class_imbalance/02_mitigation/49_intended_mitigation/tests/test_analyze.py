"""Contrasts, decision rule, input refusals, and rendering of the exp-49 analysis."""

from __future__ import annotations

import shutil

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from imbalance_benchmark.analysis.reporting.clustered_endpoints import _macro_recall_mean
from imbalance_benchmark.common import write_json

from analyze.paths import run_dir, shard_keys

from intended import cuda_paths, lr_paths, sgd_paths
from intended.cuda import PROBABILITIES, arm_rates, candidate_dir, matched_dir
from intended.cuda.select import lock_selection
from intended.analyze import analyze_dataset, contrasts, share_summary, summarize
from intended.analyze import _selected_dirs, _specs
from intended.cuda.crosscheck import crosscheck_dataset
from intended.render import render_results

from intended_world import build_world, patch_freeze_loader, manifest_test_labels, write_record, write_source_records

R = 2_000


def _dist(point: float, replicates: np.ndarray) -> np.ndarray:
    return np.concatenate([[point], replicates])


@pytest.mark.parametrize(
    ("point", "level", "verdict"),
    [(1.2, 0.1, "material"), (0.9, 0.5, "not_material"), (1.2, -0.1, "not_material")],
)
def test_summarize_rule(point: float, level: float, verdict: str) -> None:
    replicates = np.linspace(level, level + 2.0, R)  # 2.5 % quantile sits just above ``level``
    result = summarize(_dist(point, replicates))
    assert result["verdict"] == verdict and result["point"] == point
    assert result["lower"] == pytest.approx(np.quantile(replicates, 0.025))


def test_share_and_full_recovery() -> None:
    assert share_summary(_dist(0.9, np.linspace(0.6, 1.2, R)))["full_recovery"]
    assert not share_summary(_dist(0.5, np.linspace(0.3, 0.7, R)))["full_recovery"]


def _dists(rng: np.random.Generator) -> dict[str, np.ndarray]:
    labels = ["ce:r1", "ce:r100", "la:r100", "bs:r100", "lora_ce:r100", "sgd_ce:r1", "sgd_ce:r100",
              "sgd_cuda:r1", "sgd_cuda:r100", "cpu_sgd_ce:r100"]
    labels += [f"{m}:{a}" for m in ("cuda", "ce_matched") for a in ("r1", "r100")]
    labels += [f"{m}:{a}" for m in ("disalign", "crt", "gcl", "gcl2") for a in ("r1", "r100")]
    return {label: rng.normal(50.0, 1.0, R + 1) for label in labels}


def test_g_zero_for_la_bs() -> None:
    result = contrasts(_dists(np.random.default_rng(0)))["methods"]
    for method in ("la", "bs"):
        assert result[method]["G"]["point"] == 0.0 and result[method]["G_by_construction"]
        assert result[method]["R_minus_G"] == result[method]["R"]
    assert not result["disalign"]["G_by_construction"]


def test_cuda_uses_logistic_reference() -> None:
    dists = _dists(np.random.default_rng(1))
    result = contrasts(dists)
    damage = dists["ce:r1"][0] - dists["ce:r100"][0]
    for name, label in (("cuda", "cuda"), ("cuda_original", "sgd_cuda")):
        recovery = dists[f"{label}:r100"][0] - dists["ce:r100"][0]
        assert result["methods"][name]["R"]["point"] == pytest.approx(recovery)
        assert result["methods"][name]["share"]["point"] == pytest.approx(recovery / damage)
    dists["sgd_ce:r100"] = dists["sgd_ce:r100"] + 5.0
    dists["ce_matched:r100"] = dists["ce_matched:r100"] + 5.0
    assert contrasts(dists)["methods"]["cuda"] == result["methods"]["cuda"]


def test_cuda_secondary_contrasts() -> None:
    dists = _dists(np.random.default_rng(2))
    secondary = contrasts(dists)["cuda_secondary"]
    point = {k: v[0] for k, v in dists.items()}
    assert secondary["augmentation_r100"]["point"] == pytest.approx(point["cuda:r100"] - point["ce_matched:r100"])
    assert secondary["optimizer_r1"]["point"] == pytest.approx(point["ce_matched:r1"] - point["ce:r1"])
    assert secondary["implementation_r1"]["point"] == pytest.approx(point["cuda:r1"] - point["sgd_cuda:r1"])
    assert secondary["minus_bs_r100"]["point"] == pytest.approx(point["cuda:r100"] - point["bs:r100"])
    assert secondary["D_matched"]["point"] == pytest.approx(point["ce_matched:r1"] - point["ce_matched:r100"])


@pytest.fixture
def world(tmp_path, monkeypatch) -> dict:
    patch_freeze_loader(monkeypatch)
    config = build_world(tmp_path)
    write_source_records(config)
    labels = manifest_test_labels(config)
    for roots, stage in ((lr_paths(config), "lr"), (sgd_paths(config), "sgd")):
        for arm, stages in config["mitigation"]["grid"].items():
            for method, params in stages[stage].items():
                for s, d in shard_keys():
                    for param in params:
                        write_record(run_dir(roots[s], arm, method, param, d), labels, labels)
    report = tmp_path / "report"
    _write_cuda_v2(config, labels)
    lock_selection(config, report)
    write_json(report / "preflight_bracs.json", {"passed": True})
    write_json(report / "ce_reproduction_bracs.json", {"passed": True})
    return {"config": config, "report": report}


def _write_cuda_v2(config: dict, labels: np.ndarray) -> None:
    sidecar = {"curriculum": {"history": [{"levels": [1, 2, 3]}], "seen": [4, 4, 4], "augmented": [1, 2, 3]},
               "resources": {"seconds": 1.0}, "hardware": {"device": "cpu"}}
    paths = cuda_paths(config)
    for arm in ("r1", "r100"):
        for s, d in shard_keys():
            for rate in arm_rates(arm):
                for p in PROBABILITIES:
                    directory = candidate_dir(paths[s], arm, rate, p, d)
                    write_record(directory, labels, labels, validation_ba=0.5 + (p == 0.5) * 0.1)
                    write_json(directory / "cuda.json", {**sidecar, "lr": rate, "p": p})
            directory = matched_dir(paths[s], arm, d)
            write_record(directory, labels, labels)
            write_json(directory / "cuda.json", {**sidecar, "lr": arm_rates(arm)[0], "p": 0.0})


def test_analysis_runs_and_renders(world: dict) -> None:
    analysis = analyze_dataset(world["config"], world["report"])
    assert analysis["methods"]["crt"]["R"]["point"] == pytest.approx(0.0)
    methods = ("la", "bs", "disalign", "crt", "gcl", "gcl2", "sgd_cuda")
    assert set(analysis["selection_frequency"]) >= {f"{m}:r100" for m in methods} | {"sgd_cuda:r1"}
    assert sum(analysis["selection_frequency"]["la:r100"].values()) == 30
    assert analysis["cuda_selection"]["r100"]["joint"] == {"lr=0.0001,p=0.5": 30}
    assert analysis["cuda_selection"]["r1"]["lr_at_boundary"] == 30
    assert analysis["cuda_exposure"]["r100"]["augmented_fraction"] == pytest.approx(0.5)
    tex = render_results({"datasets": {"bracs": analysis, "tcga_ut": analysis}})
    assert "BRACS" in tex and "TCGA-UT" in tex and "GCL2" in tex and "tab:cuda" in tex


def test_label_mismatch_refused(world: dict) -> None:
    labels = manifest_test_labels(world["config"])
    wrong = labels[::-1].copy()
    write_record(run_dir(sgd_paths(world["config"])[2], "r100", "ce", None, 5), wrong, wrong)
    with pytest.raises(ValueError, match=r"shard \(2, 5\)"):
        analyze_dataset(world["config"], world["report"])


def test_missing_record_refused(world: dict) -> None:
    missing = run_dir(lr_paths(world["config"])[1], "r100", "la", 1.5, 3)
    shutil.rmtree(missing)
    with pytest.raises(ValueError, match="missing") as error:
        analyze_dataset(world["config"], world["report"])
    assert str(missing) in str(error.value)


def test_missing_arrays_refused(world: dict) -> None:
    broken = run_dir(sgd_paths(world["config"])[0], "r1", "cuda", 0.5, 7)
    (broken / "eval_arrays.npz").unlink()
    with pytest.raises(ValueError, match="missing") as error:
        analyze_dataset(world["config"], world["report"])
    assert str(broken) in str(error.value)


def test_failed_gate_refused(world: dict) -> None:
    write_json(world["report"] / "ce_reproduction_bracs.json", {"passed": False})
    with pytest.raises(ValueError, match="ce_reproduction"):
        analyze_dataset(world["config"], world["report"])


def _degrade(config: dict, directory, labels: np.ndarray, every: int) -> None:
    """Rewrite one record with every ``every``-th test patch wrong and its true stored BA."""
    manifest = pd.read_csv(Path(config["slurm"]["exp2_outputs"]) / "split=0" / "data" / "manifest.csv")
    cases = manifest.query("split == 'test'")["case_id"].astype(str).to_numpy()
    preds = labels.copy()
    preds[::every] = (labels[::every] + 1) % 3
    write_record(directory, labels, preds, test_ba=_macro_recall_mean(labels, preds, cases))


def test_crosscheck_agrees_with_engine(world: dict) -> None:
    config, report = world["config"], world["report"]
    labels = manifest_test_labels(config)
    for s, d in shard_keys():
        _degrade(config, run_dir(lr_paths(config)[s], "r100", "ce", None, d), labels, 2 + (s + d) % 3)
        _degrade(config, run_dir(sgd_paths(config)[s], "r1", "cuda", 0.25, d), labels, 5)
    analysis = analyze_dataset(config, report)
    dirs = _selected_dirs(_specs(config))[1]
    result = crosscheck_dataset(config, analysis, dirs, report)
    assert result["checks"]["cuda_R"]["point"] == pytest.approx(analysis["methods"]["cuda"]["R"]["point"])
    assert result["passed"], {k: v for k, v in result["checks"].items() if not v["passed"]}
