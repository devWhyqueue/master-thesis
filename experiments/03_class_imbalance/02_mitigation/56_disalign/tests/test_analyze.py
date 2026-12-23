"""Record mapping and alignment, reference checks, paired contrasts and the generated tables."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
from imbalance_benchmark.common import write_run_record

from analyze.paths import shard_keys

from gcl_bracs.analyze import alignment

from disalign_revision.analyze import check_references, contrasts, study_dirs
from disalign_revision.report import render, validation_summary

VALUES = {
    "ce:r1": 42.0,
    "ce:r100": 33.0,
    "bs:r100": 38.0,
    "original:r1": 41.9,
    "original:r100": 34.0,
    "ablation:r1": 41.8,
    "ablation:r100": 35.0,
    "revised:r1": 41.8,
    "revised:r100": 36.0,
}
PUBLISHED = {
    "baseline": {"D": {"point": 9.0}},
    "methods": {
        "bs": {"R": {"point": 5.0}},
        "disalign": {"R": {"point": 1.0}, "G": {"point": -0.1}},
    },
}


def _dists() -> dict[str, np.ndarray]:
    return {k: np.full(11, v) for k, v in VALUES.items()}


def _lock() -> dict:
    keys = [f"{s}-{d}" for s, d in shard_keys()]
    chosen = {"ablation": 2.0, "revised": 3.0}
    return {"selection": {g: {k: {"gamma": v} for k in keys} for g, v in chosen.items()}}


def test_contrasts_are_paired_per_replicate() -> None:
    dists = _dists()
    shared = np.linspace(-3, 3, 11)
    out = contrasts({k: v + shared for k, v in dists.items()})
    expected = {
        "ablation_minus_original": 1.0,
        "revised_minus_ablation": 1.0,
        "revised_minus_original": 2.0,
        "revised_minus_bs": -2.0,
        "original_minus_bs": -4.0,
    }
    for name, value in expected.items():
        block = out["paired"][name]
        assert [block[k] for k in ("point", "lower", "upper")] == pytest.approx([value] * 3)
    revised = out["methods"]["revised"]
    assert revised["R"]["point"] == pytest.approx(3.0)
    assert revised["share"]["point"] == pytest.approx(1 / 3)
    assert revised["R_minus_G"]["point"] == pytest.approx(3.2)
    assert revised["specific_share"]["point"] == pytest.approx(3.2 / 9)
    assert out["remaining_deficit_share"]["point"] == pytest.approx(0.5)
    assert out["balanced_revised_minus_original"]["point"] == pytest.approx(-0.1)


def test_references_must_match_the_published_values() -> None:
    assert check_references(_dists(), PUBLISHED)["R_bs"] == pytest.approx(5.0)
    for path in (("baseline", "D"), ("methods", "bs", "R"), ("methods", "disalign", "G")):
        changed = copy.deepcopy(PUBLISHED)
        node = changed
        for key in path:
            node = node[key]
        node["point"] += 0.02
        with pytest.raises(ValueError, match="does not reproduce"):
            check_references(_dists(), changed)


def test_study_dirs_share_the_balanced_control(tmp_path: Path) -> None:
    dirs = study_dirs({"paths": {"outputs": str(tmp_path)}}, _lock())
    assert dirs["ablation:r1"] == dirs["revised:r1"]
    assert dirs["ablation:r100"][(1, 4)].parts[-2:] == ("r100_disalign2", "draw_4")
    assert dirs["revised:r100"][(1, 4)].parts[-2:] == ("r100_disalign3", "draw_4")
    assert len(set(dirs["revised:r100"].values())) == 30


def _record(path: Path, labels: list[int]) -> Path:
    preds = np.zeros(3, dtype=int)
    test = {"labels": np.asarray(labels), "preds": preds}
    write_run_record(path, {"class_counts": {"a": 2, "b": 1}, "splits": {"test": test}})
    return path


def test_misaligned_records_are_refused(tmp_path: Path) -> None:
    good, bad = _record(tmp_path / "good", [0, 1, 0]), _record(tmp_path / "bad", [1, 0, 0])
    dirs = {label: {k: good for k in shard_keys()} for label in ("ce:r100", "revised:r100")}
    assert alignment(dirs)["shards"] == 30
    dirs["revised:r100"][(2, 9)] = bad
    with pytest.raises(ValueError, match="revised:r100"):
        alignment(dirs)


def test_render_writes_every_table_for_both_datasets() -> None:
    data = contrasts(_dists())
    data["ba"] = {k: {"point": v, "lower": v - 1, "upper": v + 1} for k, v in VALUES.items()}
    third = {"head": 50.0, "body": 40.0, "tail": 30.0}
    data["thirds"] = {k: third for k in VALUES}
    counts = {"1.5": 10, "2": 20, "3": 0, "4": 0}
    data["selection_frequency"] = {m: counts for m in ("original", "ablation", "revised")}
    text = render({"datasets": {"bracs": data, "tcga_ut": data}})
    for name in ("BA", "Recovery", "Paired", "Thirds", "Strengths", "Validation", "Penalty"):
        assert f"{{\\Table{name}}}" in text
    assert text.count("\\emph{BRACS}") == text.count("\\emph{TCGA-UT}") == 6
    assert "Revised $-$ balanced sampling & -2.00 [-2.00, -2.00] & deficit" in text
    assert "Revised DisAlign & -- & -- & 10 & 20 & 0 & 0" in text


def test_validation_summary_matches_the_diagnostic_means() -> None:
    expected = {"ce": 35.04, "original": 36.18, "lbfgs": 36.86, "ablation": 38.74, "bs": 42.59}
    means = validation_summary("bracs").mean()
    assert {k: round(means[k], 2) for k in expected} == expected
    assert round(means["revised"], 3) == 39.386
