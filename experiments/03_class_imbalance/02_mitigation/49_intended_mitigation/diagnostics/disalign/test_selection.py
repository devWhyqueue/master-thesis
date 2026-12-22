"""Check validation-only strength selection and complete candidate coverage."""

import pandas as pd
import pytest

from summarize import DATASETS, GAMMAS, KEYS, _check, gamma_grid, select


@pytest.fixture
def candidates() -> pd.DataFrame:
    """Provide one complete set of validation results with distinct winners."""
    grid = pd.MultiIndex.from_product(
        [DATASETS, range(3), range(10), GAMMAS], names=[*KEYS, "gamma"]
    )
    data = grid.to_frame(index=False).assign(
        ce=33, bs=39, penalty=0.1, loss=1, initial_loss=2
    )
    data = data.assign(original=34, adam=35 + data.gamma, lbfgs=36 - data.gamma)
    data = data.assign(converged=data.gamma > 0.5, gradient=(data.gamma == 0.5) * 0.01)
    return data


def test_gamma_selection(candidates: pd.DataFrame) -> None:
    """A fixed optimizer can choose only its own gamma and ties go to lower strength."""
    data = candidates
    _check(data)
    results = select(data.iloc[::-1])
    assert len(results) == 60
    assert (results.original_gamma == 0.5).all()
    assert (results.adam_gamma == 2).all()
    assert (results.lbfgs_gamma == 0.5).all()
    assert (results.converged_only == 35).all()
    assert not results.winner_converged.any()
    assert (results.lbfgs_minus_adam == -1.5).all()
    with pytest.raises(ValueError):
        _check(data.iloc[1:])


def test_extension(candidates: pd.DataFrame) -> None:
    """Require paired scores and the same gamma 2 anchor in every draw."""
    extension = candidates.copy()
    extension["gamma"] = extension.gamma.map(dict(zip(GAMMAS, [2, 2.5, 3, 4])))
    extension["adam"] = 35 + extension.gamma
    upper = extension.loc[(extension.dataset == "bracs") & (extension.gamma > 2)]
    extension = pd.concat(
        [extension, upper.assign(gamma=upper.gamma * 2)], ignore_index=True
    )
    grid = gamma_grid(candidates, extension.iloc[::-1])
    assert grid.shape == (60, 10)
    assert (grid.max(axis=1) - grid.loc[:, :2].max(axis=1) == 2).all()
    with pytest.raises(ValueError):
        gamma_grid(candidates, extension.iloc[1:])
    with pytest.raises(ValueError):
        gamma_grid(candidates, extension.iloc[:-1])
    extension.loc[0, "adam"] += 0.1
    with pytest.raises(AssertionError):
        gamma_grid(candidates, extension)
