"""Order of the learning curve in the report."""

from dimension.report import _curve, _curve_points


def test_learning_curve_is_ordered_by_size() -> None:
    estimate = {"point": 1.0, "ci_2_5": 0.0, "ci_97_5": 2.0}
    point = {"tuned": estimate, "low": estimate, "tuned_minus_low": estimate}
    curve = {size: {**point, "patches": 27 * int(size)} for size in ("1", "12", "2")}
    assert [size for size, _ in _curve_points({"curve": curve})] == ["1", "2", "12"]
    rows = _curve("X", {"curve": curve})
    assert rows[-1].startswith("X & 12 & 324 & 1.00 [0.00, 2.00]")
