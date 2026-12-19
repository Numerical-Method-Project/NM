import pytest
from nm import interpolate, ValidationError


def test_valid_interpolation_inside():
    r = interpolate([0, 10], [0, 100], 2.5)
    assert r["value"] == pytest.approx(25.0) and r["kind"] == "interpolation"


def test_boundary_endpoint_and_extrapolation_flag():
    assert interpolate([0, 1, 2], [5, 6, 7], 0)["value"] == pytest.approx(5.0)
    assert interpolate([0, 1, 2], [5, 6, 7], 0)["kind"] == "interpolation"
    r = interpolate([0, 1, 2], [5, 6, 7], 3)
    assert r["kind"] == "extrapolation" and r["warning"] is not None


def test_invalid_duplicate_x_rejected():
    with pytest.raises(ValidationError):
        interpolate([1, 1, 2], [3, 4, 5], 1.5)


def test_hand_calculation():
    # points (1,2) and (3,6): at x=2 -> 4
    assert interpolate([1, 3], [2, 6], 2)["value"] == pytest.approx(4.0)
