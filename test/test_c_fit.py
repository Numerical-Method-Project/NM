import pytest
from nm import fit_line, ValidationError


def test_valid_perfect_line():
    r = fit_line([0, 1, 2, 3], [1, 3, 5, 7])
    assert r["a"] == pytest.approx(1.0) and r["b"] == pytest.approx(2.0)
    assert r["sse"] == pytest.approx(0.0, abs=1e-12)


def test_boundary_two_points():
    r = fit_line([0, 2], [1, 5])
    assert r["b"] == pytest.approx(2.0) and r["sse"] == pytest.approx(0.0, abs=1e-12)


def test_invalid_constant_x_rejected():
    with pytest.raises(ValidationError):
        fit_line([2, 2, 2], [1, 2, 3])


def test_hand_calculation():
    # x=[1,2,3], y=[2,4,5]: b=1.5, a=2/3, SSE=1/6
    r = fit_line([1, 2, 3], [2, 4, 5])
    assert r["b"] == pytest.approx(1.5)
    assert r["a"] == pytest.approx(2 / 3)
    assert r["sse"] == pytest.approx(1 / 6)
