import pytest
from nm import trapz, simpson, ValidationError


def test_valid_linear_function_exact():
    x = [0, 1, 2, 3, 4]
    assert trapz(x, x)["value"] == pytest.approx(8.0)


def test_boundary_two_intervals_simpson():
    assert simpson([0, 1, 2], [0, 1, 4])["value"] == pytest.approx(8 / 3)


def test_invalid_odd_intervals_rejected():
    with pytest.raises(ValidationError):
        simpson([0, 1, 2, 3], [0, 1, 4, 9])


def test_invalid_unequal_spacing_rejected_by_simpson():
    with pytest.raises(ValidationError):
        simpson([0, 1, 3], [0, 1, 9])


def test_hand_calculation_trapz():
    # y = x on [0,2] with 2 intervals -> area 2
    assert trapz([0, 1, 2], [0, 1, 2])["value"] == pytest.approx(2.0)
    # y = x^2 with 2 intervals: trapz = 1*(0+1)/2 + 1*(1+4)/2 = 3 (exact is 8/3)
    assert trapz([0, 1, 2], [0, 1, 4])["value"] == pytest.approx(3.0)


def test_simpson_more_accurate_than_trapz_on_cubic():
    x = [i * 0.25 for i in range(9)]
    y = [xi ** 3 for xi in x]
    exact = 2.0 ** 4 / 4
    assert abs(simpson(x, y)["value"] - exact) < abs(trapz(x, y)["value"] - exact)
