import pytest
from nm import forward_diff, backward_diff, central_diff, second_derivative, h_study, rate_of_change, ValidationError

sq = lambda x: x * x


def test_valid_central_exact_for_quadratic():
    assert central_diff(sq, 3.0, 0.5) == pytest.approx(6.0)


def test_boundary_tiny_h_still_returns_number():
    assert isinstance(forward_diff(sq, 1.0, 1e-8), float)


def test_invalid_h_rejected():
    for h in (0, -0.1, float("nan")):
        with pytest.raises(ValidationError):
            forward_diff(sq, 1.0, h)


def test_hand_calculation():
    # f=x^2 at x=1, h=0.1
    assert forward_diff(sq, 1, 0.1) == pytest.approx(2.1)
    assert backward_diff(sq, 1, 0.1) == pytest.approx(1.9)
    assert central_diff(sq, 1, 0.1) == pytest.approx(2.0)
    assert second_derivative(sq, 1, 0.1) == pytest.approx(2.0)


def test_h_study_shows_truncation_then_rounding():
    import math
    rows = h_study(math.sin, math.cos, 1.0, [1e-1, 1e-5, 1e-13])["rows"]
    assert rows[1]["forward"] < rows[0]["forward"]     # smaller h -> smaller truncation error
    assert rows[2]["forward"] > rows[1]["forward"]     # too small h -> rounding error dominates


def test_rate_of_change_linear_series():
    assert rate_of_change([0, 2, 4, 6], 1.0) == pytest.approx([2, 2, 2, 2])
