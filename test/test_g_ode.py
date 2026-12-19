import math
import pytest
from nm import solve_euler, solve_rk4, ValidationError

f = lambda t, y: y


def test_valid_both_solvers_run():
    assert len(solve_euler(f, 0, 1, 1, 0.1)["y"]) == 11
    assert len(solve_rk4(f, 0, 1, 1, 0.1)["y"]) == 11


def test_boundary_zero_length_interval():
    assert solve_rk4(f, 0, 1, 0, 0.5)["y"] == [1]


def test_invalid_h_rejected():
    with pytest.raises(ValidationError):
        solve_euler(f, 0, 1, 1, 0)
    with pytest.raises(ValidationError):
        solve_rk4(f, 0, 1, 1, 0.3)       # 0.3 does not divide 1


def test_hand_calculation():
    # y'=y, y(0)=1, h=0.5: Euler -> 1.5, 2.25
    assert solve_euler(f, 0, 1, 1, 0.5)["y"] == pytest.approx([1, 1.5, 2.25])
    # one RK4 step with h=1: 1 + 1 + 1/2 + 1/6 + 1/24
    assert solve_rk4(f, 0, 1, 1, 1.0)["y"][1] == pytest.approx(65 / 24)


def test_rk4_far_more_accurate_than_euler():
    e = abs(solve_euler(f, 0, 1, 1, 0.1)["y"][-1] - math.e)
    r = abs(solve_rk4(f, 0, 1, 1, 0.1)["y"][-1] - math.e)
    assert r < e / 1000
