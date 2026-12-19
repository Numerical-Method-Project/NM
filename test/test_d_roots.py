import math
import pytest
from nm import bisection, newton, ValidationError


def test_valid_both_methods_find_sqrt2():
    f = lambda x: x * x - 2
    b = bisection(f, 1, 2, tol=1e-8)
    n = newton(f, lambda x: 2 * x, 1.0)
    assert b["root"] == pytest.approx(math.sqrt(2), abs=1e-7)
    assert n["root"] == pytest.approx(math.sqrt(2), abs=1e-9)
    assert n["iterations"] < b["iterations"]


def test_boundary_root_at_endpoint():
    assert bisection(lambda x: x - 1, 1, 3)["root"] == 1


def test_invalid_no_sign_change_rejected():
    with pytest.raises(ValidationError):
        bisection(lambda x: x * x - 2, 2, 3)


def test_invalid_zero_derivative_rejected():
    with pytest.raises(ValidationError):
        newton(lambda x: x * x - 2, lambda x: 2 * x, 0.0)


def test_hand_calculation():
    # f = x - 1.5 on [0,3]: first midpoint is exactly 1.5
    r = bisection(lambda x: x - 1.5, 0, 3)
    assert r["root"] == 1.5 and r["iterations"] == 1
    # Newton on x^2-2 from 1: x1 = 1.5
    n = newton(lambda x: x * x - 2, lambda x: 2 * x, 1.0, tol=1.0)
    assert n["history"][1] == pytest.approx(1.5)
