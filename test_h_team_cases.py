"""Member H: the five team test cases required by the brief + end-to-end run."""
import math
import pytest
from nm import (error_report, interpolate, bisection, newton, simpson, trapz,
                solve_euler, solve_rk4, compare_with_exact, ValidationError)


def test_case1_reading_with_4_percent_error_tolerance_5_is_accepted():
    r = error_report(104.0, 100.0, 5.0)
    assert r["accepted"] and "ACCEPTED" in r["message"]


def test_case2_inside_vs_outside_confidence():
    xs = [float(i) for i in range(10)]
    ys = [100 * (1 - math.exp(-x / 5)) for x in xs]
    inside = interpolate(xs, ys, 4.5)
    outside = interpolate(xs, ys, 12.0)
    assert inside["kind"] == "interpolation" and outside["kind"] == "extrapolation"
    assert outside["error_estimate"] > 10 * inside["error_estimate"]


def test_case3_invalid_interval_rejected_valid_interval_two_methods():
    f = lambda x: x ** 3 - x - 2
    with pytest.raises(ValidationError):
        bisection(f, 2, 3)
    b = bisection(f, 1, 2, tol=1e-9)
    n = newton(f, lambda x: 3 * x * x - 1, 1.5)
    assert b["root"] == pytest.approx(n["root"], abs=1e-8)
    assert n["iterations"] < b["iterations"]


def test_case4_simpson_rejects_odd_number_of_intervals():
    x = [0, 1, 2, 3]
    with pytest.raises(ValidationError):
        simpson(x, [v * v for v in x])
    assert trapz(x, [v * v for v in x])["value"] > 0    # trapezoid still works


def test_case5_euler_rk4_two_step_sizes():
    f = lambda t, y: -2 * y
    exact = lambda t: math.exp(-2 * t)
    err = {}
    for h in (0.5, 0.1):
        err[("E", h)] = compare_with_exact(solve_euler(f, 0, 1, 2, h), exact)["max_error"]
        err[("R", h)] = compare_with_exact(solve_rk4(f, 0, 1, 2, h), exact)["max_error"]
    assert err[("E", 0.1)] < err[("E", 0.5)]
    assert err[("R", 0.1)] < err[("R", 0.5)]
    assert err[("R", 0.1)] < err[("E", 0.1)]


def test_main_runs_end_to_end():
    import main
    out = main.main()
    assert out["A"]["check"]["accepted"]
    assert out["B"]["filled"][0]["kind"] == "interpolation"
    assert abs(out["D"]["newton"]["root"] - out["D"]["true_value_from_generator"]) < 0.5
    assert out["D"]["newton"]["iterations"] < out["D"]["bisection"]["iterations"]
    assert out["F"]["diff_trapz_simpson_Wh"] < 1.0
    rk, eu = [r for r in out["G"]["runs"] if r["h"] == 0.1]
    assert min(rk["max_error_W"], eu["max_error_W"]) < max(rk["max_error_W"], eu["max_error_W"])
