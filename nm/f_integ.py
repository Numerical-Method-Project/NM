"""Member F (Lecture 7): numerical integration of sampled data."""
import math

from .common import ValidationError


def _check_xy(x, y):
    if len(x) != len(y):
        raise ValidationError("x and y must have the same length")
    if len(x) < 2:
        raise ValidationError("need at least 2 points")
    for v in list(x) + list(y):
        if not math.isfinite(v):
            raise ValidationError("data contains NaN/inf (fill gaps first)")
    for i in range(len(x) - 1):
        if x[i + 1] <= x[i]:
            raise ValidationError("x must be strictly increasing")


def _trapz_value(x, y):
    return sum((x[i + 1] - x[i]) * (y[i] + y[i + 1]) / 2.0 for i in range(len(x) - 1))


def _simpson_value(x, y):
    h = (x[-1] - x[0]) / (len(x) - 1)
    s = y[0] + y[-1]
    s += 4.0 * sum(y[1:-1:2])
    s += 2.0 * sum(y[2:-1:2])
    return h / 3.0 * s


def trapz(x, y):
    """Composite trapezoid rule. Error estimate: (T_h - T_2h)/3 (Richardson style)."""
    _check_xy(x, y)
    value = _trapz_value(x, y)
    err = None
    if len(x) >= 5:
        err = abs(value - _trapz_value(x[::2], y[::2])) / 3.0
    return {"value": value, "intervals": len(x) - 1, "error_estimate": err, "order": 2}


def simpson(x, y):
    """Composite Simpson 1/3 rule. Needs an EVEN number of equal intervals."""
    _check_xy(x, y)
    n = len(x) - 1
    if n % 2 != 0:
        raise ValidationError(f"Simpson needs an even number of intervals, got {n}")
    h = (x[-1] - x[0]) / n
    for i in range(n):
        if abs((x[i + 1] - x[i]) - h) > 1e-9 * max(1.0, abs(h)):
            raise ValidationError("Simpson needs equally spaced x values")
    value = _simpson_value(x, y)
    err = None
    if n % 4 == 0 and n >= 4:
        err = abs(value - _simpson_value(x[::2], y[::2])) / 15.0
    return {"value": value, "intervals": n, "error_estimate": err, "order": 4}
