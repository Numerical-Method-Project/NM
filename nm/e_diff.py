"""Member E (Lecture 6): finite differences and the effect of the step h."""
import math

from .common import ValidationError, require_finite, require_positive


def _check(x, h):
    require_finite(x, "x")
    require_positive(h, "h")


def forward_diff(f, x, h):
    """(f(x+h) - f(x)) / h   -- truncation error O(h)."""
    _check(x, h)
    return (f(x + h) - f(x)) / h


def backward_diff(f, x, h):
    """(f(x) - f(x-h)) / h   -- truncation error O(h)."""
    _check(x, h)
    return (f(x) - f(x - h)) / h


def central_diff(f, x, h):
    """(f(x+h) - f(x-h)) / (2h)   -- truncation error O(h^2)."""
    _check(x, h)
    return (f(x + h) - f(x - h)) / (2.0 * h)


def second_derivative(f, x, h):
    """(f(x+h) - 2 f(x) + f(x-h)) / h^2   -- truncation error O(h^2)."""
    _check(x, h)
    return (f(x + h) - 2.0 * f(x) + f(x - h)) / (h * h)


def h_study(f, df_exact, x, hs):
    """Table of absolute errors of the three first-derivative formulas for several h."""
    if len(hs) < 3:
        raise ValidationError("use at least three values of h")
    exact = df_exact(x)
    rows = []
    for h in hs:
        rows.append({
            "h": h,
            "forward": abs(forward_diff(f, x, h) - exact),
            "backward": abs(backward_diff(f, x, h) - exact),
            "central": abs(central_diff(f, x, h) - exact),
        })
    return {"exact": exact, "rows": rows}


def rate_of_change(y, h):
    """Rate of change of a uniformly sampled series.

    Forward difference at the first point, backward at the last, central inside.
    """
    require_positive(h, "h")
    n = len(y)
    if n < 3:
        raise ValidationError("need at least 3 samples")
    for v in y:
        if not math.isfinite(v):
            raise ValidationError("series contains NaN/inf")
    d = [0.0] * n
    d[0] = (y[1] - y[0]) / h
    d[-1] = (y[-1] - y[-2]) / h
    for i in range(1, n - 1):
        d[i] = (y[i + 1] - y[i - 1]) / (2.0 * h)
    return d
