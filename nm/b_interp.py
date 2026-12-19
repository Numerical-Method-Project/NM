"""Member B (Lecture 3): linear interpolation with extrapolation detection."""
import math

from .common import ValidationError, require_finite


def interpolate(xs, ys, x):
    """Estimate y at x by linear interpolation between the two nearest points.

    Returns a dict with the value, the kind ('interpolation' or 'extrapolation'),
    the two points used and an error estimate.

    Error estimate (linear interpolation): |f''|/2 * |(x-x0)(x-x1)|, where f'' is
    approximated by a second divided difference of the three nearest points.
    Inside the range the product (x-x0)(x-x1) is small; outside it grows with the
    distance, which is exactly why extrapolation is less trustworthy.
    """
    if len(xs) != len(ys):
        raise ValidationError("xs and ys must have the same length")
    if len(xs) < 2:
        raise ValidationError("need at least 2 points")
    require_finite(x, "x")
    for v in list(xs) + list(ys):
        if not math.isfinite(v):
            raise ValidationError("xs and ys must be finite (remove NaN gaps first)")
    pairs = sorted(zip(xs, ys))
    xs_s = [p[0] for p in pairs]
    ys_s = [p[1] for p in pairs]
    for i in range(len(xs_s) - 1):
        if xs_s[i] == xs_s[i + 1]:
            raise ValidationError(f"duplicate x value {xs_s[i]}: interpolation is undefined")

    n = len(xs_s)
    inside = xs_s[0] <= x <= xs_s[-1]
    if inside:
        # find bracket [i, i+1]
        i = 0
        while i < n - 2 and x > xs_s[i + 1]:
            i += 1
    else:
        i = 0 if x < xs_s[0] else n - 2
    x0, x1, y0, y1 = xs_s[i], xs_s[i + 1], ys_s[i], ys_s[i + 1]
    value = y0 + (y1 - y0) * (x - x0) / (x1 - x0)

    err = None
    if n >= 3:
        j = min(i, n - 3)  # window of 3 consecutive points starting at/near the bracket
        a, b, c = xs_s[j], xs_s[j + 1], xs_s[j + 2]
        fa, fb, fc = ys_s[j], ys_s[j + 1], ys_s[j + 2]
        f2 = 2 * (((fc - fb) / (c - b) - (fb - fa) / (b - a)) / (c - a))
        err = abs(f2) / 2.0 * abs((x - x0) * (x - x1))

    kind = "interpolation" if inside else "extrapolation"
    return {
        "x": x,
        "value": value,
        "kind": kind,
        "points_used": ((x0, y0), (x1, y1)),
        "error_estimate": err,
        "warning": None if inside else "x is outside the data range: result is less reliable",
    }
