"""Member C (Lecture 4): least squares straight line y = a + b x."""
import math

from .common import ValidationError


def fit_line(x, y, x_unit="", y_unit=""):
    """Fit y = a + b*x by least squares (closed-form normal equations).

    b = Sxy / Sxx,  a = mean(y) - b*mean(x)
    Returns a, b, fitted values, residuals, SSE, R^2 and a text interpretation.
    """
    if len(x) != len(y):
        raise ValidationError("x and y must have the same length")
    n = len(x)
    if n < 2:
        raise ValidationError("need at least 2 points")
    for v in list(x) + list(y):
        if not math.isfinite(v):
            raise ValidationError("x and y must be finite (remove NaN gaps first)")
    mx = sum(x) / n
    my = sum(y) / n
    sxx = sum((xi - mx) ** 2 for xi in x)
    if sxx == 0:
        raise ValidationError("all x values are equal: slope is undefined")
    sxy = sum((xi - mx) * (yi - my) for xi, yi in zip(x, y))
    b = sxy / sxx
    a = my - b * mx
    y_hat = [a + b * xi for xi in x]
    resid = [yi - fi for yi, fi in zip(y, y_hat)]
    sse = sum(r * r for r in resid)
    sst = sum((yi - my) ** 2 for yi in y)
    r2 = 1.0 - sse / sst if sst > 0 else 1.0
    unit = f"{y_unit}/{x_unit}" if x_unit or y_unit else ""
    direction = "increases" if b > 0 else "decreases" if b < 0 else "does not change"
    return {
        "a": a,
        "b": b,
        "y_hat": y_hat,
        "residuals": resid,
        "sse": sse,
        "r2": r2,
        "n": n,
        "interpretation": f"On average y {direction} by {abs(b):.4g} {unit} (R^2 = {r2:.3f}).",
    }
