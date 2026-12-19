"""Member D (Lecture 5): root finding with bisection and Newton."""
import math

from .common import ValidationError, require_finite, require_positive


def bisection(f, a, b, tol=1e-6, max_iter=200):
    """Find a root of f in [a, b]. Requires f(a)*f(b) < 0 (sign change)."""
    require_finite(a, "a")
    require_finite(b, "b")
    require_positive(tol, "tol")
    if a >= b:
        raise ValidationError("need a < b")
    fa, fb = f(a), f(b)
    if fa == 0:
        return {"root": a, "iterations": 0, "error_bound": 0.0, "history": [a]}
    if fb == 0:
        return {"root": b, "iterations": 0, "error_bound": 0.0, "history": [b]}
    if fa * fb > 0:
        raise ValidationError(f"no sign change on [{a}, {b}]: f(a)={fa:.4g}, f(b)={fb:.4g}")
    history = []
    for k in range(1, max_iter + 1):
        m = (a + b) / 2.0
        fm = f(m)
        history.append(m)
        if fm == 0 or (b - a) / 2.0 < tol:
            return {"root": m, "iterations": k, "error_bound": (b - a) / 2.0, "history": history}
        if fa * fm < 0:
            b, fb = m, fm
        else:
            a, fa = m, fm
    raise ValidationError("bisection did not converge within max_iter")


def newton(f, df, x0, tol=1e-10, max_iter=50):
    """Newton's method x_{n+1} = x_n - f(x_n)/f'(x_n). Stops when |step| < tol."""
    require_finite(x0, "x0")
    require_positive(tol, "tol")
    x = x0
    history = [x]
    for k in range(1, max_iter + 1):
        d = df(x)
        if d == 0:
            raise ValidationError(f"derivative is zero at x={x}: Newton step undefined")
        x_new = x - f(x) / d
        history.append(x_new)
        if abs(x_new - x) < tol:
            return {"root": x_new, "iterations": k, "error_bound": abs(x_new - x), "history": history}
        x = x_new
    raise ValidationError("Newton did not converge within max_iter")
