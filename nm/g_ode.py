"""Member G (Lecture 8): Euler and RK4 for dy/dt = f(t, y)."""
import math

from .common import ValidationError, require_finite, require_positive


def _steps(t0, t_end, h):
    require_finite(t0, "t0")
    require_finite(t_end, "t_end")
    require_positive(h, "h")
    if t_end < t0:
        raise ValidationError("t_end must be >= t0")
    n_float = (t_end - t0) / h
    n = round(n_float)
    if abs(n_float - n) > 1e-9:
        raise ValidationError(f"h={h} does not divide the interval [{t0}, {t_end}] exactly")
    return n


def solve_euler(f, t0, y0, t_end, h):
    """Explicit Euler: y_{n+1} = y_n + h f(t_n, y_n). Global error O(h)."""
    n = _steps(t0, t_end, h)
    t, y = [t0], [y0]
    for k in range(n):
        y.append(y[-1] + h * f(t[-1], y[-1]))
        t.append(t0 + (k + 1) * h)
    return {"t": t, "y": y, "h": h, "steps": n, "order": 1}


def solve_rk4(f, t0, y0, t_end, h):
    """Classical 4th-order Runge-Kutta. Global error O(h^4)."""
    n = _steps(t0, t_end, h)
    t, y = [t0], [y0]
    for k in range(n):
        tk, yk = t[-1], y[-1]
        k1 = f(tk, yk)
        k2 = f(tk + h / 2.0, yk + h * k1 / 2.0)
        k3 = f(tk + h / 2.0, yk + h * k2 / 2.0)
        k4 = f(tk + h, yk + h * k3)
        y.append(yk + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0)
        t.append(t0 + (k + 1) * h)
    return {"t": t, "y": y, "h": h, "steps": n, "order": 4}


def compare_with_exact(solution, exact):
    """Max absolute error and final error against an exact solution y(t)."""
    errs = [abs(yi - exact(ti)) for ti, yi in zip(solution["t"], solution["y"])]
    return {"max_error": max(errs), "final_error": errs[-1]}
