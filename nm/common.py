"""Shared helpers: validation error type and data loading."""
import csv
import math


class ValidationError(ValueError):
    """Raised when a function receives inputs that the numerical method cannot handle."""


def require_positive(value, name):
    if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValidationError(f"{name} must be a finite positive number, got {value!r}")


def require_finite(value, name):
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValidationError(f"{name} must be a finite number, got {value!r}")


def load_series(path):
    """Read data.csv -> (t, p). Blank readings are returned as float('nan')."""
    t, p = [], []
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            t.append(float(row["t_min"]))
            cell = row["power_w"].strip()
            p.append(float(cell) if cell else float("nan"))
    return t, p
