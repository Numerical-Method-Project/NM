"""Member A (Lecture 1): error report for a measurement."""
from .common import ValidationError, require_finite, require_positive


def error_report(measured, reference, tol_pct=5.0):
    """Compare a measured value with a trusted reference value.

    abs_error = |measured - reference|
    rel_error = abs_error / |reference|
    pct_error = 100 * rel_error
    accepted  = pct_error <= tol_pct
    """
    require_finite(measured, "measured")
    require_finite(reference, "reference")
    require_positive(tol_pct, "tol_pct")
    if reference == 0:
        raise ValidationError("reference is 0: relative error is undefined")

    abs_err = abs(measured - reference)
    rel_err = abs_err / abs(reference)
    pct_err = 100.0 * rel_err
    # tiny slack so that exactly-on-the-limit values are not rejected by float noise
    accepted = pct_err <= tol_pct + 1e-9
    verdict = "ACCEPTED" if accepted else "REJECTED"
    return {
        "measured": measured,
        "reference": reference,
        "abs_error": abs_err,
        "rel_error": rel_err,
        "pct_error": pct_err,
        "tol_pct": tol_pct,
        "accepted": accepted,
        "message": f"{verdict}: error {pct_err:.2f}% vs tolerance {tol_pct:.2f}%",
    }
