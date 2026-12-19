import pytest
from nm import error_report, ValidationError


def test_valid_case_4_percent_accepted():
    r = error_report(104.0, 100.0, 5.0)
    assert r["accepted"] is True
    assert r["pct_error"] == pytest.approx(4.0)


def test_boundary_exactly_at_tolerance_is_accepted():
    assert error_report(105.0, 100.0, 5.0)["accepted"] is True


def test_invalid_zero_reference_rejected():
    with pytest.raises(ValidationError):
        error_report(1.0, 0.0)


def test_hand_calculation():
    # measured 98, reference 100 -> abs 2, rel 0.02
    r = error_report(98.0, 100.0, 1.0)
    assert r["abs_error"] == pytest.approx(2.0)
    assert r["rel_error"] == pytest.approx(0.02)
    assert r["accepted"] is False   # 2 % > 1 %
