import pytest
from clock import duration, to_minutes
from payroll import day_pay, week_pay, worked_hours


def test_to_minutes():
    assert to_minutes("00:00") == 0
    assert to_minutes("23:59") == 1439


@pytest.mark.parametrize("text", ["24:00", "12:60"])
def test_bad_time(text):
    with pytest.raises(ValueError):
        to_minutes(text)


def test_duration():
    assert duration("09:15", "17:00") == 465
    assert duration("22:00", "02:00") == 240


def test_break_only_after_six_hours():
    assert worked_hours("09:00", "15:00") == 6
    assert worked_hours("09:00", "15:30") == 6
    assert worked_hours("08:00", "17:00") == 8.5


def test_day_pay():
    assert day_pay(5, 10) == 50
    assert day_pay(8, 10) == 80
    assert day_pay(10, 10) == 110


def test_week_pay():
    shifts = [("09:00", "17:30"), ("08:00", "18:30"), ("22:00", "01:20")]
    assert week_pay(shifts, 12) == 268
