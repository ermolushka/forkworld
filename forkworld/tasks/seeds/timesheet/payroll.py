from clock import duration
from settings import BREAK_AFTER_HOURS, BREAK_MINUTES, DAILY_HOURS, OVERTIME_RATE


def worked_hours(start, end):
    minutes = duration(start, end)
    if minutes > BREAK_AFTER_HOURS * 60:
        minutes -= BREAK_MINUTES
    return minutes / 60


def day_pay(hours, rate):
    regular = min(hours, DAILY_HOURS)
    overtime = max(hours - DAILY_HOURS, 0)
    return regular * rate + overtime * rate * OVERTIME_RATE


def week_pay(shifts, rate):
    return round(sum(day_pay(worked_hours(start, end), rate) for start, end in shifts), 2)
