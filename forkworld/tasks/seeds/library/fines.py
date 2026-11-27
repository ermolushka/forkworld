from settings import FINE_PER_DAY, LOAN_DAYS, MAX_FINE


def due_day(start):
    return start + LOAN_DAYS


def days_late(start, returned):
    return max(0, returned - due_day(start))


def fine(start, returned):
    """Fine in cents."""
    return min(days_late(start, returned) * FINE_PER_DAY, MAX_FINE)
