from settings import DAILY_CAP, FREE_MINUTES, HOURLY_RATE

DAY = 24 * 60


def started_hours(minutes):
    return (minutes + 59) // 60


def fee(minutes):
    if minutes < 0:
        raise ValueError("negative duration")
    if minutes <= FREE_MINUTES:
        return 0
    days, rest = divmod(minutes, DAY)
    return days * DAILY_CAP + min(started_hours(rest) * HOURLY_RATE, DAILY_CAP)
