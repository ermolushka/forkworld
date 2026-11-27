DAY = 24 * 60


def to_minutes(text):
    hours, minutes = (int(part) for part in text.split(":"))
    if not (0 <= hours < 24 and 0 <= minutes < 60):
        raise ValueError(f"bad time: {text}")
    return hours * 60 + minutes


def duration(start, end):
    """Minutes between two times; a shift may cross midnight."""
    return (to_minutes(end) - to_minutes(start)) % DAY
