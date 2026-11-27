def parse(text):
    """Turn "m:ss" into seconds."""
    minutes, seconds = text.split(":")
    if int(seconds) >= 60:
        raise ValueError("seconds out of range")
    return int(minutes) * 60 + int(seconds)


def render(seconds):
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"
