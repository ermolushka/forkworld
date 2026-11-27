def overlaps(a, b):
    """Intervals are (start, end) and exclude the end."""
    return a[0] < b[1] and b[0] < a[1]


def merge(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def gaps(intervals, start, end):
    free = []
    cursor = start
    for low, high in merge(intervals):
        if low > cursor:
            free.append((cursor, min(low, end)))
        cursor = max(cursor, high)
        if cursor >= end:
            break
    if cursor < end:
        free.append((cursor, end))
    return free
