def split_path(path):
    return [part for part in path.split("/") if part]


def match(pattern, path):
    """Return the captured parameters, or None if the path does not match."""
    wanted = split_path(pattern)
    parts = split_path(path)
    if len(wanted) != len(parts):
        return None
    params = {}
    for expected, actual in zip(wanted, parts):
        if expected.startswith(":"):
            params[expected[1:]] = actual
        elif expected != actual:
            return None
    return params
