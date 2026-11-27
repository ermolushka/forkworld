def parse_query(text):
    result = {}
    for pair in text.split("&"):
        if not pair:
            continue
        key, _, value = pair.partition("=")
        result.setdefault(key, []).append(value)
    return result


def split_url(url):
    path, _, query = url.partition("?")
    return path, parse_query(query)
