FIELDS = ("region", "product", "units", "price")


def parse_line(line):
    parts = [part.strip() for part in line.split(",")]
    if len(parts) != len(FIELDS):
        raise ValueError(f"expected {len(FIELDS)} fields")
    record = dict(zip(FIELDS, parts))
    record["units"] = int(record["units"])
    record["price"] = float(record["price"])
    return record


def parse(text):
    lines = text.strip().splitlines()
    return [parse_line(line) for line in lines[1:] if line.strip()]
