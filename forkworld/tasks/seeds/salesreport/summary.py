def revenue(record):
    return record["units"] * record["price"]


def total_by(records, field):
    totals = {}
    for record in records:
        key = record[field]
        totals[key] = totals.get(key, 0) + revenue(record)
    return totals


def top(records, field, count=3):
    totals = total_by(records, field)
    ranked = sorted(totals.items(), key=lambda item: (-item[1], item[0]))
    return [name for name, _ in ranked[:count]]


def share(records, field, key):
    totals = total_by(records, field)
    whole = sum(totals.values())
    if whole == 0:
        return 0.0
    return round(totals.get(key, 0) / whole * 100, 1)
