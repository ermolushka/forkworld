from summary import total_by


def table(records, field, width=10):
    rows = []
    for name, amount in sorted(total_by(records, field).items()):
        rows.append(f"{name.ljust(width)}{amount:8.2f}")
    return "\n".join(rows)
