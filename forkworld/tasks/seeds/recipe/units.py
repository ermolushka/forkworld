TO_ML = {"ml": 1, "tsp": 5, "tbsp": 15, "cup": 240, "l": 1000}


def convert(amount, source, target):
    if source not in TO_ML or target not in TO_ML:
        raise KeyError("unknown unit")
    return amount * TO_ML[source] / TO_ML[target]


def best_unit(millilitres):
    for unit in ("l", "cup", "tbsp", "tsp"):
        if millilitres >= TO_ML[unit]:
            return unit
    return "ml"
