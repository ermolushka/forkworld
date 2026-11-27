from units import best_unit, convert


def scale(ingredients, servings, wanted):
    if servings <= 0 or wanted <= 0:
        raise ValueError("servings must be positive")
    factor = wanted / servings
    return {name: (amount * factor, unit) for name, (amount, unit) in ingredients.items()}


def tidy(amount, unit):
    millilitres = convert(amount, unit, "ml")
    target = best_unit(millilitres)
    return round(convert(millilitres, "ml", target), 2), target


def shopping_list(*recipes):
    totals = {}
    for ingredients in recipes:
        for name, (amount, unit) in ingredients.items():
            totals[name] = totals.get(name, 0) + convert(amount, unit, "ml")
    return {name: tidy(total, "ml") for name, total in sorted(totals.items())}
