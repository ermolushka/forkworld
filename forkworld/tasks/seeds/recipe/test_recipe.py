import pytest
from recipe import scale, shopping_list, tidy
from units import best_unit, convert


def test_convert():
    assert convert(2, "tbsp", "tsp") == 6
    assert convert(1, "l", "ml") == 1000
    with pytest.raises(KeyError):
        convert(1, "pint", "ml")
    with pytest.raises(KeyError):
        convert(1, "ml", "pint")


@pytest.mark.parametrize(
    "millilitres, unit",
    [(1000, "l"), (999, "cup"), (240, "cup"), (15, "tbsp"), (5, "tsp"), (4, "ml")],
)
def test_best_unit(millilitres, unit):
    assert best_unit(millilitres) == unit


def test_scale():
    base = {"milk": (2, "cup")}
    assert scale(base, 4, 6) == {"milk": (3.0, "cup")}
    assert scale(base, 4, 1) == {"milk": (0.5, "cup")}


@pytest.mark.parametrize("servings, wanted", [(0, 2), (2, 0)])
def test_scale_rejects_zero(servings, wanted):
    with pytest.raises(ValueError):
        scale({}, servings, wanted)


def test_tidy():
    assert tidy(48, "tsp") == (1.0, "cup")
    assert tidy(100, "ml") == (6.67, "tbsp")


def test_shopping_list():
    first = {"oil": (2, "tbsp"), "milk": (1, "cup")}
    second = {"milk": (800, "ml"), "oil": (1, "tbsp")}
    result = shopping_list(first, second)
    assert list(result) == ["milk", "oil"]
    assert result == {"milk": (1.04, "l"), "oil": (3.0, "tbsp")}
