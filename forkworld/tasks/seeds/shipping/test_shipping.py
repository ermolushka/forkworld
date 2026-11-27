import pytest
from parcel import billable_weight, volumetric_weight
from quote import cheapest, price, quote


def test_volumetric_weight():
    assert volumetric_weight(50, 40, 10) == 4


def test_billable_weight_uses_the_larger():
    assert billable_weight(6, 50, 40, 10) == 6
    assert billable_weight(2, 50, 40, 10) == 4


def test_weight_limit():
    assert billable_weight(30, 1, 1, 1) == 30
    with pytest.raises(ValueError):
        billable_weight(30.1, 1, 1, 1)


@pytest.mark.parametrize(
    "zone, weight, cost",
    [("local", 0.5, 5), ("local", 1, 5), ("local", 1.1, 7), ("national", 4, 15), ("world", 3, 24)],
)
def test_price(zone, weight, cost):
    assert price(zone, weight) == cost


def test_express():
    assert price("national", 2, express=True) == 16.5


def test_unknown_zone():
    with pytest.raises(KeyError):
        price("moon", 1)


def test_quote():
    assert quote("local", 2, (50, 40, 10)) == 11
    assert quote("local", 2, (10, 10, 10), express=True) == 10.5


def test_cheapest():
    assert cheapest(["world", "local", "national"], 2) == "local"
