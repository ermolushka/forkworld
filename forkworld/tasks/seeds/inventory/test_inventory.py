import pytest
from orders import can_fill, fill, reorder_list
from stock import OutOfStock, Stock


def make_stock(**levels):
    stock = Stock()
    for item, quantity in levels.items():
        stock.receive(item, quantity)
    return stock


def test_receive_adds_up():
    stock = make_stock(nut=3)
    stock.receive("nut", 1)
    assert stock.level("nut") == 4
    assert stock.level("bolt") == 0


def test_receive_rejects_zero():
    with pytest.raises(ValueError):
        Stock().receive("nut", 0)


def test_ship_all_then_fail():
    stock = make_stock(nut=3)
    stock.ship("nut", 3)
    assert stock.level("nut") == 0
    with pytest.raises(OutOfStock):
        stock.ship("nut", 1)


def test_can_fill():
    stock = make_stock(nut=3, bolt=2)
    assert can_fill(stock, {"nut": 3, "bolt": 2})
    assert not can_fill(stock, {"nut": 1, "bolt": 3})


def test_fill():
    stock = make_stock(nut=8, bolt=6)
    assert fill(stock, {"nut": 5, "bolt": 1}) == 6
    assert (stock.level("nut"), stock.level("bolt")) == (3, 5)


def test_fill_is_all_or_nothing():
    stock = make_stock(nut=8, bolt=1)
    with pytest.raises(OutOfStock):
        fill(stock, {"nut": 5, "bolt": 2})
    assert (stock.level("nut"), stock.level("bolt")) == (8, 1)


def test_reorder_list():
    stock = make_stock(washer=4, nut=5, bolt=1)
    assert list(reorder_list(stock).items()) == [("bolt", 19), ("washer", 16)]
