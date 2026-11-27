import pytest
from cart import Cart
from pricing import line_total, shipping, tax


def test_line_total_without_discount():
    assert line_total(2.5, 9) == 22.5


def test_bulk_discount_starts_at_ten():
    assert line_total(3, 10) == 27
    assert line_total(3, 11) == 29.7


def test_shipping():
    assert shipping(0) == 0
    assert shipping(1) == 7
    assert shipping(100) == 7
    assert shipping(100.01) == 0


def test_tax():
    assert tax(12.5) == 1.0
    assert tax(10.99) == 0.88


def test_add_accumulates():
    cart = Cart()
    cart.add("pen", 2)
    cart.add("pen", 2, 3)
    cart.add("pad", 5, 2)
    assert cart.count() == 6
    assert cart.subtotal() == 18


def test_add_rejects_zero():
    with pytest.raises(ValueError):
        Cart().add("pen", 2, 0)


def test_remove():
    cart = Cart()
    cart.add("pen", 2)
    cart.remove("pen")
    cart.remove("missing")
    assert cart.count() == 0
    assert cart.total() == 0


def test_total():
    cart = Cart()
    cart.add("pad", 5, 4)
    assert cart.total() == 28.6
