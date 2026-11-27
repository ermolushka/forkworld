from settings import REORDER_BATCH, REORDER_LEVEL
from stock import OutOfStock


def can_fill(stock, order):
    return all(stock.level(item) >= quantity for item, quantity in order.items())


def fill(stock, order):
    """Ship every line of an order, or nothing."""
    if not can_fill(stock, order):
        raise OutOfStock("order cannot be filled")
    for item, quantity in order.items():
        stock.ship(item, quantity)
    return sum(order.values())


def reorder_list(stock):
    low = {}
    for item, level in sorted(stock.levels.items()):
        if level < REORDER_LEVEL:
            low[item] = REORDER_BATCH - level
    return low
