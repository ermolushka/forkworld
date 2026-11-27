from settings import BULK_DISCOUNT, BULK_QUANTITY, FREE_SHIPPING_OVER, SHIPPING_FEE, TAX_RATE


def line_total(price, quantity):
    total = price * quantity
    if quantity >= BULK_QUANTITY:
        total -= total * BULK_DISCOUNT
    return round(total, 2)


def shipping(subtotal):
    if subtotal == 0 or subtotal > FREE_SHIPPING_OVER:
        return 0
    return SHIPPING_FEE


def tax(amount):
    return round(amount * TAX_RATE, 2)
