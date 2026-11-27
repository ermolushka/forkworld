from pricing import line_total, shipping, tax


class Cart:
    def __init__(self):
        self.items = {}

    def add(self, name, price, quantity=1):
        if quantity < 1:
            raise ValueError("quantity must be at least 1")
        old_quantity = self.items.get(name, (price, 0))[1]
        self.items[name] = (price, old_quantity + quantity)

    def remove(self, name):
        self.items.pop(name, None)

    def count(self):
        return sum(quantity for _, quantity in self.items.values())

    def subtotal(self):
        return round(sum(line_total(price, qty) for price, qty in self.items.values()), 2)

    def total(self):
        subtotal = self.subtotal()
        return round(subtotal + tax(subtotal) + shipping(subtotal), 2)
