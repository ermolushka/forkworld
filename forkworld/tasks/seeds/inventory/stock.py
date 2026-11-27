class OutOfStock(Exception):
    pass


class Stock:
    def __init__(self):
        self.levels = {}

    def level(self, item):
        return self.levels.get(item, 0)

    def receive(self, item, quantity):
        if quantity <= 0:
            raise ValueError("quantity must be positive")
        self.levels[item] = self.level(item) + quantity

    def ship(self, item, quantity):
        if quantity > self.level(item):
            raise OutOfStock(item)
        self.levels[item] -= quantity
