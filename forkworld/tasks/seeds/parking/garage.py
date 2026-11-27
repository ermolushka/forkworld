from rates import fee
from settings import SPACES


class GarageFull(Exception):
    pass


class Garage:
    def __init__(self):
        self.parked = {}
        self.revenue = 0

    def free_spaces(self):
        return SPACES - len(self.parked)

    def enter(self, plate, minute):
        plate = plate.upper()
        if plate in self.parked:
            raise ValueError("already parked")
        if self.free_spaces() == 0:
            raise GarageFull(plate)
        self.parked[plate] = minute

    def leave(self, plate, minute):
        start = self.parked.pop(plate.upper())
        charge = fee(minute - start)
        self.revenue += charge
        return charge
