from settings import TOP_FLOOR


class RequestQueue:
    def __init__(self):
        self.floors = []

    def add(self, floor):
        if not 0 <= floor <= TOP_FLOOR:
            raise ValueError("no such floor")
        if floor not in self.floors:
            self.floors.append(floor)

    def ordered(self, current, direction):
        """Floors in visiting order: ahead of the car first, then the rest."""
        above = sorted(f for f in self.floors if f >= current)
        below = sorted((f for f in self.floors if f < current), reverse=True)
        if direction > 0:
            return above + below
        return below + above
