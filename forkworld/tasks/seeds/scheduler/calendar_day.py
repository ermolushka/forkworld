from intervals import gaps, overlaps

OPEN = 9 * 60
CLOSE = 17 * 60


class Day:
    def __init__(self):
        self.meetings = {}

    def book(self, name, start, length):
        end = start + length
        if length <= 0 or start < OPEN or end > CLOSE:
            raise ValueError("outside working hours")
        for other in self.meetings.values():
            if overlaps((start, end), other):
                raise ValueError("time is taken")
        self.meetings[name] = (start, end)

    def cancel(self, name):
        return self.meetings.pop(name, None) is not None

    def first_slot(self, length):
        for start, end in gaps(self.meetings.values(), OPEN, CLOSE):
            if end - start >= length:
                return start
        return None

    def agenda(self):
        return sorted(self.meetings, key=self.meetings.get)
