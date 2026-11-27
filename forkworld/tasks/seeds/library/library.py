from fines import due_day, fine
from settings import MAX_LOANS


class Library:
    def __init__(self, titles):
        self.available = set(titles)
        self.loans = {}
        self.owed = {}

    def borrowed_by(self, member):
        return sorted(title for title, (who, _) in self.loans.items() if who == member)

    def borrow(self, member, title, day):
        if title not in self.available:
            raise KeyError(title)
        if len(self.borrowed_by(member)) >= MAX_LOANS:
            raise ValueError("too many loans")
        if self.owed.get(member, 0) > 0:
            raise ValueError("unpaid fines")
        self.available.remove(title)
        self.loans[title] = (member, day)

    def give_back(self, title, day):
        member, start = self.loans.pop(title)
        self.available.add(title)
        amount = fine(start, day)
        self.owed[member] = self.owed.get(member, 0) + amount
        return amount

    def pay(self, member, amount):
        balance = self.owed.get(member, 0)
        self.owed[member] = max(0, balance - amount)
        return max(0, amount - balance)

    def overdue(self, day):
        return sorted(title for title, (_, start) in self.loans.items() if day > due_day(start))
