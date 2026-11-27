from settings import MIN_OPENING_DEPOSIT, OVERDRAFT_LIMIT


class InsufficientFunds(Exception):
    pass


class Account:
    def __init__(self, owner, deposit):
        if deposit < MIN_OPENING_DEPOSIT:
            raise ValueError("opening deposit too small")
        self.owner = owner
        self.balance = deposit
        self.history = [("open", deposit)]

    def deposit(self, amount):
        if amount <= 0:
            raise ValueError("amount must be positive")
        self.balance += amount
        self.history.append(("deposit", amount))

    def withdraw(self, amount):
        if amount <= 0:
            raise ValueError("amount must be positive")
        if self.balance - amount < -OVERDRAFT_LIMIT:
            raise InsufficientFunds(self.owner)
        self.balance -= amount
        self.history.append(("withdraw", amount))
