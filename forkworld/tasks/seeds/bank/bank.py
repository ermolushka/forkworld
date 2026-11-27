from accounts import Account
from settings import TRANSFER_FEE


class Bank:
    def __init__(self):
        self.accounts = {}

    def open(self, owner, deposit):
        if owner in self.accounts:
            raise ValueError("account exists")
        account = Account(owner, deposit)
        self.accounts[owner] = account
        return account

    def transfer(self, source, target, amount):
        sender = self.accounts[source]
        receiver = self.accounts[target]
        sender.withdraw(amount + TRANSFER_FEE)
        receiver.deposit(amount)

    def total(self):
        return sum(account.balance for account in self.accounts.values())

    def overdrawn(self):
        return sorted(name for name, account in self.accounts.items() if account.balance < 0)
