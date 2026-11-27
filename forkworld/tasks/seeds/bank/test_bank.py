import pytest
from accounts import Account, InsufficientFunds
from bank import Bank


def test_opening_deposit():
    assert Account("ann", 10).balance == 10
    with pytest.raises(ValueError):
        Account("bob", 9)


def test_deposit_and_withdraw():
    account = Account("ann", 100)
    account.deposit(1)
    account.withdraw(31)
    assert account.balance == 70
    assert account.history == [("open", 100), ("deposit", 1), ("withdraw", 31)]


@pytest.mark.parametrize("amount", [0, -5])
def test_rejects_non_positive_amounts(amount):
    account = Account("ann", 100)
    with pytest.raises(ValueError):
        account.deposit(amount)
    with pytest.raises(ValueError):
        account.withdraw(amount)


def test_overdraft_limit():
    account = Account("ann", 10)
    account.withdraw(60)
    assert account.balance == -50
    with pytest.raises(InsufficientFunds):
        account.withdraw(1)


def test_transfer_charges_the_sender():
    bank = Bank()
    bank.open("ann", 100)
    bank.open("bob", 20)
    bank.transfer("ann", "bob", 30)
    assert bank.accounts["ann"].balance == 68
    assert bank.accounts["bob"].balance == 50
    assert bank.total() == 118


def test_duplicate_account():
    bank = Bank()
    bank.open("ann", 100)
    with pytest.raises(ValueError):
        bank.open("ann", 100)


def test_overdrawn_is_sorted():
    bank = Bank()
    for name in ("zed", "amy", "bob"):
        bank.open(name, 10)
    bank.accounts["zed"].withdraw(20)
    bank.accounts["amy"].withdraw(11)
    bank.accounts["bob"].withdraw(10)
    assert bank.overdrawn() == ["amy", "zed"]
