import pytest
from fines import days_late, due_day, fine
from library import Library


def make():
    return Library(["dune", "emma", "iliad", "ulysses"])


def test_due_and_late():
    assert due_day(3) == 17
    assert days_late(3, 10) == 0
    assert days_late(3, 20) == 3


def test_fine_is_capped():
    assert fine(0, 14) == 0
    assert fine(0, 15) == 25
    assert fine(0, 100) == 500


def test_borrow_and_return():
    library = make()
    library.borrow("ann", "emma", 0)
    assert library.borrowed_by("ann") == ["emma"]
    assert "emma" not in library.available
    assert library.give_back("emma", 10) == 0
    assert "emma" in library.available


def test_unavailable_title():
    library = make()
    library.borrow("ann", "emma", 0)
    with pytest.raises(KeyError):
        library.borrow("bob", "emma", 0)


def test_loan_limit():
    library = make()
    for title in ("ulysses", "emma", "dune"):
        library.borrow("ann", title, 0)
    assert library.borrowed_by("ann") == ["dune", "emma", "ulysses"]
    with pytest.raises(ValueError):
        library.borrow("ann", "iliad", 0)


def test_fines_block_borrowing_until_paid():
    library = make()
    library.borrow("ann", "emma", 0)
    library.borrow("ann", "dune", 0)
    assert library.give_back("emma", 16) == 50
    assert library.give_back("dune", 15) == 25
    with pytest.raises(ValueError):
        library.borrow("ann", "iliad", 16)
    assert library.pay("ann", 74) == 0
    assert library.owed["ann"] == 1
    assert library.pay("ann", 10) == 9
    library.borrow("ann", "iliad", 16)


def test_overdue():
    library = make()
    library.borrow("ann", "emma", 0)
    library.borrow("bob", "dune", 1)
    assert library.overdue(14) == []
    assert library.overdue(15) == ["emma"]
    assert library.overdue(16) == ["dune", "emma"]
