import pytest
from calendar_day import Day
from intervals import gaps, merge, overlaps


def test_overlaps():
    assert overlaps((1, 5), (4, 8))
    assert overlaps((4, 8), (1, 5))
    assert not overlaps((1, 4), (4, 8))
    assert not overlaps((4, 8), (1, 4))


def test_merge():
    assert merge([(5, 7), (1, 3), (3, 4), (6, 9)]) == [(1, 4), (5, 9)]
    assert merge([(1, 9), (2, 3)]) == [(1, 9)]
    assert merge([]) == []


def test_gaps():
    assert gaps([(2, 3), (5, 6)], 0, 8) == [(0, 2), (3, 5), (6, 8)]
    assert gaps([(0, 4)], 0, 8) == [(4, 8)]
    assert gaps([(10, 12)], 0, 8) == [(0, 8)]
    assert gaps([(0, 9)], 0, 8) == []


def test_booking_limits():
    day = Day()
    day.book("early", 540, 60)
    day.book("late", 960, 60)
    for start, length in [(539, 10), (1000, 21), (700, 0)]:
        with pytest.raises(ValueError, match="working hours"):
            day.book("bad", start, length)


def test_no_double_booking():
    day = Day()
    day.book("a", 600, 60)
    day.book("b", 660, 30)
    with pytest.raises(ValueError, match="taken"):
        day.book("c", 630, 15)


def test_first_slot():
    day = Day()
    assert day.first_slot(480) == 540
    assert day.first_slot(481) is None
    day.book("a", 540, 30)
    day.book("b", 600, 60)
    assert day.first_slot(30) == 570
    assert day.first_slot(31) == 660


def test_cancel_and_agenda():
    day = Day()
    day.book("z", 540, 30)
    day.book("a", 700, 30)
    day.book("m", 600, 30)
    assert day.agenda() == ["z", "m", "a"]
    assert day.cancel("m")
    assert not day.cancel("m")
    assert day.agenda() == ["z", "a"]
