import pytest
from garage import Garage, GarageFull
from rates import fee, started_hours


def test_started_hours():
    assert [started_hours(m) for m in (0, 1, 60, 61)] == [0, 1, 1, 2]


@pytest.mark.parametrize(
    "minutes, expected",
    [(0, 0), (30, 0), (31, 4), (60, 4), (61, 8), (360, 24), (600, 24), (1440, 24), (1500, 28)],
)
def test_fee(minutes, expected):
    assert fee(minutes) == expected


def test_negative_duration():
    with pytest.raises(ValueError):
        fee(-1)


def test_capacity():
    garage = Garage()
    for plate in ("a1", "b2", "c3"):
        garage.enter(plate, 0)
    assert garage.free_spaces() == 0
    with pytest.raises(GarageFull):
        garage.enter("d4", 0)


def test_plates_ignore_case():
    garage = Garage()
    garage.enter("ab1", 0)
    with pytest.raises(ValueError):
        garage.enter("AB1", 5)
    assert garage.leave("Ab1", 90) == 8


def test_revenue():
    garage = Garage()
    garage.enter("a", 10)
    garage.enter("b", 20)
    assert garage.leave("a", 100) == 8
    assert garage.leave("b", 60) == 4
    assert garage.revenue == 12
    assert garage.free_spaces() == 3
