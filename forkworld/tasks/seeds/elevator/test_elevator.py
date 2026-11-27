import pytest
from elevator import Elevator
from requests_queue import RequestQueue


def test_floor_limits():
    queue = RequestQueue()
    queue.add(0)
    queue.add(10)
    for floor in (-1, 11):
        with pytest.raises(ValueError):
            queue.add(floor)


def test_duplicates_are_ignored():
    queue = RequestQueue()
    queue.add(4)
    queue.add(4)
    assert queue.floors == [4]


def test_order_going_up_and_down():
    queue = RequestQueue()
    for floor in (2, 9, 5, 7, 1):
        queue.add(floor)
    assert queue.ordered(5, 1) == [5, 7, 9, 2, 1]
    assert queue.ordered(5, -1) == [2, 1, 5, 7, 9]


def test_move_tracks_time_and_direction():
    car = Elevator(6)
    car.move_to(2)
    assert (car.floor, car.direction, car.elapsed) == (2, -1, 17)
    car.move_to(2)
    assert (car.direction, car.elapsed) == (-1, 22)
    car.move_to(3)
    assert (car.direction, car.elapsed) == (1, 30)


def test_run_visits_and_clears():
    car = Elevator(3)
    for floor in (1, 8, 4):
        car.call(floor)
    assert car.run() == [4, 8, 1]
    assert car.elapsed == 51
    assert car.run() == []


def test_starts_at_ground_going_up():
    car = Elevator()
    assert (car.floor, car.direction, car.elapsed) == (0, 1, 0)
