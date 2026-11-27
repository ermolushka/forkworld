import pytest
from matrix import add, identity, multiply, shape, transpose
from walk import neighbours, rotate, spiral

WIDE = [[1, 2, 3], [4, 5, 6]]


def test_shape():
    assert shape(WIDE) == (2, 3)
    assert shape([]) == (0, 0)


def test_transpose():
    assert transpose(WIDE) == [[1, 4], [2, 5], [3, 6]]


def test_add():
    assert add(WIDE, WIDE) == [[2, 4, 6], [8, 10, 12]]
    with pytest.raises(ValueError):
        add(WIDE, [[1]])


def test_multiply():
    assert multiply(WIDE, transpose(WIDE)) == [[14, 32], [32, 77]]
    assert multiply(WIDE, identity(3)) == WIDE
    with pytest.raises(ValueError):
        multiply(WIDE, WIDE)


def test_identity():
    assert identity(2) == [[1, 0], [0, 1]]


def test_rotate():
    assert rotate(WIDE) == [[4, 1], [5, 2], [6, 3]]


def test_neighbours():
    grid = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    assert neighbours(grid, 1, 1) == [2, 8, 4, 6]
    assert neighbours(grid, 0, 0) == [4, 2]
    assert neighbours(grid, 2, 2) == [6, 8]


def test_spiral():
    grid = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    assert spiral(grid) == [1, 2, 3, 6, 9, 8, 7, 4, 5]
    assert spiral(WIDE) == [1, 2, 3, 6, 5, 4]
