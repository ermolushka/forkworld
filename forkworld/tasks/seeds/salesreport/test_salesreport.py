import pytest
from records import parse, parse_line
from render import table
from summary import revenue, share, top, total_by

DATA = """region,product,units,price
north, tea, 10, 2.5
south, tea, 4, 2.5

north, jam, 3, 4.0
east, oil, 6, 7.0
west, jam, 1, 4.0
"""


def test_parse_line():
    assert parse_line("a, b, 2, 1.5") == {"region": "a", "product": "b", "units": 2, "price": 1.5}
    with pytest.raises(ValueError):
        parse_line("a,b,2")


def test_parse_skips_header_and_blank_lines():
    records = parse(DATA)
    assert len(records) == 5
    assert records[0]["region"] == "north"


def test_revenue():
    assert revenue({"units": 3, "price": 4.0}) == 12


def test_total_by():
    assert total_by(parse(DATA), "region") == {"north": 37, "south": 10, "east": 42, "west": 4}


def test_top():
    records = parse(DATA)
    assert top(records, "region") == ["east", "north", "south"]
    assert top(records, "product", 1) == ["oil"]


def test_top_breaks_ties_by_name():
    records = parse("h\nb, x, 1, 5\na, x, 1, 5")
    assert top(records, "region") == ["a", "b"]


def test_share():
    records = parse(DATA)
    assert share(records, "product", "oil") == 45.2
    assert share(records, "product", "none") == 0.0
    assert share([], "product", "oil") == 0.0


def test_table():
    expected = "jam          16.00\noil          42.00\ntea          35.00"
    assert table(parse(DATA), "product") == expected
