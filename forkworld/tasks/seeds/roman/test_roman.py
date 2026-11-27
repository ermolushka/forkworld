import pytest
from roman import add, from_roman, to_roman

KNOWN = [(1, "I"), (4, "IV"), (9, "IX"), (14, "XIV"), (40, "XL"), (90, "XC"),
         (400, "CD"), (900, "CM"), (1994, "MCMXCIV"), (3999, "MMMCMXCIX")]


@pytest.mark.parametrize("number, text", KNOWN)
def test_to_roman(number, text):
    assert to_roman(number) == text


@pytest.mark.parametrize("number, text", KNOWN)
def test_from_roman(number, text):
    assert from_roman(text) == number


@pytest.mark.parametrize("number", [0, 4000])
def test_out_of_range(number):
    with pytest.raises(ValueError):
        to_roman(number)


@pytest.mark.parametrize("text", ["", "ABC", "IIII", "IC"])
def test_invalid(text):
    with pytest.raises(ValueError):
        from_roman(text)


def test_lower_case():
    assert from_roman("xii") == 12


def test_add():
    assert add("XIV", "XXVII") == "XLI"
