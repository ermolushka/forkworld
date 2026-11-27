import pytest
from evaluate import evaluate
from infix import to_rpn
from lexer import tokens


def test_tokens():
    assert tokens("2 3.5 +") == [("num", 2.0), ("num", 3.5), ("op", "+")]


@pytest.mark.parametrize(
    "text, value",
    [("7 2 -", 5), ("7 2 /", 3.5), ("3 4 *", 12), ("2 5 ^", 32), ("5 1 2 + * 3 -", 12)],
)
def test_evaluate(text, value):
    assert evaluate(text) == value


@pytest.mark.parametrize("text", ["+", "1 +", "1 2", ""])
def test_malformed(text):
    with pytest.raises(ValueError):
        evaluate(text)


def test_divide_by_zero():
    with pytest.raises(ZeroDivisionError, match="division by zero"):
        evaluate("1 0 /")


@pytest.mark.parametrize(
    "infix, postfix",
    [
        ("1 + 2 * 3", "1 2 3 * +"),
        ("( 1 + 2 ) * 3", "1 2 + 3 *"),
        ("8 - 3 - 2", "8 3 - 2 -"),
        ("2 ^ 3 ^ 2", "2 3 2 ^ ^"),
        ("2 * 3 ^ 2 + 1", "2 3 2 ^ * 1 +"),
        ("8 / 4 * 2", "8 4 / 2 *"),
    ],
)
def test_to_rpn(infix, postfix):
    assert to_rpn(infix) == postfix
