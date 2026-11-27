import pytest
from gradebook import Gradebook
from grading import drop_lowest, letter, mean, weighted


def test_mean():
    assert mean([1, 2, 6]) == 3
    assert mean([]) == 0.0


def test_drop_lowest():
    assert drop_lowest([70, 50, 90]) == [70, 90]
    assert drop_lowest([50]) == [50]
    assert drop_lowest([9, 3, 7], 2) == [9]


def test_weighted():
    assert weighted([0, 80, 90], [70, 90]) == pytest.approx(82.0)


@pytest.mark.parametrize(
    "score, grade",
    [(100, "A"), (90, "A"), (89.9, "B"), (80, "B"), (70, "C"), (60, "D"), (59.9, "F")],
)
def test_letter(score, grade):
    assert letter(score) == grade


def test_score_limits():
    book = Gradebook()
    book.add("ann", "exam", 0)
    book.add("ann", "exam", 100)
    for score in (-1, 101):
        with pytest.raises(ValueError):
            book.add("ann", "exam", score)
    with pytest.raises(ValueError):
        book.add("ann", "quiz", 50)


def test_report_and_ranking():
    book = Gradebook()
    for name, homework, exam in [("cat", 90, 95), ("bob", 70, 75), ("amy", 90, 95)]:
        book.add(name, "homework", homework)
        book.add(name, "exam", exam)
    assert book.final("bob") == 73.0
    assert book.report() == {"cat": "A", "bob": "C", "amy": "A"}
    assert book.ranking() == ["amy", "cat", "bob"]
