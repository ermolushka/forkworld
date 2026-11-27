from stats import average_length, frequencies, longest, most_common
from words import content_words, split_words
from wrap import wrap


def test_split_words():
    assert split_words('"Hello," she said - (twice)!') == ["hello", "she", "said", "-", "twice"]
    assert split_words(" ... ") == []


def test_content_words():
    assert content_words("The cat and a dog") == ["cat", "dog"]


def test_frequencies():
    assert frequencies("To be or not to be.") == {"be": 2, "not": 1}


def test_most_common():
    text = "pear fig apple fig pear fig kiwi apple"
    assert most_common(text) == ["fig", "apple"]
    assert most_common(text, 3) == ["fig", "apple", "pear"]


def test_average_length():
    assert average_length("ab abcd") == 3
    assert average_length("") == 0.0


def test_longest():
    assert longest("a bbb cc ddd") == "bbb"
    assert longest("") == ""


def test_wrap():
    assert wrap("one two three four", 9) == ["one two", "three", "four"]
    assert wrap("one two", 7) == ["one two"]
    assert wrap("tiny enormousword x", 5) == ["tiny", "enormousword", "x"]
    assert wrap("") == []


def test_wrap_default_width():
    assert wrap("abcdefghij abcdefghi") == ["abcdefghij abcdefghi"]
    assert wrap("abcdefghij abcdefghij") == ["abcdefghij", "abcdefghij"]
