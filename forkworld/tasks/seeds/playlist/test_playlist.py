import pytest
from durations import parse, render
from playlist import Playlist


def make():
    playlist = Playlist("mix")
    playlist.add("one", "3:00")
    playlist.add("two", "4:30")
    playlist.add("three", "2:05")
    return playlist


def test_parse():
    assert parse("2:05") == 125
    assert parse("0:59") == 59
    with pytest.raises(ValueError):
        parse("1:60")


def test_render():
    assert render(5) == "0:05"
    assert render(600) == "10:00"
    assert render(3600) == "1:00:00"
    assert render(3725) == "1:02:05"


def test_titles_and_total():
    playlist = make()
    assert playlist.titles() == ["one", "two", "three"]
    assert playlist.total() == "9:35"


def test_empty():
    playlist = Playlist("none")
    assert playlist.current() is None
    assert playlist.skip() is None
    assert playlist.total() == "0:00"


def test_skip_wraps():
    playlist = make()
    assert playlist.current() == "one"
    assert playlist.skip() == "two"
    assert playlist.skip(2) == "one"
    assert playlist.skip(-1) == "three"


def test_move():
    playlist = make()
    playlist.move("three", 0)
    assert playlist.titles() == ["three", "one", "two"]


def test_fits_skips_long_tracks():
    playlist = make()
    assert playlist.fits(305) == ["one", "three"]
    assert playlist.fits(450) == ["one", "two"]
    assert playlist.fits(100) == []
