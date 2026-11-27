import pytest
from alphabet import shift_letter
from caesar import decrypt, encrypt
from vigenere import decode, encode


def test_shift_wraps():
    assert shift_letter("z", 1) == "a"
    assert shift_letter("a", -1) == "z"


def test_shift_keeps_case_and_symbols():
    assert shift_letter("Y", 3) == "B"
    assert shift_letter("!", 3) == "!"


def test_caesar_default():
    assert encrypt("Hello, World!") == "Khoor, Zruog!"
    assert decrypt("Khoor, Zruog!") == "Hello, World!"


def test_caesar_custom_offset():
    assert encrypt("abc", 25) == "zab"
    assert decrypt("zab", 25) == "abc"


def test_vigenere_known_value():
    assert encode("Attack at dawn", "lemon") == "Lxfopv ef rnhr"
    assert decode("Lxfopv ef rnhr", "lemon") == "Attack at dawn"


def test_vigenere_key_case_is_ignored():
    assert encode("abc", "B") == "bcd"


@pytest.mark.parametrize("key", ["", "a1"])
def test_bad_key(key):
    with pytest.raises(ValueError):
        encode("abc", key)
