from symbols import PAIRS, VALUES

LARGEST = 3999


def to_roman(number):
    if not 1 <= number <= LARGEST:
        raise ValueError("out of range")
    parts = []
    for value, symbol in PAIRS:
        count, number = divmod(number, value)
        parts.append(symbol * count)
    return "".join(parts)


def from_roman(text):
    text = text.upper()
    if not text or any(ch not in VALUES for ch in text):
        raise ValueError("not a roman numeral")
    total = 0
    for index, ch in enumerate(text):
        value = VALUES[ch]
        following = VALUES.get(text[index + 1 : index + 2], 0)
        if value < following:
            total -= value
        else:
            total += value
    if to_roman(total) != text:
        raise ValueError("not in standard form")
    return total


def add(a, b):
    return to_roman(from_roman(a) + from_roman(b))
