LOWER = "abcdefghijklmnopqrstuvwxyz"


def shift_letter(letter, offset):
    if letter.lower() not in LOWER:
        return letter
    index = LOWER.index(letter.lower())
    shifted = LOWER[(index + offset) % len(LOWER)]
    if letter.isupper():
        return shifted.upper()
    return shifted
