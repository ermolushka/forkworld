from alphabet import shift_letter


def encrypt(text, offset=3):
    return "".join(shift_letter(ch, offset) for ch in text)


def decrypt(text, offset=3):
    return encrypt(text, -offset)
