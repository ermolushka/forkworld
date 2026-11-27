from alphabet import LOWER, shift_letter


def _offsets(key):
    if not key or not key.isalpha():
        raise ValueError("key must be letters")
    return [LOWER.index(ch) for ch in key.lower()]


def encode(text, key, direction=1):
    offsets = _offsets(key)
    result = []
    used = 0
    for ch in text:
        if ch.isalpha():
            offset = offsets[used % len(offsets)]
            result.append(shift_letter(ch, direction * offset))
            used += 1
        else:
            result.append(ch)
    return "".join(result)


def decode(text, key):
    return encode(text, key, -1)
