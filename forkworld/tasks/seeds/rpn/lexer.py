OPERATORS = "+-*/^"


def tokens(text):
    result = []
    for word in text.split():
        if word in OPERATORS:
            result.append(("op", word))
        else:
            result.append(("num", float(word)))
    return result
