PRECEDENCE = {"+": 1, "-": 1, "*": 2, "/": 2, "^": 3}


def to_rpn(text):
    """Convert a space-separated infix expression to postfix."""
    output = []
    stack = []
    for word in text.split():
        if word == "(":
            stack.append(word)
        elif word == ")":
            while stack[-1] != "(":
                output.append(stack.pop())
            stack.pop()
        elif word in PRECEDENCE:
            while stack and stack[-1] != "(" and _binds_first(stack[-1], word):
                output.append(stack.pop())
            stack.append(word)
        else:
            output.append(word)
    output.extend(reversed(stack))
    return " ".join(output)


def _binds_first(earlier, later):
    if later == "^":
        return PRECEDENCE[earlier] > PRECEDENCE[later]
    return PRECEDENCE[earlier] >= PRECEDENCE[later]
