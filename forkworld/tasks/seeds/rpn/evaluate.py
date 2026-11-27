from lexer import tokens


def apply(op, left, right):
    if op == "+":
        return left + right
    if op == "-":
        return left - right
    if op == "*":
        return left * right
    if op == "^":
        return left**right
    if right == 0:
        raise ZeroDivisionError("division by zero")
    return left / right


def evaluate(text):
    stack = []
    for kind, value in tokens(text):
        if kind == "num":
            stack.append(value)
            continue
        if len(stack) < 2:
            raise ValueError("not enough operands")
        right = stack.pop()
        left = stack.pop()
        stack.append(apply(value, left, right))
    if len(stack) != 1:
        raise ValueError("malformed expression")
    return stack[0]
