def shape(grid):
    return len(grid), len(grid[0]) if grid else 0


def transpose(grid):
    rows, cols = shape(grid)
    return [[grid[r][c] for r in range(rows)] for c in range(cols)]


def add(a, b):
    if shape(a) != shape(b):
        raise ValueError("shapes differ")
    return [[x + y for x, y in zip(left, right)] for left, right in zip(a, b)]


def multiply(a, b):
    if shape(a)[1] != shape(b)[0]:
        raise ValueError("shapes do not match")
    columns = transpose(b)
    return [[sum(x * y for x, y in zip(row, col)) for col in columns] for row in a]


def identity(size):
    return [[1 if r == c else 0 for c in range(size)] for r in range(size)]
