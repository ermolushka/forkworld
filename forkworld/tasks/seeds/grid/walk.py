from matrix import shape, transpose


def rotate(grid):
    """Rotate clockwise by a quarter turn."""
    return transpose(grid[::-1])


def neighbours(grid, row, col):
    rows, cols = shape(grid)
    found = []
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        r, c = row + dr, col + dc
        if 0 <= r < rows and 0 <= c < cols:
            found.append(grid[r][c])
    return found


def spiral(grid):
    result = []
    remaining = [list(row) for row in grid]
    while remaining and remaining[0]:
        result.extend(remaining.pop(0))
        remaining = transpose(remaining)[::-1]
    return result
