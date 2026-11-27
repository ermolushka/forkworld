SIZE = 3
EMPTY = "."


class Board:
    def __init__(self):
        self.cells = [[EMPTY] * SIZE for _ in range(SIZE)]

    def place(self, row, col, mark):
        if not (0 <= row < SIZE and 0 <= col < SIZE):
            raise ValueError("off the board")
        if self.cells[row][col] != EMPTY:
            raise ValueError("cell taken")
        self.cells[row][col] = mark

    def full(self):
        return all(cell != EMPTY for row in self.cells for cell in row)

    def lines(self):
        rows = [list(row) for row in self.cells]
        cols = [list(col) for col in zip(*self.cells)]
        down = [self.cells[i][i] for i in range(SIZE)]
        up = [self.cells[i][SIZE - 1 - i] for i in range(SIZE)]
        return rows + cols + [down, up]

    def render(self):
        return "\n".join("".join(row) for row in self.cells)
