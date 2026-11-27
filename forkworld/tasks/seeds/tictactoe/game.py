from board import EMPTY, Board


def winner(board):
    for line in board.lines():
        if line[0] != EMPTY and len(set(line)) == 1:
            return line[0]
    return None


class Game:
    def __init__(self):
        self.board = Board()
        self.turn = "X"

    def status(self):
        won = winner(self.board)
        if won:
            return f"{won} wins"
        if self.board.full():
            return "draw"
        return "playing"

    def play(self, row, col):
        if self.status() != "playing":
            raise ValueError("game over")
        self.board.place(row, col, self.turn)
        self.turn = "O" if self.turn == "X" else "X"
        return self.status()
