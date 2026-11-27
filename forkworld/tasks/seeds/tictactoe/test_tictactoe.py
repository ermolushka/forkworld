import pytest
from board import Board
from game import Game, winner


def filled(*rows):
    board = Board()
    for r, row in enumerate(rows):
        for c, mark in enumerate(row):
            if mark != ".":
                board.place(r, c, mark)
    return board


@pytest.mark.parametrize("row, col", [(-1, 0), (3, 0), (0, -1), (0, 3)])
def test_off_board(row, col):
    with pytest.raises(ValueError, match="off the board"):
        Board().place(row, col, "X")


def test_cell_taken():
    board = filled("X..", "...", "...")
    with pytest.raises(ValueError, match="taken"):
        board.place(0, 0, "O")


def test_render_and_full():
    board = filled("XO.", "...", "..X")
    assert board.render() == "XO.\n...\n..X"
    assert not board.full()
    assert filled("XOX", "XOO", "OXX").full()


@pytest.mark.parametrize(
    "rows",
    [("OOO", "...", "..."), ("O..", "O..", "O.."), ("O..", ".O.", "..O"), ("..O", ".O.", "O..")],
)
def test_winning_lines(rows):
    assert winner(filled(*rows)) == "O"


def test_no_winner():
    assert winner(Board()) is None
    assert winner(filled("XXO", "...", "...")) is None


def test_game_to_win():
    game = Game()
    for row, col in [(0, 0), (1, 0), (0, 1), (1, 1)]:
        assert game.play(row, col) == "playing"
    assert game.play(0, 2) == "X wins"
    with pytest.raises(ValueError, match="game over"):
        game.play(2, 2)


def test_draw():
    game = Game()
    moves = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 0), (1, 2), (2, 1), (2, 0)]
    for row, col in moves:
        assert game.play(row, col) == "playing"
    assert game.play(2, 2) == "draw"
