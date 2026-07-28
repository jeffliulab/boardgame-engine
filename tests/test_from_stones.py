"""摆局面的构造器 `from_stones` —— 跑分和测试都靠它，摆错了后面全是假数字。"""

from __future__ import annotations

import pytest

from boardgame.games.mnk import MnkPosition, from_stones
from boardgame.games.mnk.spec import BLACK, EMPTY, GOMOKU_15, TIC_TAC_TOE, WHITE


def test_摆出来的局面和走出来的完全等价():
    """同一个局面，一个摆出来、一个走出来，棋盘/轮次/哈希三样都必须一致。

    ⛔ 这是这个构造器唯一有意义的验收：哈希对不上就会污染置换表，
    而且不报错——只表现为搜索结果莫名其妙。
    """
    played = MnkPosition(GOMOKU_15)
    moves = [112, 113, 97, 98, 127, 128]
    for move in moves:
        played.make(move)

    placed = from_stones(
        GOMOKU_15,
        black=moves[0::2],
        white=moves[1::2],
        side_to_move=played.side_to_move,
        last_move=moves[-1],
    )

    assert placed.key() == played.key()
    assert placed.zobrist() == played.zobrist()
    assert placed.ply == played.ply
    assert placed.history[-1] == played.history[-1]


def test_轮次不随子数走时哈希仍然对():
    """盘上只有黑子却轮到黑走——这种局面走不出来，但摆得出来。

    哈希里的轮次键必须跟着 `side_to_move`，不能跟着子数的奇偶。
    """
    black_to_move = from_stones(GOMOKU_15, black=[0, 1, 2], side_to_move=BLACK)
    white_to_move = from_stones(GOMOKU_15, black=[0, 1, 2], side_to_move=WHITE)
    assert black_to_move.zobrist() != white_to_move.zobrist()
    # 两者的差恰好是轮次键
    difference = black_to_move.zobrist() ^ white_to_move.zobrist()
    assert difference == black_to_move._zobrist_table.side_key


def test_摆出终局会被认出来():
    """五连摆在盘上，`winner` 必须已经是黑，`is_terminal` 必须为真。"""
    won = from_stones(GOMOKU_15, black=[(7, c) for c in range(3, 8)])
    assert won.winner == BLACK
    assert won.is_terminal()
    assert won.legal_moves() == []

    not_won = from_stones(GOMOKU_15, black=[(7, c) for c in range(4, 8)])
    assert not_won.winner == EMPTY
    assert not not_won.is_terminal()


def test_接受格子编号也接受行列():
    a = from_stones(TIC_TAC_TOE, black=[4])
    b = from_stones(TIC_TAC_TOE, black=[(1, 1)])
    assert a.key() == b.key()


def test_摆重了要报错():
    with pytest.raises(ValueError):
        from_stones(TIC_TAC_TOE, black=[0], white=[0])


def test_last_move_必须在摆好的子里():
    with pytest.raises(ValueError):
        from_stones(TIC_TAC_TOE, black=[0], last_move=8)


def test_摆好之后还能正常搜索():
    """在摆出来的局面上 make/unmake 若干次，必须完好还原。"""
    pos = from_stones(GOMOKU_15, black=[112, 97], white=[113], side_to_move=WHITE)
    before = (pos.key(), pos.zobrist(), pos.ply)
    for move in (128, 96, 129):
        pos.make(move)
    for _ in range(3):
        pos.unmake()
    assert (pos.key(), pos.zobrist(), pos.ply) == before
