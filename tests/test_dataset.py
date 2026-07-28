"""训练数据：编码、棋谱重放、落盘往返。

⛔ 这一层错了不会报错，只会让训练目标悄悄变成别的东西。所以每一条都要有断言。
"""

from __future__ import annotations

import json
import random

import pytest

from boardgame.games.mnk import MnkPosition, from_stones
from boardgame.games.mnk.spec import BLACK, EMPTY, GOMOKU_9, TIC_TAC_TOE, WHITE
from boardgame.nets.dataset import (
    PLANES,
    GameRecord,
    encode,
    play_teacher_game,
    replay,
    replay_all,
)


# ---- 编码 --------------------------------------------------------------------


def test_编码是相对的_我方永远在第0层():
    """同一个盘面，轮到谁走，谁的子就在第 0 层。

    这是"训练样本翻倍"那句话的全部内容：网络永远从"我"的视角看棋盘，
    不用分别学黑棋怎么下和白棋怎么下。
    """
    cells = bytearray(TIC_TAC_TOE.squares)
    cells[0] = BLACK
    cells[4] = WHITE

    black_view = encode(cells, BLACK, 4, TIC_TAC_TOE)
    white_view = encode(cells, WHITE, 4, TIC_TAC_TOE)

    assert black_view[0][0] == 1.0 and black_view[1][4] == 1.0
    assert white_view[0][4] == 1.0 and white_view[1][0] == 1.0
    # 前两层互换即可，第 2 层（上一手）不变
    assert black_view[0] == white_view[1]
    assert black_view[1] == white_view[0]
    assert black_view[2] == white_view[2]


def test_第3层给出绝对颜色():
    cells = bytearray(TIC_TAC_TOE.squares)
    assert encode(cells, BLACK, None, TIC_TAC_TOE)[3] == [1.0] * TIC_TAC_TOE.squares
    assert encode(cells, WHITE, None, TIC_TAC_TOE)[3] == [0.0] * TIC_TAC_TOE.squares


def test_开局没有上一手():
    planes = encode(bytearray(TIC_TAC_TOE.squares), BLACK, None, TIC_TAC_TOE)
    assert len(planes) == PLANES
    assert sum(planes[2]) == 0.0


def test_空格在任何一层都不是1():
    """三层加起来为 0 的格子，就是空格——训练时的合法点掩码是这么推出来的。"""
    pos = from_stones(GOMOKU_9, black=[0, 2], white=[1], side_to_move=WHITE, last_move=2)
    planes = encode(pos.cells, pos.side_to_move, pos.history[-1], GOMOKU_9)
    for square in range(GOMOKU_9.squares):
        occupied = planes[0][square] + planes[1][square]
        assert occupied == (0.0 if pos.cells[square] == EMPTY else 1.0)


# ---- 棋谱重放 ----------------------------------------------------------------


def _record(moves, taught, winner):
    return GameRecord(moves=tuple(moves), taught=tuple(taught), winner=winner)


def test_重放出来的局面和逐手走出来的一致():
    moves = [40, 41, 30, 31, 20]
    record = _record(moves, taught=[0, 2, 4], winner=EMPTY)
    samples = replay(record, GOMOKU_9)

    assert [s.move for s in samples] == [40, 30, 20]

    pos = MnkPosition(GOMOKU_9)
    for index, move in enumerate(moves):
        if index in record.taught:
            sample = samples[record.taught.index(index)]
            last = moves[index - 1] if index else None
            assert sample.planes == encode(pos.cells, pos.side_to_move, last, GOMOKU_9)
        pos.make(move)


def test_价值目标按走棋方取符号():
    """黑赢时，黑走的那几手是 +1，白走的那几手是 −1。"""
    record = _record([40, 41, 30, 31], taught=[0, 1, 2, 3], winner=BLACK)
    outcomes = [s.outcome for s in replay(record, GOMOKU_9)]
    assert outcomes == [1.0, -1.0, 1.0, -1.0]


def test_和棋全是0():
    record = _record([40, 41, 30], taught=[0, 1, 2], winner=EMPTY)
    assert all(s.outcome == 0.0 for s in replay(record, GOMOKU_9))


def test_没被记的那几手不产生样本():
    record = _record([40, 41, 30, 31], taught=[0, 3], winner=EMPTY)
    assert len(replay(record, GOMOKU_9)) == 2


# ---- 落盘往返 ----------------------------------------------------------------


def test_json往返逐位相同():
    record = _record([1, 2, 3], taught=[0, 2], winner=BLACK)
    back = GameRecord.from_json(json.loads(json.dumps(record.to_json())))
    assert back == record


# ---- 真的跑一局 --------------------------------------------------------------


class _AlwaysFirst:
    """最笨的"老师"：永远下编号最小的空格。用来测流程，不测棋力。"""

    def choose(self, pos):
        return pos.legal_moves()[0]


def test_扰动过的那一手不进训练集():
    """扰动率 100% 时一条样本都不该有，但棋照下不误。"""
    record = play_teacher_game(
        TIC_TAC_TOE, _AlwaysFirst, (), random.Random(0), exploration=1.0
    )
    assert record.taught == ()
    assert len(record.moves) > 0


def test_扰动率为0时每一手都被记():
    record = play_teacher_game(
        TIC_TAC_TOE, _AlwaysFirst, (), random.Random(0), exploration=0.0
    )
    assert list(record.taught) == list(range(len(record.moves)))
    # 这个"老师"只会按顺序填格子，双方都一样，所以黑必然先连成一条边
    assert record.winner == BLACK


def test_棋谱重放的样本数就是taught的长度():
    records = [
        play_teacher_game(
            TIC_TAC_TOE, _AlwaysFirst, (), random.Random(seed), exploration=0.4
        )
        for seed in range(20)
    ]
    assert len(replay_all(records, TIC_TAC_TOE)) == sum(len(r.taught) for r in records)


@pytest.mark.parametrize("seed", range(10))
def test_开局走法会被算进棋谱(seed):
    opening = (0, 4)
    record = play_teacher_game(
        TIC_TAC_TOE, _AlwaysFirst, opening, random.Random(seed), exploration=0.0
    )
    assert record.moves[: len(opening)] == opening
    # 开局那两手不是老师下的，不该出现在 taught 里
    assert min(record.taught) >= len(opening)
