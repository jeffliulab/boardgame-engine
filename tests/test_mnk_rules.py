"""m,n,k 规则的正确性验收。

⛔ 这里没有一条测试是"下几盘看着对"。规则的正确性只认两种证据：
    1. **穷举**：把所有可能的获胜位置逐条枚举出来，一条一条验，
       并且枚举出的条数要和纸上算的闭式公式对上。
    2. **对拍**：快实现（只查刚落的子，O(k)）和参考实现（扫全盘，
       怎么笨怎么写）在几十万个局面上给出完全一致的答案。
"""

from __future__ import annotations

import pytest

from boardgame.games.mnk import BLACK, EMPTY, WHITE, MnkPosition, MnkSpec, TIC_TAC_TOE
from boardgame.games.mnk.position import wins_at
from boardgame.games.mnk.reference import (
    count_winning_lines,
    iter_winning_lines,
    winner_by_full_scan,
)

# 要验的几种规格：从井字棋到五子棋标准盘，覆盖方盘、长盘、不同 k
SPECS = [
    MnkSpec(3, 3, 3, name="井字棋"),
    MnkSpec(4, 4, 3),
    MnkSpec(5, 5, 4),
    MnkSpec(6, 7, 4, name="四子棋盘面"),
    MnkSpec(9, 9, 5, name="五子棋 9×9"),
    MnkSpec(15, 15, 5, name="五子棋 15×15"),
]


@pytest.mark.parametrize("spec", SPECS, ids=lambda s: s.label())
def test_winning_line_count_matches_closed_form(spec: MnkSpec) -> None:
    """枚举出的获胜线条数，必须等于闭式公式算出来的条数。

    这是"我们真的覆盖了全部获胜位置"的证明。
    15×15 连 5 的答案是 572 条（横 165 + 竖 165 + 两个斜向各 121）。
    """
    enumerated = list(iter_winning_lines(spec))
    assert len(enumerated) == count_winning_lines(spec)
    # 枚举不许重复
    assert len(set(enumerated)) == len(enumerated)


def test_gomoku_15_has_572_winning_lines() -> None:
    """五子棋标准盘的获胜线条数是一个可以手算的定数，钉死它。"""
    assert count_winning_lines(MnkSpec(15, 15, 5)) == 572


@pytest.mark.parametrize("spec", SPECS, ids=lambda s: s.label())
def test_every_winning_line_is_detected(spec: MnkSpec) -> None:
    """逐条摆出每一种获胜位置：

    * 摆满 k 个子，从**这条线上任意一格**判定都必须是赢（无一漏判）
    * 只摆 k−1 个子，从任意一格判定都必须不是赢（无一误判）
    * 参考实现扫全盘的结论必须和快实现一致
    """
    for line in iter_winning_lines(spec):
        cells = [EMPTY] * spec.squares

        # ---- 满 k 个：必须全部判赢 ----
        for square in line:
            cells[square] = BLACK
        for square in line:
            assert wins_at(spec, cells, square, BLACK), f"漏判：{spec.label()} 线 {line}"
        assert winner_by_full_scan(spec, cells) == BLACK

        # ---- 缺一个：必须全部判不赢 ----
        for missing in line:
            cells[missing] = EMPTY
            for square in line:
                if square == missing:
                    continue
                assert not wins_at(
                    spec, cells, square, BLACK
                ), f"误判：{spec.label()} 线 {line} 缺 {missing}"
            assert winner_by_full_scan(spec, cells) == EMPTY
            cells[missing] = BLACK

        for square in line:
            cells[square] = EMPTY


def test_opponent_stones_do_not_count() -> None:
    """一条线上混了对手的子就不算连成。"""
    spec = MnkSpec(9, 9, 5)
    cells = [EMPTY] * spec.squares
    line = next(iter(iter_winning_lines(spec)))
    for square in line:
        cells[square] = BLACK
    cells[line[2]] = WHITE
    for square in line:
        if cells[square] == BLACK:
            assert not wins_at(spec, cells, square, BLACK)
    assert winner_by_full_scan(spec, cells) == EMPTY


def test_overline_rule_is_a_parameter_not_a_hardcode() -> None:
    """连超过 k 个算不算赢，必须由规格里的 allow_overline 决定。

    自由规则（默认）：长连算赢——仓里那份 294 行的传统五子棋引擎就是这套规则。
    连珠的长连禁手：必须恰好 k 个，六连不算赢。
    """
    freestyle = MnkSpec(9, 9, 5, allow_overline=True)
    exact_only = MnkSpec(9, 9, 5, allow_overline=False)

    # 在第 0 行摆 6 个连着的黑子
    cells = [EMPTY] * freestyle.squares
    six = [freestyle.square(0, col) for col in range(6)]
    for square in six:
        cells[square] = BLACK

    assert wins_at(freestyle, cells, six[0], BLACK) is True
    assert winner_by_full_scan(freestyle, cells) == BLACK

    assert wins_at(exact_only, cells, six[0], BLACK) is False
    assert winner_by_full_scan(exact_only, cells) == EMPTY

    # 恰好 5 个时两套规则都判赢
    cells[six[5]] = EMPTY
    assert wins_at(freestyle, cells, six[0], BLACK) is True
    assert wins_at(exact_only, cells, six[0], BLACK) is True


def test_spec_rejects_impossible_configurations() -> None:
    """规格自己要能挡住不成立的参数，而不是让搜索跑到一半才炸。"""
    with pytest.raises(ValueError):
        MnkSpec(3, 3, 4)  # 连 4 个，但棋盘最长边只有 3
    with pytest.raises(ValueError):
        MnkSpec(0, 3, 3)
    with pytest.raises(ValueError):
        MnkSpec(3, 3, 0)


def test_terminal_and_legal_moves_stop_after_a_win() -> None:
    """分出胜负之后就没有合法走法了，也不能再落子。"""
    pos = MnkPosition(TIC_TAC_TOE)
    # X 走 0,1,2（第一行），O 走 3,4
    for square in (0, 3, 1, 4, 2):
        pos.make(square)
    assert pos.winner == BLACK
    assert pos.is_terminal()
    assert pos.legal_moves() == []
    with pytest.raises(ValueError):
        pos.make(5)


def test_full_board_without_a_line_is_a_draw() -> None:
    pos = MnkPosition(TIC_TAC_TOE)
    # 一盘下满九手谁也没连成的棋，终局是
    #   X X O
    #   O O X
    #   X O X
    for square in (0, 4, 8, 2, 6, 7, 1, 3, 5):
        pos.make(square)
    assert pos.is_terminal()
    assert pos.winner == EMPTY
    assert pos.terminal_value() == 0
