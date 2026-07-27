"""井字棋整棵博弈树的穷举统计，逐个对上公开答案。

这四个数是棋类算法领域被反复引用的定数，任何一个对不上，
都说明规则内核有问题——而不是"差不多就行"：

    可达局面数    5,478
    完整对局数  255,168
    终局局面数      958   = 先手胜 626 + 后手胜 316 + 和棋 16
    博弈树节点数 549,946

穷举的同时还做两件事：把快实现和参考实现在每个局面上对拍，
把增量哈希和从头重算的哈希对拍。三件事一次跑完，零分歧才算过。
"""

from __future__ import annotations

import pytest

from boardgame.games.mnk import TIC_TAC_TOE, MnkSpec
from boardgame.games.mnk.enumerate import (
    census,
    collision_study,
    expected_collisions,
)

# 公开答案。⛔ 这些是外部事实，不是我们的实现算出来再抄回去的。
TIC_TAC_TOE_POSITIONS = 5_478
TIC_TAC_TOE_GAMES = 255_168
TIC_TAC_TOE_TERMINALS = 958
TIC_TAC_TOE_X_WINS = 626
TIC_TAC_TOE_O_WINS = 316
TIC_TAC_TOE_DRAWS = 16
TIC_TAC_TOE_TREE_NODES = 549_946


@pytest.fixture(scope="module")
def ttt_census():
    return census(TIC_TAC_TOE, cross_check=True)


def test_tic_tac_toe_matches_published_counts(ttt_census) -> None:
    result, _ = ttt_census
    assert result.positions == TIC_TAC_TOE_POSITIONS
    assert result.games == TIC_TAC_TOE_GAMES
    assert result.nodes_visited == TIC_TAC_TOE_TREE_NODES
    assert result.terminal_positions == TIC_TAC_TOE_TERMINALS
    assert result.black_wins == TIC_TAC_TOE_X_WINS
    assert result.white_wins == TIC_TAC_TOE_O_WINS
    assert result.draws == TIC_TAC_TOE_DRAWS
    # 终局的三类必须正好把终局局面分完，不重不漏
    assert result.black_wins + result.white_wins + result.draws == result.terminal_positions


def test_fast_and_reference_rule_implementations_never_disagree(ttt_census) -> None:
    """5478 个局面上，O(k) 的快实现和扫全盘的参考实现零分歧。

    这一条同时也覆盖了增量哈希——`census` 在对拍时会把 `zobrist()` 和
    `rebuild_hash()` 一起比。
    """
    result, _ = ttt_census
    assert result.disagreements == []


def test_first_player_wins_far_more_often_than_second(ttt_census) -> None:
    """先手优势在终局分布上看得见：626 : 316，实测比值 1.98。

    ⚠️ 这**不表示**先手能赢——博弈值仍然是和棋（见 test_search_equivalence）。
    它只说明在"把所有终局一视同仁地数一遍"这个口径下，先手胜的终局更多。
    把这两件事分清楚很重要：**终局计数不是胜率，胜率不是博弈值**。
    后面五子棋和围棋的每一个胜率数字，都要回来重读这一条。
    """
    result, _ = ttt_census
    ratio = result.black_wins / result.white_wins
    assert 1.9 < ratio < 2.1, f"先手/后手终局数比值 {ratio:.2f}"
    assert result.draws < result.white_wins


def test_bounded_depth_census_on_a_bigger_board() -> None:
    """大一点的盘没法算穷，但可以封顶——封顶之后两个实现仍然必须零分歧。

    这是把"穷举验证"这套办法推广到五子棋去的唯一可行形式：
    不求算穷，但求在能算的范围内一个字都不差。
    """
    spec = MnkSpec(5, 5, 4, name="5×5 连 4")
    max_ply = 4
    result, seen = census(spec, max_ply=max_ply, cross_check=True)
    assert result.disagreements == []
    assert result.positions == len(seen)
    assert result.positions > 0
    # 可达局面数不可能超过"从 25 格里依次挑 max_ply 个"的排列数
    upper_bound = 1
    for taken in range(max_ply):
        upper_bound *= spec.squares - taken
    assert result.positions <= upper_bound


# ---- Zobrist 碰撞分析 -------------------------------------------------------


def test_expected_collisions_is_numerically_stable_at_64_bits() -> None:
    """生日问题的期望值必须用高精度算。

    用双精度浮点算 64 位的情况会发生灾难性抵消：(1 − 2⁻⁶⁴)ⁿ 直接等于 1.0，
    算出来的期望会变成 n 本身，离真值差十几个数量级。
    5478 个局面丢进 2⁶⁴ 个槽，期望碰撞数约 5478²/2⁶⁵ ≈ 8×10⁻¹³。
    """
    value = expected_collisions(5_478, 64)
    assert 1e-13 < value < 1e-11
    # 和 n²/(2·2^b) 这个常用近似对得上
    approximation = 5_478**2 / (2 * 2**64)
    assert abs(value - approximation) / approximation < 0.01


def test_zobrist_never_collides_at_full_width(ttt_census) -> None:
    """64 位全宽下 5478 个局面零碰撞。这是"够用"的证明，不是"够随机"的证明。"""
    _, seen = ttt_census
    assert len({h for h in seen.values()}) == len(seen)


def test_truncated_zobrist_deviates_from_the_birthday_model(ttt_census) -> None:
    """⭐ 实测结论：**Zobrist 的低位截断不服从生日模型，非线性哈希服从**。

    Zobrist 是异或线性的——局面的指纹就是若干个随机数异或起来。
    只要某几个随机数异或出来的值末尾恰好带一串零，一整簇局面就会同时撞在一起，
    碰撞因此是"成团"的而不是均匀撒开的。换一个种子重跑，实测/理论能从 0.46
    跳到 3.38（见 S1 第 1 章的多种子对照）。

    同一批局面换成 SHA-256（非线性）做对照，实测就稳稳贴在理论期望上。

    **这条实测直接决定了置换表怎么设计**：低位只能用来选槽，
    不能用来判断"是不是同一个局面"——必须另存一份来自高位的校验键。
    见 S1 第 3 章。
    """
    _, seen = ttt_census
    rows = {row.bits: row for row in collision_study(seen)}

    # 对照组（SHA-256）在有统计意义的几档上都贴着理论期望
    for bits in (12, 14, 16):
        row = rows[bits]
        assert 0.8 < row.control_ratio < 1.25, (
            f"{bits} 位下非线性哈希本该贴合生日模型，实测比值 {row.control_ratio:.2f}"
        )

    # Zobrist 至少在一档上明显偏离（当前种子下是 16 位，实测约 0.46）
    deviating = [
        bits
        for bits in (12, 14, 16, 18, 20)
        if not (0.8 < rows[bits].zobrist_ratio < 1.25)
    ]
    assert deviating, "Zobrist 低位截断居然处处贴合生日模型——请重新检查这条结论"
