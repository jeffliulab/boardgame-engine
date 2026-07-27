"""置换表的验收：**开表和不开表，答案必须逐位相同**。

置换表是这个项目里第一个"会静默出错"的东西。界的类型写错、胜负分的步数没换算、
校验键取错位置——三种错法都不会抛异常，只会让引擎偶尔下出莫名其妙的坏棋。
所以验收只有一种形式：拿不带表的版本当基准真相，逐个局面对答案。
"""

from __future__ import annotations

import pytest

from boardgame.games.mnk import TIC_TAC_TOE, MnkPosition
from boardgame.search.alphabeta import alphabeta
from boardgame.search.alphabeta_tt import alphabeta_tt, alphabeta_tt_root
from boardgame.search.minimax import minimax_root
from boardgame.search.scores import WIN_SCORE, WIN_THRESHOLD
from boardgame.search.stats import SearchStats
from boardgame.search.transposition import (
    VERIFICATION_BITS,
    Bound,
    TranspositionTable,
    score_into_table,
    score_out_of_table,
)

TO_THE_END = 10_000


def _walk_all_positions(table: TranspositionTable) -> tuple[int, int]:
    """遍历井字棋每一个可达局面，比对开表与不开表的分数。

    返回 `(局面总数, 不一致个数)`。
    """
    pos = MnkPosition(TIC_TAC_TOE)
    seen: set[tuple[bytes, int]] = set()
    counts = [0, 0]  # [总数, 不一致数]

    def walk() -> None:
        key = pos.key()
        if key in seen:
            return
        seen.add(key)
        counts[0] += 1
        if alphabeta(pos, TO_THE_END) != alphabeta_tt(pos, TO_THE_END, table=table):
            counts[1] += 1
        if pos.is_terminal():
            return
        for move in pos.legal_moves():
            pos.make(move)
            walk()
            pos.unmake()

    walk()
    return counts[0], counts[1]


# ---- 1. 硬验收：开表不许改变任何一个分数 ------------------------------------


def test_table_never_changes_a_single_value() -> None:
    """5,478 个可达局面上，开表和不开表的分数必须逐位相同。

    表故意开得很小（4,096 槽）且**在所有局面之间共享**——这是最容易出错的配置：
    槽位撞车频繁、旧记录不断被挤掉、跨搜索的记录混在一起。
    大表下不出错不算什么，小表共享下不出错才说明界和校验都写对了。
    """
    table = TranspositionTable(size_bits=12)
    total, mismatches = _walk_all_positions(table)
    assert total == 5_478
    assert mismatches == 0, f"{mismatches} 个局面上开表和不开表算出了不同的分数"
    # 这个配置下确实发生了大量槽位撞车，否则这条测试就没在考验校验键
    assert table.stats.index_collisions > 10_000


def test_root_move_values_match_plain_minimax() -> None:
    """根节点每个走法的精确分数也必须和纯 minimax 逐个相同。"""
    pos = MnkPosition(TIC_TAC_TOE)
    plain = dict(minimax_root(pos, TO_THE_END))
    with_table = dict(
        alphabeta_tt_root(pos, TO_THE_END, table=TranspositionTable(size_bits=12))
    )
    assert plain == with_table


@pytest.mark.parametrize("size_bits", [1, 4, 8, 12, 20])
def test_correct_at_every_table_size(size_bits: int) -> None:
    """表大小从 2 槽到 100 万槽都必须给出同样的答案。

    2 槽的表几乎每次查表都撞车，等于在做压力测试——答案依然不许变。
    """
    pos = MnkPosition(TIC_TAC_TOE)
    table = TranspositionTable(size_bits=size_bits)
    assert alphabeta_tt(pos, TO_THE_END, table=table) == alphabeta(pos, TO_THE_END) == 0


# ---- 2. 校验键为什么非有不可（实测，不是惯例）--------------------------------


def test_without_a_verification_key_the_answers_go_wrong() -> None:
    """⭐ 把校验键关掉，量一量到底会错多少。

    实测：4,096 槽的共享表下，**5,478 个局面里有 41.9% 算出了错误的分数**；
    校验键开着时是 0%。

    这条对照把"置换表必须带校验键"从一句惯例变成了一个数字。
    它也解释了为什么这类 bug 特别难查：程序不报错、大部分局面还是对的，
    只有四成局面悄悄给了错答案。
    """
    broken = TranspositionTable(size_bits=12, verify=False)
    total, mismatches = _walk_all_positions(broken)
    assert total == 5_478
    assert mismatches > total * 0.2, (
        f"关掉校验键只错了 {mismatches} 个（{mismatches / total:.1%}），"
        "低得不正常——请检查 verify=False 是不是真的生效了"
    )

    healthy = TranspositionTable(size_bits=12, verify=True)
    _, healthy_mismatches = _walk_all_positions(healthy)
    assert healthy_mismatches == 0


def test_slot_comes_from_low_bits_and_key_from_high_bits() -> None:
    """槽号取低位、校验键取高位——依据是 S1 第 1 章那条 Zobrist 低位不够随机的实测。

    两者都取低位的话，等于把"选槽"和"确认是同一个局面"两次判断
    押在同一批可疑的比特上。
    """
    table = TranspositionTable(size_bits=12)
    # 低 12 位相同、高位不同的两个哈希：必须落进同一个槽，但校验键不同
    low = 0x0ABC
    hash_a = (0x1111_1111 << 32) | low
    hash_b = (0x2222_2222 << 32) | low
    assert table._slot(hash_a) == table._slot(hash_b)
    assert table._verification(hash_a) != table._verification(hash_b)
    assert table._verification(hash_a) == hash_a >> (64 - VERIFICATION_BITS)


# ---- 3. 胜负分的步数换算 -----------------------------------------------------


def test_mate_scores_round_trip_through_the_table() -> None:
    """胜负分存表要换算成"距本局面几步"，取出来再换算回"距搜索起点几步"。

    少了这一步，同一个局面在不同深度被查到时会读出错误的杀棋步数，
    引擎会在必胜线上绕圈子。
    """
    for ply in (0, 1, 5, 30):
        for score in (WIN_SCORE - 3, -(WIN_SCORE - 7), 0, 42, -42):
            stored = score_into_table(score, ply)
            assert score_out_of_table(stored, ply) == score


def test_only_decisive_scores_get_ply_adjusted() -> None:
    """普通分数不许被步数动过——只有胜负分才带距离信息。"""
    ordinary = WIN_THRESHOLD - 1
    assert score_into_table(ordinary, 10) == ordinary
    assert score_into_table(-ordinary, 10) == -ordinary
    decisive = WIN_SCORE - 2
    assert score_into_table(decisive, 10) == decisive + 10
    assert score_into_table(-decisive, 10) == -decisive - 10


# ---- 4. 表本身的行为 ---------------------------------------------------------


def test_store_and_probe_round_trip() -> None:
    table = TranspositionTable(size_bits=8)
    zobrist = 0xDEAD_BEEF_1234_5678
    table.store(zobrist, depth=5, value=123, bound=Bound.EXACT, move=7, ply=0)
    value, move = table.probe(zobrist, depth=5, alpha=-1000, beta=1000, ply=0)
    assert value == 123
    assert move == 7


def test_shallow_entry_gives_the_move_but_not_the_score() -> None:
    """记录太浅时分数不能用，但"上次哪一手最好"仍然是最好的排序线索。"""
    table = TranspositionTable(size_bits=8)
    zobrist = 0x1234_5678_9ABC_DEF0
    table.store(zobrist, depth=2, value=99, bound=Bound.EXACT, move=3, ply=0)
    value, move = table.probe(zobrist, depth=6, alpha=-1000, beta=1000, ply=0)
    assert value is None
    assert move == 3
    assert table.stats.shallow == 1


def test_bounds_are_only_usable_on_the_right_side_of_the_window() -> None:
    """下界只有在 ≥ beta 时能用，上界只有在 ≤ alpha 时能用。搞反了就是最经典的那个 bug。"""
    table = TranspositionTable(size_bits=8)
    zobrist = 0xABCD_EF01_2345_6789

    table.store(zobrist, depth=4, value=50, bound=Bound.LOWER, move=1, ply=0)
    assert table.probe(zobrist, 4, alpha=-100, beta=40, ply=0)[0] == 50  # 50 >= beta
    assert table.probe(zobrist, 4, alpha=-100, beta=100, ply=0)[0] is None  # 界不够强

    table.store(zobrist, depth=4, value=-50, bound=Bound.UPPER, move=1, ply=0)
    assert table.probe(zobrist, 4, alpha=-40, beta=100, ply=0)[0] == -50  # -50 <= alpha
    assert table.probe(zobrist, 4, alpha=-100, beta=100, ply=0)[0] is None


def test_replacement_prefers_deeper_entries() -> None:
    """深的记录更贵、复用价值更高，不许被浅的覆盖。"""
    table = TranspositionTable(size_bits=8)
    zobrist = 0x0F0F_0F0F_0F0F_0F0F
    table.store(zobrist, depth=9, value=10, bound=Bound.EXACT, move=1, ply=0)
    table.store(zobrist, depth=2, value=20, bound=Bound.EXACT, move=2, ply=0)
    value, move = table.probe(zobrist, depth=9, alpha=-1000, beta=1000, ply=0)
    assert value == 10 and move == 1


def test_empty_slot_is_a_miss_not_a_collision() -> None:
    table = TranspositionTable(size_bits=8)
    assert table.probe(0x1234, 1, -1000, 1000, 0) == (None, None)
    assert table.stats.misses == 1
    assert table.stats.index_collisions == 0


def test_clear_resets_everything() -> None:
    table = TranspositionTable(size_bits=8)
    table.store(0x1234, depth=1, value=5, bound=Bound.EXACT, move=0, ply=0)
    assert table.occupancy() > 0
    table.clear()
    assert table.occupancy() == 0.0
    assert table.stats.stores == 0


def test_rejects_absurd_sizes() -> None:
    with pytest.raises(ValueError):
        TranspositionTable(size_bits=0)
    with pytest.raises(ValueError):
        TranspositionTable(size_bits=40)


# ---- 5. 它到底省了多少 -------------------------------------------------------


def test_table_cuts_the_node_count_several_fold() -> None:
    """实测（井字棋，算到底，棋盘顺序）：

        不开表          20,866 节点
        4,096 槽         6,167 节点   约 1/3.4
        100 万槽         5,473 节点   约 1/3.8

    表大到装得下全部 5,478 个局面之后就不再变好了——这是"表该开多大"的直接依据。
    """

    def nodes(size_bits: int | None) -> int:
        pos = MnkPosition(TIC_TAC_TOE)
        stats = SearchStats()
        if size_bits is None:
            alphabeta(pos, TO_THE_END, stats=stats)
        else:
            alphabeta_tt(
                pos, TO_THE_END, table=TranspositionTable(size_bits=size_bits), stats=stats
            )
        return stats.nodes

    without = nodes(None)
    small = nodes(12)
    large = nodes(20)

    assert without == 20_866
    assert small == 6_167
    assert large == 5_473
    assert large < small < without
    # 大表至少要省掉三分之二
    assert large * 3 < without
