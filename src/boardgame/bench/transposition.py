"""跑分：置换表省了多少，以及不带校验键会错多少。

这是 S1 第 3 章的两张表。第二张尤其重要——它把"置换表必须带校验键"
从一句惯例变成一个可以看见的数字。

跑法：
    python -m boardgame.bench.transposition
"""

from __future__ import annotations

from ..games.mnk import TIC_TAC_TOE, MnkPosition
from ..search.alphabeta import alphabeta
from ..search.alphabeta_tt import alphabeta_tt
from ..search.minimax import minimax
from ..search.stats import SearchStats, Timer
from ..search.transposition import TranspositionTable

SEARCH_TO_END = 10_000
TABLE_SIZES = (4, 8, 12, 16, 20)


def table_cost() -> str:
    """不同表大小下的节点数与命中率。"""
    baseline_stats = SearchStats()
    pos = MnkPosition(TIC_TAC_TOE)
    with Timer(baseline_stats):
        baseline_value = alphabeta(pos, SEARCH_TO_END, stats=baseline_stats)

    plain_stats = SearchStats()
    with Timer(plain_stats):
        minimax(MnkPosition(TIC_TAC_TOE), SEARCH_TO_END, stats=plain_stats)

    lines = [
        "【表 1】置换表省了多少（井字棋，算到底，棋盘顺序）",
        "",
        f"{'配置':<18}{'节点数':>10}{'对不开表':>10}{'可用命中率':>12}"
        f"{'槽位撞车率':>12}{'占用率':>9}{'耗时':>9}{'博弈值':>8}",
        "-" * 92,
        f"{'纯 minimax':<18}{plain_stats.nodes:>10,}{'—':>10}{'—':>12}"
        f"{'—':>12}{'—':>9}{plain_stats.elapsed_s:>8.3f}s{'0':>8}",
        f"{'alpha-beta 不开表':<18}{baseline_stats.nodes:>10,}{'1/1':>10}{'—':>12}"
        f"{'—':>12}{'—':>9}{baseline_stats.elapsed_s:>8.3f}s{baseline_value:>8}",
    ]

    for size_bits in TABLE_SIZES:
        table = TranspositionTable(size_bits=size_bits)
        stats = SearchStats()
        pos = MnkPosition(TIC_TAC_TOE)
        with Timer(stats):
            value = alphabeta_tt(pos, SEARCH_TO_END, table=table, stats=stats)
        label = f"开表 2^{size_bits}={1 << size_bits} 槽"
        shrink = f"1/{baseline_stats.nodes / stats.nodes:.1f}"
        lines.append(
            f"{label:<18}{stats.nodes:>10,}{shrink:>10}"
            f"{table.stats.hit_rate:>12.1%}{table.stats.collision_rate:>12.1%}"
            f"{table.occupancy():>9.1%}{stats.elapsed_s:>8.3f}s{value:>8}"
        )

    lines.append("")
    lines.append("表大到装得下全部 5,478 个局面之后就不再变好——这就是「表该开多大」的依据。")
    lines.append("所有行的博弈值必须相同：置换表不许改变任何一个答案。")
    return "\n".join(lines)


def verification_experiment() -> str:
    """把校验键关掉，数一数有多少个局面算错了。"""
    lines = [
        "【表 2】不带校验键会错多少（全部 5,478 个可达局面，逐个和不开表对答案）",
        "",
        f"{'表大小':>12} {'校验键':>7} {'算错的局面':>12} {'错误率':>9} {'槽位撞车':>12}",
        "-" * 58,
    ]
    for size_bits in (8, 12, 16, 20):
        for verify in (True, False):
            table = TranspositionTable(size_bits=size_bits, verify=verify)
            pos = MnkPosition(TIC_TAC_TOE)
            seen: set[tuple[bytes, int]] = set()
            counts = [0, 0]

            def walk() -> None:
                key = pos.key()
                if key in seen:
                    return
                seen.add(key)
                counts[0] += 1
                if alphabeta(pos, SEARCH_TO_END) != alphabeta_tt(
                    pos, SEARCH_TO_END, table=table
                ):
                    counts[1] += 1
                if pos.is_terminal():
                    return
                for move in pos.legal_moves():
                    pos.make(move)
                    walk()
                    pos.unmake()

            walk()
            total, wrong = counts
            lines.append(
                f"{1 << size_bits:>12,} {'开' if verify else '关':>7} "
                f"{wrong:>12,} {wrong / total:>9.1%} "
                f"{table.stats.index_collisions:>12,}"
            )
    lines.append("")
    lines.append("⛔ 读法：关掉校验键之后程序不报错、大部分局面还是对的，")
    lines.append("   只有一部分悄悄给了错答案——这正是这类 bug 难查的原因。")
    lines.append("   校验键取哈希的**高位**，依据是 S1 第 1 章那条低位不够随机的实测。")
    return "\n".join(lines)


def main() -> None:
    for block in (table_cost(), verification_experiment()):
        print(block)
        print("\n" + "=" * 72 + "\n")


if __name__ == "__main__":
    main()
