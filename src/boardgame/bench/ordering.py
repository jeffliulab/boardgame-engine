"""跑分：走法排序对 alpha-beta 剪枝效果的影响。

这是 S1 第 2 章的头号表。它要回答的问题只有一个——
**"先试好棋"到底值多少钱？**

理论上：分支因子 b、深度 d 的博弈树，纯搜索要看 b^d 个叶子；
排序完美时 alpha-beta 只要看约 2·b^(d/2) 个，也就是**平方根量级**。
这张表把这条理论放到一个能算穷的游戏上实测，看它对不对得上。

跑法：
    python -m boardgame.bench.ordering
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..games.mnk import TIC_TAC_TOE, MnkPosition, MnkSpec
from ..search.alphabeta import alphabeta
from ..search.minimax import minimax
from ..search.ordering import ExactOracle, OracleOrder, RandomOrder, natural_order
from ..search.stats import SearchStats, Timer

#: "算到底"的深度。任何大于棋盘格子数的值都等价。
SEARCH_TO_END = 10_000


@dataclass(frozen=True)
class BenchRow:
    label: str
    nodes: int
    leaves: int
    cutoffs: int
    first_move_cutoff_rate: float
    elapsed_s: float
    value: int


def _run(pos: MnkPosition, label: str, *, pruning: bool, order) -> BenchRow:
    stats = SearchStats()
    with Timer(stats):
        if pruning:
            value = alphabeta(pos, SEARCH_TO_END, order=order, stats=stats)
        else:
            value = minimax(pos, SEARCH_TO_END, order=order, stats=stats)
    return BenchRow(
        label=label,
        nodes=stats.nodes,
        leaves=stats.leaves,
        cutoffs=stats.cutoffs,
        first_move_cutoff_rate=stats.first_move_cutoff_rate,
        elapsed_s=stats.elapsed_s,
        value=value,
    )


def run(spec: MnkSpec = TIC_TAC_TOE, random_seeds: tuple[int, ...] = (1, 42, 20260727)) -> list[BenchRow]:
    """把同一棵博弈树用不同排序各搜一遍。所有行的 `value` 必须相同。"""
    rows: list[BenchRow] = []

    pos = MnkPosition(spec)
    rows.append(_run(pos, "纯 minimax（不剪枝）", pruning=False, order=None))
    rows.append(_run(pos, "alpha-beta · 棋盘顺序", pruning=True, order=natural_order))

    for seed in random_seeds:
        order = RandomOrder(seed)
        order.reset()
        rows.append(_run(pos, f"alpha-beta · 随机顺序 seed={seed}", pruning=True, order=order))

    # 完美排序：先把整张精确分数表算出来，之后排序只是查表。
    # 求解 oracle 本身的开销不计入下面这一行的节点数——它是"作弊"的代价，
    # 单独报出来，不能混进 alpha-beta 的成绩里。
    oracle = ExactOracle()
    oracle.value(pos)
    rows.append(
        _run(pos, "alpha-beta · 完美排序（作弊）", pruning=True, order=OracleOrder(oracle))
    )
    return rows


def format_table(rows: list[BenchRow]) -> str:
    baseline_nodes = rows[0].nodes
    baseline_leaves = rows[0].leaves
    header = (
        f"{'排序方式':<30}{'节点数':>12}{'叶子数':>12}"
        f"{'对纯搜索':>10}{'首着截断率':>12}{'耗时':>10}{'博弈值':>8}"
    )
    lines = [header, "-" * 96]
    for row in rows:
        shrink = f"1/{baseline_nodes / row.nodes:.0f}" if row.nodes else "—"
        rate = "—" if math.isnan(row.first_move_cutoff_rate) else f"{row.first_move_cutoff_rate:.1%}"
        lines.append(
            f"{row.label:<30}{row.nodes:>12,}{row.leaves:>12,}"
            f"{shrink:>10}{rate:>12}{row.elapsed_s:>9.3f}s{row.value:>8}"
        )
    best = min(rows, key=lambda r: r.leaves)
    lines.append("")
    lines.append(
        f"平方根界对照：纯搜索叶子 {baseline_leaves:,}，其平方根 ≈ "
        f"{math.sqrt(baseline_leaves):,.0f}；完美排序实测叶子 {best.leaves:,}"
    )
    values = {row.value for row in rows}
    lines.append(
        f"博弈值一致性：{'✅ 全部相同 = ' + str(values.pop()) if len(values) == 1 else '❌ 出现分歧 ' + str(values)}"
    )
    return "\n".join(lines)


def main() -> None:
    rows = run()
    print(format_table(rows))


if __name__ == "__main__":
    main()
