"""跑分：MCTS 想得越久越准，但它的天花板在哪。

这是 S1 第 4 章的两张表：
  表 1  模拟次数 vs 与完美走法的一致率 —— 收敛曲线
  表 2  按局面类型拆开看 —— 暴露出"保住结果但不保证最快"这条真实性质

跑法：
    python -m boardgame.bench.mcts
"""

from __future__ import annotations

import random
import time

from ..games.mnk import TIC_TAC_TOE, MnkPosition
from ..search.mcts import MCTS
from ..search.ordering import ExactOracle

SIMULATION_LADDER = (10, 50, 200, 800, 3_000)
SAMPLE_SIZE = 300
SAMPLE_SEED = 0


def _sign(value: int) -> int:
    return (value > 0) - (value < 0)


def _collect() -> tuple[ExactOracle, list[list[int]]]:
    pos = MnkPosition(TIC_TAC_TOE)
    oracle = ExactOracle()
    oracle.value(pos)

    seen: set[tuple[bytes, int]] = set()
    out: list[list[int]] = []

    def walk() -> None:
        key = pos.key()
        if key in seen:
            return
        seen.add(key)
        if pos.is_terminal():
            return
        out.append(list(pos.history))
        for move in pos.legal_moves():
            pos.make(move)
            walk()
            pos.unmake()

    walk()
    rng = random.Random(SAMPLE_SEED)
    rng.shuffle(out)
    return oracle, out[:SAMPLE_SIZE]


def _position(moves: list[int]) -> MnkPosition:
    pos = MnkPosition(TIC_TAC_TOE)
    for move in moves:
        pos.make(move)
    return pos


def convergence_table(oracle: ExactOracle, sample: list[list[int]]) -> str:
    lines = [
        f"【表 1】模拟次数 vs 走法质量（井字棋，{len(sample)} 个非终局局面，种子固定）",
        "",
        f"{'模拟次数':>9} {'严格=最优（含步数）':>20} {'博弈结果不变':>15} {'耗时':>9}",
        "-" * 58,
    ]
    for simulations in SIMULATION_LADDER:
        engine = MCTS(simulations=simulations, seed=1)
        strict = outcome = 0
        start = time.perf_counter()
        for moves in sample:
            pos = _position(moves)
            scored = oracle.move_values(pos)
            best = scored[0][1]
            exact_set = {move for move, value in scored if value == best}
            outcome_set = {
                move for move, value in scored if _sign(value) == _sign(best)
            }
            pick = engine.search(pos)
            strict += pick in exact_set
            outcome += pick in outcome_set
        elapsed = time.perf_counter() - start
        lines.append(
            f"{simulations:>9,} {strict / len(sample):>20.1%} "
            f"{outcome / len(sample):>15.1%} {elapsed:>8.1f}s"
        )
    lines.append("")
    lines.append("两列的差就是 MCTS 的软肋：它的胜负信号只有 −1/0/+1，**不带步数**，")
    lines.append("所以赢的时候未必挑最快的赢法。「结果不变」那一列才是它该被验收的口径。")
    return "\n".join(lines)


def breakdown_table(oracle: ExactOracle, sample: list[list[int]], simulations: int = 3_000) -> str:
    lines = [
        f"【表 2】按局面类型拆开（{simulations:,} 次模拟）",
        "",
        f"{'局面类型':<10} {'严格=最优':>12} {'结果不变':>12} {'样本':>8}",
        "-" * 46,
    ]
    engine = MCTS(simulations=simulations, seed=1)
    buckets: dict[str, list[int]] = {}
    for moves in sample:
        pos = _position(moves)
        scored = oracle.move_values(pos)
        best = scored[0][1]
        exact_set = {move for move, value in scored if value == best}
        outcome_set = {move for move, value in scored if _sign(value) == _sign(best)}
        pick = engine.search(pos)
        tag = {1: "我方必胜", 0: "和棋", -1: "我方必败"}[_sign(best)]
        bucket = buckets.setdefault(tag, [0, 0, 0])
        bucket[0] += pick in exact_set
        bucket[1] += pick in outcome_set
        bucket[2] += 1

    for tag in ("我方必胜", "和棋", "我方必败"):
        if tag not in buckets:
            continue
        strict, outcome, total = buckets[tag]
        lines.append(
            f"{tag:<10} {strict / total:>12.1%} {outcome / total:>12.1%} {total:>8}"
        )
    lines.append("")
    lines.append("「结果不变」三行都应该是 100% —— 这是 MCTS 唯一的硬验收。")
    lines.append("「严格=最优」在必胜和必败两类上到不了 100%，因为那两类才有步数可比。")
    return "\n".join(lines)


def hard_position() -> str:
    """一个需要几千次模拟才收敛的局面，顺带展示随机模拟的信号有多弱。"""
    pos = _position([5, 3, 7])
    oracle = ExactOracle()
    oracle.value(MnkPosition(TIC_TAC_TOE))
    scored = dict(oracle.move_values(pos))
    drawing = sorted(move for move, value in scored.items() if value == 0)

    lines = [
        "【表 3】一个把软肋暴露干净的局面",
        "",
        str(pos),
        f"轮到白（O）。精确解表：只有走 {drawing} 能守和，其余全输——**包括中心点 4**。",
        "",
        f"{'模拟次数':>9}  八个种子各选了哪一手",
        "-" * 58,
    ]
    for simulations in (200, 1_000, 3_000, 10_000):
        picks = [MCTS(simulations=simulations, seed=seed).search(pos) for seed in range(8)]
        ok = sum(1 for move in picks if move in drawing)
        lines.append(f"{simulations:>9,}  {picks}   对 {ok}/8")

    engine = MCTS(simulations=1_000, seed=1)
    engine.search(pos)
    lines.append("")
    lines.append("1,000 次模拟时的根节点分布（访问次数几乎是平的，价值也挤成一团）：")
    for move, visits in sorted(engine.last_stats.root_visits.items(), key=lambda kv: -kv[1]):
        mark = "守和" if move in drawing else "输"
        lines.append(
            f"    走法 {move}: 访问 {visits:>5}  价值 "
            f"{engine.last_stats.root_values[move]:+.3f}   （{mark}）"
        )
    lines.append("")
    lines.append("为什么分不开：从一个已经输定的局面随便乱下，照样能赢下不少盘。")
    lines.append("这正是 S2 第 2 章「纯 MCTS 撞墙」的动机，也是非要接价值网络不可的理由。")
    return "\n".join(lines)


def main() -> None:
    oracle, sample = _collect()
    for block in (
        convergence_table(oracle, sample),
        breakdown_table(oracle, sample),
        hard_position(),
    ):
        print(block)
        print("\n" + "=" * 72 + "\n")


if __name__ == "__main__":
    main()
