"""跑分：纯 MCTS 在五子棋上撞墙。

S1 第 4 章的蒙特卡洛树搜索在井字棋上表现很好——给足模拟次数就能收敛到完美走法。
这一章把同一套代码原样搬到 15×15 上，看它能走多远。

⚠️ 这一章要回答的不是「它输没输」，而是**它为什么输**。有两个互相独立的嫌疑：

    ① 棋盘太宽    —— 15×15 开局 225 个合法点，预算摊薄到每个走法只剩几次访问
    ② 模拟没信号  —— 随机下到底的胜负，和当前局面的真实优劣关系不大

分不清这两个，就不知道该往哪个方向修（前者加裁剪就够，后者非换掉随机模拟不可）。
所以这里做消融：给 MCTS 用上和传统引擎**完全相同**的邻域候选点，
把①单独去掉，看还剩多少。

跑法：
    python -m boardgame.bench.mcts_wall            # 默认 100 局
    python -m boardgame.bench.mcts_wall 200 8
"""

from __future__ import annotations

import random
import sys
import time

from ..arena.elo import estimate_elo
from ..arena.parallel import default_workers, play_match_parallel
from ..arena.player import MctsPlayer
from ..arena.referee import random_openings
from ..baselines.legacy_gomoku import LEGACY_SPEC
from ..engines.mnk_classic import ClassicGomokuPlayer, neighbourhood
from ..games.mnk import EMPTY, MnkPosition
from ..games.mnk.spec import BLACK
from ..search.mcts import MCTS

#: MCTS 每手跑多少次模拟。⛔ 两个变体必须相同，否则量的是预算不是方法。
SIMULATIONS = 2_000

#: 传统引擎的档位。和 S2 第 0–1 章一致，参数已冻结。
CLASSIC_DEPTH = 4
CLASSIC_TIME = 1.0


def near(pos, ply):
    """和传统引擎完全相同的邻域候选点（半径 2）。"""
    return neighbourhood(pos, 2)


class NaiveMctsFactory:
    """裸 MCTS：全部合法走法都考虑。"""

    __slots__ = ()

    def __call__(self, seed: int):
        return MctsPlayer(
            MCTS(simulations=SIMULATIONS, seed=seed), name=f"裸 MCTS {SIMULATIONS} 次"
        )


class PrunedMctsFactory:
    """MCTS + 邻域裁剪：候选点和传统引擎一模一样。"""

    __slots__ = ()

    def __call__(self, seed: int):
        return MctsPlayer(
            MCTS(simulations=SIMULATIONS, seed=seed, candidates=near),
            name=f"MCTS+邻域裁剪 {SIMULATIONS} 次",
        )


class ClassicFactory:
    __slots__ = ()

    def __call__(self, seed: int):
        return ClassicGomokuPlayer(
            LEGACY_SPEC, depth=CLASSIC_DEPTH, time_limit=CLASSIC_TIME
        )


def rollout_signal_table(samples: int = 1_500) -> str:
    """随机模拟到底能不能反映局面的真实优劣。

    这是嫌疑②的直接证据：拿几个**真实价值已知**的局面，看随机模拟读出多少。
    """

    def place(black=(), white=(), turn=BLACK):
        pos = MnkPosition(LEGACY_SPEC)
        squares = []
        for row, col in black:
            square = LEGACY_SPEC.square(row, col)
            pos.cells[square] = BLACK
            squares.append(square)
        for row, col in white:
            square = LEGACY_SPEC.square(row, col)
            pos.cells[square] = 3 - BLACK
            squares.append(square)
        pos._history = squares
        pos._side = turn
        return pos

    def winrate(pos, player, seed=7):
        rng = random.Random(seed)
        score = 0.0
        for _ in range(samples):
            clone = pos.copy()
            while not clone.is_terminal():
                moves = clone.legal_moves()
                clone.make(rng.choice(moves))
            if clone.winner == player:
                score += 1.0
            elif clone.winner == EMPTY:
                score += 0.5
        return score / samples

    cases = [
        ("黑活四，轮到黑", place(black=[(7, c) for c in range(4, 8)]), BLACK, "必胜 100%"),
        ("黑活三，轮到黑", place(black=[(7, c) for c in range(5, 8)]), BLACK, "大优"),
        ("盘上只有一子", place(black=[(7, 7)], turn=3 - BLACK), BLACK, "约略均势"),
        (
            "白活四，轮到黑",
            place(white=[(7, c) for c in range(4, 8)], turn=BLACK),
            BLACK,
            "必败 0%",
        ),
    ]
    lines = [
        f"【表 1】随机模拟读出的胜率 vs 局面的真实价值（每格 {samples:,} 次模拟）",
        "",
        f"{'局面':<20}{'真实价值':>12}{'随机模拟读数':>14}",
        "-" * 48,
    ]
    for name, pos, player, truth in cases:
        lines.append(f"{name:<20}{truth:>12}{winrate(pos, player):>13.1%}")
    lines.append("")
    lines.append("排序是对的，但**量程被压扁了**：100% 必胜只读出七成多，0% 必败读出两成多。")
    lines.append("MCTS 不需要准确的价值，只需要排序正确——所以这不是致命伤，")
    lines.append("但它意味着要分开两手接近的棋，需要多得多的样本。")
    return "\n".join(lines)


def budget_table() -> str:
    """预算摊到每个根走法上还剩多少——嫌疑①的直接证据。"""
    pos = MnkPosition(LEGACY_SPEC)
    for square in (112, 113, 97, 98, 127):
        pos.make(square)
    lines = [
        f"【表 2】{SIMULATIONS:,} 次模拟摊到根节点各走法上",
        "",
        f"{'候选点':<14}{'根走法数':>10}{'平均访问':>10}{'最多访问':>10}",
        "-" * 46,
    ]
    for label, cand in (("全部合法点", None), ("邻域候选点", near)):
        engine = MCTS(simulations=SIMULATIONS, seed=1, candidates=cand)
        engine.search(pos)
        visits = sorted(engine.last_stats.root_visits.values(), reverse=True)
        lines.append(
            f"{label:<14}{len(visits):>10}{sum(visits) / len(visits):>10.1f}{visits[0]:>10}"
        )
    lines.append("")
    lines.append("⛔ 平均访问次数是统计能不能分辨的下限——个位数的访问量，什么也分不出来。")
    return "\n".join(lines)


def match_table(games: int, workers: int | None) -> str:
    openings = random_openings(LEGACY_SPEC, plies=2, count=max(1, games // 2), seed=20260727)
    count = workers if workers is not None else default_workers()
    lines = [
        f"【表 3】两个变体各自对传统引擎（{len(openings) * 2} 局，先后手成对轮换）",
        "",
        f"{'变体':<26}{'战绩':>16}{'得分率':>9}{'95% 区间':>18}",
        "-" * 72,
    ]
    for label, factory in (
        ("裸 MCTS（全部 225 点）", NaiveMctsFactory()),
        ("MCTS + 邻域裁剪", PrunedMctsFactory()),
    ):
        start = time.perf_counter()
        result = play_match_parallel(
            LEGACY_SPEC,
            factory,
            ClassicFactory(),
            openings,
            name_a=label,
            name_b="传统引擎",
            workers=count,
        )
        estimate = estimate_elo(result.wins, result.draws, result.losses)
        record = f"{result.wins}胜{result.draws}和{result.losses}负"
        interval = f"[{estimate.elo_low:+.0f}, {estimate.elo_high:+.0f}]"
        lines.append(
            f"{label:<26}{record:>16}{result.score:>9.1%}{interval:>18}"
            f"   {time.perf_counter() - start:.0f}s"
        )
    return "\n".join(lines)


def main() -> None:
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else None
    for block in (budget_table(), rollout_signal_table(), match_table(games, workers)):
        print(block)
        print("\n" + "=" * 72 + "\n")


if __name__ == "__main__":
    main()
