"""跑分：量具自检 —— 证明 Elo 估计器和 SPRT 本身是准的。

这是 S1 第 5 章的证据。它不测任何引擎的强弱，只测**量具**：
喂已知答案的输入，看量具能不能把答案还原出来。

跑法：
    python -m boardgame.bench.arena
"""

from __future__ import annotations

import random

from ..arena.elo import (
    elo_to_score,
    estimate_elo,
    fit_elo_ladder,
    games_needed,
)
from ..arena.player import PerfectPlayer, RandomPlayer, SearchPlayer
from ..arena.referee import random_openings, round_robin
from ..arena.sprt import SprtConfig, calibrate
from ..games.mnk import TIC_TAC_TOE, MnkPosition
from ..search.ordering import ExactOracle

#: 自检用的和棋率。真实游戏的和棋率要实测，这里只是给"要打多少局"一个演示口径。
DEMO_DRAW_RATES = (0.0, 0.30, 0.60)
DEMO_ELO_TARGETS = (200, 100, 50, 20, 10, 5)


def table_games_needed() -> str:
    lines = [
        "【表 1】要有把握检出多大的差距，得打多少局（95% 置信）",
        "",
        f"{'目标 Elo':>9} {'和棋率':>7} {'50%功效':>10} {'80%功效':>10} {'90%功效':>10}",
        "-" * 50,
    ]
    for target in DEMO_ELO_TARGETS:
        for draw_rate in DEMO_DRAW_RATES:
            try:
                row = [games_needed(target, draw_rate, power=p) for p in (0.5, 0.8, 0.9)]
            except ValueError:
                lines.append(
                    f"{target:>9} {draw_rate:>7.0%} "
                    f"{'—（这么大的差距配不上这么高的和棋率）':>10}"
                )
                continue
            lines.append(
                f"{target:>9} {draw_rate:>7.0%} {row[0]:>10,} {row[1]:>10,} {row[2]:>10,}"
            )
    lines.append("")
    lines.append("⛔ 读法：常见的「打 200 局看胜率」只够检出 50 Elo 以上的差距。")
    lines.append("   20 Elo 要一千多局，5 Elo 要两万多局——所以才需要 SPRT 提前停。")
    return "\n".join(lines)


def table_interval_width() -> str:
    lines = [
        "【表 2】置信区间有多宽（和棋率 30% 的平局对打）",
        "",
        f"{'局数':>8} {'战绩':>18} {'95% 区间半宽':>14}",
        "-" * 45,
    ]
    for games in (50, 100, 200, 400, 1_000, 4_000, 20_000):
        draws = round(games * 0.30)
        wins = losses = (games - draws) // 2
        draws = games - wins - losses
        estimate = estimate_elo(wins, draws, losses)
        record = f"{wins}胜 {draws}和 {losses}负"
        lines.append(f"{games:>8,} {record:>18} {'±' + format(estimate.margin, '.0f'):>14}")
    lines.append("")
    lines.append("局数翻四倍，误差棒减半——这就是为什么小提升的验证代价那么高。")
    return "\n".join(lines)


def table_coverage(trials: int = 600, games_per_match: int = 400) -> str:
    """置信区间的实际覆盖率：宣称 95%，实际是多少。"""
    lines = [
        f"【表 3】置信区间的实际覆盖率（每格 {trials} 场 × {games_per_match} 局模拟）",
        "",
        f"{'真实 Elo 差':>11} {'和棋率':>7} {'区间盖住真值的比例':>20}",
        "-" * 45,
    ]
    rng = random.Random(20260727)
    for true_elo in (0.0, 20.0, 50.0, 150.0):
        for draw_rate in (0.0, 0.30):
            score = elo_to_score(true_elo)
            win_rate = score - draw_rate / 2.0
            covered = 0
            for _ in range(trials):
                wins = draws = losses = 0
                for _ in range(games_per_match):
                    roll = rng.random()
                    if roll < win_rate:
                        wins += 1
                    elif roll < win_rate + draw_rate:
                        draws += 1
                    else:
                        losses += 1
                estimate = estimate_elo(wins, draws, losses)
                if estimate.elo_low <= true_elo <= estimate.elo_high:
                    covered += 1
            lines.append(
                f"{true_elo:>11.0f} {draw_rate:>7.0%} {covered / trials:>20.1%}"
            )
    lines.append("")
    lines.append("全部落在 95% 附近 = 估计器没有系统性地把区间给窄或给宽。")
    return "\n".join(lines)


def table_sprt(trials: int = 400) -> str:
    config = SprtConfig(elo0=0, elo1=10, alpha=0.05, beta=0.05)
    lines = [
        f"【表 4】SPRT 的实际错误率（{config.label()}，和棋率 30%，每行 {trials} 次模拟）",
        "",
        f"{'真实 Elo':>9} {'接受H1':>9} {'接受H0':>9} {'未判':>6} {'平均局数':>10} {'中位局数':>10}",
        "-" * 60,
    ]
    for true_elo in (-20, -5, 0, 5, 10, 20, 50):
        result = calibrate(true_elo, 0.30, config, trials=trials, max_games=60_000)
        lines.append(
            f"{true_elo:>9} {result.h1_rate:>9.1%} {result.h0_rate:>9.1%} "
            f"{result.undecided:>6} {result.mean_games:>10,.0f} {result.median_games:>10,.0f}"
        )
    lines.append("")
    lines.append("读法：真值 0（H0 成立）那一行的「接受H1」应该 ≈ α = 5%；")
    lines.append("      真值 10（H1 成立）那一行的「接受H1」应该 ≈ 1−β = 95%；")
    lines.append("      中间的 5 Elo 落在无所谓区间里，五五开是设计如此，不是缺陷。")
    return "\n".join(lines)


def table_ladder() -> str:
    """井字棋上的真实循环赛：搜索越深，天梯排位必须越高。"""
    spec = TIC_TAC_TOE
    oracle = ExactOracle()
    oracle.value(MnkPosition(spec))
    players = [
        RandomPlayer(1, name="随机"),
        SearchPlayer(1, seed=2, name="搜索深度1"),
        SearchPlayer(2, seed=3, name="搜索深度2"),
        SearchPlayer(3, seed=4, name="搜索深度3"),
        SearchPlayer(9, seed=5, name="搜索算到底"),
        PerfectPlayer(oracle, seed=6, name="完美（查表）"),
    ]
    openings = random_openings(spec, plies=1, count=9, seed=7)
    results = round_robin(spec, players, openings)
    ladder = fit_elo_ladder(
        [(r.player_a, r.player_b, r.wins, r.draws, r.losses) for r in results],
        anchor="随机",
    )

    lines = [
        f"【表 5】井字棋循环赛天梯（{len(openings)} 个开局 × 正反各一盘 = 每对 {len(openings) * 2} 局）",
        "",
        f"{'对局者':<16} {'Elo（锚点=随机）':>16}",
        "-" * 34,
    ]
    for name, rating in sorted(ladder.items(), key=lambda item: -item[1]):
        lines.append(f"{name:<16} {rating:>16.0f}")
    lines.append("")
    lines.append("⚠️ 每对只有 18 局，误差棒极大——这张表只证明**顺序**对，不证明差距的数值。")
    lines.append("   「搜索算到底」和「完美（查表）」的硬指标是**互相全和 18/18**（下面列出）；")
    lines.append("   它们在天梯上的分数会差几十分，那是各自对阵别人时的抽样噪声，不是强弱差别。")
    lines.append("")
    for result in results:
        if result.player_a == "搜索算到底" or result.player_b == "搜索算到底":
            lines.append(f"  {result.player_a} vs {result.player_b}: "
                         f"{result.wins}胜 {result.draws}和 {result.losses}负")
    return "\n".join(lines)


def main() -> None:
    for table in (
        table_games_needed(),
        table_interval_width(),
        table_coverage(),
        table_sprt(),
        table_ladder(),
    ):
        print(table)
        print("\n" + "=" * 72 + "\n")


if __name__ == "__main__":
    main()
