"""跑分：基准对手的能力卡。

S2 之后每一版五子棋引擎都要和这个基准对手对打，所以先把它自己量清楚——
它有多快、战术基本盘过不过、对随机能赢多少。这张卡是后面所有胜率的参照系。

⛔ 卡上的参数（depth / branch / time_limit）一旦定下就不许随手改，
改了之后所有历史胜率都不可比。

跑法：
    python -m boardgame.bench.baseline
"""

from __future__ import annotations

import time

from ..arena.elo import estimate_elo
from ..arena.player import RandomPlayer
from ..arena.referee import play_match, random_openings
from ..baselines.legacy_gomoku import LEGACY_SPEC, LegacyGomokuPlayer, legacy_module
from ..games.mnk.spec import BLACK, WHITE

#: 自对弈测速走多少手。开局最快、中局最慢，走到二十手左右就能看出分布。
SPEED_PLIES = 20

#: 对随机对局者打几个开局（每个开局正反各一盘）。
RANDOM_OPENINGS = 4


def tactical_card() -> str:
    """三项战术基本盘。过不了的话它就不配当基准对手。"""
    legacy = legacy_module()

    def board(black=(), white=()):
        game = legacy.Gomoku()
        for row, col in black:
            game.place(row, col, BLACK)
        for row, col in white:
            game.place(row, col, WHITE)
        return game

    cases = [
        (
            "自己一步杀",
            board(black=[(7, 4), (7, 5), (7, 6), (7, 7)], white=[(1, 1), (2, 2), (3, 3)]),
            lambda move, game: game.makes_five(move[0], move[1], BLACK),
            "必须直接成五",
        ),
        (
            "挡单个即杀点",
            board(black=[(7, 3), (1, 1), (2, 2)], white=[(7, 4), (7, 5), (7, 6), (7, 7)]),
            lambda move, game: move == (7, 8),
            "唯一的堵点是 (7,8)",
        ),
        (
            "应活三",
            board(black=[(1, 1), (2, 2)], white=[(7, 5), (7, 6), (7, 7)]),
            lambda move, game: move in {(7, 3), (7, 4), (7, 8), (7, 9)},
            "不应就会被做成活四，活四挡不住",
        ),
    ]

    lines = [
        "【表 1】基准对手的战术基本盘（执黑，depth=4 / branch=10 / time_limit=4）",
        "",
        f"{'项目':<14}{'选点':>10}{'耗时':>9}{'结果':>8}   说明",
        "-" * 78,
    ]
    for name, game, ok, note in cases:
        ai = legacy.AI(player=BLACK, max_depth=4, branch=10, time_limit=4.0)
        start = time.perf_counter()
        move = ai.best_move(game)
        elapsed = time.perf_counter() - start
        verdict = "✅ 过" if ok(move, game) else "❌ 不过"
        lines.append(f"{name:<14}{str(move):>10}{elapsed:>8.2f}s{verdict:>8}   {note}")
    return "\n".join(lines)


def speed_card() -> str:
    """自对弈测速。它决定了打一场比赛要多久。"""
    legacy = legacy_module()
    game = legacy.Gomoku()
    engines = {
        BLACK: legacy.AI(player=BLACK, max_depth=4, branch=10, time_limit=4.0),
        WHITE: legacy.AI(player=WHITE, max_depth=4, branch=10, time_limit=4.0),
    }
    player = BLACK
    times: list[float] = []
    for _ in range(SPEED_PLIES):
        start = time.perf_counter()
        row, col = engines[player].best_move(game)
        times.append(time.perf_counter() - start)
        game.place(row, col, player)
        if game.check_win(row, col):
            break
        player = WHITE if player == BLACK else BLACK

    times.sort()
    median = times[len(times) // 2]
    per_game = median * 40  # 一盘按 40 手估
    lines = [
        f"【表 2】每手耗时（自对弈前 {len(times)} 手）",
        "",
        f"  最短 {times[0]:.2f}s   中位 {median:.2f}s   最长 {times[-1]:.2f}s",
        "",
        f"  一盘按 40 手估计约 {per_game:.0f}s；单线程打 400 局约 {per_game * 400 / 3600:.1f} 小时。",
        "  ⚠️ 这是估算，不是实测——真实对局的手数分布和这里的自对弈不一定一样。",
        "  16 线程并行的话除以 16，但那要等 S2 把并行对打搭起来。",
    ]
    return "\n".join(lines)


def versus_random_card() -> str:
    """对随机对局者的成绩。这是它作为「基准」的下限。"""
    baseline = LegacyGomokuPlayer(time_limit=1.0, name="传统引擎 depth4（限时1秒）")
    openings = random_openings(LEGACY_SPEC, plies=2, count=RANDOM_OPENINGS, seed=5)
    start = time.perf_counter()
    result = play_match(LEGACY_SPEC, baseline, RandomPlayer(7, name="随机"), openings)
    elapsed = time.perf_counter() - start
    estimate = estimate_elo(result.wins, result.draws, result.losses)

    return "\n".join(
        [
            f"【表 3】{baseline.name}  vs  随机（{len(openings)} 个开局 × 正反各一盘）",
            "",
            f"  {result.wins}胜 {result.draws}和 {result.losses}负   得分率 {result.score:.0%}   "
            f"用时 {elapsed:.0f}s",
            f"  执黑 {result.as_black}   执白 {result.as_white}",
            f"  {estimate.verdict()}",
            "",
            "  ⚠️ 只有几局，误差棒极大——这一格只用来确认「碾压随机」这个下限成立，",
            "     不是一个可以引用的强度数字。真正的强度要等 S2 有了对手才谈得上。",
        ]
    )


def main() -> None:
    for block in (tactical_card(), speed_card(), versus_random_card()):
        print(block)
        print("\n" + "=" * 78 + "\n")


if __name__ == "__main__":
    main()
