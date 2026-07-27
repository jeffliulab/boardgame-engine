"""跑分：新引擎 vs legacy 基准对手。

这是 S2 第 1 章的头号数字。实验设计是「**评估一分不差，只换搜索**」，
所以胜率差可以干净地归因到搜索工程（置换表、走法排序、VCF 算杀、增量评估）上。

⚠️ 局数要够。S1 第5章那张表说：和棋率 30% 时，检出 50 Elo 需要 262 局、
检出 100 Elo 需要 63 局。**打十几局什么也证明不了**——我们第一次就是打了 12 局，
拿到 4胜4和4负、区间 ±174 Elo，等于白跑。

跑法：
    python -m boardgame.bench.gomoku_match            # 默认 128 局
    python -m boardgame.bench.gomoku_match 300 8      # 300 局、8 个进程
"""

from __future__ import annotations

import sys
import time

from ..arena.parallel import default_workers, play_match_parallel
from ..arena.referee import random_openings
from ..baselines.legacy_gomoku import LEGACY_SPEC, LegacyGomokuPlayer
from ..engines.mnk_classic import ClassicGomokuPlayer

#: 两边统一的每手时限。⛔ 必须一样，否则量的是"谁被允许想得久"。
MATCH_TIME_LIMIT = 1.0

#: 开局强制走几手。太少则棋局雷同，太多等于替引擎下棋。
OPENING_PLIES = 2


class ClassicFactory:
    """在子进程里现场造一个新引擎对局者。必须是模块级的类，才能被 pickle。"""

    __slots__ = ("time_limit", "depth")

    def __init__(self, time_limit: float = MATCH_TIME_LIMIT, depth: int = 4) -> None:
        self.time_limit = time_limit
        self.depth = depth

    def __call__(self, seed: int):
        return ClassicGomokuPlayer(
            LEGACY_SPEC, time_limit=self.time_limit, depth=self.depth
        )


class LegacyFactory:
    """在子进程里现场造一个 legacy 基准对局者。"""

    __slots__ = ("time_limit", "depth")

    def __init__(self, time_limit: float = MATCH_TIME_LIMIT, depth: int = 4) -> None:
        self.time_limit = time_limit
        self.depth = depth

    def __call__(self, seed: int):
        return LegacyGomokuPlayer(time_limit=self.time_limit, max_depth=self.depth)


#: 两种对打口径，回答的是两个不同的问题。
#:   等深度  —— 同样看 4 层时，TT + 走法排序 + 算杀选点是不是更好？（隔离搜索质量）
#:   等时间  —— 同样给 1 秒时，谁下得更强？（实战口径，速度优势能变成深度）
#: ⚠️ 只报其中一个是不够的：等深度掩盖了速度优势，等时间混合了速度和质量。
PROTOCOLS = {
    "equal-depth": {
        "label": "等深度（两边都锁死 4 层）",
        "new": dict(time_limit=MATCH_TIME_LIMIT, depth=4),
        "old": dict(time_limit=MATCH_TIME_LIMIT, depth=4),
    },
    "equal-time": {
        "label": "等时间（两边都 1 秒/手，上限 8 层，各自能走多深走多深）",
        "new": dict(time_limit=MATCH_TIME_LIMIT, depth=8),
        "old": dict(time_limit=MATCH_TIME_LIMIT, depth=8),
    },
}


def run(games: int = 128, workers: int | None = None, protocol: str = "equal-time") -> str:
    if protocol not in PROTOCOLS:
        raise ValueError(f"未知口径 {protocol!r}，可选：{sorted(PROTOCOLS)}")
    config = PROTOCOLS[protocol]
    pairs = max(1, games // 2)  # 一个开局出两局（正反手）
    openings = random_openings(LEGACY_SPEC, plies=OPENING_PLIES, count=pairs, seed=20260727)
    if len(openings) < pairs:
        note = f"（只生成出 {len(openings)} 个不同开局，实际 {len(openings) * 2} 局）"
    else:
        note = ""

    count = workers if workers is not None else default_workers()
    start = time.perf_counter()
    result = play_match_parallel(
        LEGACY_SPEC,
        ClassicFactory(**config["new"]),
        LegacyFactory(**config["old"]),
        openings,
        name_a=f"新引擎 TT+VCF+增量评估（上限{config['new']['depth']}层）",
        name_b=f"legacy 基准（上限{config['old']['depth']}层）",
        workers=count,
    )
    elapsed = time.perf_counter() - start
    draw_rate = result.draws / result.games if result.games else 0.0

    lines = [
        f"【新引擎 vs legacy 基准对手 · {config['label']}】评估一分不差，只换搜索",
        "",
        result.summary(),
        "",
        f"  和棋率 {draw_rate:.0%}   {count} 个进程   用时 {elapsed / 60:.1f} 分钟"
        f"（折合串行约 {elapsed * count / 60:.0f} 分钟）{note}",
        "",
        "  ⚠️ 读法：区间盖住 0 就是「未能证明有差别」，不许写成「略有提升」。",
        "     两边时限完全相同，开局相同且先后手成对轮换。",
    ]
    return "\n".join(lines)


def main() -> None:
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 128
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else None
    protocol = sys.argv[3] if len(sys.argv) > 3 else "equal-time"
    print(run(games, workers, protocol))


if __name__ == "__main__":
    main()
