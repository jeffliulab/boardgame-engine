"""跑数据：多进程让传统引擎自对弈，把棋谱落盘。

纯 CPU，不碰显卡。跑法：

    python -m boardgame.nets.generate 2000                 # 2000 局，默认输出路径
    python -m boardgame.nets.generate 2000 data/raw/x.jsonl

## 老师就是第 1、2 章那个对手，一个参数都没改

`depth=4` + `time_limit=1.0`，和 `bench.mcts_wall` 里的 `CLASSIC_DEPTH` / `CLASSIC_TIME`
完全一致。这样"网络在模仿谁"和"网络最后要打谁"是同一个东西，没有任何解释空间。

⚠️ **走过一段弯路，记在这里当反面教材。**
一开始为了让数据可复现，我把时限设成无穷大、只留深度上限——想着"深度有限，
工作量自然有限"。结果 5000 局的生成任务在第 276 局卡死。实测那一手：

    盘上 20 子、邻域 92 个候选点，VCF 算杀只展开了 **1,919 个节点**，却花了 **26 秒**——
    每秒只有 73 个节点。

所以爆炸的不是节点数，是**每个节点的单价**：VCF 的每个节点都要重算一遍邻域、
再对邻域里每一个点试着落子看能不能成五，是 O(候选点²) 的活。棋盘越挤单价越高。

教训有两条：
① **"有深度上限"不等于"有时间上限"**——单价可以随局面爆涨，深度约束不住它；
② 想要一个不看钟的上限，得数**工作量**而不是数**深度**。
   引擎因此加了一个 `vcf_nodes` 参数（数节点的闸门，见 `search.timeout.NodeLimitReached`），
   但对这一章来说时限已经够用，所以这里仍然用时限。

⛔ 代价要说清楚：**时限让老师不可复现**。机器忙的时候它会停在更浅的地方，
同一个局面两次可能给出两手不同的棋。所以可复现的不是"生成过程"，而是**产物**——
棋谱一旦落盘就是确定的，训练和评估全部从棋谱重放。数据集本身要进资产包留存。
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from ..arena.parallel import default_workers
from ..arena.referee import random_openings
from ..baselines.legacy_gomoku import LEGACY_SPEC
from ..baselines.opponent import BASELINE_DEPTH, BASELINE_TIME, make_baseline
from ..games.mnk.spec import MnkSpec
from .dataset import GameRecord, GenerationStats, play_teacher_game

#: 老师的档位。⛔ 单一真相在 `baselines.opponent`，见模块头。
TEACHER_DEPTH = BASELINE_DEPTH
TEACHER_TIME = BASELINE_TIME

#: 有多大比例的手不听老师、随机下一个邻域点（见 `play_teacher_game` 的说明）。
EXPLORATION = 0.25

#: 开局强制随机走几手，保证各局起点不同。
OPENING_PLIES = 2

#: 默认落盘位置。`data/raw/` 已在 .gitignore 里——数据不进 git，只进资产包。
DEFAULT_OUTPUT = Path("data/raw/teacher-selfplay.jsonl")


class TeacherFactory:
    """造一个老师引擎。必须是模块级的类才能被 pickle 送进子进程。"""

    __slots__ = ("spec",)

    def __init__(self, spec: MnkSpec) -> None:
        self.spec = spec

    def __call__(self):
        return make_baseline(self.spec)


_state: dict = {}


def _init_worker(spec: MnkSpec, factory: TeacherFactory, exploration: float) -> None:
    _state["spec"] = spec
    _state["factory"] = factory
    _state["exploration"] = exploration


def _run(task: tuple[int, tuple[int, ...]]) -> GameRecord:
    index, opening = task
    # 局号当种子：并行和串行会生成完全一样的一批棋谱
    return play_teacher_game(
        _state["spec"],
        _state["factory"],
        opening,
        random.Random(index),
        _state["exploration"],
    )


def generate_parallel(
    spec: MnkSpec,
    factory: TeacherFactory,
    games: int,
    *,
    seed: int = 20260728,
    exploration: float = EXPLORATION,
    opening_plies: int = OPENING_PLIES,
    workers: int | None = None,
    progress_every: int = 50,
):
    """并行生成 `games` 局棋谱，返回 `(棋谱列表, 统计)`。"""
    openings = random_openings(spec, plies=opening_plies, count=games, seed=seed)
    if not openings:
        openings = [()]
    tasks = [(index, openings[index % len(openings)]) for index in range(games)]

    count = workers if workers is not None else default_workers()
    done: dict[int, GameRecord] = {}
    stats = GenerationStats()
    start = time.perf_counter()
    with ProcessPoolExecutor(
        max_workers=count,
        initializer=_init_worker,
        initargs=(spec, factory, exploration),
    ) as pool:
        # ⚠️ 用 submit + as_completed，不用 pool.map。
        #    map 是**按下标顺序**吐结果的：一局慢的会把后面几十局已经算完的堵在管道里，
        #    进度条看上去像卡死了（实际没卡）。这里按完成顺序收，最后再按局号排回去。
        futures = {pool.submit(_run, task): task[0] for task in tasks}
        for future in as_completed(futures):
            index = futures[future]
            record = future.result()
            done[index] = record
            stats.add(record)
            if progress_every and stats.games % progress_every == 0:
                rate = stats.games / (time.perf_counter() - start)
                left = (games - stats.games) / rate if rate else 0.0
                print(
                    f"  {stats.games}/{games} 局   {rate:.1f} 局/秒   "
                    f"剩余约 {left / 60:.0f} 分钟   累计 {stats.samples:,} 条样本",
                    flush=True,
                )
    records = [done[index] for index in sorted(done)]
    return records, stats


def save(records, path: Path) -> None:
    """一行一局，方便追加和流式读取。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record.to_json(), separators=(",", ":")) + "\n")


def load(path: Path) -> list[GameRecord]:
    with path.open(encoding="utf-8") as handle:
        return [GameRecord.from_json(json.loads(line)) for line in handle if line.strip()]


def main() -> None:
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    output = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_OUTPUT
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else None

    count = workers if workers is not None else default_workers()
    print(
        f"生成 {games} 局老师自对弈   {count} 个进程   "
        f"老师 depth{TEACHER_DEPTH}/{TEACHER_TIME}s   扰动 {EXPLORATION:.0%}",
        flush=True,
    )
    start = time.perf_counter()
    records, stats = generate_parallel(
        LEGACY_SPEC, TeacherFactory(LEGACY_SPEC), games, workers=workers
    )
    save(records, output)
    size = os.path.getsize(output)
    print(stats.summary())
    print(
        f"用时 {(time.perf_counter() - start) / 60:.1f} 分钟   "
        f"写入 {output}（{size / 1024:.0f} KB）"
    )


if __name__ == "__main__":
    main()
