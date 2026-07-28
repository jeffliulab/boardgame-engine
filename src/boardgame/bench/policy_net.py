"""跑分：监督热启动的双头网络到底学到了什么。

S2 第 2 章把纯 MCTS 输棋的责任判给了**估值**——随机模拟读一个必胜局面只读出 77%，
读一个必败局面还读出 26%，量程被压得几乎分不开好坏。第 3 章换上一个学出来的估值，
这里就在**同一批局面**上重考一遍，两组数字直接可比。

三张表：

    表 1  价值头 vs 随机模拟，考同一批已知答案的局面（第 2 章表 1 的续集）
    表 2  策略头和老师的一致率（top-1 / top-5）
    表 3  对打：只看策略头、完全不搜索的网络，打随机、打第 2 章的纯 MCTS、打传统引擎

⛔ 表 1 和表 2 都只说明「学得像不像」，**唯一的棋力判据是表 3**。

跑法：
    python -m boardgame.bench.policy_net                  # 默认 checkpoint，200 局
    python -m boardgame.bench.policy_net 400
"""

from __future__ import annotations

import random
import sys
import time
from pathlib import Path

import torch

from ..arena.elo import estimate_elo
from ..arena.parallel import default_workers, play_match_parallel
from ..arena.referee import random_openings
from ..baselines.legacy_gomoku import LEGACY_SPEC
from ..games.mnk import EMPTY
from ..nets.dataset import replay_all
from ..nets.generate import DEFAULT_OUTPUT, load
from ..nets.player import PolicyNetFactory, PolicyNetPlayer, load_net
from ..nets.train import DEFAULT_CHECKPOINT, HOLDOUT_SHARE, SEED, evaluate, pack
from .mcts_wall import (
    CLASSIC_DEPTH,
    CLASSIC_TIME,
    SIMULATIONS,
    ClassicFactory,
    NaiveMctsFactory,
)
from .positions import known_cases

#: 随机模拟那一列取多少样本。⛔ 必须和第 2 章一致，否则两栏不可比。
ROLLOUT_SAMPLES = 1_500


class RandomFactory:
    """可 pickle 的随机对局者工厂。"""

    __slots__ = ()

    def __call__(self, seed: int):
        from ..arena.player import RandomPlayer

        return RandomPlayer(seed=seed)


def rollout_winrate(pos, player, samples: int, seed: int = 7) -> float:
    """第 2 章那一列：随机下到底，数赢的比例。原样搬过来当对照。"""
    rng = random.Random(seed)
    score = 0.0
    for _ in range(samples):
        clone = pos.copy()
        while not clone.is_terminal():
            clone.make(rng.choice(clone.legal_moves()))
        if clone.winner == player:
            score += 1.0
        elif clone.winner == EMPTY:
            score += 0.5
    return score / samples


def value_table(checkpoint: Path) -> str:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, blob = load_net(checkpoint, device)
    agent = PolicyNetPlayer(LEGACY_SPEC, model, device)

    lines = [
        "【表 1】价值头 vs 随机模拟，同一批已知答案的局面",
        "",
        f"{'局面':<20}{'真实价值':>12}{'随机模拟':>12}{'价值头':>12}",
        "-" * 58,
    ]
    for case in known_cases(LEGACY_SPEC):
        rollout = rollout_winrate(case.position, case.player, ROLLOUT_SAMPLES)
        _, value = agent.evaluate(case.position)
        # 价值头是从「轮到走棋的一方」看的；换算成从 case.player 看的胜率
        signed = value if case.position.side_to_move == case.player else -value
        lines.append(
            f"{case.name:<20}{case.truth:>12}{rollout:>11.1%}{(signed + 1) / 2:>11.1%}"
        )
    lines.append("")
    lines.append(
        f"（网络：第 {blob['epoch']} 轮的那一版，留出集 top-1 {blob['top1']:.1%}）"
    )
    return "\n".join(lines)


def accuracy_table(checkpoint: Path, source: Path) -> str:
    """在留出集上重算一遍命中率。

    ⛔ 这里**必须用和训练时完全相同的切分**（同一个种子、同一个比例），
    否则算出来的是「在训练过的数据上的命中率」，虚高且毫无意义。
    """
    records = load(source)
    shuffled = list(records)
    random.Random(SEED).shuffle(shuffled)
    cut = max(1, int(len(shuffled) * HOLDOUT_SHARE))
    holdout = replay_all(shuffled[:cut], LEGACY_SPEC)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_net(checkpoint, device)
    data = pack(holdout, LEGACY_SPEC.rows, LEGACY_SPEC.cols)
    policy_loss, value_loss, top1, top5, mae = evaluate(model, data, device, 512)

    return "\n".join(
        [
            f"【表 2】策略头和老师的一致率（留出集 {len(shuffled[:cut])} 局 / {len(holdout):,} 条）",
            "",
            f"{'指标':<22}{'数值':>12}",
            "-" * 36,
            f"{'top-1 命中率':<22}{top1:>11.1%}",
            f"{'top-5 命中率':<22}{top5:>11.1%}",
            f"{'策略损失（交叉熵）':<22}{policy_loss:>12.4f}",
            f"{'价值损失（均方误差）':<22}{value_loss:>12.4f}",
            f"{'价值平均绝对误差':<22}{mae:>12.3f}",
            "",
            "⚠️ 命中率量的是「和老师像不像」，不是「下得好不好」。"
            "老师本身只有 depth 4。",
        ]
    )


def match_table(checkpoint: Path, games: int, workers: int | None) -> str:
    openings = random_openings(
        LEGACY_SPEC, plies=2, count=max(1, games // 2), seed=20260728
    )
    count = workers if workers is not None else default_workers()
    net = PolicyNetFactory(LEGACY_SPEC, checkpoint, name="策略头贪心（不搜索）")

    lines = [
        f"【表 3】策略头贪心对打（{len(openings) * 2} 局，先后手成对轮换，自由规则）",
        "",
        f"{'对手':<24}{'战绩':>16}{'得分率':>9}{'95% 区间':>18}",
        "-" * 70,
    ]
    # ⚠️ 中间那个对手是有意加的。第 2 章的纯 MCTS 对传统引擎是 0/200；
    #    如果这一章的网络也是 0/200，光看这一栏根本说不出"比第 2 章强"。
    #    让两者直接打一场，才有一个能分辨的判据。
    opponents = [
        ("随机落子", RandomFactory()),
        (f"第2章纯 MCTS（{SIMULATIONS:,} 次模拟）", NaiveMctsFactory()),
        (f"传统引擎 depth{CLASSIC_DEPTH}/{CLASSIC_TIME}s", ClassicFactory()),
    ]
    for label, factory in opponents:
        start = time.perf_counter()
        result = play_match_parallel(
            LEGACY_SPEC,
            net,
            factory,
            openings,
            name_a="策略头贪心",
            name_b=label,
            workers=count,
        )
        estimate = estimate_elo(result.wins, result.draws, result.losses)
        record = f"{result.wins}胜{result.draws}和{result.losses}负"
        interval = f"[{estimate.elo_low:+.0f}, {estimate.elo_high:+.0f}]"
        lines.append(
            f"{label:<24}{record:>16}{result.score:>9.1%}{interval:>18}"
            f"   {time.perf_counter() - start:.0f}s"
        )
    return "\n".join(lines)


def main() -> None:
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    checkpoint = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_CHECKPOINT
    source = Path(sys.argv[3]) if len(sys.argv) > 3 else DEFAULT_OUTPUT
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else None

    for block in (
        value_table(checkpoint),
        accuracy_table(checkpoint, source),
        match_table(checkpoint, games, workers),
    ):
        print(block)
        print("\n" + "=" * 72 + "\n", flush=True)


if __name__ == "__main__":
    main()
