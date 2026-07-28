"""跑分：监督热启动的双头网络到底学到了什么。

S2 第 2 章把纯 MCTS 输棋的责任判给了**估值**——随机模拟读一个必胜局面只读出 77%，
读一个必败局面还读出 26%，量程被压得几乎分不开好坏。第 3 章换上一个学出来的估值，
这里就在**同一批局面**上重考一遍，两组数字直接可比。

五张表，一张接一张地回答上一张提出的问题：

    表 1   价值头 vs 随机模拟，考同一批已知答案的局面（第 2 章表 1 的续集）
    表 2   策略头和老师的一致率（top-1 / top-5），外加一个**看着很差**的价值误差
    表 3   价值头分阶段：符号正确率与"敢不敢下结论"——表 2 那个误差到底该怎么读
    表 3b  把"标签噪声"这个嫌疑单独验一次（并控制手数，排除混淆）
    表 4   对打：只看策略头、完全不搜索的网络，打随机、打第 2 章的纯 MCTS、打传统引擎

⛔ 前四张都只说明「学得像不像」，**唯一的棋力判据是表 4**。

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
from ..games.mnk import EMPTY, MnkPosition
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


#: 按手数分的档。五子棋一局平均 27 手，所以档口取在开局 / 中盘 / 收官。
PHASE_EDGES = (0, 10, 20, 30, 10**9)


def calibration_table(checkpoint: Path, source: Path) -> str:
    """价值头在不同阶段的表现——用来判断「平均绝对误差 0.86」到底意味着什么。

    ⛔ 这张表是为了回答一个具体的质疑而加的，不是凑数：
    表 2 里价值头的平均绝对误差是 0.855，而「不管什么局面一律猜 0」的误差是 1.0。
    看上去像"几乎什么都没学到"。但表 1 又显示它在必胜/必败局面上读得比随机模拟准得多。

    两者其实不矛盾，**是这个指标本身有问题**：标签只有 ±1 两种取值，
    而一个开局局面的真实价值本来就接近 0。一个**完全正确**的价值头在这种局面上
    输出 0，也要挨 1.0 的绝对误差。所以平均绝对误差衡量的不只是网络准不准，
    还混进了"这批局面本身有多确定"。

    于是这里改用两个分得开的指标：
      * **符号正确率**——它猜的赢家对不对。这个指标不受"真实价值接近 0"的影响。
      * **平均输出绝对值**——它有多敢下结论。开局该接近 0，收官该接近 1。
    再按手数分档，看它是不是"越接近终局越有把握"。
    """
    records = load(source)
    shuffled = list(records)
    random.Random(SEED).shuffle(shuffled)
    cut = max(1, int(len(shuffled) * HOLDOUT_SHARE))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_net(checkpoint, device)
    agent = PolicyNetPlayer(LEGACY_SPEC, model, device)

    buckets: dict[int, list[tuple[float, float]]] = {}
    for record in shuffled[:cut]:
        pos = MnkPosition(LEGACY_SPEC)
        wanted = set(record.taught)
        for index, move in enumerate(record.moves):
            if index in wanted:
                if record.winner == EMPTY:
                    truth = 0.0
                else:
                    truth = 1.0 if record.winner == pos.side_to_move else -1.0
                _, value = agent.evaluate(pos)
                edge = next(e for e in PHASE_EDGES[1:] if index < e)
                buckets.setdefault(edge, []).append((value, truth))
            pos.make(move)

    lines = [
        "【表 3】价值头分阶段的表现（留出集，按这一手是第几手分档）",
        "",
        f"{'手数':<12}{'样本数':>9}{'符号正确率':>12}{'平均|输出|':>12}{'平均绝对误差':>14}",
        "-" * 62,
    ]
    low = 0
    for edge in PHASE_EDGES[1:]:
        rows = buckets.get(edge, [])
        if not rows:
            low = edge
            continue
        label = f"{low}–{edge - 1}" if edge < 10**8 else f"{low}+"
        right = sum(1 for v, t in rows if (v > 0) == (t > 0)) / len(rows)
        confidence = sum(abs(v) for v, _ in rows) / len(rows)
        error = sum(abs(v - t) for v, t in rows) / len(rows)
        lines.append(
            f"{label:<12}{len(rows):>9,}{right:>11.1%}{confidence:>12.3f}{error:>14.3f}"
        )
        low = edge
    lines.append("")
    lines.append("⚠️ 「一律猜 0」这条基线的符号正确率是 50%、平均绝对误差是 1.000。")
    return "\n".join(lines)


def noise_table(checkpoint: Path, source: Path) -> str:
    """把「标签噪声」这个嫌疑单独拎出来验一次。

    表 3 会看到一个反常现象：价值头越接近终局越敢下结论，符号正确率反而更低。
    最顺口的解释是数据里的**扰动手**——四分之一的手是随机下的，
    所以一个局面的胜负可能是被它后面某一手随机棋决定的，和这个局面本身无关。

    ⛔ 但"顺口"不是证据。这里做一个能证伪它的切分：
    对每一条样本，数一数**它之后还有几手是扰动手**。如果噪声解释成立，
    那么"后面一手扰动都没有"的样本，符号正确率必须明显更高。
    如果两边差不多，这个解释就被推翻了，得另找原因。

    扰动手是能精确认出来的：棋谱里 `taught` 记了哪几手是老师下的，
    开局之后**不在** `taught` 里的每一手，就是一手扰动。
    """
    records = load(source)
    shuffled = list(records)
    random.Random(SEED).shuffle(shuffled)
    cut = max(1, int(len(shuffled) * HOLDOUT_SHARE))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_net(checkpoint, device)
    agent = PolicyNetPlayer(LEGACY_SPEC, model, device)

    clean: list[tuple[float, float]] = []
    dirty: list[tuple[float, float]] = []
    for record in shuffled[:cut]:
        taught = set(record.taught)
        # 开局那几手不是扰动，是每局都有的随机起点；从第一手老师棋算起
        first = min(taught) if taught else len(record.moves)
        noisy = [i for i in range(first, len(record.moves)) if i not in taught]

        pos = MnkPosition(LEGACY_SPEC)
        for index, move in enumerate(record.moves):
            if index in taught:
                if record.winner == EMPTY:
                    truth = 0.0
                else:
                    truth = 1.0 if record.winner == pos.side_to_move else -1.0
                _, value = agent.evaluate(pos)
                later = sum(1 for i in noisy if i > index)
                (clean if later == 0 else dirty).append((value, truth, index))
            pos.make(move)

    def summarise(rows):
        right = sum(1 for v, t, _ in rows if (v > 0) == (t > 0)) / len(rows)
        error = sum(abs(v - t) for v, t, _ in rows) / len(rows)
        return right, error

    lines = [
        "【表 3b】按「这一手之后还有没有扰动手」切开看价值头",
        "",
        f"{'这一手之后的扰动手':<24}{'样本数':>9}{'符号正确率':>12}{'平均绝对误差':>14}",
        "-" * 62,
    ]
    for label, rows in (("0 手（干净）", clean), ("≥1 手（被污染）", dirty)):
        if rows:
            right, error = summarise(rows)
            lines.append(f"{label:<24}{len(rows):>9,}{right:>11.1%}{error:>14.3f}")

    # ⛔ 上面那个切分有一个明显的混淆：越靠近终局，后面能出现扰动手的机会越少，
    #    所以"干净"那一栏天然偏向收官局面——而收官局面本来就更好判断。
    #    不控制这一点的话，88% 里有多少是"标签干净"、多少是"局面本来就好判断"，说不清楚。
    #    所以再按手数分档，在**同一档之内**比一次。
    lines.append("")
    lines.append("控制手数之后再比一次（同一档内，干净 vs 被污染）：")
    lines.append("")
    lines.append(f"{'手数':<12}{'干净 n':>9}{'干净正确率':>12}{'污染 n':>9}{'污染正确率':>12}")
    lines.append("-" * 58)
    low = 0
    for edge in PHASE_EDGES[1:]:
        a = [r for r in clean if low <= r[2] < edge]
        b = [r for r in dirty if low <= r[2] < edge]
        if a and b:
            label = f"{low}–{edge - 1}" if edge < 10**8 else f"{low}+"
            lines.append(
                f"{label:<12}{len(a):>9,}{summarise(a)[0]:>11.1%}"
                f"{len(b):>9,}{summarise(b)[0]:>11.1%}"
            )
        low = edge
    return "\n".join(lines)


def match_table(checkpoint: Path, games: int, workers: int | None) -> str:
    openings = random_openings(
        LEGACY_SPEC, plies=2, count=max(1, games // 2), seed=20260728
    )
    count = workers if workers is not None else default_workers()
    net = PolicyNetFactory(LEGACY_SPEC, checkpoint, name="策略头贪心（不搜索）")

    lines = [
        f"【表 4】策略头贪心对打（{len(openings) * 2} 局，先后手成对轮换，自由规则）",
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

    # ⚠️ 存的是「怎么算」而不是「算出来的」：写成元组里放三个调用的话，
    #    Python 会**先把三张表全算完**再开始打印，前两张几秒就好的表也得等
    #    最后那场几十分钟的对打跑完才看得见。
    blocks = (
        lambda: value_table(checkpoint),
        lambda: accuracy_table(checkpoint, source),
        lambda: calibration_table(checkpoint, source),
        lambda: noise_table(checkpoint, source),
        lambda: match_table(checkpoint, games, workers),
    )
    for make in blocks:
        print(make())
        print("\n" + "=" * 72 + "\n", flush=True)


if __name__ == "__main__":
    main()
