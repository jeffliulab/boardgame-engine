"""SPRT —— 一边打一边判，够显著了就停。

固定局数的问题在于局数得先猜：猜少了什么也证明不了，猜多了白烧算力。
SPRT（序贯概率比检验）把这个决定交给数据本身——每下完一局就更新一次
"两个假设谁更像真的"，一旦证据够强就立刻停。

两个假设：
    H0：这次改动带来的提升 ≤ elo0（通常取 0，"没变强"）
    H1：这次改动带来的提升 ≥ elo1（通常取 5 或 10，"值得留下"）

证据的度量叫**对数似然比**（LLR）：正得越多越支持 H1，负得越多越支持 H0。
一旦 LLR 冲出 [下界, 上界] 就停：
    上界 = log((1−β)/α)    冲上去 = 接受 H1（改动有效）
    下界 = log(β/(1−α))    掉下去 = 接受 H0（改动无效）
α 是假阳性率（没变强却说变强了），β 是假阴性率（变强了却没测出来）。

LLR 用的是 Van den Bergh 的正态近似（业界标准做法，fast-chess / cutechess 同款）：

    LLR ≈ n · (s₁ − s₀) · (2·s̄ − s₀ − s₁) / (2·σ̂²)

其中 s̄ 是实测平均得分、σ̂² 是每局得分的样本方差、s₀ s₁ 是两个假设对应的期望得分。
⚠️ 是**近似**不是精确：所以本模块自带一套模拟自检，用已知答案的输入反过来验
实际的假阳性率和功效有没有落在承诺的 α、β 上。
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from enum import Enum

from .elo import elo_to_score


class SprtDecision(str, Enum):
    KEEP_GOING = "继续"
    ACCEPT_H0 = "接受H0"  # 改动无效
    ACCEPT_H1 = "接受H1"  # 改动有效


@dataclass(frozen=True)
class SprtConfig:
    """一次 SPRT 的设定。

    `elo0=0, elo1=10` 是引擎开发的常用档：在"完全没提升"和"提升至少 10 Elo"
    之间做判断。区间越窄，需要的局数越多——⛔ 别为了显得严格就把 elo1 设成 2，
    那会让一次检验打上十万局。
    """

    elo0: float = 0.0
    elo1: float = 10.0
    alpha: float = 0.05
    beta: float = 0.05

    def __post_init__(self) -> None:
        if self.elo1 <= self.elo0:
            raise ValueError(f"elo1 必须大于 elo0：{self.elo1} <= {self.elo0}")
        if not 0.0 < self.alpha < 0.5 or not 0.0 < self.beta < 0.5:
            raise ValueError("alpha 和 beta 都必须落在 (0, 0.5)")

    @property
    def upper_bound(self) -> float:
        return math.log((1.0 - self.beta) / self.alpha)

    @property
    def lower_bound(self) -> float:
        return math.log(self.beta / (1.0 - self.alpha))

    def label(self) -> str:
        return (
            f"SPRT[{self.elo0:g}, {self.elo1:g}] "
            f"α={self.alpha:g} β={self.beta:g} "
            f"界 [{self.lower_bound:.2f}, {self.upper_bound:.2f}]"
        )


@dataclass(frozen=True)
class SprtResult:
    config: SprtConfig
    wins: int
    draws: int
    losses: int
    llr: float
    decision: SprtDecision

    @property
    def games(self) -> int:
        return self.wins + self.draws + self.losses

    def summary(self) -> str:
        return (
            f"{self.wins}胜 {self.draws}和 {self.losses}负 / {self.games} 局  "
            f"LLR={self.llr:+.3f}  → {self.decision.value}"
        )


def log_likelihood_ratio(
    wins: int, draws: int, losses: int, config: SprtConfig = SprtConfig()
) -> float:
    """算当前证据的对数似然比。样本方差为 0（还没出现过任何差别）时返回 0。"""
    games = wins + draws + losses
    if games <= 0:
        return 0.0

    mean = (wins + 0.5 * draws) / games
    second_moment = (wins * 1.0 + draws * 0.25) / games
    variance = second_moment - mean * mean
    if variance <= 0.0:
        # 全部同一种结果（比如全和棋）。方差为 0，正态近似不成立，
        # 老实返回 0 = "还看不出来"，而不是造一个无穷大出来。
        return 0.0

    s0 = elo_to_score(config.elo0)
    s1 = elo_to_score(config.elo1)
    return games * (s1 - s0) * (2.0 * mean - s0 - s1) / (2.0 * variance)


def sprt(
    wins: int, draws: int, losses: int, config: SprtConfig = SprtConfig()
) -> SprtResult:
    """在当前战绩上做一次判断。"""
    llr = log_likelihood_ratio(wins, draws, losses, config)
    if llr >= config.upper_bound:
        decision = SprtDecision.ACCEPT_H1
    elif llr <= config.lower_bound:
        decision = SprtDecision.ACCEPT_H0
    else:
        decision = SprtDecision.KEEP_GOING
    return SprtResult(config, wins, draws, losses, llr, decision)


# ---- 自检：用已知答案的模拟数据反过来验这套检验 ----------------------------


def sample_result(true_elo: float, draw_rate: float, rng: random.Random) -> float:
    """按给定的真实 Elo 差和和棋率，抽一局的结果（1 / 0.5 / 0）。"""
    score = elo_to_score(true_elo)
    win_rate = score - draw_rate / 2.0
    loss_rate = 1.0 - score - draw_rate / 2.0
    if win_rate < 0 or loss_rate < 0:
        raise ValueError(
            f"和棋率 {draw_rate:.0%} 和 {true_elo:g} Elo 不相容"
        )
    roll = rng.random()
    if roll < win_rate:
        return 1.0
    if roll < win_rate + draw_rate:
        return 0.5
    return 0.0


@dataclass(frozen=True)
class SprtTrial:
    decision: SprtDecision
    games: int


def simulate_one(
    true_elo: float,
    draw_rate: float,
    config: SprtConfig,
    rng: random.Random,
    max_games: int = 100_000,
) -> SprtTrial:
    """模拟一次完整的 SPRT：一直打到出结论或者打满上限。"""
    wins = draws = losses = 0
    for _ in range(max_games):
        outcome = sample_result(true_elo, draw_rate, rng)
        if outcome == 1.0:
            wins += 1
        elif outcome == 0.5:
            draws += 1
        else:
            losses += 1
        result = sprt(wins, draws, losses, config)
        if result.decision is not SprtDecision.KEEP_GOING:
            return SprtTrial(result.decision, wins + draws + losses)
    return SprtTrial(SprtDecision.KEEP_GOING, max_games)


@dataclass(frozen=True)
class SprtCalibration:
    """一批模拟的汇总：这套检验在已知真值下实际表现如何。"""

    true_elo: float
    draw_rate: float
    trials: int
    accept_h1: int
    accept_h0: int
    undecided: int
    mean_games: float
    median_games: float

    @property
    def h1_rate(self) -> float:
        return self.accept_h1 / self.trials

    @property
    def h0_rate(self) -> float:
        return self.accept_h0 / self.trials


def calibrate(
    true_elo: float,
    draw_rate: float,
    config: SprtConfig = SprtConfig(),
    trials: int = 400,
    seed: int = 20260727,
    max_games: int = 100_000,
) -> SprtCalibration:
    """跑很多次模拟，看这套检验的实际假阳性率和功效。

    这是"量具本身要先被校准"的具体做法——SPRT 是我们后面判断每一次改动的
    唯一依据，它自己必须先在已知答案上被验过。
    """
    rng = random.Random(seed)
    accept_h1 = accept_h0 = undecided = 0
    lengths: list[int] = []
    for _ in range(trials):
        trial = simulate_one(true_elo, draw_rate, config, rng, max_games)
        lengths.append(trial.games)
        if trial.decision is SprtDecision.ACCEPT_H1:
            accept_h1 += 1
        elif trial.decision is SprtDecision.ACCEPT_H0:
            accept_h0 += 1
        else:
            undecided += 1
    lengths.sort()
    return SprtCalibration(
        true_elo=true_elo,
        draw_rate=draw_rate,
        trials=trials,
        accept_h1=accept_h1,
        accept_h0=accept_h0,
        undecided=undecided,
        mean_games=sum(lengths) / len(lengths),
        median_games=float(lengths[len(lengths) // 2]),
    )
