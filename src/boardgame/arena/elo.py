"""Elo 与置信区间 —— 把一串胜负记录变成一个**带误差棒**的强度差。

这一章要钉死的观念只有一个：

    ⛔ **没有置信区间的胜率不是结论。**

实测：200 局、和棋率 30% 的一场平局对打，95% 置信区间是 **±40 Elo**；
和棋率 0% 时更宽，±48 Elo。也就是说"改完之后胜率 52%"这句话，
在 200 局的样本下**什么也没证明**——40 Elo 以内的真实提升根本测不出来。
后面每一章报胜率时都必须同时报区间；区间盖住 0 的，一律写成"未能证明变强"。

Elo 的定义：强度差 Δ 的两个引擎，强者的期望得分（胜记 1、和记 0.5、负记 0）是

    s = 1 / (1 + 10^(-Δ/400))

反过来 Δ = -400 · log10(1/s - 1)。这就是全部数学。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

#: Elo 公式里的那个 400。它定义了"差 400 分 = 期望得分 10 比 1"。
ELO_SCALE = 400.0

#: 常用置信水平对应的**双侧**正态分位数。95% 用 1.96 是行业惯例。
Z_SCORES = {0.68: 1.0, 0.90: 1.6449, 0.95: 1.9600, 0.99: 2.5758}

#: 常用功效对应的**单侧**正态分位数。功效 = 真有差别时能测出来的概率。
POWER_Z = {0.50: 0.0, 0.80: 0.8416, 0.90: 1.2816, 0.95: 1.6449}


def score_to_elo(score: float) -> float:
    """期望得分 → Elo 差。得分 0 或 1 时是 ∓∞（样本还没能给出任何界）。"""
    if score <= 0.0:
        return float("-inf")
    if score >= 1.0:
        return float("inf")
    return -ELO_SCALE * math.log10(1.0 / score - 1.0)


def elo_to_score(elo: float) -> float:
    """Elo 差 → 期望得分。"""
    return 1.0 / (1.0 + 10.0 ** (-elo / ELO_SCALE))


@dataclass(frozen=True)
class EloEstimate:
    """一场比赛的强度估计。"""

    wins: int
    draws: int
    losses: int
    confidence: float

    #: 期望得分（胜 1 / 和 0.5 / 负 0 的平均）
    score: float
    #: 点估计
    elo: float
    #: 置信区间的两端
    elo_low: float
    elo_high: float
    #: 得分的标准误
    score_stderr: float
    #: 样本方差为 0（每一局结果都一样）。此时正态近似不成立，
    #: 区间是用三倍法则给的保守界，不是常规的正态区间。
    degenerate: bool = False

    @property
    def games(self) -> int:
        return self.wins + self.draws + self.losses

    @property
    def margin(self) -> float:
        """误差棒的半宽（Elo）。区间有一端是无穷时返回 inf。"""
        if math.isinf(self.elo_low) or math.isinf(self.elo_high):
            return float("inf")
        return (self.elo_high - self.elo_low) / 2.0

    @property
    def is_significant(self) -> bool:
        """置信区间盖没盖住 0。没盖住才算"证明了变强/变弱"。"""
        return self.elo_low > 0.0 or self.elo_high < 0.0

    def verdict(self) -> str:
        """一句人话结论。"""
        note = "，样本无方差、区间取自三倍法则" if self.degenerate else ""
        if not self.is_significant:
            return (
                f"未能证明有差别（{self.games} 局，"
                f"置信区间 [{self.elo_low:+.0f}, {self.elo_high:+.0f}] Elo 盖住了 0{note}）"
            )
        direction = "变强" if self.elo > 0 else "变弱"
        magnitude = "∞" if math.isinf(self.elo) else f"{abs(self.elo):.0f}"
        return (
            f"{direction} {magnitude} Elo"
            f"（{self.games} 局，{self.confidence:.0%} 区间 "
            f"[{self.elo_low:+.0f}, {self.elo_high:+.0f}]{note}）"
        )

    def summary(self) -> str:
        return (
            f"{self.wins}胜 {self.draws}和 {self.losses}负 / {self.games} 局，"
            f"得分率 {self.score:.1%}，{self.verdict()}"
        )


def estimate_elo(wins: int, draws: int, losses: int, confidence: float = 0.95) -> EloEstimate:
    """从胜/和/负算 Elo 差和置信区间。

    区间的算法：先算每局得分的样本方差，得到得分率的标准误，
    在**得分这一侧**加减误差棒，再把两端各自换算成 Elo。
    （不能在 Elo 这一侧直接加减——Elo 和得分之间是非线性的，
    直接加减会在得分接近 0 或 1 时给出离谱的区间。）

    n 局全胜或全负时区间有一端是无穷，这是诚实的：样本还没有给出上界。

    **每一局结果都一样时（全和棋、全胜、全负）样本方差是 0**，正态近似彻底失效——
    直接套公式会给出一个宽度为 0 的区间，等于宣称"我们精确知道两者差多少"，那是假的。
    这时改用**三倍法则**：n 次试验里一件事一次都没发生，它的发生率在 95% 置信下
    不超过 −ln(0.05)/n ≈ 3/n。拿这个上界推出得分能落在什么范围，
    得到的区间才是诚实的。（这种情况在棋类里非常常见：两个强引擎互相全和。）
    """
    games = wins + draws + losses
    if games <= 0:
        raise ValueError("至少要有一局才能估计强度")
    if confidence not in Z_SCORES:
        raise ValueError(f"未支持的置信水平 {confidence}，可选：{sorted(Z_SCORES)}")

    score = (wins + 0.5 * draws) / games
    # 每局得分取值 {1, 0.5, 0}，样本二阶矩
    second_moment = (wins * 1.0 + draws * 0.25) / games
    variance = max(second_moment - score * score, 0.0)
    degenerate = variance <= 0.0

    if degenerate:
        stderr = 0.0
        # 三倍法则：0 次观测 → 发生率上界 = −ln(1−置信度)/n
        rate_bound = -math.log(1.0 - confidence) / games
        if score == 0.5:  # 全和棋：胜和负都没出现过
            low_score = 0.5 - rate_bound / 2.0
            high_score = 0.5 + rate_bound / 2.0
        elif score >= 1.0:  # 全胜：没出现过非胜局
            low_score, high_score = 1.0 - rate_bound, 1.0
        else:  # 全负
            low_score, high_score = 0.0, rate_bound
    else:
        stderr = math.sqrt(variance / games)
        z = Z_SCORES[confidence]
        low_score = score - z * stderr
        high_score = score + z * stderr

    low_score = min(max(low_score, 0.0), 1.0)
    high_score = min(max(high_score, 0.0), 1.0)

    return EloEstimate(
        wins=wins,
        draws=draws,
        losses=losses,
        confidence=confidence,
        score=score,
        elo=score_to_elo(score),
        elo_low=score_to_elo(low_score),
        elo_high=score_to_elo(high_score),
        score_stderr=stderr,
        degenerate=degenerate,
    )


def fit_elo_ladder(
    pairings: Sequence[tuple[str, str, int, int, int]],
    anchor: str | None = None,
    anchor_rating: float = 0.0,
    *,
    max_iterations: int = 20_000,
    tolerance: float = 1e-7,
) -> dict[str, float]:
    """从两两对打的战绩拟合出一张 Elo 天梯。

    参数
    ----
    pairings
        若干条 `(甲, 乙, 甲胜, 和, 甲负)`。同一对可以出现多条，会被合并。
    anchor
        把谁的分数钉在 `anchor_rating` 上。Elo 只有相对意义，必须钉一个基准，
        否则整张表可以整体平移。不指定就用第一个出现的名字。

    做法：对数似然的梯度上升。每一轮把每个人的"实际得分 − 期望得分"当梯度，
    推着他的分往对的方向走，直到所有人的实际和期望都对得上为止。

    ⚠️ **有人全胜或全负时，他的分数会跑向无穷**。这不是 bug——数据确实没给出界。
    这种情况下这里会停在一个很大的有限值上，报告里必须注明"该项未收敛"。
    为什么会这样，见 `estimate_elo` 里同样的说明。

    S2 起的自对弈天梯（每隔若干轮存一个快照，全部快照互相打循环赛）直接用它。
    """
    if not pairings:
        raise ValueError("没有对局数据，拟合不出天梯")

    names: list[str] = []
    for name_a, name_b, *_ in pairings:
        for name in (name_a, name_b):
            if name not in names:
                names.append(name)
    anchor = anchor or names[0]
    if anchor not in names:
        raise ValueError(f"锚点 {anchor!r} 没有参加过任何对局")

    ratings = {name: 0.0 for name in names}
    # 梯度里那个常数：d(期望得分)/d(Elo) 在 0 分差处等于 ln10/400/4
    step = ELO_SCALE / math.log(10.0)

    for _ in range(max_iterations):
        gradient = {name: 0.0 for name in names}
        for name_a, name_b, wins, draws, losses in pairings:
            games = wins + draws + losses
            if games == 0:
                continue
            actual = wins + 0.5 * draws
            expected = games * elo_to_score(ratings[name_a] - ratings[name_b])
            residual = actual - expected
            gradient[name_a] += residual
            gradient[name_b] -= residual

        total_games = sum(w + d + l for _, _, w, d, l in pairings)
        scale = step / max(total_games, 1)
        largest = 0.0
        for name in names:
            delta = scale * gradient[name]
            ratings[name] += delta
            largest = max(largest, abs(delta))

        # 重新钉锚点，避免整张表整体漂移
        offset = anchor_rating - ratings[anchor]
        for name in names:
            ratings[name] += offset

        if largest < tolerance:
            break

    return ratings


def score_variance(score: float, draw_rate: float) -> float:
    """给定期望得分和和棋率，每局得分的方差。

    和棋率会显著影响方差：和棋多 → 结果集中在 0.5 → 方差小 → 同样的差距更容易测出来。
    所以任何"要打多少局"的问题都必须先说清和棋率，没有一个通用答案。
    """
    win_rate = score - draw_rate / 2.0
    loss_rate = 1.0 - score - draw_rate / 2.0
    if win_rate < 0 or loss_rate < 0:
        raise ValueError(
            f"和棋率 {draw_rate:.0%} 和期望得分 {score:.3f} 不相容——"
            "这么大的差距不可能配这么高的和棋率"
        )
    return win_rate * 1.0 + draw_rate * 0.25 - score * score


def games_needed(
    elo_difference: float,
    draw_rate: float,
    confidence: float = 0.95,
    power: float = 0.80,
) -> int:
    """要**有把握**检出这么大的 Elo 差，大约需要多少局。

    两个参数缺一不可，少了任何一个算出来的局数都会偏乐观：

    * `confidence` —— 假阳性率。95% 表示"没差别却报有差别"的概率控制在 5%。
    * `power`      —— 功效，也就是**真有差别时能测出来的概率**。
                      只保证置信度、不保证功效的话，算出来的是"平均而言区间
                      刚好压住 0"的局数，实际有一半的时候会漏掉，是常见的低估。

    公式：n = 方差 × ((z_置信 + z_功效) / 得分优势)²

    实测量级（和棋率 30%、95% 置信、80% 功效）见本模块的自检脚本；
    ⛔ 这里不写死具体数字——它们由代码算出来，写死就会和实现漂移。
    """
    if elo_difference <= 0:
        raise ValueError("目标 Elo 差必须为正")
    if not 0.0 <= draw_rate < 1.0:
        raise ValueError("和棋率必须在 [0, 1) 之间")
    if confidence not in Z_SCORES:
        raise ValueError(f"未支持的置信水平 {confidence}，可选：{sorted(Z_SCORES)}")
    if power not in POWER_Z:
        raise ValueError(f"未支持的功效 {power}，可选：{sorted(POWER_Z)}")

    score = elo_to_score(elo_difference)
    advantage = score - 0.5
    if advantage <= 0:
        raise ValueError("目标 Elo 差太小，无法给出有限的局数")
    variance = score_variance(score, draw_rate)
    z_total = Z_SCORES[confidence] + POWER_Z[power]
    return math.ceil(variance * (z_total / advantage) ** 2)
