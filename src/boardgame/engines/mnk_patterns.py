"""五子棋的棋型评估 —— 和 legacy 基准对手**逐分相同**，但改成增量维护。

## 为什么故意用一模一样的评估函数

S2 第 1 章要回答的问题是「把 S1 的搜索工程（置换表、走法排序、算杀）用上之后，
引擎强了多少」。如果同时换掉评估函数，赢了也说不清是搜索的功劳还是评估的功劳。

所以这里的棋型表、分值、攻守权重，全部和 `legacy/gomoku_engine.py` 保持一致——
**分数一分不差**，唯一的区别是怎么算出来的。评估函数的改进留到后面单独做，
那时候才有干净的对照。

## 唯一的改动：从"每次扫全盘"改成"只重算受影响的四条线"

legacy 的 `evaluate()` 每次都把 15 行 + 15 列 + 两个斜向各 21 条（长度 ≥ 5 的）共 **72 条线**
全部重建成字符串再打分，一次评估是 O(行×列)。但落一个子只会改变**穿过这一格的四条线**，
其余 68 条一个字都没变。

于是我们给每条线缓存一个分数，落子/悔棋时只重算那四条，一次更新是 O(4×边长)。
15×15 上这是**十几倍**的差距，而搜索的绝大部分时间就花在评估上。

⚠️ 增量维护是典型的"写错了也不报错"的东西，所以有一条硬验收：
随机走几千步，每一步都把增量分数和从头重算的分数比一次，必须逐分相同。
"""

from __future__ import annotations

from typing import Sequence

from ..games.mnk.spec import EMPTY, MnkSpec, opponent

#: 连成五子。和 legacy 的 `WIN_SCORE` 相同。
FIVE_SCORE = 10_000_000

#: 棋型模式表，站在「己方 = X，空 = _，对方或墙 = O」的视角。
#: ⛔ 逐条抄自 legacy 基准对手，一个数都没改——理由见模块头。
#: 分值之间刻意拉开数量级，这样即使有少量重叠计数也不影响搜索的决策。
PATTERNS: tuple[tuple[str, int], ...] = (
    ("XXXXX", FIVE_SCORE),  # 五连
    ("_XXXX_", 500_000),  # 活四：两端都能成五，挡不住
    ("XXXX_", 50_000),  # 冲四：只有一个成五点
    ("_XXXX", 50_000),
    ("XXX_X", 50_000),  # 跳冲四
    ("X_XXX", 50_000),
    ("XX_XX", 50_000),
    ("_XXX_", 5_000),  # 活三：不应就会被做成活四
    ("_XX_X_", 5_000),  # 跳活三
    ("_X_XX_", 5_000),
    ("XXX__", 500),  # 眠三
    ("__XXX", 500),
    ("_XX_", 200),  # 活二
    ("__XX__", 200),
    ("_X_X_", 200),
)

#: 防守略重于进攻。和 legacy 相同。
OPPONENT_WEIGHT = 1.1

#: 己方 / 对方 / 空 在模式串里的记号。棋盘边界按「对方」处理（都堵死一条线）。
_SELF, _OTHER, _GAP = "X", "O", "_"


def _count_overlapping(text: str, pattern: str) -> int:
    """数 pattern 在 text 里出现了几次，**允许重叠**。"""
    count = start = 0
    while True:
        index = text.find(pattern, start)
        if index < 0:
            return count
        count += 1
        start = index + 1


def score_line(line: str) -> int:
    """给一条已经转成模式串的线打分。"""
    score = 0
    for pattern, value in PATTERNS:
        if pattern in line:  # 先做一次廉价判断，绝大多数模式根本不在
            score += value * _count_overlapping(line, pattern)
    return score


class LineIndex:
    """把棋盘上所有「长度 ≥ k 的直线」预先算出来，并记下每个格子属于哪几条。

    这是增量评估的地基：落子之后要知道「哪几条线变了」，靠的就是这张表。
    一个格子最多属于四条线（横、竖、两个斜向），边角上会更少。
    """

    __slots__ = ("spec", "lines", "lines_of_square")

    def __init__(self, spec: MnkSpec) -> None:
        self.spec = spec
        rows, cols, k = spec.rows, spec.cols, spec.k

        lines: list[tuple[int, ...]] = []
        for row in range(rows):  # 横
            lines.append(tuple(row * cols + col for col in range(cols)))
        for col in range(cols):  # 竖
            lines.append(tuple(row * cols + col for row in range(rows)))
        for start_row in range(rows):  # 右下斜，从左列和上行各起一批
            lines.append(
                tuple(
                    (start_row + step) * cols + step
                    for step in range(min(rows - start_row, cols))
                )
            )
        for start_col in range(1, cols):
            lines.append(
                tuple(
                    step * cols + (start_col + step)
                    for step in range(min(rows, cols - start_col))
                )
            )
        for start_row in range(rows):  # 右上斜
            lines.append(
                tuple(
                    (start_row - step) * cols + step
                    for step in range(min(start_row + 1, cols))
                )
            )
        for start_col in range(1, cols):
            lines.append(
                tuple(
                    (rows - 1 - step) * cols + (start_col + step)
                    for step in range(min(rows, cols - start_col))
                )
            )

        # 短过 k 的线永远连不成，直接丢掉——省下的是每次评估的常数开销
        self.lines: tuple[tuple[int, ...], ...] = tuple(
            line for line in lines if len(line) >= k
        )

        membership: list[list[int]] = [[] for _ in range(spec.squares)]
        for line_id, line in enumerate(self.lines):
            for square in line:
                membership[square].append(line_id)
        self.lines_of_square: tuple[tuple[int, ...], ...] = tuple(
            tuple(ids) for ids in membership
        )

    def render(self, cells: Sequence[int], line_id: int, player: int) -> str:
        """把一条线转成从 `player` 视角看的模式串，两端补墙。"""
        other = opponent(player)
        glyphs = [_OTHER]  # 左边的墙
        for square in self.lines[line_id]:
            piece = cells[square]
            if piece == player:
                glyphs.append(_SELF)
            elif piece == other:
                glyphs.append(_OTHER)
            else:
                glyphs.append(_GAP)
        glyphs.append(_OTHER)  # 右边的墙
        return "".join(glyphs)


# 同一个规格的索引只建一次：15×15 有 72 条线、225 个格子的归属表，没必要每局重算。
_INDEX_CACHE: dict[tuple[int, int, int], LineIndex] = {}


def index_for(spec: MnkSpec) -> LineIndex:
    key = (spec.rows, spec.cols, spec.k)
    cached = _INDEX_CACHE.get(key)
    if cached is None:
        cached = LineIndex(spec)
        _INDEX_CACHE[key] = cached
    return cached


class PatternEvaluator:
    """增量维护的棋型评估。

    用法：跟着局面一起 `make` / `unmake`，随时 `score_for(player)` 取分。
    ⚠️ 它**必须**和局面同步推进——漏掉一次 update，之后所有分数都是错的，
    而且不会报错。所以有一条硬验收随时可以调用：`verify(cells)`。
    """

    __slots__ = ("spec", "index", "_scores", "_history")

    def __init__(self, spec: MnkSpec) -> None:
        self.spec = spec
        self.index = index_for(spec)
        line_count = len(self.index.lines)
        # _scores[player-1][line_id]
        self._scores: list[list[int]] = [[0] * line_count, [0] * line_count]
        self._history: list[tuple[tuple[int, int, int], ...]] = []

    # ---- 跟着局面推进 ------------------------------------------------------

    def apply(self, cells: Sequence[int], square: int) -> None:
        """棋盘上 `square` 刚发生变化，重算受影响的那几条线。

        `cells` 必须是**变化之后**的棋盘。
        """
        changed: list[tuple[int, int, int]] = []
        for line_id in self.index.lines_of_square[square]:
            for player in (1, 2):
                old = self._scores[player - 1][line_id]
                new = score_line(self.index.render(cells, line_id, player))
                if new != old:
                    changed.append((player, line_id, old))
                    self._scores[player - 1][line_id] = new
        self._history.append(tuple(changed))

    def undo(self) -> None:
        """撤回最近一次 `apply`。"""
        if not self._history:
            raise ValueError("没有可以撤回的评估更新")
        for player, line_id, old in self._history.pop():
            self._scores[player - 1][line_id] = old

    # ---- 取分 --------------------------------------------------------------

    def player_total(self, player: int) -> int:
        """某一方的棋型总分。"""
        return sum(self._scores[player - 1])

    def score_for(self, player: int) -> int:
        """从 `player` 的角度看整个局面值多少。

        ⚠️ **取整的位置必须和 legacy 一模一样**：先给对方那一项取整，再相减，
        写成 `己方 − int(对方 × 1.1)`。

        写成 `int(己方 − 对方 × 1.1)` 会差 1 分——因为 `1.1 * 400` 在双精度里是
        440.00000000000006，前者算出 600 − 440 = 160，后者算出
        int(159.99999999999994) = 159。我们第一版就是这么写的，
        124 步的对比里出现了 11 处分歧，全是这个原因。

        差 1 分要紧吗？在这里要紧：本章的整个实验设计就是"评估一分不差，
        只换搜索"，只要有一分对不上，赢了就说不清是搜索的功劳还是评估的功劳。
        """
        mine = self.player_total(player)
        theirs = self.player_total(opponent(player))
        return mine - int(theirs * OPPONENT_WEIGHT)

    # ---- 硬验收 ------------------------------------------------------------

    def recompute(self, cells: Sequence[int]) -> list[list[int]]:
        """从棋盘现状把所有线重算一遍。只用于验收，不在热路径上。"""
        return [
            [
                score_line(self.index.render(cells, line_id, player))
                for line_id in range(len(self.index.lines))
            ]
            for player in (1, 2)
        ]

    def verify(self, cells: Sequence[int]) -> bool:
        """增量维护的分数，是否等于从头重算的分数。"""
        return self._scores == self.recompute(cells)


def full_board_score(spec: MnkSpec, cells: Sequence[int], player: int) -> int:
    """不带任何增量的参考实现：扫全盘算分。

    它就是 legacy 的算法，留在这里当增量版的对照物。
    ⛔ 不要在搜索里调用它——它慢十几倍，存在的意义只是"证明快的那个没算错"。
    """
    index = index_for(spec)
    other = opponent(player)
    mine = sum(
        score_line(index.render(cells, line_id, player))
        for line_id in range(len(index.lines))
    )
    theirs = sum(
        score_line(index.render(cells, line_id, other))
        for line_id in range(len(index.lines))
    )
    # 取整位置必须和 `PatternEvaluator.score_for` 一致，理由见那里的说明
    return mine - int(theirs * OPPONENT_WEIGHT)


def line_of_empty(spec: MnkSpec) -> int:
    """空盘的棋型分。用于测试基线（应当是 0）。"""
    return full_board_score(spec, [EMPTY] * spec.squares, 1)
