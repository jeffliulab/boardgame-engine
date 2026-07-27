"""走法排序 —— alpha-beta 剪不剪得动，几乎全看这个。

alpha-beta 的剪枝要靠"先搜到一个足够好的走法"才能把后面的都剪掉。
所以同一个算法，先试好棋和先试烂棋，节点数能差出一个平方根的量级：
分支因子 b、深度 d 的树，纯搜索是 b^d 个叶子，**排序完美时是 b^(d/2)**。
这不是玄学，是可以量出来的——S1 第 2 章那张节点数对比表就是干这个的。

这里提供三种排序，用来把这条规律量出来：
  * `natural_order`  —— 棋盘顺序，什么都不做，当下界基准
  * `RandomOrder`    —— 打乱，看排序质量的方差
  * `OracleOrder`    —— **作弊的完美排序**：先把答案算出来，再按答案排

⛔ `OracleOrder` 只能用于教学演示和上界测量。它需要先知道每个走法的真实分数，
而知道真实分数就等于已经把棋下完了——实战中不存在这种排序器。
实战里逼近它的办法（置换表里的最佳走法、杀手走法、历史启发）是 S1 第 3 章
和 S3 第 2 章的内容。
"""

from __future__ import annotations

import random
from typing import Any, Sequence

from .scores import WIN_SCORE


def natural_order(pos: Any, moves: Sequence[Any], ply: int) -> Sequence[Any]:
    """原样返回。作为"完全不排序"的基准。"""
    return moves


class RandomOrder:
    """把走法打乱。用来看"排序质量"这件事本身的方差有多大。

    自带随机数发生器且种子固定，所以同一个种子跑两次，节点数必须完全一样。
    """

    __slots__ = ("_rng", "seed")

    def __init__(self, seed: int) -> None:
        self.seed = seed
        self._rng = random.Random(seed)

    def reset(self) -> None:
        """把随机数发生器拨回起点，让下一次搜索可复现。"""
        self._rng = random.Random(self.seed)

    def __call__(self, pos: Any, moves: Sequence[Any], ply: int) -> Sequence[Any]:
        shuffled = list(moves)
        self._rng.shuffle(shuffled)
        return shuffled


def deepen(score: int) -> int:
    """把一个"从子局面看"的分数换算到"从父局面看"要经过的一步缩水。

    胜负分是 ±(WIN_SCORE − 距离)，往上走一层距离就加一，也就是绝对值减一。
    非胜负分（含 0）不受影响。
    """
    if score > 0:
        return score - 1
    if score < 0:
        return score + 1
    return 0


class ExactOracle:
    """整棵博弈树的精确分数表（带记忆化）。

    只对能算穷的游戏有意义——井字棋 5478 个局面，几秒就算完。
    五子棋和国际象棋上它是不存在的，所以它只活在 S1。

    它同时是一件量具：`minimax()` 不带记忆化地重算一遍，结果必须和它逐位相同。
    两个独立写法给出同一张表，才说明分数约定（步数缩水那套）没写错。
    """

    __slots__ = ("_memo", "_nodes")

    def __init__(self) -> None:
        self._memo: dict[Any, int] = {}
        self._nodes = 0

    @property
    def size(self) -> int:
        """表里存了多少个不同的局面。"""
        return len(self._memo)

    @property
    def nodes(self) -> int:
        """求解过程中展开过多少个节点（记忆化命中的不算）。"""
        return self._nodes

    def value(self, pos: Any) -> int:
        """局面的精确分数，从轮到走棋的一方看，距离从这个局面自己算起。"""
        key = pos.key()
        cached = self._memo.get(key)
        if cached is not None:
            return cached

        self._nodes += 1
        if pos.is_terminal():
            from .scores import terminal_score

            result = terminal_score(pos.terminal_value(), 0)
        else:
            best = -(WIN_SCORE * 2)
            for move in pos.legal_moves():
                pos.make(move)
                child = self.value(pos)
                pos.unmake()
                score = -deepen(child)
                if score > best:
                    best = score
            result = best

        self._memo[key] = result
        return result

    def move_values(self, pos: Any) -> list[tuple[Any, int]]:
        """根节点每个走法的精确分数，从高到低排。"""
        scored: list[tuple[Any, int]] = []
        for move in pos.legal_moves():
            pos.make(move)
            child = self.value(pos)
            pos.unmake()
            scored.append((move, -deepen(child)))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored


class OracleOrder:
    """⛔ 作弊的完美排序：先问答案，再按答案从好到坏排。

    存在的意义只有一个——量出"排序完美时 alpha-beta 能省到什么程度"，
    给实战排序器画一条上界。
    """

    __slots__ = ("oracle",)

    def __init__(self, oracle: ExactOracle) -> None:
        self.oracle = oracle

    def __call__(self, pos: Any, moves: Sequence[Any], ply: int) -> Sequence[Any]:
        scored: list[tuple[int, Any]] = []
        for move in moves:
            pos.make(move)
            child = self.oracle.value(pos)
            pos.unmake()
            scored.append((-deepen(child), move))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [move for _, move in scored]
