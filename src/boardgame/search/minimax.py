"""纯 Minimax（negamax 写法）—— 把该看的全看一遍，一个不剪。

它慢得没法用来下棋，但它是整个项目的**基准真相**：
后面每一种剪枝、每一个置换表、每一处启发，都必须证明自己和它给出**完全相同**
的分数。剪枝的定义就是"少算但答案不变"；答案变了那不叫剪枝，那叫写错了。

negamax 是 minimax 的一种写法：因为分数永远从"轮到走棋的一方"看，
所以对手眼里的好就是我眼里的坏，递归回来取个负号就行，不用写两套逻辑
（一套找最大、一套找最小）。
"""

from __future__ import annotations

from typing import Any, Sequence

from .scores import terminal_score
from .stats import SearchStats
from .types import Evaluator, MoveOrder


def minimax(
    pos: Any,
    depth: int,
    *,
    evaluate: Evaluator | None = None,
    order: MoveOrder | None = None,
    stats: SearchStats | None = None,
    ply: int = 0,
) -> int:
    """返回局面的分数，从轮到走棋的一方看。

    参数
    ----
    depth
        还要往下看几层。到 0 就停下来叫评估函数。
        井字棋这种能算穷的游戏可以直接给一个大于 81 的数，等于"算到底"。
    evaluate
        深度用完时给局面打分。不给就返回 0（等价于"看不出好坏"）——
        对能算到底的游戏这没有影响，因为永远走不到深度上限。
    order
        走法排序器。**纯 minimax 的分数不受排序影响**，这里留这个口子
        是为了让它和 alpha-beta 用完全一样的走法顺序，两者的节点数才可比。
    stats
        计数器。
    ply
        从搜索起点算走了几步，用来给胜负分做步数缩水。
    """
    if stats is not None:
        stats.nodes += 1

    if pos.is_terminal():
        if stats is not None:
            stats.leaves += 1
        return terminal_score(pos.terminal_value(), ply)

    if depth <= 0:
        if stats is not None:
            stats.leaves += 1
        return evaluate(pos) if evaluate is not None else 0

    moves: Sequence[Any] = pos.legal_moves()
    if order is not None:
        moves = order(pos, moves, ply)

    best = None
    for move in moves:
        pos.make(move)
        score = -minimax(
            pos, depth - 1, evaluate=evaluate, order=order, stats=stats, ply=ply + 1
        )
        pos.unmake()
        if best is None or score > best:
            best = score
    # 走到这里 moves 一定非空：非终局局面必然有合法走法。
    assert best is not None
    return best


def minimax_root(
    pos: Any,
    depth: int,
    *,
    evaluate: Evaluator | None = None,
    order: MoveOrder | None = None,
    stats: SearchStats | None = None,
) -> list[tuple[Any, int]]:
    """把根节点每个走法的分数都算出来，按分数从高到低排。

    比"只返回最好的一手"多给了两样东西：
      * 排序器的"完美排序"需要每个走法的真实分数
      * 和 alpha-beta 对答案时，逐个走法比对比只比一个最优值严格得多
    """
    if stats is not None:
        stats.nodes += 1
    if pos.is_terminal():
        if stats is not None:
            stats.leaves += 1
        return []

    scored: list[tuple[Any, int]] = []
    for move in pos.legal_moves():
        pos.make(move)
        score = -minimax(
            pos, depth - 1, evaluate=evaluate, order=order, stats=stats, ply=1
        )
        pos.unmake()
        scored.append((move, score))
    scored.sort(key=lambda item: item[1], reverse=True)
    return scored
