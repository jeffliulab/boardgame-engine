"""Alpha-Beta 剪枝 —— 答案和纯 minimax 一模一样，但少看很多。

一句话原理：搜到一半发现"这一支再怎么好，对手也不会让我走到这儿"，
那这一支剩下的部分就不用看了。alpha 是"我已经保证能拿到的分"，
beta 是"对手已经保证不会让我超过的分"。一旦 alpha ≥ beta，
说明这个节点的真实分数落在对手根本不会选的区间里，剩下的走法怎么算都白算。

**它不改变答案。** 这不是一句口号，是这一章的硬验收：
同样的走法顺序下，alpha-beta 给出的根节点分数必须和纯 minimax 逐位相同。
对不上就是剪错了——最常见的原因是窗口传递时忘了取负号或者忘了交换。

这里用的是 fail-soft 写法：截断时返回**实际搜到的最好分**，而不是把窗口边界
原样吐回去（那叫 fail-hard）。fail-soft 给出的信息更多，置换表能存更紧的界。
"""

from __future__ import annotations

from typing import Any, Sequence

from .scores import NEG_INF, POS_INF, terminal_score
from .stats import SearchStats
from .types import Evaluator, MoveOrder, MoveProvider


def alphabeta(
    pos: Any,
    depth: int,
    alpha: int = NEG_INF,
    beta: int = POS_INF,
    *,
    evaluate: Evaluator | None = None,
    order: MoveOrder | None = None,
    candidates: MoveProvider | None = None,
    stats: SearchStats | None = None,
    ply: int = 0,
) -> int:
    """返回局面的分数，从轮到走棋的一方看。

    窗口 `(alpha, beta)` 是全开时（默认值），返回的分数是**精确的**，
    和纯 minimax 完全一致。窗口收窄时返回值可能只是一个界——那是调用方
    自己选择的取舍，不是算法出错。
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

    moves: Sequence[Any] = (
        candidates(pos, ply) if candidates is not None else pos.legal_moves()
    )
    if order is not None:
        moves = order(pos, moves, ply)

    best = NEG_INF
    for index, move in enumerate(moves):
        pos.make(move)
        # 换手：对手的窗口是我的窗口取负再左右交换
        score = -alphabeta(
            pos,
            depth - 1,
            -beta,
            -alpha,
            evaluate=evaluate,
            order=order,
            candidates=candidates,
            stats=stats,
            ply=ply + 1,
        )
        pos.unmake()

        if score > best:
            best = score
            if score > alpha:
                alpha = score
        if alpha >= beta:
            # 截断：对手不会让局面走到这个节点，剩下的走法不用算了
            if stats is not None:
                stats.record_cutoff(index)
            break

    return best


def alphabeta_root(
    pos: Any,
    depth: int,
    *,
    evaluate: Evaluator | None = None,
    order: MoveOrder | None = None,
    candidates: MoveProvider | None = None,
    stats: SearchStats | None = None,
    exact: bool = True,
) -> list[tuple[Any, int]]:
    """算出根节点每个走法的分数，按分数从高到低排。

    参数
    ----
    exact
        True  —— 每个走法都用全开窗口重新搜，**每个分数都是精确值**。
                 慢，但这是和 minimax 对答案时唯一站得住的口径。
        False —— 走法之间共享 alpha（实战下棋的标准做法）。快得多，
                 但除了最好的那个之外，其余走法拿到的只是"不比它好"这条界，
                 分数本身不精确。⛔ 别拿这个模式的分数去和 minimax 比。
    """
    if stats is not None:
        stats.nodes += 1
    if pos.is_terminal():
        if stats is not None:
            stats.leaves += 1
        return []

    moves: Sequence[Any] = (
        candidates(pos, 0) if candidates is not None else pos.legal_moves()
    )
    if order is not None:
        moves = order(pos, moves, 0)

    scored: list[tuple[Any, int]] = []
    alpha = NEG_INF
    for move in moves:
        # 根节点的窗口是 (alpha, POS_INF)，换手后子节点的窗口是 (-POS_INF, -alpha)。
        # exact 模式下 alpha 一直是 NEG_INF，于是子窗口就是全开的 (NEG_INF, POS_INF)。
        child_alpha = NEG_INF
        child_beta = POS_INF if exact else -alpha
        pos.make(move)
        score = -alphabeta(
            pos,
            depth - 1,
            child_alpha,
            child_beta,
            evaluate=evaluate,
            order=order,
            candidates=candidates,
            stats=stats,
            ply=1,
        )
        pos.unmake()
        scored.append((move, score))
        if score > alpha:
            alpha = score

    scored.sort(key=lambda item: item[1], reverse=True)
    return scored
