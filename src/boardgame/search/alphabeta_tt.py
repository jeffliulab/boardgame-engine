"""带置换表的 Alpha-Beta。

和第 2 章那个不带表的版本只差三处，但这三处每一处都能写错：

1. **进节点先查表。** 查到一条深度够、界也够强的记录，直接返回，整棵子树都省了。
2. **查不到分数也要拿走法。** 就算记录太浅、分数不能用，"上次这个局面哪一手最好"
   仍然是最好的排序线索。把它排在最前面试，剪枝效率立刻上一个台阶。
3. **出节点写表，并且写对界的类型。** 发生 beta 截断写 LOWER，
   一个走法都没抬高 alpha 写 UPPER，否则写 EXACT。写错了不会立刻报错，
   只会让引擎偶尔下出莫名其妙的坏棋——所以本章的硬验收是"开表 == 不开表"。

⛔ 第 2 章那份 `alphabeta.py` **不许**被改成带表的。两份并存是有意的：
不带表的那份是这一份的基准真相，改掉它就没有对照组了。
"""

from __future__ import annotations

from typing import Any, Sequence

from .scores import NEG_INF, POS_INF, terminal_score
from .stats import SearchStats
from .transposition import Bound, TranspositionTable
from .timeout import check as check_deadline
from .types import Evaluator, MoveOrder, MoveProvider


def alphabeta_tt(
    pos: Any,
    depth: int,
    alpha: int = NEG_INF,
    beta: int = POS_INF,
    *,
    table: TranspositionTable,
    evaluate: Evaluator | None = None,
    order: MoveOrder | None = None,
    candidates: MoveProvider | None = None,
    deadline: float | None = None,
    stats: SearchStats | None = None,
    ply: int = 0,
) -> int:
    """带置换表的 alpha-beta。窗口全开时返回精确值，和不带表的版本逐位相同。

    `deadline` 给定时，每个节点入口都会看表，过点就抛 `SearchTimeout`。
    ⛔ 不给（默认）时一行开销都不加，行为和以前逐位相同。
    """
    check_deadline(deadline)
    if stats is not None:
        stats.nodes += 1

    alpha_original = alpha

    # ---- 1. 先查表 ----
    cached_value, cached_move = table.probe(pos.zobrist(), depth, alpha, beta, ply)
    if cached_value is not None:
        if stats is not None:
            stats.leaves += 1
        return cached_value

    if pos.is_terminal():
        if stats is not None:
            stats.leaves += 1
        # 终局不入表：判定本身是 O(k) 的，存它反而占位置
        return terminal_score(pos.terminal_value(), ply)

    if depth <= 0:
        if stats is not None:
            stats.leaves += 1
        return evaluate(pos) if evaluate is not None else 0

    # ---- 2. 排序：表里记的最佳走法排最前 ----
    moves: Sequence[Any] = (
        candidates(pos, ply) if candidates is not None else pos.legal_moves()
    )
    if order is not None:
        moves = order(pos, moves, ply)
    if cached_move is not None and cached_move in moves:
        moves = [cached_move] + [m for m in moves if m != cached_move]

    best = NEG_INF
    best_move: Any = None
    for index, move in enumerate(moves):
        pos.make(move)
        try:
            # ⚠️ 必须 try/finally：超时异常会穿过这里，unmake 漏掉的话
            # 局面就停在半路上，而且不会报错
            score = -alphabeta_tt(
                pos,
                depth - 1,
                -beta,
                -alpha,
                table=table,
                evaluate=evaluate,
                order=order,
                candidates=candidates,
                deadline=deadline,
                stats=stats,
                ply=ply + 1,
            )
        finally:
            pos.unmake()

        if score > best:
            best = score
            best_move = move
            if score > alpha:
                alpha = score
        if alpha >= beta:
            if stats is not None:
                stats.record_cutoff(index)
            break

    # ---- 3. 写表，界的类型必须对 ----
    if best >= beta:
        bound = Bound.LOWER  # 发生了截断，真实值至少这么大
    elif best <= alpha_original:
        bound = Bound.UPPER  # 没有任何走法抬高 alpha，真实值至多这么大
    else:
        bound = Bound.EXACT
    table.store(pos.zobrist(), depth, best, bound, best_move, ply)

    return best


def alphabeta_tt_root(
    pos: Any,
    depth: int,
    *,
    table: TranspositionTable,
    evaluate: Evaluator | None = None,
    order: MoveOrder | None = None,
    candidates: MoveProvider | None = None,
    deadline: float | None = None,
    stats: SearchStats | None = None,
) -> list[tuple[Any, int]]:
    """算出根节点每个走法的**精确**分数，按分数从高到低排。

    每个走法都用全开窗口重搜，口径和 `alphabeta_root(exact=True)` 一致，
    这样两者才能逐位对答案。
    """
    if stats is not None:
        stats.nodes += 1
    if pos.is_terminal():
        if stats is not None:
            stats.leaves += 1
        return []

    root_moves = candidates(pos, 0) if candidates is not None else pos.legal_moves()
    scored: list[tuple[Any, int]] = []
    for move in root_moves:
        pos.make(move)
        try:
            score = -alphabeta_tt(
                pos,
                depth - 1,
                NEG_INF,
                POS_INF,
                table=table,
                evaluate=evaluate,
                order=order,
                candidates=candidates,
                deadline=deadline,
                stats=stats,
                ply=1,
            )
        finally:
            pos.unmake()
        scored.append((move, score))
    scored.sort(key=lambda item: item[1], reverse=True)
    return scored
