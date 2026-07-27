"""搜索用的分数约定。

全项目只有这一套约定，minimax、alpha-beta、置换表、MCTS 全部照它来——
换一套约定就意味着两次搜索的结果不能直接比，那这个项目最核心的
"每一版对上一版对打"就没法做了。

三条规矩：

1. **分数永远从"轮到走棋的一方"看。** 正数代表当前这一方占优。
2. **赢棋的分数按步数缩水。** 三步将死比七步将死更值钱，所以是
   `WIN_SCORE - ply` 而不是一个固定的大数。少了这一条，引擎会
   出现"明明能一步赢，却在那里绕圈子"的经典毛病。
3. **判断"这是不是一个胜负分"用阈值，不用相等。** 因为分数被步数
   减过，不会正好等于 WIN_SCORE。
"""

from __future__ import annotations

from ..game import DRAW

#: 赢棋的基准分。取一个远大于任何评估函数输出的数，
#: 这样"能赢"永远压过"局面看起来好"。
WIN_SCORE = 1_000_000

#: 一局棋最多能有多少手。分数缩水最多减掉这么多，所以只要
#: WIN_SCORE 减去它仍然远大于评估函数的量程，胜负分就不会和普通分混淆。
MAX_PLY = 1024

#: 超过这个值就认定是"某一方已经赢定了"的分数。
WIN_THRESHOLD = WIN_SCORE - MAX_PLY

#: 搜索窗口的两端。用具名常量而不是 float("inf")，
#: 是为了让所有分数都留在整数域里——整数比较快，而且不会出现 nan。
NEG_INF = -(WIN_SCORE * 2)
POS_INF = WIN_SCORE * 2


def terminal_score(terminal_value: int, ply: int) -> int:
    """把 WIN / DRAW / LOSS 换算成带步数缩水的分数。

    参数
    ----
    terminal_value
        `Position.terminal_value()` 的返回值，从轮到走棋的一方看。
    ply
        从**搜索起点**算起走了多少步。注意不是从开局算起——
        同一个局面在不同深度被搜到时，缩水量必须一致，否则置换表会存进
        互相矛盾的分数。
    """
    if terminal_value == DRAW:
        return 0
    return terminal_value * (WIN_SCORE - ply)


def is_decisive(score: int) -> bool:
    """这个分数是不是已经代表分出胜负了。"""
    return abs(score) >= WIN_THRESHOLD


def moves_to_end(score: int) -> int | None:
    """从一个胜负分里读出"还有几手结束"。不是胜负分就返回 None。"""
    if not is_decisive(score):
        return None
    return WIN_SCORE - abs(score)
