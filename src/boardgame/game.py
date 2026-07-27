"""棋类通用接口 —— 搜索、裁判、训练循环都只依赖这里定义的协议。

两条贯穿全项目的设计约定（S1 第 1 章讲透，之后所有游戏照办）：

1. **落子—递归—悔棋，不复制棋盘。**
   搜索每秒要进出几万个局面。复制一份 15×15 的棋盘比异或两个整数贵几个数量级，
   所以局面对象是可变的：`make()` 往前走一步，`unmake()` 撤回来，走到哪儿都能原路返回。

2. **所有和胜负有关的取值，都从「当前轮到走棋的一方」看。**
   这样 negamax 每层取一次负号就够了，代码里不用到处判断"我现在是黑还是白"。
   赢是 +1、和是 0、输是 -1，具体分数由搜索层去缩放。
"""

from __future__ import annotations

from typing import Protocol, Sequence, TypeVar

# ---- 从「轮到走棋的一方」看的三种结局 --------------------------------------
# 只有这三个值，别的都由搜索层在它们基础上算（比如按步数缩放，让快赢的分更高）。
WIN = 1
DRAW = 0
LOSS = -1

MoveT = TypeVar("MoveT")


class Position(Protocol[MoveT]):
    """一个可搜索的棋类局面。

    实现方只需保证：从任意局面出发做若干次 `make`，再做同样次数的 `unmake`，
    棋盘、轮次、哈希三样东西都必须逐位回到原样。S1 第 1 章的往返一致性测试
    就是在验这一条——它一旦破了，上面所有的搜索结果都是假的。
    """

    @property
    def side_to_move(self) -> int:
        """轮到谁走。取值由具体游戏定义（m,n,k 里是 BLACK / WHITE）。"""

    @property
    def ply(self) -> int:
        """从开局起已经走了多少步。搜索用它来算"几步之内将死"。"""

    def legal_moves(self) -> Sequence[MoveT]:
        """当前局面的全部合法走法。

        ⛔ 这里只管「规则允许」，不管「值不值得走」。
        像五子棋的邻域裁剪那种"只看已有棋子附近"的取舍属于引擎的判断，
        写在引擎里，不许混进规则层——否则规则层就没法被穷举验证了。
        """

    def make(self, move: MoveT) -> None:
        """走一步。必须同时增量维护 zobrist 哈希。"""

    def unmake(self) -> None:
        """撤回最近一步。"""

    def is_terminal(self) -> bool:
        """这局是不是已经结束了（分出胜负，或者无子可下）。"""

    def terminal_value(self) -> int:
        """终局分数，从当前轮到走棋的一方看，取 WIN / DRAW / LOSS 之一。

        只在 `is_terminal()` 为真时有意义。
        """

    def zobrist(self) -> int:
        """局面的数字指纹。同一个局面必须给同一个数，且随 make/unmake 增量更新。"""
