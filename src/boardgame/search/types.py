"""搜索层的可插拔接口。

搜索本身不认识任何一个具体的游戏。它只要三样东西：
一个符合 `Position` 协议的局面、一个可选的评估函数、一个可选的走法排序器。
换游戏就换局面，换强弱就换评估，换剪枝效率就换排序——彼此不互相污染。
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

#: 评估函数：给一个非终局的局面打分，**从轮到走棋的一方看**，单位随游戏定。
#: 返回 0 表示"没有评估函数"时的中立值。
Evaluator = Callable[[Any], int]

#: 走法排序器：拿到一个局面和它的全部合法走法，返回重新排过序的走法。
#: 第三个参数是当前深度（从搜索起点算的步数），有些排序策略要用到它。
#: ⛔ 排序器只许改顺序，不许增删走法——删走法那叫剪枝，是搜索的事，不是排序的事。
MoveOrder = Callable[[Any, Sequence[Any], int], Sequence[Any]]
