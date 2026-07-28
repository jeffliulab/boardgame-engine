"""几个**真实价值已知**的五子棋局面 —— 用来考「估值」这件事本身。

S2 第 2 章拿它们考随机模拟，第 3 章拿它们考价值头，
往后每一版估值都会在同一批局面上留一行。⛔ 所以这批局面**只增不改**：
改了旧数字就没法比了。

「真实价值已知」是指不用搜索、靠棋理就能断言的：
盘上有活四且轮到自己走，那就是赢定了，没有别的可能。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..games.mnk import MnkPosition, from_stones
from ..games.mnk.spec import BLACK, WHITE, MnkSpec

#: 摆在棋盘正中那一行，避开边界效应。
_ROW = 7


@dataclass(frozen=True)
class KnownCase:
    """一个已知答案的局面。"""

    name: str
    position: MnkPosition
    #: 从谁的角度问「赢面多大」
    player: int
    #: 真实价值的说法（人话）
    truth: str
    #: 真实价值折算成 0~1 的胜率；`None` 表示只能定性（比如「大优」）
    target: float | None


def known_cases(spec: MnkSpec) -> list[KnownCase]:
    """返回考卷。`spec` 决定棋盘大小，正中那一行的位置随之变化。"""
    row = spec.rows // 2
    col = spec.cols // 2

    def line(start: int, length: int) -> list[tuple[int, int]]:
        return [(row, start + offset) for offset in range(length)]

    return [
        KnownCase(
            name="黑活四，轮到黑",
            position=from_stones(
                spec, black=line(col - 3, 4), side_to_move=BLACK, last_move=(row, col)
            ),
            player=BLACK,
            truth="必胜 100%",
            target=1.0,
        ),
        KnownCase(
            name="黑活三，轮到黑",
            position=from_stones(
                spec, black=line(col - 2, 3), side_to_move=BLACK, last_move=(row, col)
            ),
            player=BLACK,
            truth="大优",
            target=None,
        ),
        KnownCase(
            name="盘上只有一子",
            position=from_stones(
                spec, black=[(row, col)], side_to_move=WHITE, last_move=(row, col)
            ),
            player=BLACK,
            truth="约略均势",
            target=None,
        ),
        KnownCase(
            name="白活四，轮到黑",
            position=from_stones(
                spec, white=line(col - 3, 4), side_to_move=BLACK, last_move=(row, col)
            ),
            player=BLACK,
            truth="必败 0%",
            target=0.0,
        ),
    ]


__all__ = ["KnownCase", "known_cases"]
