"""S2 的**基准对手**：整个五子棋系列一切胜率都是对它量出来的。

⛔ 这里的两个数字是**冻结的**。S2 第 1 章用它、第 2 章用它、第 3 章拿它当老师、
后面每一章都拿它当标尺——任何一处改了档位，前面所有胜率就都不可比了。
要改必须改在这一个地方，并且把受影响的章节全部重跑。

为什么单独开一个文件：这个配置原本抄在跑分脚本里，第 3 章要造训练数据时又抄了一遍，
两处一旦漂移就会出现"网络模仿的引擎"和"网络对打的引擎"不是同一个东西，
而且**不会报错**——只会让结论悄悄失去意义。
"""

from __future__ import annotations

from typing import Any

from .legacy_gomoku import LEGACY_SPEC

#: 基准对手的搜索深度上限。
BASELINE_DEPTH = 4

#: 基准对手每手的时间上限（秒）。**这是实战口径**：迭代加深按墙上时间停，
#: 所以它不可复现（见 `arena.parallel` 里那段说明）。
BASELINE_TIME = 1.0


def make_baseline(spec: Any = LEGACY_SPEC):
    """造一个基准对手引擎侧的对局者。"""
    from ..engines.mnk_classic import ClassicGomokuPlayer

    return ClassicGomokuPlayer(spec, depth=BASELINE_DEPTH, time_limit=BASELINE_TIME)


class BaselineFactory:
    """可 pickle 的工厂，给并行对打和并行造数据用。"""

    __slots__ = ("spec",)

    def __init__(self, spec: Any = LEGACY_SPEC) -> None:
        self.spec = spec

    def __call__(self, seed: int | None = None):
        return make_baseline(self.spec)

    @property
    def label(self) -> str:
        return f"传统引擎 depth{BASELINE_DEPTH}/{BASELINE_TIME}s"


__all__ = ["BASELINE_DEPTH", "BASELINE_TIME", "BaselineFactory", "make_baseline"]
