"""搜索过程的计数器。

搜索质量的每一句话都要有数字撑着，而"访问了多少个节点"是最基本的那一个：
它不受机器快慢、后台负载、CPU 频率影响，同样的算法在任何机器上跑出来
的节点数**必须完全一样**。所以它既是性能指标，也是一条正确性检查——
改了排序、加了剪枝之后节点数没变，说明改动根本没生效。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class SearchStats:
    """一次搜索的计数。"""

    #: 访问过的节点总数（含叶子和终局）
    nodes: int = 0
    #: 其中因为到达深度上限或终局而没有继续往下展开的
    leaves: int = 0
    #: beta 截断次数。只有 alpha-beta 及其衍生算法会累加。
    cutoffs: int = 0
    #: 每次截断发生时，它是本节点试过的第几个走法（从 0 起）。
    #: 这个分布是走法排序好不好的直接证据：排序完美时应该几乎全是 0。
    cutoff_move_index: dict[int, int] = field(default_factory=dict)
    #: 墙上时间，秒。会随机器和负载波动，只用于估吞吐量，不用于回归比对。
    elapsed_s: float = 0.0

    def record_cutoff(self, move_index: int) -> None:
        self.cutoffs += 1
        self.cutoff_move_index[move_index] = self.cutoff_move_index.get(move_index, 0) + 1

    @property
    def nodes_per_second(self) -> float:
        if self.elapsed_s <= 0:
            return float("nan")
        return self.nodes / self.elapsed_s

    @property
    def first_move_cutoff_rate(self) -> float:
        """截断里有多大比例发生在第一个走法上。走法排序质量的单一数字。"""
        if self.cutoffs == 0:
            return float("nan")
        return self.cutoff_move_index.get(0, 0) / self.cutoffs

    def summary(self) -> str:
        parts = [f"节点 {self.nodes:,}", f"叶子 {self.leaves:,}"]
        if self.cutoffs:
            parts.append(f"截断 {self.cutoffs:,}")
            parts.append(f"首着截断率 {self.first_move_cutoff_rate:.1%}")
        if self.elapsed_s > 0:
            parts.append(f"{self.elapsed_s:.3f}s")
            parts.append(f"{self.nodes_per_second:,.0f} nps")
        return "  ".join(parts)


class Timer:
    """上下文管理器：把一段搜索的墙上时间记进 SearchStats。"""

    __slots__ = ("stats", "_start")

    def __init__(self, stats: SearchStats) -> None:
        self.stats = stats
        self._start = 0.0

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stats.elapsed_s += time.perf_counter() - self._start
