"""置换表 —— 算过的局面别重算。

同一个局面可以由很多条不同的走法顺序到达（井字棋里 5,478 个局面撑起了
549,946 个博弈树节点，平均每个局面被重复走到 100 次）。把算过的结果记下来，
下次撞见直接查，是搜索里性价比最高的一项优化。

## 表里存什么

不能只存一个分数。alpha-beta 在窗口收窄时返回的可能只是一个**界**，
所以每条记录必须带上"这个分数是精确值、还是上界、还是下界"：

    EXACT  —— 精确值。搜索时窗口全开，或者最好的走法落在窗口内。
    LOWER  —— 下界。发生了 beta 截断，真实值至少这么大（可能更大）。
    UPPER  —— 上界。所有走法都没超过 alpha，真实值至多这么大。

把这三种混为一谈是这个领域最经典的 bug，症状是"看起来能用，但偶尔下出莫名其妙的
坏棋"。所以本章的硬验收是：**开表和不开表，搜索结果必须逐位相同**。

## 索引和校验键为什么必须分开取

表的大小是固定的（比如 2^20 条），所以要用哈希的一部分来选槽。
自然的做法是取**低位**当槽号。但两个不同的局面完全可能落到同一个槽里，
所以还必须再存一份**校验键**，命中时先核对是不是同一个局面。

⭐ 校验键必须取自**高位**，不能也用低位。依据是 S1 第 1 章的实测：
Zobrist 是异或线性的，它的低位截断根本不服从生日模型，碰撞是成团出现的、
而且随种子剧烈波动（16 位下实测/理论从 0.46 跳到 3.38），
而同一批局面用非线性哈希做对照就稳稳贴合模型。
低位既选槽又当校验，等于把两次判断押在同一批可疑的比特上。

本模块提供 `verify=False` 开关，专门用来**把校验键关掉、量一量到底会错多少**——
不是为了实用，是为了让"必须要有校验键"这句话有数字撑着。

## 胜负分必须按步数换算

分数里的胜负项是 ±(WIN_SCORE − 距搜索起点的步数)。同一个局面在搜索树的不同深度
被查到时，"距起点的步数"是不一样的，所以存进表之前要换算成**距本局面的步数**，
取出来时再换算回去。少了这一步，引擎会报出错误的杀棋步数，并可能在杀棋线上绕圈。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

from .scores import WIN_SCORE, WIN_THRESHOLD


class Bound(IntEnum):
    """记录里这个分数是什么性质。"""

    EXACT = 0
    LOWER = 1  # 真实值 ≥ 记录值（发生过 beta 截断）
    UPPER = 2  # 真实值 ≤ 记录值（所有走法都没抬高 alpha）


#: 校验键取哈希的高多少位。32 位下两个不同局面的校验键相同的概率约 2⁻³²，
#: 在本项目的规模下等于不会发生；实战引擎通常用 16~32 位来省内存。
VERIFICATION_BITS = 32


@dataclass
class TTStats:
    """置换表的运行统计。命中率是它值不值得的直接证据。"""

    probes: int = 0
    #: 槽是空的
    misses: int = 0
    #: 槽里有东西，校验键也对上了
    key_hits: int = 0
    #: 校验键对上了，但记录的深度不够用，只能重算
    shallow: int = 0
    #: 命中且可用
    useful: int = 0
    #: 槽里有东西但校验键对不上 —— 两个不同局面撞到同一个槽
    index_collisions: int = 0
    stores: int = 0
    #: 存进去时挤掉了另一个局面的记录
    replacements: int = 0

    @property
    def hit_rate(self) -> float:
        if self.probes == 0:
            return float("nan")
        return self.useful / self.probes

    @property
    def collision_rate(self) -> float:
        if self.probes == 0:
            return float("nan")
        return self.index_collisions / self.probes

    def summary(self) -> str:
        return (
            f"查表 {self.probes:,}  可用命中 {self.useful:,}（{self.hit_rate:.1%}）  "
            f"深度不够 {self.shallow:,}  槽位撞车 {self.index_collisions:,}"
            f"（{self.collision_rate:.1%}）  写入 {self.stores:,}  挤掉 {self.replacements:,}"
        )


def score_into_table(score: int, ply: int) -> int:
    """存表前：把"距搜索起点几步"的胜负分换算成"距本局面几步"。"""
    if score >= WIN_THRESHOLD:
        return score + ply
    if score <= -WIN_THRESHOLD:
        return score - ply
    return score


def score_out_of_table(score: int, ply: int) -> int:
    """取表后：换算回"距搜索起点几步"。"""
    if score >= WIN_THRESHOLD:
        return score - ply
    if score <= -WIN_THRESHOLD:
        return score + ply
    return score


class TranspositionTable:
    """定长的置换表，槽号取哈希低位、校验键取哈希高位。

    参数
    ----
    size_bits
        表有 2^size_bits 条。定长而不是无限增长的字典，是因为实战中局面数远超内存，
        表必然要溢出——从第一天就按"会溢出"来设计，后面才不用重写。
    verify
        是否核对校验键。⛔ 实战永远是 True。设成 False 只用于做那个
        "不校验会错多少"的对照实验。
    """

    __slots__ = ("size_bits", "mask", "verify", "keys", "depths", "values", "bounds", "moves", "stats")

    def __init__(self, size_bits: int = 20, verify: bool = True) -> None:
        if not 1 <= size_bits <= 30:
            raise ValueError(f"size_bits 取值要在 1~30 之间，收到 {size_bits}")
        self.size_bits = size_bits
        size = 1 << size_bits
        self.mask = size - 1
        self.verify = verify
        # 平行数组而不是对象数组：Python 里少一层对象开销，且清表只要重填三个列表
        self.keys: list[int] = [-1] * size  # -1 = 空槽（校验键非负）
        self.depths: list[int] = [0] * size
        self.values: list[int] = [0] * size
        self.bounds: list[int] = [Bound.EXACT] * size
        self.moves: list[object] = [None] * size
        self.stats = TTStats()

    @property
    def size(self) -> int:
        return len(self.keys)

    def clear(self) -> None:
        size = self.size
        self.keys = [-1] * size
        self.depths = [0] * size
        self.values = [0] * size
        self.bounds = [Bound.EXACT] * size
        self.moves = [None] * size
        self.stats = TTStats()

    def _slot(self, zobrist: int) -> int:
        """槽号取哈希的**低位**。"""
        return zobrist & self.mask

    def _verification(self, zobrist: int) -> int:
        """校验键取哈希的**高位**——理由见模块头。"""
        if not self.verify:
            return 0
        return zobrist >> (64 - VERIFICATION_BITS)

    def probe(
        self, zobrist: int, depth: int, alpha: int, beta: int, ply: int
    ) -> tuple[int | None, object]:
        """查表。

        返回 `(可直接用的分数 或 None, 表里记的最佳走法 或 None)`。

        分数为 None 时走法仍然可能有用——即使记录的深度不够、分数不能直接用，
        "上次搜这个局面时哪一手最好"依然是极好的走法排序线索。
        这一条本身就能大幅提高剪枝效率。
        """
        stats = self.stats
        stats.probes += 1
        slot = self._slot(zobrist)
        stored_key = self.keys[slot]
        if stored_key == -1:
            stats.misses += 1
            return None, None
        if stored_key != self._verification(zobrist):
            # 两个不同的局面落到了同一个槽。校验键把它挡住了。
            stats.index_collisions += 1
            return None, None

        stats.key_hits += 1
        move = self.moves[slot]
        if self.depths[slot] < depth:
            stats.shallow += 1
            return None, move

        value = score_out_of_table(self.values[slot], ply)
        bound = self.bounds[slot]
        if bound == Bound.EXACT:
            stats.useful += 1
            return value, move
        if bound == Bound.LOWER and value >= beta:
            stats.useful += 1
            return value, move
        if bound == Bound.UPPER and value <= alpha:
            stats.useful += 1
            return value, move
        # 记录有效但界不够强，落不进当前窗口——只能拿走法当排序线索
        return None, move

    def store(
        self, zobrist: int, depth: int, value: int, bound: Bound, move: object, ply: int
    ) -> None:
        """写表。替换策略：**深度优先** —— 只有新记录搜得不比旧的浅时才覆盖。

        深的记录更贵、复用价值更高。更精细的策略（分桶、按年龄淘汰）留到 S3。
        """
        slot = self._slot(zobrist)
        key = self._verification(zobrist)
        stored_key = self.keys[slot]
        if stored_key != -1:
            same_position = stored_key == key
            if same_position and self.depths[slot] > depth:
                return  # 已有更深的记录，别用浅的覆盖
            if not same_position:
                if self.depths[slot] > depth:
                    return
                self.stats.replacements += 1

        self.stats.stores += 1
        self.keys[slot] = key
        self.depths[slot] = depth
        self.values[slot] = score_into_table(value, ply)
        self.bounds[slot] = bound
        self.moves[slot] = move

    def occupancy(self) -> float:
        """表里有多少比例的槽被占了。接近 1 说明表太小，该加大了。"""
        used = sum(1 for key in self.keys if key != -1)
        return used / self.size


def clamp_mate_score(score: int) -> int:
    """把分数夹回合法范围。防止存取换算把胜负分推出量程。"""
    return max(-WIN_SCORE, min(WIN_SCORE, score))
