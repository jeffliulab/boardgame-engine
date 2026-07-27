"""Zobrist 哈希 —— 给每个局面算一个几乎唯一的数字指纹。

做法很简单：开局前给「每个格子 × 每种棋子」各摇一个随机的 64 位数存起来。
局面的指纹就是盘上所有子对应的那些随机数**异或**在一起，再按轮到谁走
异或一个额外的数。

它值钱的地方在于**增量**：落一个子只要异或一次、悔一步再异或同一个数就还原了，
不用重新扫整个棋盘。搜索每秒进出几万个局面，这个差别是数量级的。

为什么异或能行：随机数异或起来近似均匀分布，两个不同局面撞到同一个指纹的概率
大约是 局面数² / 2^64。S1 第 1 章的碰撞率实测就是在验这个估计。
"""

from __future__ import annotations

import random

#: Zobrist 随机数的位宽。64 位是行业惯例：置换表的键就这么长。
ZOBRIST_BITS = 64

#: 固定随机种子。
#: 固定它不是偷懒——哈希碰撞率的实测数字、置换表命中率、以及所有回归测试
#: 都必须可复现，随机种子一变这些数字就对不上了。
ZOBRIST_SEED = 20260727


class ZobristTable:
    """一张对应固定格子数的 Zobrist 随机数表。

    表和棋盘尺寸绑定（格子数），和 k、和规则无关，所以同尺寸的不同玩法可以共用。
    """

    __slots__ = ("squares", "players", "piece_keys", "side_key")

    def __init__(self, squares: int, players: int = 2, seed: int = ZOBRIST_SEED) -> None:
        if squares < 1:
            raise ValueError(f"格子数必须为正：{squares}")
        if players < 1:
            raise ValueError(f"棋子种类数必须为正：{players}")
        rng = random.Random(seed)
        self.squares = squares
        self.players = players
        #: piece_keys[格子编号][棋子编号-1] —— 棋子编号从 1 起（0 留给空格）
        self.piece_keys: tuple[tuple[int, ...], ...] = tuple(
            tuple(rng.getrandbits(ZOBRIST_BITS) for _ in range(players))
            for _ in range(squares)
        )
        #: 轮次键：每走一步异或一次，让指纹里带上"现在轮到谁"
        self.side_key: int = rng.getrandbits(ZOBRIST_BITS)

    def piece_key(self, square: int, player: int) -> int:
        """某个格子上放着某种棋子对应的随机数。player 从 1 起。"""
        return self.piece_keys[square][player - 1]


# 同尺寸的表只建一次：建表要摇几百到几万个随机数，没必要每开一局重来。
_TABLE_CACHE: dict[tuple[int, int, int], ZobristTable] = {}


def table_for(squares: int, players: int = 2, seed: int = ZOBRIST_SEED) -> ZobristTable:
    """取一张（必要时新建并缓存）指定规格的 Zobrist 表。"""
    key = (squares, players, seed)
    cached = _TABLE_CACHE.get(key)
    if cached is None:
        cached = ZobristTable(squares, players, seed)
        _TABLE_CACHE[key] = cached
    return cached
