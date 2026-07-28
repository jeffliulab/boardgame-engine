"""m,n,k 棋类家族：井字棋 (3,3,3) 和五子棋 (15,15,5) 是同一套代码的两组参数。"""

from .position import MnkPosition, from_stones, wins_at
from .spec import (
    BLACK,
    DIRECTIONS,
    EMPTY,
    FIRST_PLAYER,
    GOMOKU_9,
    GOMOKU_15,
    TIC_TAC_TOE,
    WHITE,
    MnkSpec,
    opponent,
)
from .zobrist import ZOBRIST_SEED, ZobristTable, table_for

__all__ = [
    "BLACK",
    "DIRECTIONS",
    "EMPTY",
    "FIRST_PLAYER",
    "GOMOKU_9",
    "GOMOKU_15",
    "MnkPosition",
    "MnkSpec",
    "from_stones",
    "wins_at",
    "TIC_TAC_TOE",
    "WHITE",
    "ZOBRIST_SEED",
    "ZobristTable",
    "opponent",
    "table_for",
]
