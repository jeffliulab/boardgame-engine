"""局面对象的验收：落子—悔棋必须**完全**可逆，哈希必须和从头算的一致。

为什么这一条是死线：搜索每秒进出几万个局面，全靠 `make` / `unmake` 原路返回。
一旦有一个字段没还原干净（棋盘、轮次、哈希、赢家任一），错误不会立刻报出来，
而是让搜索在一棵**被污染的树**上继续算，算出一堆看起来正常的假分数。
这类 bug 不报错，只让结论全是假的——所以必须用穷举和随机往返把它堵死。
"""

from __future__ import annotations

import random

import pytest

from boardgame.games.mnk import (
    BLACK,
    EMPTY,
    FIRST_PLAYER,
    MnkPosition,
    MnkSpec,
    TIC_TAC_TOE,
    ZobristTable,
    table_for,
)

ROUND_TRIP_SPECS = [
    TIC_TAC_TOE,
    MnkSpec(5, 5, 4),
    MnkSpec(9, 9, 5, name="五子棋 9×9"),
    MnkSpec(15, 15, 5, name="五子棋 15×15"),
]


@pytest.mark.parametrize("spec", ROUND_TRIP_SPECS, ids=lambda s: s.label())
def test_random_walk_round_trip(spec: MnkSpec) -> None:
    """随机走一万步再全部撤销，棋盘、轮次、哈希、赢家必须逐位复原。

    走法从 `legal_moves()` 里随机取，走到终局就退回来继续，
    这样覆盖到的局面形态比人工构造的多得多。
    """
    rng = random.Random(20260727)
    pos = MnkPosition(spec)
    snapshots: list[tuple[bytes, int, int, int]] = []

    steps = 10_000
    for _ in range(steps):
        moves = pos.legal_moves()
        if not moves:
            # 终局或下满了，退回一步再继续
            pos.unmake()
            snapshots.pop()
            continue
        snapshots.append((bytes(pos.cells), pos.side_to_move, pos.zobrist(), pos.winner))
        pos.make(rng.choice(moves))

    # 一路撤回起点，每一步都要和当初的快照逐位相同
    while snapshots:
        pos.unmake()
        cells, side, zob, winner = snapshots.pop()
        assert bytes(pos.cells) == cells
        assert pos.side_to_move == side
        assert pos.zobrist() == zob
        assert pos.winner == winner

    assert pos.ply == 0
    assert pos.side_to_move == FIRST_PLAYER
    assert pos.zobrist() == 0
    assert set(pos.cells) == {EMPTY}


@pytest.mark.parametrize("spec", ROUND_TRIP_SPECS, ids=lambda s: s.label())
def test_incremental_hash_equals_recomputed_hash(spec: MnkSpec) -> None:
    """增量维护的哈希，必须一直等于从棋盘现状从头算出来的哈希。

    增量哈希是搜索性能的关键，也是最容易写漏一次异或的地方——
    漏了以后置换表会把两个不同局面当成同一个，产生"看起来合理的错着"。
    """
    rng = random.Random(11)
    pos = MnkPosition(spec)
    for _ in range(2_000):
        moves = pos.legal_moves()
        if not moves:
            pos.unmake()
            continue
        pos.make(rng.choice(moves))
        assert pos.zobrist() == pos.rebuild_hash()


def test_empty_board_hash_is_zero() -> None:
    """空盘、黑先的哈希约定为 0：所有异或都还没发生。"""
    assert MnkPosition(TIC_TAC_TOE).zobrist() == 0


def test_same_position_different_move_order_has_same_hash() -> None:
    """同一个局面，不管走法顺序如何，哈希必须一样——这正是置换表能省事的原因。"""
    a = MnkPosition(TIC_TAC_TOE)
    for square in (0, 4, 8, 2):
        a.make(square)
    b = MnkPosition(TIC_TAC_TOE)
    for square in (8, 2, 0, 4):
        b.make(square)
    assert bytes(a.cells) == bytes(b.cells)
    assert a.side_to_move == b.side_to_move
    assert a.zobrist() == b.zobrist()
    assert a.key() == b.key()


def test_side_to_move_is_part_of_the_hash() -> None:
    """轮到谁走必须进哈希。否则"同样的子力、轮次不同"会被当成同一个局面。"""
    table = table_for(TIC_TAC_TOE.squares)
    pos = MnkPosition(TIC_TAC_TOE, zobrist_table=table)
    pos.make(0)
    hash_after_one = pos.zobrist()
    # 手工把同样的一个子摆上去，但假装还是黑走
    assert hash_after_one == table.piece_key(0, BLACK) ^ table.side_key
    assert table.side_key != 0


def test_copy_is_independent() -> None:
    """拷贝出来的局面必须和原件互不影响（对战裁判和自对弈依赖这一点）。"""
    original = MnkPosition(TIC_TAC_TOE)
    original.make(4)
    clone = original.copy()
    clone.make(0)
    assert original.ply == 1
    assert clone.ply == 2
    assert original.cells[0] == EMPTY
    assert original.zobrist() != clone.zobrist()


def test_unmake_on_empty_board_raises() -> None:
    with pytest.raises(ValueError):
        MnkPosition(TIC_TAC_TOE).unmake()


def test_zobrist_table_is_reused_for_same_size() -> None:
    """同尺寸共用一张表：建表要摇几万个随机数，不该每开一局重来。"""
    assert table_for(225) is table_for(225)
    assert table_for(225) is not table_for(81)


def test_zobrist_is_deterministic_across_processes() -> None:
    """固定种子 → 固定随机数表。所有可复现的实测数字都靠这一条。"""
    first = ZobristTable(squares=9, seed=20260727)
    second = ZobristTable(squares=9, seed=20260727)
    assert first.piece_keys == second.piece_keys
    assert first.side_key == second.side_key

    different = ZobristTable(squares=9, seed=1)
    assert different.piece_keys != first.piece_keys
