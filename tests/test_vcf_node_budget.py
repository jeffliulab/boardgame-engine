"""算杀的**节点闸门** —— 一个不看钟、因此可复现的上限。

背景（S2 第 3 章造训练数据时踩到的）：给算杀设深度上限**不等于**给它设时间上限。
实测有一手棋的算杀只展开了 1,919 个节点，却烧掉 26 秒——每秒 73 个节点。
爆炸的不是节点数，是每个节点的单价（要重算邻域、再逐点试落子）。

所以「数深度」拦不住它，得「数工作量」。
"""

from __future__ import annotations

import time

import pytest

from boardgame.engines.mnk_classic import (
    ClassicGomokuEngine,
    find_vcf,
    neighbourhood,
)
from boardgame.games.mnk import from_stones
from boardgame.games.mnk.spec import BLACK, GOMOKU_15, WHITE
from boardgame.search.timeout import NodeLimitReached, SearchTimeout

SPEC = GOMOKU_15


def _has_vcf_position():
    """黑有连四：算杀必须一步就找到成五点。"""
    return from_stones(
        SPEC,
        black=[(7, 4), (7, 5), (7, 6), (7, 7)],
        white=[(1, 1), (2, 2), (3, 3)],
        side_to_move=BLACK,
        last_move=(7, 7),
    )


def _crowded_position():
    """就是那个真实的病态局面 —— 20 子、邻域 92 点、算杀不设限要跑 26 秒。

    来源：S2 第 3 章造数据时第 276 局第 20 手。⛔ 别把它换成手编的局面：
    手编的稀疏局面算杀一层就返回了，闸门根本触发不了，测试会假过。
    """
    return from_stones(
        SPEC,
        black=[
            (3, 1), (4, 1), (5, 4), (5, 7), (6, 9),
            (7, 8), (8, 6), (8, 7), (8, 8), (9, 8),
        ],
        white=[
            (2, 1), (3, 2), (4, 0), (4, 3), (4, 7),
            (5, 8), (6, 8), (6, 10), (8, 9), (9, 6),
        ],
        side_to_move=BLACK,
        last_move=(9, 6),
    )


def test_默认不设上限_行为和以前完全一样():
    """⛔ `vcf_nodes` 默认是 None。第 1、2 章的所有数字都是在这个默认下量的，
    这个测试钉住"加了参数没改默认行为"。"""
    engine = ClassicGomokuEngine(SPEC)
    assert engine.vcf_nodes is None
    assert engine.find_vcf(_has_vcf_position(), BLACK) is not None
    assert engine.vcf_node_limits == 0


def test_节点数被数出来了():
    """病态局面上算杀必须真的往下递归——这是后面几条测试成立的前提。"""
    engine = ClassicGomokuEngine(SPEC, vcf_nodes=30)
    engine.find_vcf(_crowded_position(), BLACK)
    assert engine.last_vcf_nodes == 30


def test_上限设到1就立刻放弃():
    """只给一个节点的额度，进第二个节点时就该停。"""
    engine = ClassicGomokuEngine(SPEC, vcf_nodes=1)
    assert engine.find_vcf(_crowded_position(), BLACK) is None
    assert engine.vcf_node_limits == 1
    # 撞的是节点闸门，不是时限闸门——两个要分得开
    assert engine.vcf_timeouts == 0


def test_上限够大时结果和不设限一致():
    """闸门只该在爆炸时起作用，正常局面上一个字都不许改。"""
    free = ClassicGomokuEngine(SPEC)
    expected = free.find_vcf(_has_vcf_position(), BLACK)

    capped = ClassicGomokuEngine(SPEC, vcf_nodes=1_000_000)
    assert capped.find_vcf(_has_vcf_position(), BLACK) == expected
    assert capped.vcf_node_limits == 0


def test_被掐断之后局面必须完好():
    """⛔ 这是最要紧的一条：异常穿过递归时，`make` 都配了 `finally: unmake` 吗？

    漏一个就会把局面停在半路上，而且**不报错**——之后所有搜索都在一个脏盘面上进行。
    """
    pos = _crowded_position()
    before = (pos.key(), pos.zobrist(), pos.ply, bytes(pos.cells))

    engine = ClassicGomokuEngine(SPEC, vcf_nodes=8)
    engine.find_vcf(pos, BLACK)
    assert engine.vcf_node_limits == 1  # 确实被掐断了，不是自然结束

    assert (pos.key(), pos.zobrist(), pos.ply, bytes(pos.cells)) == before


def test_时限被掐断之后局面也必须完好():
    """同上，换成时限闸门再验一遍——两条路径都要还原。"""
    pos = _crowded_position()
    before = (pos.key(), pos.zobrist(), pos.ply, bytes(pos.cells))

    engine = ClassicGomokuEngine(SPEC, vcf_nodes=200)
    engine.find_vcf(pos, BLACK, deadline=time.perf_counter() - 1.0)

    assert (pos.key(), pos.zobrist(), pos.ply, bytes(pos.cells)) == before
    assert engine.vcf_timeouts == 1


def test_节点闸门是超时异常的子类():
    """已有的 `except SearchTimeout` 必须照样接得住，不用改一行。"""
    assert issubclass(NodeLimitReached, SearchTimeout)


def test_下棋主入口不受影响():
    """`best_move` 用的是时限闸门；设了节点上限也不该让它选出非法走法。"""
    pos = _crowded_position()
    engine = ClassicGomokuEngine(SPEC, vcf_nodes=20, time_limit=1.0)
    move = engine.best_move(pos)
    assert move in pos.legal_moves()


@pytest.mark.parametrize("cap", [1, 2, 5, 50])
def test_不同上限下都不许崩也不许乱走(cap):
    pos = _crowded_position()
    engine = ClassicGomokuEngine(SPEC, vcf_nodes=cap)
    move = engine.find_vcf(pos, BLACK)
    assert move is None or move in neighbourhood(pos, engine.radius)


def test_模块级入口不受影响():
    """`find_vcf` 这个便捷入口没有节点上限参数，行为保持原样。"""
    assert find_vcf(_has_vcf_position(), BLACK) is not None
