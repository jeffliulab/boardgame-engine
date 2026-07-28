"""MCTS 的验收：**模拟次数给足，必须收敛到不改变博弈结果的走法**。

随机算法没法像 alpha-beta 那样逐位对答案，但在能算穷的游戏上它有一个同样干净的
判据：拿精确解表当裁判，看它选的那一手会不会把赢的局面下成和、把和的局面下成输。

⭐ 一条必须写清楚的实测结论：**MCTS 保住结果，但不保证最快**。
原味 MCTS 的胜负信号只有 −1 / 0 / +1，里面**不带"几步之内"的信息**，
所以它赢的时候未必挑最快的赢法，输定了的时候也不会刻意拖延。
实测（井字棋，3,000 次模拟，400 个局面）：

    局面类型      与含步数的最优走法一致    博弈结果不变
    和棋                  100.0%            100.0%
    我方必败               98.4%            100.0%
    我方必胜               96.7%            100.0%

所以验收断言写的是"结果不变"，不是"和精确解表逐字相同"——
后者会把一个正确实现判成失败。
"""

from __future__ import annotations

import random

import pytest

from boardgame.games.mnk import BLACK, TIC_TAC_TOE, MnkPosition
from boardgame.search.mcts import MCTS, Node
from boardgame.search.ordering import ExactOracle


def _sign(value: int) -> int:
    return (value > 0) - (value < 0)


@pytest.fixture(scope="module")
def oracle() -> ExactOracle:
    oracle = ExactOracle()
    oracle.value(MnkPosition(TIC_TAC_TOE))
    return oracle


@pytest.fixture(scope="module")
def non_terminal_positions() -> list[list[int]]:
    """全部非终局可达局面，每个用一条走法序列表示。"""
    pos = MnkPosition(TIC_TAC_TOE)
    seen: set[tuple[bytes, int]] = set()
    out: list[list[int]] = []

    def walk() -> None:
        key = pos.key()
        if key in seen:
            return
        seen.add(key)
        if pos.is_terminal():
            return
        out.append(list(pos.history))
        for move in pos.legal_moves():
            pos.make(move)
            walk()
            pos.unmake()

    walk()
    return out


def _position(moves: list[int]) -> MnkPosition:
    pos = MnkPosition(TIC_TAC_TOE)
    for move in moves:
        pos.make(move)
    return pos


def _outcome_preserved(engine: MCTS, pos: MnkPosition, oracle: ExactOracle) -> bool:
    """MCTS 选的这一手，有没有把博弈结果下坏。"""
    scored = oracle.move_values(pos)
    best_sign = _sign(scored[0][1])
    acceptable = {move for move, value in scored if _sign(value) == best_sign}
    return engine.search(pos) in acceptable


# ---- 1. 硬验收 ---------------------------------------------------------------


def test_mcts_never_ruins_the_game_theoretic_outcome(
    non_terminal_positions: list[list[int]], oracle: ExactOracle
) -> None:
    """⭐ 抽 150 个局面，3,000 次模拟，**一个都不许把结果下坏**。

    ⚠️ 3,000 这个数字是实测出来的，不是随手写的：1,000 次时仍有个别局面下不对
    （见下面 `test_a_position_that_needs_thousands_of_simulations`）。
    """
    rng = random.Random(0)
    sample = non_terminal_positions[:]
    rng.shuffle(sample)
    sample = sample[:150]

    engine = MCTS(simulations=3_000, seed=1)
    failures = [
        moves for moves in sample if not _outcome_preserved(engine, _position(moves), oracle)
    ]
    assert failures == [], f"{len(failures)} 个局面上 MCTS 把博弈结果下坏了，例：{failures[:3]}"


def test_a_position_that_needs_thousands_of_simulations(oracle: ExactOracle) -> None:
    """⭐ 一个把 MCTS 的软肋暴露得很干净的局面。

        . . .
        O . X
        . X .

    轮到 O。精确解表说：**只有走 2 和走 8 能守和，其余全输——包括中心点 4**。

    实测（8 个种子）：
        200 次模拟   → 大多选 0 或 6，输
        1,000 次模拟 → 大多选 6，仍然输
        3,000 次模拟 → 8 个种子全部选 8，对
        10,000 次    → 同上

    为什么这么难：1,000 次模拟时六个走法的访问次数几乎是平的
    （223 / 213 / 197 / 131 / 131 / 105），价值也全挤在 −0.30 到 −0.52 之间。
    原因是**随机模拟的信号太弱**——从一个已经输定的局面随便乱下，
    照样能赢下不少盘，于是"输定了"和"能守和"在统计上分不开。

    这正是 S2 第 2 章「纯 MCTS 撞墙」要讲的东西，也是为什么后面非要接一个
    价值网络不可：把"随便乱下的胜率"换成"学出来的局面判断"。
    """
    pos = _position([5, 3, 7])
    scored = dict(oracle.move_values(pos))
    drawing = {move for move, value in scored.items() if value == 0}
    assert drawing == {2, 8}, "这个局面的性质变了，测试的前提得重写"
    assert scored[4] < 0, "中心点在这个局面里是输棋——这正是它反直觉的地方"

    weak = [MCTS(simulations=1_000, seed=seed).search(pos) for seed in range(8)]
    strong = [MCTS(simulations=3_000, seed=seed).search(pos) for seed in range(8)]
    assert not all(move in drawing for move in weak), "1,000 次模拟居然全对了，请重新校准这条实测"
    assert all(move in drawing for move in strong), f"3,000 次模拟仍然下错：{strong}"


@pytest.mark.slow
def test_mcts_preserves_the_outcome_on_a_large_sample(
    non_terminal_positions: list[list[int]], oracle: ExactOracle
) -> None:
    """全量一点的版本：400 个局面 × 3,000 次模拟。"""
    rng = random.Random(0)
    sample = non_terminal_positions[:]
    rng.shuffle(sample)
    sample = sample[:400]

    engine = MCTS(simulations=3_000, seed=1)
    failures = sum(
        0 if _outcome_preserved(engine, _position(moves), oracle) else 1 for moves in sample
    )
    assert failures == 0


def test_agreement_improves_with_more_simulations(
    non_terminal_positions: list[list[int]], oracle: ExactOracle
) -> None:
    """"想得越久越准"必须是量得出来的。

    实测（100 个局面）：10 次模拟约 79%、200 次约 96%、800 次约 97%
    （这里比的是含步数的严格一致，所以到不了 100%——原因见模块头）。
    """
    rng = random.Random(0)
    sample = non_terminal_positions[:]
    rng.shuffle(sample)
    sample = sample[:100]

    def strict_agreement(simulations: int) -> float:
        engine = MCTS(simulations=simulations, seed=1)
        hits = 0
        for moves in sample:
            pos = _position(moves)
            scored = oracle.move_values(pos)
            best = scored[0][1]
            optimal = {move for move, value in scored if value == best}
            if engine.search(pos) in optimal:
                hits += 1
        return hits / len(sample)

    few = strict_agreement(10)
    many = strict_agreement(400)
    assert few < many, f"模拟次数从 10 加到 400，一致率反而没涨（{few:.1%} → {many:.1%}）"
    assert many > 0.90


# ---- 2. 战术上的基本盘 -------------------------------------------------------


def test_mcts_takes_an_immediate_win() -> None:
    """一步就能赢的时候必须赢。连这个都做不到就别谈别的了。"""
    pos = MnkPosition(TIC_TAC_TOE)
    # X:0 O:3 X:1 O:4 —— 轮到 X，下 2 立刻连成第一行
    for square in (0, 3, 1, 4):
        pos.make(square)
    assert pos.side_to_move == BLACK
    assert MCTS(simulations=500, seed=1).search(pos) == 2


def test_mcts_blocks_an_immediate_loss() -> None:
    """对手一步就要赢的时候必须挡。

    这一条同时是**符号约定的照妖镜**：回传时少取一次负号的话，
    搜索会一路挑对自己最差的走法，这里就会不挡反而自杀。
    """
    pos = MnkPosition(TIC_TAC_TOE)
    # X:0 O:3 X:8 O:4 —— 轮到 X，O 已有 3、4，下一手 5 就赢，必须挡 5
    for square in (0, 3, 8, 4):
        pos.make(square)
    assert MCTS(simulations=800, seed=1).search(pos) == 5


def test_mcts_does_not_walk_into_a_loss_from_the_start() -> None:
    """井字棋开局是和棋，MCTS 选的第一手必须仍然是和棋（九个点都是）。"""
    pos = MnkPosition(TIC_TAC_TOE)
    oracle = ExactOracle()
    move = MCTS(simulations=1_000, seed=3).search(pos)
    pos.make(move)
    # 走完之后从对手视角看仍然是 0（和棋）
    assert oracle.value(pos) == 0


# ---- 3. 可复现与统计口径 -----------------------------------------------------


def test_same_seed_gives_the_same_move() -> None:
    """随机算法也必须可复现，否则任何改动都没法验证。"""
    pos = MnkPosition(TIC_TAC_TOE)
    first = MCTS(simulations=300, seed=7).search(pos)
    second = MCTS(simulations=300, seed=7).search(pos)
    assert first == second


def test_reset_rewinds_the_random_stream() -> None:
    pos = MnkPosition(TIC_TAC_TOE)
    engine = MCTS(simulations=300, seed=7)
    first = engine.search(pos)
    engine.reset()
    assert engine.search(pos) == first


def test_search_restores_the_position() -> None:
    """搜索期间会反复 make/unmake，结束时必须原样还原。"""
    pos = MnkPosition(TIC_TAC_TOE)
    pos.make(4)
    before = (bytes(pos.cells), pos.side_to_move, pos.zobrist(), pos.ply)
    MCTS(simulations=500, seed=1).search(pos)
    assert (bytes(pos.cells), pos.side_to_move, pos.zobrist(), pos.ply) == before


def test_visit_counts_add_up_to_the_simulation_budget() -> None:
    """根节点各走法的访问次数加起来必须等于模拟次数。对不上说明有模拟走丢了。"""
    pos = MnkPosition(TIC_TAC_TOE)
    engine = MCTS(simulations=500, seed=2)
    engine.search(pos)
    assert sum(engine.last_stats.root_visits.values()) == 500


def test_root_values_are_from_the_root_players_point_of_view() -> None:
    """根节点每个走法的价值必须是"对我方好不好"，不是"对对手好不好"。

    符号搞反的话，这里会看到"一步就赢的那一手价值是 −1"。
    """
    pos = MnkPosition(TIC_TAC_TOE)
    for square in (0, 3, 1, 4):
        pos.make(square)
    engine = MCTS(simulations=800, seed=1)
    engine.search(pos)
    values = engine.last_stats.root_values
    assert values[2] > 0.9, f"一步制胜的走法价值只有 {values[2]:+.2f}，符号可能反了"
    assert values[2] == max(values.values())


# ---- 4. 参数与边界 -----------------------------------------------------------


def test_more_simulations_means_more_tree_nodes() -> None:
    pos = MnkPosition(TIC_TAC_TOE)
    small = MCTS(simulations=50, seed=1)
    large = MCTS(simulations=2_000, seed=1)
    small.search(pos)
    large.search(pos)
    assert large.last_stats.nodes > small.last_stats.nodes


def test_unvisited_children_are_tried_first() -> None:
    """没访问过的孩子 UCB 记为无穷大——保证每个走法至少被翻一次牌。"""
    root = Node(move=None, parent=None, untried=[])
    root.visits = 10
    child = Node(move=1, parent=root, untried=[])
    assert child.ucb_from_parent(1.0) == float("inf")


def test_rejects_bad_parameters() -> None:
    with pytest.raises(ValueError):
        MCTS(simulations=0)
    with pytest.raises(ValueError):
        MCTS(simulations=10, final_choice="随便挑")


def test_terminal_position_is_rejected() -> None:
    pos = MnkPosition(TIC_TAC_TOE)
    for square in (0, 3, 1, 4, 2):
        pos.make(square)
    assert pos.is_terminal()
    with pytest.raises(ValueError):
        MCTS(simulations=10).search(pos)


# ---- 5. 候选点钩子（S2 第2章）------------------------------------------------


def test_candidates_hook_restricts_both_tree_and_rollout() -> None:
    """候选点生成器要同时管住树的展开**和**随机模拟。

    只管树不管模拟的话，模拟还是会跑遍全盘——而模拟才是 MCTS 的大头开销。
    """
    from boardgame.games.mnk import MnkSpec

    spec = MnkSpec(9, 9, 5)
    pos = MnkPosition(spec)
    for square in (40, 41, 31):
        pos.make(square)

    allowed = sorted(pos.legal_moves())[:6]

    def only_six(position, ply):
        return [m for m in allowed if position.cells[m] == 0] or position.legal_moves()

    engine = MCTS(simulations=200, seed=1, candidates=only_six)
    move = engine.search(pos)
    assert move in allowed, "选出的一手不在候选点里，说明树没走这个钩子"
    # 根节点的孩子数不该超过候选点数
    assert len(engine.last_stats.root_visits) <= len(allowed)


def test_candidates_hook_concentrates_the_budget() -> None:
    """⭐ 这个钩子存在的理由：把同样的预算摊到少得多的走法上。

    15×15 开局有 225 个合法点，2000 次模拟摊下去每个走法只轮到个位数——
    统计上什么也分不出来。限制到邻域之后，同样的预算才落到有意义的点上。
    """
    from boardgame.engines.mnk_classic import neighbourhood
    from boardgame.games.mnk import MnkSpec

    spec = MnkSpec(15, 15, 5)
    pos = MnkPosition(spec)
    for square in (112, 113, 97, 98, 127):
        pos.make(square)

    def near(position, ply):
        return neighbourhood(position, 2)

    wide = MCTS(simulations=600, seed=1)
    wide.search(pos)
    narrow = MCTS(simulations=600, seed=1, candidates=near)
    narrow.search(pos)

    wide_avg = sum(wide.last_stats.root_visits.values()) / len(wide.last_stats.root_visits)
    narrow_avg = sum(narrow.last_stats.root_visits.values()) / len(
        narrow.last_stats.root_visits
    )
    assert len(narrow.last_stats.root_visits) < len(wide.last_stats.root_visits)
    assert narrow_avg > wide_avg * 1.5, (
        f"裁剪之后平均访问只从 {wide_avg:.1f} 涨到 {narrow_avg:.1f}，预算没集中起来"
    )


def test_no_candidates_hook_means_no_behaviour_change() -> None:
    """⛔ 不给钩子时，S1 第4章那些结论必须原样成立。"""
    pos = MnkPosition(TIC_TAC_TOE)
    first = MCTS(simulations=300, seed=7).search(pos)
    second = MCTS(simulations=300, seed=7, candidates=None).search(pos)
    assert first == second
