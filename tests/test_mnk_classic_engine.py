"""S2 第1章 · 传统派引擎的验收。

这一章的实验设计是「**评估一分不差，只换搜索**」，所以验收分两半：

1. **评估侧**：新写的增量评估，必须和 legacy 基准对手的扫全盘评估**逐分相同**，
   也必须和自己的从头重算版本逐分相同。差一分，这一章的归因就不成立了。
2. **搜索侧**：邻域裁剪、走法排序、VCF 算杀各自的行为要钉住。
   ⚠️ 这一侧**没有**「答案不变」这种验收——邻域裁剪是有意的取舍，它会漏解。
"""

from __future__ import annotations

import random
import time

import pytest

from boardgame.arena import RandomPlayer, play_game
from boardgame.baselines import legacy_module
from boardgame.baselines.legacy_gomoku import LEGACY_SPEC
from boardgame.engines.mnk_classic import (
    ClassicGomokuEngine,
    ClassicGomokuPlayer,
    EvaluatedPosition,
    find_vcf,
    five_points,
    neighbourhood,
)
from boardgame.engines.mnk_patterns import (
    PatternEvaluator,
    full_board_score,
    index_for,
    score_line,
)
from boardgame.games.mnk import BLACK, EMPTY, WHITE, MnkPosition, MnkSpec

SPEC = LEGACY_SPEC


@pytest.fixture(scope="module")
def legacy():
    return legacy_module()


def _position(black=(), white=(), turn=BLACK) -> MnkPosition:
    """直接摆一个局面。⚠️ 只用于测试，摆出来的未必是真实对局能到达的。"""
    pos = MnkPosition(SPEC)
    squares = []
    for row, col in black:
        square = SPEC.square(row, col)
        pos.cells[square] = BLACK
        squares.append(square)
    for row, col in white:
        square = SPEC.square(row, col)
        pos.cells[square] = WHITE
        squares.append(square)
    pos._history = squares
    pos._side = turn
    return pos


# ---- 1. 评估侧：一分不差 -----------------------------------------------------


def test_line_index_covers_exactly_the_playable_lines() -> None:
    """15×15 连 5 一共 72 条长度 ≥ 5 的直线：15 横 + 15 竖 + 两个斜向各 21 条。"""
    assert len(index_for(SPEC).lines) == 72
    assert len(index_for(MnkSpec(9, 9, 5)).lines) == 36
    assert len(index_for(MnkSpec(3, 3, 3)).lines) == 8


def test_empty_board_scores_zero() -> None:
    assert full_board_score(SPEC, [EMPTY] * SPEC.squares, BLACK) == 0


def test_incremental_evaluation_equals_recomputation() -> None:
    """随机走三千步，每一步都把增量分数和从头重算的分数比一次。

    增量维护是典型的「写错也不报错」——漏掉一次更新，之后所有分数都是错的。
    """
    rng = random.Random(7)
    pos = MnkPosition(SPEC)
    evaluator = PatternEvaluator(SPEC)
    for _ in range(3_000):
        moves = pos.legal_moves()
        if not moves:
            pos.unmake()
            evaluator.undo()
            continue
        square = rng.choice(moves)
        pos.make(square)
        evaluator.apply(pos.cells, square)
        assert evaluator.verify(pos.cells), f"第 {pos.ply} 步之后增量分数和重算对不上"
        if pos.is_terminal():
            pos.unmake()
            evaluator.undo()


@pytest.mark.parametrize("seed", [11, 7, 42])
def test_our_evaluation_matches_the_baseline_exactly(legacy, seed: int) -> None:
    """⭐ 和 legacy 的评估必须**一分不差**，两个方向都比。

    ⚠️ 取整的位置很要紧：legacy 写的是 `己方 − int(对方 × 1.1)`。
    写成 `int(己方 − 对方 × 1.1)` 会因为 1.1×400 = 440.00000000000006 而差 1 分，
    我们第一版就是这么错的，124 步的对比里冒出 11 处分歧。
    """
    rng = random.Random(seed)
    pos = MnkPosition(SPEC)
    board = legacy.Gomoku()
    evaluator = PatternEvaluator(SPEC)
    player = BLACK
    checked = 0
    while True:
        moves = pos.legal_moves()
        if not moves:
            break
        square = rng.choice(moves)
        row, col = divmod(square, SPEC.cols)
        pos.make(square)
        board.place(row, col, player)
        evaluator.apply(pos.cells, square)
        checked += 1
        for side in (BLACK, WHITE):
            expected = board.evaluate(side)
            assert evaluator.score_for(side) == expected, f"增量版第 {checked} 步对不上"
            assert full_board_score(SPEC, list(pos.cells), side) == expected
        if pos.is_terminal():
            break
        player = WHITE if player == BLACK else BLACK
    assert checked > 30


def test_wall_counts_as_a_block() -> None:
    """棋盘边界要当成被对方堵死。贴边的三连不该被当成活三。"""
    index = index_for(SPEC)
    middle = _position(black=[(7, 5), (7, 6), (7, 7)])
    edge = _position(black=[(7, 0), (7, 1), (7, 2)])
    row_line = next(i for i, line in enumerate(index.lines) if line[0] == SPEC.square(7, 0))
    assert score_line(index.render(middle.cells, row_line, BLACK)) > score_line(
        index.render(edge.cells, row_line, BLACK)
    )


# ---- 2. 候选点：有意的取舍 ---------------------------------------------------


def test_empty_board_plays_the_centre() -> None:
    assert neighbourhood(MnkPosition(SPEC)) == [SPEC.square(7, 7)]


def test_neighbourhood_only_looks_near_existing_stones() -> None:
    """半径 2 意味着一个孤子周围最多 24 个候选点，而不是全盘 224 个。"""
    pos = _position(black=[(7, 7)])
    area = neighbourhood(pos, radius=2)
    assert len(area) == 24  # 5×5 的方块减去中心那一格
    assert SPEC.square(0, 0) not in area
    assert len(pos.legal_moves()) == 224  # 规则层依然给出全部合法点


def test_candidate_pruning_is_a_tradeoff_not_a_proof() -> None:
    """⚠️ 邻域裁剪会漏解——这不是 bug，是这一章明确接受的取舍。

    构造一个远离战场的必胜点：黑在角落已经有四连，成五点在 (0,4)，
    但棋盘中央另有一堆棋子，半径 2 的邻域够不到角落。
    """
    pos = _position(
        black=[(0, 0), (0, 1), (0, 2), (0, 3)],
        white=[(7, 7), (7, 8), (8, 7)],
    )
    winning = SPEC.square(0, 4)
    assert winning in five_points(pos, BLACK, pos.legal_moves())
    # 只看中央那堆棋子附近的话，就看不到这个必胜点
    near_centre = neighbourhood(_position(white=[(7, 7), (7, 8), (8, 7)]), radius=2)
    assert winning not in near_centre


# ---- 3. VCF 算杀 -------------------------------------------------------------


def _replay_forced_line(pos: MnkPosition, player: int, engine: ClassicGomokuEngine) -> bool:
    """照着 VCF 给的路子走一遍：我冲四、对方被迫挡，看最后是不是真成五。

    这是能拿到的最强独立检查——它不信任递归里的记账，而是把整条线真的走出来。
    """
    other = WHITE if player == BLACK else BLACK
    for _ in range(engine.vcf_depth * 2 + 2):
        area = neighbourhood(pos, engine.radius)
        mine = five_points(pos, player, area)
        if mine:
            pos.make(mine[0])
            return pos.winner == player
        move = engine.find_vcf(pos, player)
        if move is None:
            return False
        pos.make(move)
        if pos.winner == player:
            return True
        blocks = five_points(pos, player, neighbourhood(pos, engine.radius))
        if len(blocks) != 1:
            return len(blocks) >= 2  # 双四，对方挡不过来
        if five_points(pos, other, neighbourhood(pos, engine.radius)):
            return False  # 对方自己先成五，这条线不成立
        pos.make(blocks[0])
    return False


def test_vcf_finds_a_win_and_the_line_really_wins() -> None:
    """黑有连四时算杀必须立刻找到成五点，且照着走真的赢。"""
    pos = _position(black=[(7, 4), (7, 5), (7, 6), (7, 7)], white=[(1, 1), (2, 2), (3, 3)])
    move = find_vcf(pos, BLACK)
    assert move is not None
    engine = ClassicGomokuEngine(SPEC, vcf_depth=6)
    assert _replay_forced_line(pos.copy(), BLACK, engine) is True


def test_vcf_returns_only_forcing_moves() -> None:
    """算杀返回的每一手，要么直接成五，要么造成至少一个成五威胁。

    返回一手不逼人的棋，说明递归里的"强制"判断写漏了。
    """
    pos = _position(black=[(7, 5), (7, 6), (7, 7), (5, 5), (6, 6)], white=[(0, 0), (1, 1), (2, 3)])
    move = find_vcf(pos, BLACK, depth=6)
    assert move is not None
    pos.make(move)
    made_five = pos.winner == BLACK
    threats = five_points(pos, BLACK, neighbourhood(pos, 2))
    assert made_five or threats, "算杀返回了一手不构成威胁的棋"


def test_vcf_finds_nothing_when_there_is_nothing() -> None:
    """没有杀的时候不许报有杀——假阳性比找不到更糟。"""
    assert find_vcf(MnkPosition(SPEC), BLACK, depth=4) is None
    quiet = _position(black=[(7, 7)], white=[(7, 8)])
    assert find_vcf(quiet, BLACK, depth=4) is None


# ---- 4. 引擎与评估器的同步 ---------------------------------------------------


def test_evaluated_position_stays_in_sync() -> None:
    """包了一层的局面，走一步撤一步之后评估器必须跟着还原。"""
    rng = random.Random(3)
    wrapper = EvaluatedPosition(MnkPosition(SPEC))
    snapshots = []
    for _ in range(200):
        moves = wrapper.legal_moves()
        if not moves:
            break
        snapshots.append(wrapper.evaluator.score_for(BLACK))
        wrapper.make(rng.choice(moves))
        assert wrapper.evaluator.verify(wrapper.cells)
        if wrapper.is_terminal():
            break
    while snapshots:
        wrapper.unmake()
        assert wrapper.evaluator.score_for(BLACK) == snapshots.pop()
    assert wrapper.ply == 0


def test_evaluated_position_picks_up_an_existing_board() -> None:
    """从一个已经走了若干手的局面包起来时，评估器要能补上历史。"""
    pos = MnkPosition(SPEC)
    for square in (112, 113, 97, 98):
        pos.make(square)
    wrapper = EvaluatedPosition(pos)
    assert wrapper.evaluator.verify(wrapper.cells)
    assert wrapper.evaluator.score_for(BLACK) == full_board_score(SPEC, list(pos.cells), BLACK)


# ---- 5. 引擎的战术基本盘 -----------------------------------------------------


def test_engine_takes_an_immediate_win() -> None:
    engine = ClassicGomokuEngine(SPEC, time_limit=1.0)
    pos = _position(black=[(7, 4), (7, 5), (7, 6), (7, 7)], white=[(1, 1), (2, 2), (3, 3)])
    move = engine.best_move(pos)
    assert move in {SPEC.square(7, 3), SPEC.square(7, 8)}


def test_engine_blocks_a_single_immediate_threat() -> None:
    engine = ClassicGomokuEngine(SPEC, time_limit=1.0)
    pos = _position(black=[(7, 3), (1, 1), (2, 2)], white=[(7, 4), (7, 5), (7, 6), (7, 7)])
    assert engine.best_move(pos) == SPEC.square(7, 8)


def test_engine_answers_an_open_three() -> None:
    engine = ClassicGomokuEngine(SPEC, time_limit=1.0)
    pos = _position(black=[(1, 1), (2, 2)], white=[(7, 5), (7, 6), (7, 7)])
    move = engine.best_move(pos)
    assert move in {SPEC.square(7, r) for r in (3, 4, 8, 9)}, f"没应活三，走了 {divmod(move, 15)}"


def test_engine_opens_in_the_centre() -> None:
    engine = ClassicGomokuEngine(SPEC, time_limit=1.0)
    assert engine.best_move(MnkPosition(SPEC)) == SPEC.square(7, 7)


def test_engine_does_not_disturb_the_position() -> None:
    engine = ClassicGomokuEngine(SPEC, time_limit=1.0)
    pos = MnkPosition(SPEC)
    for square in (112, 113, 97, 98, 127):
        pos.make(square)
    before = (bytes(pos.cells), pos.side_to_move, pos.zobrist(), pos.ply)
    move = engine.best_move(pos)
    assert move in pos.legal_moves()
    assert (bytes(pos.cells), pos.side_to_move, pos.zobrist(), pos.ply) == before


def test_engine_beats_random_as_both_colours() -> None:
    player = ClassicGomokuPlayer(SPEC, time_limit=0.5)
    as_black = play_game(SPEC, player, RandomPlayer(1))
    as_white = play_game(SPEC, RandomPlayer(2), player)
    assert as_black.forfeit_reason is None and as_white.forfeit_reason is None
    assert as_black.winner == BLACK
    assert as_white.winner == WHITE


# ---- 6. 评估量程与搜索量程不许重叠 -------------------------------------------


def test_static_evaluation_never_looks_like_a_mate_score() -> None:
    """⭐ 一个实测过的 bug 的回归测试。

    棋型分最高到 1,000 万（五连），而搜索侧判断「这是不是杀棋分」的阈值只有 998,976。
    两个活四的静态评估就有 **1,202,000**，已经越过阈值——于是置换表会把它当成杀棋分，
    按步数缩放一下再存。

    实测的后果：在 ply=3 存入 1,202,000，在 ply=7 读出来变成 **1,201,996**。
    而置换表存在的意义就是给不同分支复用，同一个局面在不同 ply 被查到是常态、不是例外，
    所以这个漂移会实实在在污染搜索结果，而且**不会报错**。

    修法是把静态评估夹在阈值以内。这条测试守着「夹紧确实生效」。
    """
    from boardgame.search.scores import is_decisive
    from boardgame.engines.mnk_classic import EVAL_LIMIT, _evaluate

    pos = _position(
        black=[(3, c) for c in range(2, 6)] + [(9, c) for c in range(2, 6)]
    )
    wrapper = EvaluatedPosition(pos)
    raw = wrapper.evaluator.score_for(BLACK)
    assert raw > EVAL_LIMIT, "这个局面的静态分本该越过阈值，否则测试前提变了"
    assert is_decisive(raw), "越过阈值的分数会被搜索当成杀棋分——这正是要修的"

    clamped = _evaluate(wrapper)
    assert clamped == EVAL_LIMIT
    assert not is_decisive(clamped), "夹紧之后不许再被当成杀棋分"


def test_clamping_leaves_ordinary_scores_alone() -> None:
    """夹紧只影响分数大到离谱的局面，普通局面一分不动。"""
    from boardgame.engines.mnk_classic import _evaluate

    pos = _position(black=[(7, 6), (7, 7)], white=[(8, 7)])
    wrapper = EvaluatedPosition(pos)
    assert _evaluate(wrapper) == wrapper.evaluator.score_for(pos.side_to_move)


# ---- 7. 时间闸门（S2 第1章事故的回归测试）----------------------------------


def test_move_respects_its_time_budget_even_with_absurd_settings() -> None:
    """⭐ 一次真实事故的回归测试。

    背景：一场 400 局的对打里，7 个进程 40 分钟就跑完了各自那份，
    剩下 1 个在**同一手棋上烧了将近 3 小时**，把整场比赛堵死。

    根因是三处都没有时限——主搜索只在根节点两个走法之间看表、
    `alphabeta_tt` 递归内部完全不看、VCF 算杀更是只有深度上限。

    这条测试把深度上限和算杀深度都调到离谱的值（12 / 20），
    在一个没有战术捷径的密集局面上逼引擎真去搜，然后要求它**照样按时返回**。
    """
    pos = _dense_position_without_shortcuts()
    for limit in (0.05, 0.2, 1.0):
        engine = ClassicGomokuEngine(SPEC, depth=12, vcf_depth=20, time_limit=limit)
        start = time.perf_counter()
        move = engine.best_move(pos)
        elapsed = time.perf_counter() - start
        assert move in pos.legal_moves()
        # 允许一点余量：时限是在节点边界检查的，最后一个节点会跑完
        assert elapsed <= limit * 1.6 + 0.2, (
            f"时限 {limit}s 却用了 {elapsed:.2f}s——时间闸门没生效"
        )


def test_position_survives_a_timeout() -> None:
    """⚠️ 超时异常穿过搜索时，局面必须原样还原。

    `make` 之后如果不配 try/finally 的 `unmake`，异常一抛局面就停在半路上——
    而且**不会报错**，之后所有搜索都在一个脏局面上进行。
    """
    pos = _dense_position_without_shortcuts()
    before = (bytes(pos.cells), pos.side_to_move, pos.zobrist(), pos.ply)
    engine = ClassicGomokuEngine(SPEC, depth=12, vcf_depth=20, time_limit=0.05)
    engine.best_move(pos)
    assert (bytes(pos.cells), pos.side_to_move, pos.zobrist(), pos.ply) == before


def test_alphabeta_tt_raises_on_an_expired_deadline_and_restores_the_position() -> None:
    """搜索层自己也要守住这两条：超时抛异常、局面不留残迹。"""
    from boardgame.search.alphabeta_tt import alphabeta_tt
    from boardgame.search.timeout import SearchTimeout
    from boardgame.search.transposition import TranspositionTable

    pos = _dense_position_without_shortcuts()
    wrapper = EvaluatedPosition(pos)
    before = (bytes(pos.cells), pos.side_to_move, pos.zobrist(), pos.ply)
    with pytest.raises(SearchTimeout):
        alphabeta_tt(
            wrapper,
            8,
            table=TranspositionTable(size_bits=12),
            deadline=time.perf_counter() - 1.0,  # 已经过期
        )
    assert (bytes(pos.cells), pos.side_to_move, pos.zobrist(), pos.ply) == before


def test_no_deadline_means_no_behaviour_change() -> None:
    """⛔ 不给 deadline 时，节点数必须和加时间闸门之前逐个相同。

    S1 那些精确到个位的断言（549,946 / 20,866 / 1,892 / 6,167 / 5,473）
    就是靠这一条继续成立的。
    """
    from boardgame.games.mnk import TIC_TAC_TOE
    from boardgame.search.alphabeta_tt import alphabeta_tt
    from boardgame.search.stats import SearchStats
    from boardgame.search.transposition import TranspositionTable

    stats = SearchStats()
    alphabeta_tt(
        MnkPosition(TIC_TAC_TOE),
        10_000,
        table=TranspositionTable(size_bits=12),
        stats=stats,
    )
    assert stats.nodes == 6_167


def test_vcf_gives_up_when_it_runs_out_of_time() -> None:
    """算杀超时要老实返回「没找到」，并把这次超时记下来。

    ⚠️ 于是「找不到」有了第三种含义（时间不够），报结论时必须分清。
    """
    pos = _dense_position_without_shortcuts()
    engine = ClassicGomokuEngine(SPEC, vcf_depth=20)
    result = engine.find_vcf(pos, pos.side_to_move, deadline=time.perf_counter() - 1.0)
    assert result is None
    assert engine.vcf_timeouts == 1


def _dense_position_without_shortcuts() -> MnkPosition:
    """造一个双方都没有即时成五点的密集局面——只有这样才会真的进算杀和主搜索。"""
    rng = random.Random(11)
    for _ in range(60):
        pos = MnkPosition(SPEC)
        placed = 0
        while placed < 70:
            moves = pos.legal_moves()
            if not moves:
                break
            pos.make(rng.choice(moves))
            placed += 1
            if pos.is_terminal():
                break
        if pos.is_terminal():
            continue
        area = neighbourhood(pos, 2)
        mine = five_points(pos, pos.side_to_move, area)
        theirs = five_points(pos, 3 - pos.side_to_move, area)
        if not mine and len(theirs) != 1:
            return pos
    raise AssertionError("没能造出一个无战术捷径的密集局面")
