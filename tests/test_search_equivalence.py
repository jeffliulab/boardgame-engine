"""搜索的硬验收：**剪枝不许改变答案**。

剪枝的定义就是"少算，但答案一个字都不变"。答案变了那不叫剪枝，叫写错了。
所以这一组测试全部是"两个独立算法给出逐位相同的结果"这种形式：

    纯 minimax  ==  alpha-beta（全开窗口） ==  记忆化精确解表
    换任何一种走法排序，上面这条等式都必须继续成立

这是整个项目最重要的一类测试。后面每加一样东西（置换表、空着裁剪、LMR、NNUE），
都要在它自己的层面上重做一遍同样形式的验收。
"""

from __future__ import annotations

import random

import pytest

from boardgame.games.mnk import TIC_TAC_TOE, MnkPosition, MnkSpec
from boardgame.search.alphabeta import alphabeta, alphabeta_root
from boardgame.search.minimax import minimax, minimax_root
from boardgame.search.ordering import ExactOracle, OracleOrder, RandomOrder, natural_order
from boardgame.search.stats import SearchStats

#: 大于任何棋盘格子数 = "算到底"
TO_THE_END = 10_000


def _all_reachable_positions(spec: MnkSpec) -> list[list[int]]:
    """穷举出全部可达局面，每个用它的一条走法序列表示（同一局面只留一条）。"""
    pos = MnkPosition(spec)
    seen: set[tuple[bytes, int]] = set()
    out: list[list[int]] = []

    def walk() -> None:
        key = pos.key()
        if key in seen:
            return
        seen.add(key)
        out.append(list(pos.history))
        if pos.is_terminal():
            return
        for move in pos.legal_moves():
            pos.make(move)
            walk()
            pos.unmake()

    walk()
    return out


@pytest.fixture(scope="module")
def reachable() -> list[list[int]]:
    return _all_reachable_positions(TIC_TAC_TOE)


@pytest.fixture(scope="module")
def oracle_and_root() -> tuple[ExactOracle, MnkPosition]:
    pos = MnkPosition(TIC_TAC_TOE)
    oracle = ExactOracle()
    oracle.value(pos)
    return oracle, pos


def _position_from(moves: list[int]) -> MnkPosition:
    pos = MnkPosition(TIC_TAC_TOE)
    for move in moves:
        pos.make(move)
    return pos


# ---- 1. 井字棋的博弈值 -------------------------------------------------------


def test_tic_tac_toe_is_a_draw_with_perfect_play() -> None:
    """公认答案：井字棋双方都走最优，结果是和棋。三种算法必须都给出 0。"""
    pos = MnkPosition(TIC_TAC_TOE)
    assert minimax(pos, TO_THE_END) == 0
    assert alphabeta(pos, TO_THE_END) == 0
    assert ExactOracle().value(pos) == 0


def test_every_opening_move_draws() -> None:
    """再强一点的公认结论：井字棋**九个开局点全都是和棋**，没有哪一手更好。"""
    pos = MnkPosition(TIC_TAC_TOE)
    scored = minimax_root(pos, TO_THE_END)
    assert len(scored) == 9
    assert {value for _, value in scored} == {0}


# ---- 2. alpha-beta 必须和纯 minimax 逐位相同 --------------------------------


def test_alphabeta_root_matches_minimax_root_exactly() -> None:
    """根节点九个走法的分数，两种算法必须逐个相同。

    只比"最好的那一手"是不够的——那只要求一个数字对上；
    逐个走法比对要求整张表都对上，能抓到只在个别分支上出错的剪枝 bug。
    """
    pos = MnkPosition(TIC_TAC_TOE)
    plain = dict(minimax_root(pos, TO_THE_END))
    pruned = dict(alphabeta_root(pos, TO_THE_END, exact=True))
    assert plain == pruned


def test_alphabeta_matches_oracle_on_every_reachable_position(
    reachable: list[list[int]], oracle_and_root: tuple[ExactOracle, MnkPosition]
) -> None:
    """全部 5478 个可达局面上，alpha-beta 的精确值必须等于记忆化精确解表。"""
    oracle, _ = oracle_and_root
    assert len(reachable) == 5478
    for moves in reachable:
        pos = _position_from(moves)
        assert alphabeta(pos, TO_THE_END) == oracle.value(pos), f"走法序列 {moves}"


def test_oracle_matches_plain_minimax_on_a_sample(reachable: list[list[int]]) -> None:
    """精确解表是记忆化算的，纯 minimax 是不记忆化重算的——两个独立写法要对上。

    抽样而不是全量，是因为从浅局面跑纯 minimax 很贵（根节点一次就要 55 万个节点）。
    全量版本在下面的 slow 测试里。
    """
    rng = random.Random(7)
    sample = [moves for moves in reachable if len(moves) >= 3]
    rng.shuffle(sample)
    oracle = ExactOracle()
    for moves in sample[:400]:
        pos = _position_from(moves)
        assert minimax(pos, TO_THE_END) == oracle.value(pos), f"走法序列 {moves}"


@pytest.mark.slow
def test_alphabeta_matches_plain_minimax_everywhere(reachable: list[list[int]]) -> None:
    """全量版：每一个可达局面上，纯 minimax 和 alpha-beta 都必须逐位相同。

    要不带记忆化地重算一两百万个节点，井字棋这一档实测约 3 秒。
    单独分出来不是因为现在慢，而是因为棋盘一大它就会失控——
    从第一天就把"全量对拍"和"日常回归"分开，后面才不用回头改。跑法：
        pytest -m slow
    """
    for moves in reachable:
        pos = _position_from(moves)
        assert minimax(pos, TO_THE_END) == alphabeta(pos, TO_THE_END), f"走法序列 {moves}"


# ---- 3. 走法排序只影响快慢，不影响答案 --------------------------------------


def test_move_ordering_never_changes_the_value(
    oracle_and_root: tuple[ExactOracle, MnkPosition]
) -> None:
    """换任何一种排序，根节点每个走法的精确分数都必须一模一样。"""
    oracle, _ = oracle_and_root
    orders = {
        "棋盘顺序": natural_order,
        "随机 seed=1": RandomOrder(1),
        "随机 seed=42": RandomOrder(42),
        "完美排序": OracleOrder(oracle),
    }
    baseline = None
    for label, order in orders.items():
        pos = MnkPosition(TIC_TAC_TOE)
        scored = dict(alphabeta_root(pos, TO_THE_END, order=order, exact=True))
        if baseline is None:
            baseline = scored
        else:
            assert scored == baseline, f"排序「{label}」改变了分数"


def test_ordering_changes_node_count_a_lot(
    oracle_and_root: tuple[ExactOracle, MnkPosition]
) -> None:
    """答案不变，代价要变——而且要变得很明显，否则说明剪枝根本没生效。

    实测（井字棋，算到底）：
        纯 minimax        549,946 节点
        棋盘顺序           20,866 节点   约 1/26
        完美排序            1,892 节点   约 1/291
    """
    oracle, _ = oracle_and_root

    def count(pruning: bool, order) -> int:
        pos = MnkPosition(TIC_TAC_TOE)
        stats = SearchStats()
        if pruning:
            alphabeta(pos, TO_THE_END, order=order, stats=stats)
        else:
            minimax(pos, TO_THE_END, order=order, stats=stats)
        return stats.nodes

    plain = count(False, None)
    natural = count(True, natural_order)
    perfect = count(True, OracleOrder(oracle))

    assert plain == 549_946
    assert natural == 20_866
    assert perfect == 1_892
    # 完美排序必须比棋盘顺序省一个量级以上
    assert perfect * 10 < natural < plain


def test_perfect_ordering_cuts_on_the_first_move_every_time(
    oracle_and_root: tuple[ExactOracle, MnkPosition]
) -> None:
    """完美排序下，每一次 beta 截断都应该发生在**第一个**走法上。

    这是"排序真的把最好的排在了最前面"的直接证据，比只看节点数更硬。
    """
    oracle, _ = oracle_and_root
    pos = MnkPosition(TIC_TAC_TOE)
    stats = SearchStats()
    alphabeta(pos, TO_THE_END, order=OracleOrder(oracle), stats=stats)
    assert stats.cutoffs > 0
    assert stats.first_move_cutoff_rate == 1.0


# ---- 4. 窗口收窄时的口径 -----------------------------------------------------


def test_shared_alpha_root_still_finds_the_right_value() -> None:
    """实战下棋用的共享 alpha 模式（快）也必须给出正确的**最优值**。

    ⚠️ 但它只保证最优值正确：其余走法拿到的是"不比最优值好"这条界，
    不是精确分数。所以 `exact=False` 的分数**不能**拿去和 minimax 比。
    """
    pos = MnkPosition(TIC_TAC_TOE)
    exact_best = max(value for _, value in alphabeta_root(pos, TO_THE_END, exact=True))
    fast_best = max(value for _, value in alphabeta_root(pos, TO_THE_END, exact=False))
    assert exact_best == fast_best == 0


def test_shared_alpha_is_cheaper_than_exact() -> None:
    """共享 alpha 之所以是实战默认，就是因为它更省。把这个差量出来。"""

    def count(exact: bool) -> int:
        pos = MnkPosition(TIC_TAC_TOE)
        stats = SearchStats()
        alphabeta_root(pos, TO_THE_END, order=natural_order, stats=stats, exact=exact)
        return stats.nodes

    assert count(exact=False) < count(exact=True)
