"""量具本身的验收 —— 在拿它去量别人之前，先证明它自己是准的。

这一组测试的形式和别处不一样：别处是"两个独立实现给出相同结果"，
这里是**"喂已知答案的输入，看量具能不能把答案还原出来"**。

    Elo 估计器  → 从已知真实差距的模拟数据里，置信区间要有 95% 的时候盖住真值
    SPRT        → 真值恰好是 H0 时误判率要落在承诺的 α 上，恰好是 H1 时功效要落在 1−β 上
    天梯拟合    → 从已知评分造出来的战绩，要能把评分反解回去
    对战裁判    → 先后手确实轮换、非法走法确实判负、同种子确实可复现
"""

from __future__ import annotations

import random

import pytest

from boardgame.arena import (
    PerfectPlayer,
    RandomPlayer,
    SearchPlayer,
    SprtConfig,
    SprtDecision,
    calibrate,
    elo_to_score,
    estimate_elo,
    fit_elo_ladder,
    games_needed,
    play_game,
    play_match,
    random_openings,
    round_robin,
    score_to_elo,
    sprt,
)
from boardgame.games.mnk import TIC_TAC_TOE, MnkPosition, WHITE
from boardgame.search.ordering import ExactOracle


# ---- 1. Elo 换算 ------------------------------------------------------------


def test_elo_and_score_are_inverses() -> None:
    for elo in (-800, -400, -100, -1, 0, 1, 100, 400, 800):
        assert score_to_elo(elo_to_score(elo)) == pytest.approx(elo, abs=1e-9)


def test_400_elo_means_ten_to_one() -> None:
    """Elo 的定义就是"差 400 分 = 期望得分 10 比 1"。这是定义，不是巧合。"""
    score = elo_to_score(400)
    assert score / (1 - score) == pytest.approx(10.0, rel=1e-9)


def test_equal_strength_is_half_a_point() -> None:
    assert elo_to_score(0) == pytest.approx(0.5)
    assert score_to_elo(0.5) == pytest.approx(0.0)


# ---- 2. 置信区间的覆盖率（量具的核心验收）----------------------------------


def _simulate_match(
    true_elo: float, draw_rate: float, games: int, rng: random.Random
) -> tuple[int, int, int]:
    """按已知的真实强度差模拟一场比赛的战绩。"""
    score = elo_to_score(true_elo)
    win_rate = score - draw_rate / 2.0
    wins = draws = losses = 0
    for _ in range(games):
        roll = rng.random()
        if roll < win_rate:
            wins += 1
        elif roll < win_rate + draw_rate:
            draws += 1
        else:
            losses += 1
    return wins, draws, losses


@pytest.mark.parametrize("true_elo", [0.0, 50.0, 150.0])
def test_confidence_interval_covers_the_truth_about_95_percent_of_the_time(
    true_elo: float,
) -> None:
    """⭐ 这是 Elo 估计器唯一有意义的验收。

    做法：按已知的真实差距造 600 场各 400 局的比赛，每场算一次 95% 置信区间，
    数一数有多少场的区间真的盖住了真值。答案必须落在 95% 附近——
    明显偏低说明区间给窄了（会让人把噪声当成进步），
    明显偏高说明给宽了（会让真实的进步测不出来）。
    """
    rng = random.Random(20260727)
    trials, games_per_match, draw_rate = 600, 400, 0.30
    covered = 0
    for _ in range(trials):
        wins, draws, losses = _simulate_match(true_elo, draw_rate, games_per_match, rng)
        estimate = estimate_elo(wins, draws, losses, confidence=0.95)
        if estimate.elo_low <= true_elo <= estimate.elo_high:
            covered += 1
    coverage = covered / trials
    assert 0.92 <= coverage <= 0.98, f"真值 {true_elo} 下覆盖率 {coverage:.1%}，应该在 95% 附近"


def test_interval_shrinks_like_one_over_sqrt_n() -> None:
    """局数翻四倍，误差棒大约减半。这是"要打多少局"那笔账的根据。"""
    small = estimate_elo(wins=35, draws=30, losses=35)  # 100 局
    large = estimate_elo(wins=140, draws=120, losses=140)  # 400 局
    ratio = small.margin / large.margin
    assert 1.8 < ratio < 2.2, f"误差棒之比 {ratio:.2f}，本该接近 2"


def test_two_hundred_games_cannot_detect_twenty_elo() -> None:
    """⛔ 这一条是全项目的纪律：200 局测不出 20 Elo，别拿 52% 的胜率说事。"""
    estimate = estimate_elo(wins=70, draws=60, losses=70)
    assert estimate.games == 200
    assert estimate.margin > 20, f"200 局的误差棒是 ±{estimate.margin:.0f} Elo"
    assert not estimate.is_significant
    assert "未能证明" in estimate.verdict()


# ---- 3. 零方差时不许给出假的精确区间 ----------------------------------------


def test_all_draws_does_not_pretend_to_be_precise() -> None:
    """全和棋时样本方差是 0。直接套正态公式会给出宽度为 0 的区间，那是假的。

    正确做法是三倍法则：18 局全和只能说明差距在 ±58 Elo 以内，
    200 局全和才能收紧到 ±5 Elo。
    """
    few = estimate_elo(wins=0, draws=18, losses=0)
    many = estimate_elo(wins=0, draws=200, losses=0)
    assert few.degenerate and many.degenerate
    assert few.margin > 0.0, "零方差时区间宽度不许是 0"
    assert few.margin > many.margin, "局数多了区间必须变窄"
    assert 50 < few.margin < 70
    assert 3 < many.margin < 8


def test_all_wins_gives_a_finite_lower_bound_and_infinite_upper() -> None:
    """全胜时上界确实是无穷（样本没给上界），但下界必须是有限的。"""
    estimate = estimate_elo(wins=18, draws=0, losses=0)
    assert estimate.elo == float("inf")
    assert estimate.elo_high == float("inf")
    assert 100 < estimate.elo_low < 500
    assert estimate.is_significant


# ---- 4. "要打多少局" --------------------------------------------------------


def test_games_needed_is_monotone_and_matches_known_scale() -> None:
    """差距越小、要求功效越高，需要的局数越多；和棋越多越省局数。"""
    assert games_needed(100, 0.3) < games_needed(50, 0.3) < games_needed(20, 0.3)
    assert games_needed(20, 0.6) < games_needed(20, 0.3) < games_needed(20, 0.0)
    assert games_needed(20, 0.3, power=0.5) < games_needed(20, 0.3, power=0.9)
    # 检出 20 Elo 需要上千局，这是这个领域的常识量级
    assert 1_000 < games_needed(20, 0.3) < 3_000


def test_games_needed_rejects_incompatible_inputs() -> None:
    """200 Elo 的差距不可能配 60% 的和棋率——这种输入必须报错，不能硬算。"""
    with pytest.raises(ValueError):
        games_needed(200, 0.6)
    with pytest.raises(ValueError):
        games_needed(-10, 0.3)


# ---- 5. SPRT ----------------------------------------------------------------


def test_sprt_bounds_come_from_alpha_and_beta() -> None:
    config = SprtConfig(elo0=0, elo1=10, alpha=0.05, beta=0.05)
    assert config.upper_bound == pytest.approx(2.9444, abs=1e-3)
    assert config.lower_bound == pytest.approx(-2.9444, abs=1e-3)


def test_sprt_rejects_a_degenerate_indifference_region() -> None:
    with pytest.raises(ValueError):
        SprtConfig(elo0=10, elo1=10)
    with pytest.raises(ValueError):
        SprtConfig(elo0=10, elo1=0)


def test_sprt_stays_undecided_when_there_is_no_evidence() -> None:
    assert sprt(0, 0, 0).decision is SprtDecision.KEEP_GOING
    assert sprt(5, 5, 5).decision is SprtDecision.KEEP_GOING
    # 全和棋：方差为 0，正态近似不适用，老实说"还看不出来"
    assert sprt(0, 500, 0).llr == 0.0


def test_sprt_accepts_h1_on_an_overwhelming_result() -> None:
    result = sprt(wins=400, draws=100, losses=100)
    assert result.decision is SprtDecision.ACCEPT_H1


def test_sprt_accepts_h0_on_an_overwhelming_negative() -> None:
    result = sprt(wins=100, draws=100, losses=400)
    assert result.decision is SprtDecision.ACCEPT_H0


@pytest.mark.slow
def test_sprt_error_rates_match_what_it_promises() -> None:
    """⭐ SPRT 的核心验收：把真值恰好设成 H0 和 H1，看实际错误率对不对得上承诺。

    实测（400 次模拟，和棋率 30%，SPRT[0, 10] α=β=0.05）：
        真值   0 Elo → 误接受 H1 的比例 4.0%   （承诺 α = 5%）
        真值  10 Elo → 正确接受 H1 的比例 95.8%（承诺 1−β = 95%）
        真值   5 Elo → 48%，正好在无所谓区间中间五五开
    """
    config = SprtConfig(elo0=0, elo1=10, alpha=0.05, beta=0.05)

    at_h0 = calibrate(0.0, 0.30, config, trials=300, seed=1, max_games=60_000)
    assert at_h0.undecided == 0, "样本上限太小，有试验没跑出结论"
    assert at_h0.h1_rate <= 0.10, f"假阳性率 {at_h0.h1_rate:.1%} 高过承诺的 5%"

    at_h1 = calibrate(10.0, 0.30, config, trials=300, seed=2, max_games=60_000)
    assert at_h1.undecided == 0
    assert at_h1.h1_rate >= 0.90, f"功效 {at_h1.h1_rate:.1%} 低于承诺的 95%"

    # 差距越大，判得越快
    at_far = calibrate(50.0, 0.30, config, trials=100, seed=3, max_games=60_000)
    assert at_far.mean_games < at_h1.mean_games


def test_sprt_quick_calibration_smoke() -> None:
    """日常回归用的小样本版：只验方向对不对，不验精确的错误率。"""
    config = SprtConfig(elo0=0, elo1=10)
    strong = calibrate(80.0, 0.30, config, trials=40, seed=5, max_games=20_000)
    weak = calibrate(-80.0, 0.30, config, trials=40, seed=6, max_games=20_000)
    assert strong.h1_rate > 0.9
    assert weak.h0_rate > 0.9


# ---- 6. 天梯拟合 ------------------------------------------------------------


def test_ladder_fit_recovers_known_ratings() -> None:
    """用已知评分造战绩，再拟合回去。差距要能还原到几十 Elo 以内。"""
    truth = {"甲": 0.0, "乙": 100.0, "丙": 250.0}
    rng = random.Random(3)
    pairings = []
    for i, a in enumerate(truth):
        for b in list(truth)[i + 1 :]:
            wins, draws, losses = _simulate_match(
                truth[a] - truth[b], 0.30, 3_000, rng
            )
            pairings.append((a, b, wins, draws, losses))

    fitted = fit_elo_ladder(pairings, anchor="甲")
    assert fitted["甲"] == pytest.approx(0.0, abs=1e-6)
    for name, expected in truth.items():
        assert fitted[name] == pytest.approx(expected, abs=30.0), f"{name} 拟合偏差过大"
    # 顺序必须完全正确
    assert fitted["甲"] < fitted["乙"] < fitted["丙"]


def test_ladder_needs_an_anchor_that_played() -> None:
    with pytest.raises(ValueError):
        fit_elo_ladder([("甲", "乙", 10, 0, 10)], anchor="丙")
    with pytest.raises(ValueError):
        fit_elo_ladder([])


# ---- 7. 对战裁判 ------------------------------------------------------------


def test_openings_are_distinct_and_not_already_finished() -> None:
    openings = random_openings(TIC_TAC_TOE, plies=2, count=20, seed=11)
    assert len(set(openings)) == len(openings)
    for opening in openings:
        pos = MnkPosition(TIC_TAC_TOE)
        for move in opening:
            pos.make(move)
        assert not pos.is_terminal(), f"开局 {opening} 走完就结束了"
        assert pos.ply == 2


def test_openings_do_not_silently_repeat_when_it_runs_out() -> None:
    """小盘上开局本来就没几种。生成不出来时要如实少给，不许重复也不许死循环。"""
    openings = random_openings(TIC_TAC_TOE, plies=1, count=100, seed=1)
    assert len(openings) == 9  # 井字棋只有九个第一手
    assert len(set(openings)) == 9


def test_match_alternates_colors_in_pairs() -> None:
    """每个开局必须打两盘，双方各执一次先手。"""
    openings = random_openings(TIC_TAC_TOE, plies=1, count=4, seed=2)
    result = play_match(
        TIC_TAC_TOE, RandomPlayer(1), RandomPlayer(2), openings, keep_records=True
    )
    assert result.games == len(openings) * 2
    black_games = sum(result.as_black)
    white_games = sum(result.as_white)
    assert black_games == white_games == len(openings)
    assert result.wins + result.draws + result.losses == result.games


def test_illegal_move_forfeits_the_game() -> None:
    """走非法棋的一方直接判负，而且必须在记录里留下原因。"""

    class Cheater:
        name = "作弊者"

        def reset(self) -> None:
            pass

        def choose(self, pos):
            return 999  # 棋盘上根本没有这一格

    record = play_game(TIC_TAC_TOE, Cheater(), RandomPlayer(1))
    assert record.winner == WHITE
    assert record.forfeit_reason is not None
    assert "非法走法" in record.forfeit_reason


def test_match_is_reproducible_with_the_same_seeds() -> None:
    """同样的对局者、同样的开局，跑两次必须得到完全一样的账。

    这是所有可复现实验的地基：结果不可复现的话，"这一版比上一版强"就没法验证。
    """
    openings = random_openings(TIC_TAC_TOE, plies=1, count=9, seed=7)

    def run() -> tuple[int, int, int]:
        result = play_match(
            TIC_TAC_TOE, RandomPlayer(1), SearchPlayer(3, seed=2), openings
        )
        return result.wins, result.draws, result.losses

    assert run() == run()


def test_deterministic_players_need_openings_to_play_different_games() -> None:
    """⚠️ 这一条是"为什么必须要有开局多样性"的实证。

    两个不带随机的引擎从空盘出发只会下出同一盘棋——打一万局也是那一盘。
    """
    fixed_a = SearchPlayer(2, seed=0, name="甲")
    fixed_b = SearchPlayer(2, seed=0, name="乙")
    first = play_game(TIC_TAC_TOE, fixed_a, fixed_b)
    second = play_game(TIC_TAC_TOE, fixed_a, fixed_b)
    assert first.moves == second.moves

    # 换成不同开局，棋就不一样了
    openings = random_openings(TIC_TAC_TOE, plies=1, count=3, seed=1)
    games = [play_game(TIC_TAC_TOE, fixed_a, fixed_b, o).moves for o in openings]
    assert len(set(games)) == len(games)


def test_perfect_players_always_draw_tic_tac_toe() -> None:
    """两个完美对局者在井字棋上必然全和——这是博弈值为 0 的直接后果。

    这也顺带验证了完美对局者确实完美：任何一盘出现胜负都说明它有 bug。
    """
    oracle = ExactOracle()
    oracle.value(MnkPosition(TIC_TAC_TOE))
    openings = random_openings(TIC_TAC_TOE, plies=1, count=9, seed=4)
    result = play_match(
        TIC_TAC_TOE, PerfectPlayer(oracle, seed=1), PerfectPlayer(oracle, seed=2), openings
    )
    assert result.wins == 0 and result.losses == 0
    assert result.draws == result.games == 18


def test_ladder_orders_players_by_search_depth() -> None:
    """整套量具跑通的收尾：搜索越深，天梯上排得越高。

    这不是一个精确断言（深度和 Elo 之间没有闭式关系），
    但顺序必须对——顺序都错了说明裁判或统计有问题。
    """
    oracle = ExactOracle()
    oracle.value(MnkPosition(TIC_TAC_TOE))
    players = [
        RandomPlayer(1, name="随机"),
        SearchPlayer(1, seed=2, name="深度1"),
        SearchPlayer(3, seed=3, name="深度3"),
        PerfectPlayer(oracle, seed=4, name="完美"),
    ]
    openings = random_openings(TIC_TAC_TOE, plies=1, count=9, seed=7)
    results = round_robin(TIC_TAC_TOE, players, openings)
    ladder = fit_elo_ladder(
        [(r.player_a, r.player_b, r.wins, r.draws, r.losses) for r in results],
        anchor="随机",
    )
    assert ladder["随机"] < ladder["深度1"] < ladder["深度3"] <= ladder["完美"]
