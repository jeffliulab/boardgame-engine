"""S2 第0章 · 把 m,n,k 内核开到 15×15，接上传统引擎当基准对手。

这一章要办成两件事：

1. **证明两套规则实现说的是同一个游戏**。`legacy/` 里那份 294 行引擎自带一套
   胜负判定，我们的 m,n,k 内核是另一套，参考实现是第三套。它们必须在几万步上
   逐步一致——不然后面拿它当基准对手打出来的胜率，量的是「谁的规则更宽松」。
2. **把这个基准对手的能力边界钉住**。它强在哪、弱在哪，都要有测试守着，
   免得将来神经网络引擎赢了它，我们却说不清赢的是什么。

⚠️ 基准对手的参数（depth / branch / time_limit）一旦定下就**不许随手改**——
改了之后所有历史胜率都不可比。要换档位就新起一个名字，两个都留着。
"""

from __future__ import annotations

import random

import pytest

from boardgame.arena import RandomPlayer, play_game, play_match, random_openings
from boardgame.baselines import LegacyGomokuPlayer, legacy_module
from boardgame.baselines.legacy_gomoku import LEGACY_SPEC
from boardgame.games.mnk import BLACK, EMPTY, WHITE, MnkPosition, MnkSpec
from boardgame.games.mnk.reference import winner_by_full_scan


@pytest.fixture(scope="module")
def legacy():
    return legacy_module()


# ---- 1. 三套规则实现的对拍 --------------------------------------------------


def _cross_check_random_games(legacy, games: int, seed: int) -> tuple[int, int]:
    """随机对局，每一步都拿三套实现比一次。返回 (总步数, 分歧数)。"""
    rng = random.Random(seed)
    steps = disagreements = 0
    for _ in range(games):
        board = legacy.Gomoku()
        pos = MnkPosition(LEGACY_SPEC)
        player = BLACK
        while True:
            moves = pos.legal_moves()
            if not moves:
                break
            square = rng.choice(moves)
            row, col = divmod(square, LEGACY_SPEC.cols)

            board.place(row, col, player)
            pos.make(square)
            steps += 1

            legacy_win = board.check_win(row, col)
            ours_win = pos.winner == player
            reference_win = winner_by_full_scan(LEGACY_SPEC, list(pos.cells)) == player
            if not (legacy_win == ours_win == reference_win):
                disagreements += 1

            if legacy_win or pos.is_terminal():
                break
            player = WHITE if player == BLACK else BLACK
    return steps, disagreements


def test_three_rule_implementations_agree(legacy) -> None:
    """传统引擎、我们的快实现、参考实现，三方在几千步上零分歧。"""
    steps, disagreements = _cross_check_random_games(legacy, games=20, seed=20260727)
    assert steps > 1_000
    assert disagreements == 0, f"{steps} 步里出现 {disagreements} 处规则分歧"


@pytest.mark.slow
def test_three_rule_implementations_agree_on_a_large_sample(legacy) -> None:
    """全量一点的版本。实测 400 局 / 43,980 步，三方零分歧。"""
    steps, disagreements = _cross_check_random_games(legacy, games=400, seed=20260727)
    assert steps > 40_000
    assert disagreements == 0


def test_overline_counts_as_a_win_in_both_implementations(legacy) -> None:
    """自由规则下六连算赢。两套实现必须一致，否则"同一个游戏"就不成立。

    这一条不是形式主义：连珠规则里六连是**禁手**、不算赢，
    我们的内核用 `allow_overline` 参数支持两种规则，而 legacy 只会自由规则。
    """
    board = legacy.Gomoku()
    pos = MnkPosition(LEGACY_SPEC)
    for col in range(6):
        board.place(7, col, BLACK)
        pos.cells[pos.spec.square(7, col)] = BLACK
    assert board.check_win(7, 0) is True
    assert winner_by_full_scan(LEGACY_SPEC, list(pos.cells)) == BLACK

    # 换成禁手规则，同一个盘面就不算赢了
    renju = MnkSpec(15, 15, 5, allow_overline=False)
    assert winner_by_full_scan(renju, list(pos.cells)) == EMPTY


# ---- 2. 基准对手的战术基本盘 ------------------------------------------------


def _position_with(black=(), white=()) -> MnkPosition:
    """直接摆一个局面（绕过轮流落子的限制，只为构造测试用的形状）。

    ⚠️ 只用于测试。摆出来的局面可能不是任何一盘真实对局能到达的。
    """
    pos = MnkPosition(LEGACY_SPEC)
    for row, col in black:
        pos.cells[pos.spec.square(row, col)] = BLACK
    for row, col in white:
        pos.cells[pos.spec.square(row, col)] = WHITE
    return pos


def _legacy_board(legacy, black=(), white=()):
    board = legacy.Gomoku()
    for row, col in black:
        board.place(row, col, BLACK)
    for row, col in white:
        board.place(row, col, WHITE)
    return board


def test_baseline_takes_an_immediate_win(legacy) -> None:
    """自己一步能赢时必须赢。连这个都做不到就不配当基准对手。"""
    board = _legacy_board(
        legacy, black=[(7, 4), (7, 5), (7, 6), (7, 7)], white=[(1, 1), (2, 2), (3, 3)]
    )
    ai = legacy.AI(player=BLACK, max_depth=4, branch=10, time_limit=4.0)
    row, col = ai.best_move(board)
    assert board.makes_five(row, col, BLACK)


def test_baseline_blocks_a_single_immediate_threat(legacy) -> None:
    """对手只有一个即杀点时必须堵。"""
    board = _legacy_board(
        legacy, black=[(7, 3), (1, 1), (2, 2)], white=[(7, 4), (7, 5), (7, 6), (7, 7)]
    )
    ai = legacy.AI(player=BLACK, max_depth=4, branch=10, time_limit=4.0)
    assert ai.best_move(board) == (7, 8)


def test_baseline_answers_an_open_three(legacy) -> None:
    """对手活三（`_XXX_`）时必须应。

    不应的话对手下一手就成活四——活四有两个成五点，**挡不住**。
    所以「不应活三」是一个真正会输棋的错误，而不是风格问题。
    """
    board = _legacy_board(legacy, black=[(1, 1), (2, 2)], white=[(7, 5), (7, 6), (7, 7)])
    ai = legacy.AI(player=BLACK, max_depth=4, branch=10, time_limit=4.0)
    move = ai.best_move(board)
    assert move in {(7, 3), (7, 4), (7, 8), (7, 9)}, f"没有应活三，走了 {move}"


def test_two_immediate_threats_are_already_lost(legacy) -> None:
    """⭐ 一条被更正过的事实。

    传统引擎的堵截捷径只在「对手恰好有一个即杀点」时触发；有两个时它不堵，
    直接落进搜索。这看起来像个缺陷，我们一开始也是这么记的。

    **穷举之后发现不是。** 白方形成活四（两端 (7,3) 和 (7,8) 都能成五）之后，
    把黑方 225 格的每一手都试一遍：**没有任何一手能让白方失去即杀点，
    也没有任何一手能让黑方自己先成五**。这个局面本来就已经输了，
    堵不堵都一样，所以 `len(threats) == 1` 的写法是正确的。

    留着这条测试，是为了让这个结论有代码守着——免得将来又有人（包括我们自己）
    把它当成 bug 去"修"。
    """
    board = _legacy_board(legacy, white=[(7, 4), (7, 5), (7, 6), (7, 7)])
    threats = [(r, c) for (r, c) in board.candidates() if board.makes_five(r, c, WHITE)]
    assert sorted(threats) == [(7, 3), (7, 8)], "这个局面的性质变了，测试前提要重写"

    rescues = []
    for row in range(LEGACY_SPEC.rows):
        for col in range(LEGACY_SPEC.cols):
            if board.board[row][col] != EMPTY:
                continue
            board.place(row, col, BLACK)
            remaining = [
                (r, c) for (r, c) in board.candidates() if board.makes_five(r, c, WHITE)
            ]
            saves_by_winning = board.check_win(row, col)
            board.undo()
            if saves_by_winning or not remaining:
                rescues.append((row, col))

    assert rescues == [], f"居然存在自救着法 {rescues[:3]}——那这就真是个缺陷了"


# ---- 3. 适配器 ---------------------------------------------------------------


def test_adapter_plays_legal_moves_as_both_colors() -> None:
    """基准对手要能执黑也能执白——裁判会强制轮换。"""
    baseline = LegacyGomokuPlayer(time_limit=1.0)
    as_black = play_game(LEGACY_SPEC, baseline, RandomPlayer(1))
    as_white = play_game(LEGACY_SPEC, RandomPlayer(2), baseline)
    for record in (as_black, as_white):
        assert record.forfeit_reason is None, record.forfeit_reason
        assert record.plies > 0


def test_adapter_does_not_disturb_the_position() -> None:
    """选点期间不许改动传进去的局面。"""
    baseline = LegacyGomokuPlayer(time_limit=1.0)
    pos = MnkPosition(LEGACY_SPEC)
    for square in (112, 113, 97, 98):
        pos.make(square)
    before = (bytes(pos.cells), pos.side_to_move, pos.zobrist(), pos.ply)
    move = baseline.choose(pos)
    assert move in pos.legal_moves()
    assert (bytes(pos.cells), pos.side_to_move, pos.zobrist(), pos.ply) == before


def test_adapter_rejects_a_board_it_cannot_play() -> None:
    """规格对不上必须显式报错，不许默默下错棋。"""
    baseline = LegacyGomokuPlayer(time_limit=1.0)
    with pytest.raises(ValueError, match="只会下"):
        baseline.choose(MnkPosition(MnkSpec(9, 9, 5)))
    with pytest.raises(ValueError, match="只会下"):
        baseline.choose(MnkPosition(MnkSpec(15, 15, 5, allow_overline=False)))


def test_adapter_name_records_the_settings() -> None:
    """名字里带档位——两个不同强度的实例不能在天梯上被当成同一个对手。"""
    assert LegacyGomokuPlayer().name != LegacyGomokuPlayer(max_depth=6).name


def test_baseline_beats_random_decisively() -> None:
    """基准对手对随机必须碾压。这是它作为「基准」的下限。"""
    baseline = LegacyGomokuPlayer(time_limit=1.0)
    openings = random_openings(LEGACY_SPEC, plies=2, count=2, seed=5)
    result = play_match(LEGACY_SPEC, baseline, RandomPlayer(7), openings)
    assert result.games == 4
    assert result.losses == 0, f"输给了随机：{result.summary()}"
    assert result.wins == result.games
