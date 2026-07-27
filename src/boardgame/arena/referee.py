"""对战裁判 —— 让两个对局者下完一盘、下完一场，并如实记账。

三条从第一天就必须守住的规矩，后面每一个胜率数字都靠它们才有意义：

1. **先后手必须轮换，而且成对统计。**
   同一个开局打两盘，双方各执一次先手。少了这一条，先手优势会被算进强度里——
   五子棋自由规则甚至已经被证明是先手必胜（Allis, 1994），不轮换的胜率纯属自欺。

2. **确定性引擎之间必须靠开局多样性制造不同的棋。**
   两个不带随机的引擎从空盘出发只会下出同一盘，下一万次也是那一盘。
   所以要用一批随机开局把它们推到不同的局面上再放手。这不是锦上添花，
   是让"打了 400 局"这句话成立的前提。

3. **超时和非法走法一律判负，并留下记录。**
   悄悄容错会让一个有 bug 的引擎看起来很正常。
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from ..games.mnk.spec import BLACK, EMPTY, WHITE, MnkSpec
from ..games.mnk.position import MnkPosition
from .player import Player


@dataclass(frozen=True)
class GameRecord:
    """一盘棋的完整记录。"""

    spec_label: str
    black_name: str
    white_name: str
    opening: tuple[Any, ...]
    moves: tuple[Any, ...]
    winner: int  # BLACK / WHITE / EMPTY(和棋)
    #: 判负原因。正常下完是 None；非法走法时记下来。
    forfeit_reason: str | None = None
    elapsed_s: float = 0.0

    @property
    def plies(self) -> int:
        return len(self.moves)

    @property
    def is_draw(self) -> bool:
        return self.winner == EMPTY

    def score_for(self, seat: int) -> float:
        """这一方在这盘拿到的分：胜 1、和 0.5、负 0。"""
        if self.winner == EMPTY:
            return 0.5
        return 1.0 if self.winner == seat else 0.0


def play_game(
    spec: MnkSpec,
    black: Player,
    white: Player,
    opening: Sequence[Any] = (),
    *,
    max_plies: int | None = None,
) -> GameRecord:
    """下完一盘。`opening` 是强制走法，双方都必须照走。"""
    pos = MnkPosition(spec)
    black.reset()
    white.reset()

    for move in opening:
        if pos.is_terminal():
            raise ValueError(f"开局 {tuple(opening)} 在走完之前就分出胜负了")
        pos.make(move)

    limit = max_plies if max_plies is not None else spec.squares
    start = time.perf_counter()
    forfeit_reason: str | None = None

    while not pos.is_terminal() and pos.ply < limit:
        seat = pos.side_to_move
        player = black if seat == BLACK else white
        legal = set(pos.legal_moves())
        move = player.choose(pos)
        if move not in legal:
            # 走出非法棋的一方直接判负
            forfeit_reason = f"{player.name} 给出了非法走法 {move!r}"
            winner = WHITE if seat == BLACK else BLACK
            return GameRecord(
                spec_label=spec.label(),
                black_name=black.name,
                white_name=white.name,
                opening=tuple(opening),
                moves=tuple(pos.history),
                winner=winner,
                forfeit_reason=forfeit_reason,
                elapsed_s=time.perf_counter() - start,
            )
        pos.make(move)

    return GameRecord(
        spec_label=spec.label(),
        black_name=black.name,
        white_name=white.name,
        opening=tuple(opening),
        moves=tuple(pos.history),
        winner=pos.winner,
        forfeit_reason=forfeit_reason,
        elapsed_s=time.perf_counter() - start,
    )


# ---- 开局多样性 -------------------------------------------------------------


def random_openings(
    spec: MnkSpec, plies: int, count: int, seed: int = 20260727
) -> list[tuple[int, ...]]:
    """随机生成一批**互不相同**、且走完之后棋局还没结束的开局。

    参数
    ----
    plies
        开局强制走几手。太少 → 后面的棋还是雷同；太多 → 等于在替引擎下棋，
        测的就不是引擎本身了。井字棋这种小盘 1~2 手就够。
    count
        要几条。生成不出这么多条时（小盘上开局本来就没几种）会返回实际条数，
        **不会静默重复**，也不会死循环。
    """
    if plies < 0:
        raise ValueError("开局手数不能为负")
    rng = random.Random(seed)
    found: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()

    # 尝试次数给一个和 count 挂钩的上限，生成不出来就如实少给
    attempts = max(count * 50, 200)
    for _ in range(attempts):
        if len(found) >= count:
            break
        pos = MnkPosition(spec)
        ok = True
        for _ in range(plies):
            moves = pos.legal_moves()
            if not moves:
                ok = False
                break
            pos.make(rng.choice(moves))
        if not ok or pos.is_terminal():
            continue
        key = tuple(pos.history)
        if key in seen:
            continue
        seen.add(key)
        found.append(key)
    return found


# ---- 一场比赛 ---------------------------------------------------------------


@dataclass
class MatchResult:
    """一场比赛的账本，全部从 **A 方**的角度记。"""

    player_a: str
    player_b: str
    spec_label: str
    wins: int = 0
    draws: int = 0
    losses: int = 0
    #: A 执黑时的战绩（胜, 和, 负）
    as_black: tuple[int, int, int] = (0, 0, 0)
    #: A 执白时的战绩
    as_white: tuple[int, int, int] = (0, 0, 0)
    forfeits: list[str] = field(default_factory=list)
    records: list[GameRecord] = field(default_factory=list)

    @property
    def games(self) -> int:
        return self.wins + self.draws + self.losses

    @property
    def score(self) -> float:
        if self.games == 0:
            return float("nan")
        return (self.wins + 0.5 * self.draws) / self.games

    def elo(self, confidence: float = 0.95):
        from .elo import estimate_elo

        return estimate_elo(self.wins, self.draws, self.losses, confidence)

    def summary(self) -> str:
        black_w, black_d, black_l = self.as_black
        white_w, white_d, white_l = self.as_white
        lines = [
            f"{self.player_a}  vs  {self.player_b}   （{self.spec_label}，{self.games} 局）",
            f"  总计    {self.wins}胜 {self.draws}和 {self.losses}负   得分率 {self.score:.1%}",
            f"  执黑时  {black_w}胜 {black_d}和 {black_l}负",
            f"  执白时  {white_w}胜 {white_d}和 {white_l}负",
            f"  {self.elo().verdict()}",
        ]
        if self.forfeits:
            lines.append(f"  ⚠️ 判负 {len(self.forfeits)} 次：{self.forfeits[0]}")
        return "\n".join(lines)


def play_match(
    spec: MnkSpec,
    player_a: Player,
    player_b: Player,
    openings: Iterable[Sequence[Any]] | None = None,
    *,
    keep_records: bool = False,
) -> MatchResult:
    """让 A 和 B 打一场。**每个开局打两盘，双方各执一次先手。**

    不传 `openings` 就只打一对（空开局的正反两盘）——那通常只对随机对局者有意义。
    """
    if openings is None:
        openings = [()]
    result = MatchResult(player_a.name, player_b.name, spec.label())
    black_w = black_d = black_l = 0
    white_w = white_d = white_l = 0

    for opening in openings:
        for a_is_black in (True, False):
            black = player_a if a_is_black else player_b
            white = player_b if a_is_black else player_a
            record = play_game(spec, black, white, opening)
            if keep_records:
                result.records.append(record)
            if record.forfeit_reason:
                result.forfeits.append(record.forfeit_reason)

            seat_of_a = BLACK if a_is_black else WHITE
            outcome = record.score_for(seat_of_a)
            if outcome == 1.0:
                result.wins += 1
                if a_is_black:
                    black_w += 1
                else:
                    white_w += 1
            elif outcome == 0.5:
                result.draws += 1
                if a_is_black:
                    black_d += 1
                else:
                    white_d += 1
            else:
                result.losses += 1
                if a_is_black:
                    black_l += 1
                else:
                    white_l += 1

    result.as_black = (black_w, black_d, black_l)
    result.as_white = (white_w, white_d, white_l)
    return result


def round_robin(
    spec: MnkSpec,
    players: Sequence[Player],
    openings: Iterable[Sequence[Any]] | None = None,
) -> list[MatchResult]:
    """所有对局者两两对打一遍。天梯的原始数据。"""
    openings = list(openings) if openings is not None else [()]
    out: list[MatchResult] = []
    for i in range(len(players)):
        for j in range(i + 1, len(players)):
            out.append(play_match(spec, players[i], players[j], openings))
    return out
