"""把一个 m,n,k 游戏的博弈树**整棵算穷**，数清楚里面有什么。

这是 S1 第 0 章的证据来源。井字棋小到可以穷举，所以关于它的每一句话
都能被证明，而不是"跑了几盘看着对"。

穷举同时给出三样东西：
  * 局面数、对局数、终局的胜负分布 —— 和公开答案对得上才算规则写对了
  * 快实现与参考实现的逐局面比对 —— 证明 O(k) 的胜负判定没有偷工减料
  * Zobrist 指纹的实测碰撞数 —— 和生日问题的理论期望对照
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from decimal import Decimal, localcontext

from .position import MnkPosition
from .reference import replay, winner_by_full_scan
from .spec import BLACK, WHITE, MnkSpec
from .zobrist import ZOBRIST_BITS


@dataclass
class TreeCensus:
    """一次穷举的全部统计结果。"""

    spec_label: str
    max_ply: int | None

    #: 不同的可达局面数（含开局、含终局；同一个棋盘不同走法顺序只算一个）
    positions: int = 0
    #: 完整对局数（走法序列的条数，走到分出胜负或下满为止）
    games: int = 0
    #: 终局局面数
    terminal_positions: int = 0
    #: 终局局面里先手（黑）赢的、后手（白）赢的、和棋的
    black_wins: int = 0
    white_wins: int = 0
    draws: int = 0
    #: 博弈树里被访问过的节点总数（同一个局面走不同顺序到达会被重复计）
    nodes_visited: int = 0
    #: 快实现和参考实现给出不同答案的局面数。任何一次不一致都是致命错误。
    disagreements: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"规格            {self.spec_label}"
            + (f"（只到第 {self.max_ply} 手）" if self.max_ply is not None else ""),
            f"可达局面数      {self.positions:,}",
            f"完整对局数      {self.games:,}",
            f"博弈树节点数    {self.nodes_visited:,}",
            f"终局局面数      {self.terminal_positions:,}",
            f"  先手(X)胜     {self.black_wins:,}",
            f"  后手(O)胜     {self.white_wins:,}",
            f"  和棋          {self.draws:,}",
            f"规则实现不一致  {len(self.disagreements)}",
        ]
        return "\n".join(lines)


def census(
    spec: MnkSpec,
    max_ply: int | None = None,
    cross_check: bool = True,
) -> tuple[TreeCensus, dict[tuple[bytes, int], int]]:
    """穷举整棵博弈树。

    参数
    ----
    spec
        游戏规格。井字棋能整棵算穷；再大的盘必须给 `max_ply` 封顶。
    max_ply
        只走到第几手为止。None 表示走到底。
    cross_check
        是否对每个访问到的局面用参考实现（扫全盘）复核一遍胜负判定。
        关掉能快一倍多，但那就失去了这次穷举最重要的价值。

    返回
    ----
    (统计结果, 局面表)。局面表把每个可达局面的精确标识映射到它的 Zobrist 指纹，
    交给 `collision_study()` 做碰撞分析。
    """
    result = TreeCensus(spec_label=spec.label(), max_ply=max_ply)
    seen: dict[tuple[bytes, int], int] = {}
    pos = MnkPosition(spec)

    def visit() -> None:
        result.nodes_visited += 1
        key = pos.key()
        if key not in seen:
            seen[key] = pos.zobrist()
            result.positions += 1
            _classify_new_position(pos, result, cross_check)

        depth_capped = max_ply is not None and pos.ply >= max_ply
        if pos.is_terminal() or depth_capped:
            result.games += 1
            return

        for move in pos.legal_moves():
            pos.make(move)
            visit()
            pos.unmake()

    visit()
    return result, seen


def _classify_new_position(
    pos: MnkPosition, result: TreeCensus, cross_check: bool
) -> None:
    """统计一个**首次见到**的局面，并（可选）和参考实现对答案。"""
    fast_winner = pos.winner
    if cross_check:
        ref_cells = replay(pos.spec, pos.history)
        ref_winner = winner_by_full_scan(pos.spec, ref_cells)
        if list(ref_cells) != list(pos.cells):
            result.disagreements.append(f"棋盘不一致：走法 {list(pos.history)}")
        elif ref_winner != fast_winner:
            result.disagreements.append(
                f"胜负判定不一致：走法 {list(pos.history)}，"
                f"快实现={fast_winner} 参考实现={ref_winner}"
            )
        if pos.zobrist() != pos.rebuild_hash():
            result.disagreements.append(f"哈希不一致：走法 {list(pos.history)}")

    if not pos.is_terminal():
        return
    result.terminal_positions += 1
    if fast_winner == BLACK:
        result.black_wins += 1
    elif fast_winner == WHITE:
        result.white_wins += 1
    else:
        result.draws += 1


# ---- Zobrist 碰撞分析 -------------------------------------------------------


@dataclass(frozen=True)
class CollisionRow:
    """碰撞分析表的一行。"""

    bits: int
    distinct_positions: int
    zobrist_collisions: int
    control_collisions: int
    expected_collisions: float

    @property
    def zobrist_ratio(self) -> float:
        """Zobrist 实测 / 理论期望。"""
        if self.expected_collisions <= 0:
            return float("nan")
        return self.zobrist_collisions / self.expected_collisions

    @property
    def control_ratio(self) -> float:
        """对照组（SHA-256）实测 / 理论期望。"""
        if self.expected_collisions <= 0:
            return float("nan")
        return self.control_collisions / self.expected_collisions


def expected_collisions(n: int, bits: int) -> float:
    """生日问题的期望碰撞数：n 个局面丢进 2^bits 个槽，有多少个落在已占用的槽上。

    公式是 n − 2^b × (1 − (1 − 2^−b)^n)。
    用 Decimal 而不是 float 算，是因为位宽一大就会发生灾难性抵消——
    64 位下 (1 − 2^−64)^n 在双精度里直接等于 1.0，算出来的期望会变成 n 本身，
    离真值（约 10^−15）差了十几个数量级。
    """
    if n <= 0:
        return 0.0
    with localcontext() as ctx:
        # 位宽 64 时需要约 20 位有效数字，留足余量
        ctx.prec = 60
        slots = Decimal(1 << bits)
        occupied = slots * (Decimal(1) - (Decimal(1) - Decimal(1) / slots) ** n)
        return float(Decimal(n) - occupied)


def _control_hash(key: tuple[bytes, int]) -> int:
    """对照组哈希：拿局面的精确标识过一遍 SHA-256，取前 64 位。

    它和 Zobrist 的区别只有一个——**它不是异或线性的**。
    有了这一列，"Zobrist 偏离理论期望"才能被归因到 Zobrist 的结构上，
    而不是被归因到"井字棋局面集合本身就不随机"。
    """
    digest = hashlib.sha256(key[0] + bytes([key[1]])).digest()
    return int.from_bytes(digest[:8], "big")


def collision_study(
    seen: dict[tuple[bytes, int], int],
    bit_widths: tuple[int, ...] = (12, 14, 16, 18, 20, 24, 32, ZOBRIST_BITS),
) -> list[CollisionRow]:
    """把指纹截断到不同位宽，数实测碰撞数，和理论期望以及对照组比。

    为什么要截断：64 位下几千个局面撞不上的概率高到实测永远是 0，
    "0 次碰撞"证明不了随机性好，只证明了空间大。截短到十几位碰撞就会大量出现，
    这时实测数贴不贴合生日模型，才真正说得出点什么。

    ⚠️ 实测结论（井字棋 5478 个局面，见 S1 第 1 章）：
    **Zobrist 的低位截断明显不服从生日模型，而且随种子剧烈波动**——
    16 位下换五个种子，实测/理论从 0.46 一路跳到 3.38；同一批局面用 SHA-256
    做对照则一直贴在 1.0 附近。原因是 Zobrist 是异或线性的：只要某几个随机数
    异或出来的值恰好末尾有一串零，一整簇局面就会同时撞在一起。
    这条实测直接决定了置换表怎么设计——**低位只能用来选槽，不能用来判断
    "是不是同一个局面"，必须另存一份来自高位的校验键**（见 S1 第 3 章）。
    """
    n = len(seen)
    rows: list[CollisionRow] = []
    control = [_control_hash(key) for key in seen]
    for bits in bit_widths:
        mask = (1 << bits) - 1
        # "碰撞的局面数" = 总局面数 − 被占用的槽数
        zobrist_hit = n - len({h & mask for h in seen.values()})
        control_hit = n - len({h & mask for h in control})
        rows.append(
            CollisionRow(
                bits=bits,
                distinct_positions=n,
                zobrist_collisions=zobrist_hit,
                control_collisions=control_hit,
                expected_collisions=expected_collisions(n, bits),
            )
        )
    return rows


def format_collision_table(rows: list[CollisionRow]) -> str:
    header = (
        f"{'位宽':>4} {'局面数':>8} {'Zobrist':>9} {'比值':>6} "
        f"{'SHA256':>8} {'比值':>6} {'理论期望':>12}"
    )
    lines = [header, "-" * 60]
    for row in rows:
        show = row.expected_collisions >= 0.5
        z_ratio = f"{row.zobrist_ratio:.2f}" if show else "—"
        c_ratio = f"{row.control_ratio:.2f}" if show else "—"
        expected = (
            f"{row.expected_collisions:.2f}"
            if row.expected_collisions >= 0.01
            else f"{row.expected_collisions:.2e}"
        )
        lines.append(
            f"{row.bits:>4} {row.distinct_positions:>8,} "
            f"{row.zobrist_collisions:>9,} {z_ratio:>6} "
            f"{row.control_collisions:>8,} {c_ratio:>6} {expected:>12}"
        )
    return "\n".join(lines)
