"""传统派五子棋引擎 —— 把 S1 的搜索工程用到五子棋上。

和 `legacy/` 那份基准对手比，**评估函数一分不差**（见 `mnk_patterns`），
换掉的全是搜索侧的东西：

| | legacy 基准对手 | 本引擎 |
|---|---|---|
| 评估 | 每次扫全盘 | 增量维护，只重算受影响的四条线 |
| 置换表 | 无 | 有（S1 第3章那套：低位选槽、高位校验、三种界） |
| 走法排序 | 局部攻防分 | 局部攻防分 + 置换表记的最佳走法 |
| 算杀 | 无 | VCF（连续冲四），分支极窄、能算很深 |
| 时间控制 | 迭代加深 + 超时 | 同左 |

这样设计是为了让第 1 章的胜率**可归因**：赢了就是搜索工程的功劳，
因为评估那一侧一个字都没动。

⚠️ **本引擎会漏解。** 它只看已有棋子附近的空点（邻域裁剪），
并且把每个节点的候选数截到前若干个。这不是剪枝（剪枝的定义是"少算但答案不变"），
而是拿正确性换速度的取舍——15×15 开局有 225 个合法点，全看的话一层都搜不完。
凡是用了它的结论都要写明这一点。
"""

from __future__ import annotations

import time
from typing import Any, Sequence

from ..games.mnk.position import MnkPosition, wins_at
from ..games.mnk.spec import EMPTY, MnkSpec, opponent
from ..search.alphabeta_tt import alphabeta_tt
from ..search.scores import NEG_INF, WIN_THRESHOLD
from ..search.stats import SearchStats
from ..search.timeout import NodeLimitReached, SearchTimeout, deadline_after
from ..search.timeout import check as check_deadline
from ..search.transposition import TranspositionTable
from .mnk_patterns import PatternEvaluator, score_line

#: 候选点的邻域半径：只看距已有棋子这么远以内的空点。
#: 2 是五子棋引擎的常用取值——五连最长跨 5 格，半径 2 足够覆盖所有有意义的延伸点。
DEFAULT_RADIUS = 2

#: 每个节点最多展开多少个候选。截断是漏解的主要来源，但不截就搜不动。
DEFAULT_BRANCH = 10

#: 主搜索的最大深度（迭代加深的上限）。
DEFAULT_DEPTH = 4

#: 每手的时间上限（秒）。到点就用上一层完成的结果。
DEFAULT_TIME_LIMIT = 4.0

#: VCF 算杀最多往下追几个回合（一个回合 = 我冲四 + 对方挡）。
DEFAULT_VCF_DEPTH = 8

#: 置换表大小的二次幂。2^18 = 26 万条，五子棋一手搜下来足够。
DEFAULT_TABLE_BITS = 18

#: 一手棋的总预算里，分给 VCF 算杀的比例，其余留给主搜索。
#: 算杀的分支很窄但**深度不设限**，在四三满盘的局面上可以炸开——
#: S2 第1章实测过一场对打里有一手在算杀上烧了近 3 小时。
#: 给它一半预算是个折中：够找到常见的连续冲四，又不至于把主搜索饿死。
VCF_BUDGET_SHARE = 0.5

#: 局部打分时，以落点为中心朝一个方向各看几格。
#: 4 是因为五连跨 5 格：中心加两边各 4 格，任何穿过中心的五连都在窗口里。
_WINDOW_RADIUS = 4


# ---- 局部战术判断 ------------------------------------------------------------


def five_points(pos: MnkPosition, player: int, squares: Sequence[int]) -> list[int]:
    """`squares` 里哪些空点，`player` 落下去就立刻连成五。"""
    cells = pos.cells
    spec = pos.spec
    found = []
    for square in squares:
        if cells[square] != EMPTY:
            continue
        cells[square] = player
        if wins_at(spec, cells, square, player):
            found.append(square)
        cells[square] = EMPTY
    return found


def point_score(pos: MnkPosition, square: int, player: int) -> int:
    """假设 `player` 落在 `square`，这一点在四个方向上的局部棋型分。

    只看穿过这一点的四条短窗口，代价是常数级——用于走法排序，不是用于评估局面。
    口径和 legacy 的 `point_score` 一致。
    """
    spec = pos.spec
    cells = pos.cells
    rows, cols = spec.rows, spec.cols
    row, col = divmod(square, cols)
    total = 0
    for d_row, d_col in ((1, 0), (0, 1), (1, 1), (1, -1)):
        glyphs = []
        for step in range(-_WINDOW_RADIUS, _WINDOW_RADIUS + 1):
            if step == 0:
                glyphs.append("X")  # 假设自己落在这里
                continue
            r, c = row + step * d_row, col + step * d_col
            if not (0 <= r < rows and 0 <= c < cols):
                glyphs.append("O")  # 出界当成被堵
                continue
            piece = cells[r * cols + c]
            glyphs.append("X" if piece == player else ("_" if piece == EMPTY else "O"))
        total += score_line("".join(glyphs))
    return total


def neighbourhood(pos: MnkPosition, radius: int = DEFAULT_RADIUS) -> list[int]:
    """距已有棋子 `radius` 之内的全部空点。空盘时返回正中一点。

    ⚠️ 这是**取舍**不是剪枝：裁掉的点里可能藏着最好的一手。
    """
    spec = pos.spec
    if pos.ply == 0:
        return [spec.square(spec.rows // 2, spec.cols // 2)]
    cells = pos.cells
    rows, cols = spec.rows, spec.cols
    found: set[int] = set()
    for stone in pos.history:
        row, col = divmod(stone, cols)
        for d_row in range(-radius, radius + 1):
            r = row + d_row
            if not (0 <= r < rows):
                continue
            for d_col in range(-radius, radius + 1):
                c = col + d_col
                if 0 <= c < cols:
                    square = r * cols + c
                    if cells[square] == EMPTY:
                        found.add(square)
    return sorted(found)


# ---- 让搜索能看见评估分 ------------------------------------------------------


class EvaluatedPosition:
    """把局面和增量评估器绑在一起，一起 make / unmake。

    S1 的搜索只认 `Position` 协议、自己调 `make` / `unmake`，
    所以要让增量评估跟上，最干净的办法就是套一层：搜索照常操作这个对象，
    它在转发的同时把评估器也推进一步。

    ⛔ 不要绕过它直接动里面那个 `MnkPosition`——那样评估器就和棋盘脱节了，
    而且不会报错。
    """

    __slots__ = ("position", "evaluator")

    def __init__(self, position: MnkPosition, evaluator: PatternEvaluator | None = None) -> None:
        self.position = position
        self.evaluator = evaluator or PatternEvaluator(position.spec)
        # 评估器从空盘起步，把已经走过的棋补上
        for square in position.history:
            self.evaluator.apply(position.cells, square)

    # -- 转发 --
    @property
    def spec(self) -> MnkSpec:
        return self.position.spec

    @property
    def cells(self):
        return self.position.cells

    @property
    def history(self):
        return self.position.history

    @property
    def side_to_move(self) -> int:
        return self.position.side_to_move

    @property
    def ply(self) -> int:
        return self.position.ply

    @property
    def winner(self) -> int:
        return self.position.winner

    def legal_moves(self):
        return self.position.legal_moves()

    def is_terminal(self) -> bool:
        return self.position.is_terminal()

    def terminal_value(self) -> int:
        return self.position.terminal_value()

    def zobrist(self) -> int:
        return self.position.zobrist()

    def key(self):
        return self.position.key()

    # -- 同步推进 --
    def make(self, square: int) -> None:
        self.position.make(square)
        self.evaluator.apply(self.position.cells, square)

    def unmake(self) -> None:
        self.position.unmake()
        self.evaluator.undo()

    def score(self) -> int:
        """当前轮到走棋一方的静态评估分。"""
        return self.evaluator.score_for(self.position.side_to_move)


#: 静态评估分的上限，必须**严格小于**搜索的胜负分阈值。
#:
#: ⛔ 这不是可有可无的保险，是一个实测过的 bug 的修法。
#: 棋型分的量程最高到 1,000 万（五连），而搜索侧判断"这是不是杀棋分"的阈值只有
#: 998,976。两个活四的静态评估就有 1,202,000，已经越过阈值——于是置换表会把它
#: 当成杀棋分去做按步数的缩放。实测：在 ply=3 存入 1,202,000，在 ply=7 读出来
#: 变成 1,201,996。而置换表存在的意义就是给不同分支复用，同一个局面在不同 ply
#: 被查到是常态不是例外，所以这个漂移会实实在在污染搜索。
#:
#: 夹紧只影响那些静态分已经大到离谱的局面（那种局面早就赢定了，
#: 差几分不影响选点），代价可以忽略。
EVAL_LIMIT = WIN_THRESHOLD - 1


def _evaluate(pos: EvaluatedPosition) -> int:
    """静态评估，并夹在胜负分阈值以内。"""
    raw = pos.score()
    if raw > EVAL_LIMIT:
        return EVAL_LIMIT
    if raw < -EVAL_LIMIT:
        return -EVAL_LIMIT
    return raw


# ---- 引擎 --------------------------------------------------------------------


class ClassicGomokuEngine:
    """棋型评估 + alpha-beta + 置换表 + VCF 算杀。"""

    __slots__ = (
        "spec",
        "depth",
        "branch",
        "time_limit",
        "radius",
        "vcf_depth",
        "table",
        "last_stats",
        "last_vcf_hit",
        "vcf_timeouts",
        "vcf_node_limits",
        "vcf_nodes",
        "last_vcf_nodes",
        "moves_played",
        "_deadline",
        "_vcf_left",
    )

    def __init__(
        self,
        spec: MnkSpec,
        *,
        depth: int = DEFAULT_DEPTH,
        branch: int = DEFAULT_BRANCH,
        time_limit: float = DEFAULT_TIME_LIMIT,
        radius: int = DEFAULT_RADIUS,
        vcf_depth: int = DEFAULT_VCF_DEPTH,
        vcf_nodes: int | None = None,
        table_bits: int = DEFAULT_TABLE_BITS,
    ) -> None:
        self.spec = spec
        self.depth = depth
        self.branch = branch
        self.time_limit = time_limit
        self.radius = radius
        self.vcf_depth = vcf_depth
        #: 算杀最多展开多少个节点。`None` = 不限（只受深度和时限约束）。
        #:
        #: ⚠️ 为什么要有这个：VCF 的分支不像它看上去那么窄。
        #: 「对手只有一个应手」保证的是**应手**唯一，不是**冲四点**唯一——
        #: 一个满是三四的局面上，我方可选的冲四点能有几十个，深度 8 就是几十的 8 次方。
        #: 时限能兜住它，但时限会让搜索不可复现（见 `search.timeout.NodeLimitReached`）。
        #: 造训练数据要的是**可复现**的上限，所以这里给一个数节点的闸门。
        self.vcf_nodes = vcf_nodes
        self.table = TranspositionTable(size_bits=table_bits)
        self.last_stats = SearchStats()
        #: 上一手是不是靠算杀找到的。用来统计 VCF 的贡献。
        self.last_vcf_hit = False
        #: 算杀被**时限**掐掉过多少次。⛔ 这个数字大 = 算杀在爆炸，
        #: 说明「深度不设限的 VCF」在当前局面分布上撑不住。
        self.vcf_timeouts = 0
        #: 算杀被**节点上限**掐掉过多少次。和上面那个分开记，才知道是哪个闸门在起作用。
        self.vcf_node_limits = 0
        #: 上一次算杀展开了多少节点。用来给 `vcf_nodes` 定值：
        #: 先不设限跑一批棋，看这个数的分布，再挑一个盖住绝大多数的阈值。
        self.last_vcf_nodes = 0
        #: 一共选过多少手。和上面两个一起看才有意义（比例）。
        self.moves_played = 0
        self._deadline = 0.0
        self._vcf_left = 0

    # -- 候选点与排序 --

    def _candidates(self, pos: Any, ply: int) -> list[int]:
        """搜索用的候选点：邻域内的空点，按局部攻防分排序后截断。"""
        raw = neighbourhood(_raw(pos), self.radius)
        if not raw:
            return []
        player = pos.side_to_move
        other = opponent(player)
        base = _raw(pos)
        scored = [
            (point_score(base, square, player) + point_score(base, square, other), square)
            for square in raw
        ]
        scored.sort(reverse=True)
        return [square for _, square in scored[: self.branch]]

    # -- VCF 算杀 --

    def find_vcf(
        self,
        pos: MnkPosition,
        player: int,
        depth: int | None = None,
        *,
        deadline: float | None = None,
    ) -> int | None:
        """连续冲四算杀：只走能造成「下一手就成五」的着法，逼对手唯一应手。

        因为对手每一步只有一个合法应对，分支极窄，所以能算得比主搜索深得多。
        找到就返回第一手，找不到返回 None。

        ⚠️ 「找不到」有**四种**可能，报结论时要分清：
        ① 真的没有连续冲四杀；
        ② 有 VCT（冲四加活三）但没有纯 VCF——本函数不找 VCT；
        ③ **时间用完了**。深度不设限的算杀在四三满盘的局面上会炸，
           所以必须给它一个 deadline，超时就当作「这一手没找到」。
        ④ **节点数用完了**（只在设了 `vcf_nodes` 时才可能）。
           和③是同一件事的两种闸门：③跟着钟走、④跟着工作量走。
        """
        self._vcf_left = self.vcf_nodes if self.vcf_nodes is not None else -1
        self.last_vcf_nodes = 0
        try:
            return self._vcf(
                pos, player, self.vcf_depth if depth is None else depth, deadline
            )
        except NodeLimitReached:
            self.vcf_node_limits += 1
            return None
        except SearchTimeout:
            self.vcf_timeouts += 1
            return None

    def _vcf(
        self, pos: MnkPosition, player: int, depth: int, deadline: float | None = None
    ) -> int | None:
        check_deadline(deadline)
        # -1 = 不限；否则每进一个节点扣一个额度，扣光就停。
        # ⚠️ 先扣额度再记数：被拒之门外的那个节点不算"展开过"，
        #    否则 last_vcf_nodes 会永远比上限多 1，看着像闸门没生效。
        if self._vcf_left >= 0:
            if self._vcf_left == 0:
                raise NodeLimitReached
            self._vcf_left -= 1
        self.last_vcf_nodes += 1
        if depth <= 0:
            return None
        other = opponent(player)
        area = neighbourhood(pos, self.radius)

        # 先看有没有直接成五
        immediate = five_points(pos, player, area)
        if immediate:
            return immediate[0]

        for move in area:
            pos.make(move)
            try:
                threats = five_points(pos, player, neighbourhood(pos, self.radius))
                if not threats:
                    continue  # 这一手没造成冲四，不算强制着，VCF 不走它
                if len(threats) >= 2:
                    return move  # 双四：对手挡不过来
                block = threats[0]

                # 对手若自己有成五点，他直接赢，不会来挡
                if five_points(pos, other, neighbourhood(pos, self.radius)):
                    continue

                pos.make(block)
                try:
                    if pos.winner == other:
                        continue
                    if self._vcf(pos, player, depth - 1, deadline) is not None:
                        return move
                finally:
                    pos.unmake()
            finally:
                pos.unmake()
        return None

    # -- 主入口 --

    def best_move(self, pos: Any) -> int:
        """选一手。顺序是：直接成五 → 挡对手成五 → 算杀 → 主搜索。

        ⛔ **整手棋只有一个时间预算**，算杀和主搜索分着用。
        以前算杀不受时限管，结果在四三满盘的局面上能烧掉几小时——
        引擎在锦标赛里超时判负，在对打脚本里则是把整场比赛堵死。
        """
        base = _raw(pos)
        move_deadline = deadline_after(self.time_limit)
        self.moves_played += 1
        player = base.side_to_move
        other = opponent(player)
        self.last_vcf_hit = False

        if base.ply == 0:
            return self.spec.square(self.spec.rows // 2, self.spec.cols // 2)

        area = neighbourhood(base, self.radius)
        if not area:
            legal = base.legal_moves()
            if not legal:
                raise ValueError("没有合法走法")
            return legal[0]

        # 1. 自己一步成五
        mine = five_points(base, player, area)
        if mine:
            return mine[0]

        # 2. 对手一步成五：只有一个点时才有堵的意义
        #    （两个及以上时局面已经必败，堵哪个都一样——见 S2 第0章的穷举结论）
        theirs = five_points(base, other, area)
        if len(theirs) == 1:
            return theirs[0]

        # 3. 算杀（只分到一部分预算，剩下的留给主搜索）
        vcf_deadline = min(
            move_deadline, deadline_after(self.time_limit * VCF_BUDGET_SHARE)
        )
        killer = self.find_vcf(base, player, deadline=vcf_deadline)
        if killer is not None:
            self.last_vcf_hit = True
            return killer

        # 4. 主搜索：迭代加深 + 置换表，用剩下的时间
        return self._search(pos, area, deadline=move_deadline)

    def _search(
        self, pos: Any, area: Sequence[int], deadline: float | None = None
    ) -> int:
        evaluated = pos if isinstance(pos, EvaluatedPosition) else EvaluatedPosition(_raw(pos))
        stats = SearchStats()
        self.table.clear()
        self._deadline = deadline if deadline is not None else deadline_after(self.time_limit)

        ordered = self._candidates(evaluated, 0)
        best_move = ordered[0] if ordered else area[0]

        for depth in range(2, self.depth + 1):
            alpha = NEG_INF
            current_best = None
            timed_out = False
            for move in ordered:
                if time.perf_counter() > self._deadline:
                    timed_out = True
                    break
                evaluated.make(move)
                try:
                    score = -alphabeta_tt(
                        evaluated,
                        depth - 1,
                        NEG_INF,
                        -alpha,
                        table=self.table,
                        evaluate=_evaluate,
                        candidates=self._candidates,
                        deadline=self._deadline,
                        stats=stats,
                        ply=1,
                    )
                except SearchTimeout:
                    # 这一层没搜完，丢掉本层的半成品，用上一层的结果
                    timed_out = True
                    break
                finally:
                    evaluated.unmake()
                if current_best is None or score > alpha:
                    alpha = score
                    current_best = move
            if current_best is not None:
                best_move = current_best
                # 把当前最优提到最前，下一层剪枝更快
                ordered = [best_move] + [m for m in ordered if m != best_move]
                if alpha >= WIN_THRESHOLD:
                    break
            if timed_out:
                break

        self.last_stats = stats
        return best_move


def _raw(pos: Any) -> MnkPosition:
    """从可能被包过一层的局面里取出底层的 MnkPosition。"""
    return pos.position if isinstance(pos, EvaluatedPosition) else pos


# ---- 包成对局者 --------------------------------------------------------------


class ClassicGomokuPlayer:
    """让 `ClassicGomokuEngine` 能进对战裁判。"""

    __slots__ = ("_name", "engine")

    def __init__(self, spec: MnkSpec, *, name: str | None = None, **kwargs: Any) -> None:
        self.engine = ClassicGomokuEngine(spec, **kwargs)
        depth = self.engine.depth
        branch = self.engine.branch
        self._name = name or f"新引擎 depth{depth}/branch{branch}+TT+VCF"

    @property
    def name(self) -> str:
        return self._name

    def reset(self) -> None:
        self.engine.table.clear()

    def choose(self, pos: Any) -> int:
        return self.engine.best_move(pos)


__all__ = [
    "ClassicGomokuEngine",
    "ClassicGomokuPlayer",
    "EvaluatedPosition",
    "find_vcf",
    "five_points",
    "neighbourhood",
    "point_score",
]


def find_vcf(
    pos: MnkPosition, player: int, *, depth: int = DEFAULT_VCF_DEPTH, radius: int = DEFAULT_RADIUS
) -> int | None:
    """独立调用的算杀入口（不需要先造引擎）。"""
    engine = ClassicGomokuEngine(pos.spec, vcf_depth=depth, radius=radius)
    return engine.find_vcf(pos, player, depth)
