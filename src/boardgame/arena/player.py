"""对局者：能在一个局面上选出一手棋的东西。

对战裁判不关心对手是搜索引擎、神经网络还是随机数——只要能选出一手合法棋就行。
这个接口从 S1 一直用到 SS1，中间不会变。

⚠️ **确定性对局者之间下棋，每一盘都会一模一样。**
两个不带随机的引擎从同一个开局出发，会走出完全相同的一盘，下一万盘也是同一盘。
所以对打测强度必须靠**开局多样性**（见 `referee.random_openings`），
这不是锦上添花，是让胜率有意义的前提。
"""

from __future__ import annotations

import random
from typing import Any, Protocol, Sequence

from ..search.alphabeta import alphabeta_root
from ..search.ordering import ExactOracle
from ..search.stats import SearchStats
from ..search.types import Evaluator, MoveOrder


class Player(Protocol):
    """一个能下棋的东西。"""

    @property
    def name(self) -> str:
        """人看的名字，会出现在对局记录和 Elo 天梯里。"""

    def choose(self, pos: Any) -> Any:
        """在当前局面上选一手棋。**不许改动传进来的局面**——用完必须还原。"""

    def reset(self) -> None:
        """开新的一盘之前调用。有内部状态（随机数、置换表）的对局者在这里清干净。"""


class RandomPlayer:
    """瞎走。所有强度的下界基准。"""

    __slots__ = ("_name", "seed", "_rng")

    def __init__(self, seed: int, name: str | None = None) -> None:
        self.seed = seed
        self._name = name or f"随机 seed={seed}"
        self._rng = random.Random(seed)

    @property
    def name(self) -> str:
        return self._name

    def reset(self) -> None:
        self._rng = random.Random(self.seed)

    def choose(self, pos: Any) -> Any:
        return self._rng.choice(list(pos.legal_moves()))


class SearchPlayer:
    """用 alpha-beta 搜索选棋。

    深度是它唯一的强度旋钮——同一个引擎不同深度互相对打，
    是验证 Elo 估计器的标准做法（强弱顺序已知，只是差多少未知）。

    平手走法的处理：分数相同的走法里**随机挑一个**，而不是永远挑第一个。
    这样两个同深度的引擎对打才不会每盘都一样。挑法由自带的随机数发生器
    决定，种子固定，所以整场比赛仍然可复现。
    """

    __slots__ = ("_name", "depth", "seed", "evaluate", "order", "_rng", "last_stats")

    def __init__(
        self,
        depth: int,
        *,
        seed: int = 0,
        evaluate: Evaluator | None = None,
        order: MoveOrder | None = None,
        name: str | None = None,
    ) -> None:
        self.depth = depth
        self.seed = seed
        self.evaluate = evaluate
        self.order = order
        self._name = name or f"alpha-beta 深度{depth}"
        self._rng = random.Random(seed)
        self.last_stats = SearchStats()

    @property
    def name(self) -> str:
        return self._name

    def reset(self) -> None:
        self._rng = random.Random(self.seed)

    def choose(self, pos: Any) -> Any:
        stats = SearchStats()
        scored = alphabeta_root(
            pos,
            self.depth,
            evaluate=self.evaluate,
            order=self.order,
            stats=stats,
            exact=True,
        )
        self.last_stats = stats
        best_value = scored[0][1]
        tied = [move for move, value in scored if value == best_value]
        return self._rng.choice(tied)


class PerfectPlayer:
    """查精确解表下棋，永不出错。只对能算穷的游戏存在（S1 只有井字棋这一档）。

    它是天梯的上界：任何引擎对它的胜率都不可能超过这个游戏的博弈值所允许的上限。
    """

    __slots__ = ("_name", "oracle", "seed", "_rng")

    def __init__(self, oracle: ExactOracle, *, seed: int = 0, name: str | None = None) -> None:
        self.oracle = oracle
        self.seed = seed
        self._name = name or "完美对局者"
        self._rng = random.Random(seed)

    @property
    def name(self) -> str:
        return self._name

    def reset(self) -> None:
        self._rng = random.Random(self.seed)

    def choose(self, pos: Any) -> Any:
        scored = self.oracle.move_values(pos)
        best_value = scored[0][1]
        tied = [move for move, value in scored if value == best_value]
        return self._rng.choice(tied)


class MctsPlayer:
    """用蒙特卡洛树搜索选棋。模拟次数是它唯一的强度旋钮。

    ⚠️ 它的胜负信号只有输/和/赢三档，**不带"几步之内"的信息**。
    所以它会挑一个能赢的走法，但不保证挑最快的那个；输定了的局面里
    也不会刻意拖延。这不是 bug，是原味 MCTS 的真实性质（见 S1 第 4 章的实测）。
    """

    __slots__ = ("_name", "engine")

    def __init__(self, engine: Any, name: str | None = None) -> None:
        self.engine = engine
        self._name = name or f"MCTS {engine.simulations} 次模拟"

    @property
    def name(self) -> str:
        return self._name

    def reset(self) -> None:
        self.engine.reset()

    def choose(self, pos: Any) -> Any:
        return self.engine.search(pos)


class ScriptedPlayer:
    """照着一串预定走法下棋，走完之后交给后备对局者。

    只用于测试和复现某一盘特定的棋。
    """

    __slots__ = ("_name", "_moves", "_index", "fallback")

    def __init__(self, moves: Sequence[Any], fallback: Player, name: str = "剧本") -> None:
        self._moves = list(moves)
        self._index = 0
        self.fallback = fallback
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def reset(self) -> None:
        self._index = 0
        self.fallback.reset()

    def choose(self, pos: Any) -> Any:
        if self._index < len(self._moves):
            move = self._moves[self._index]
            self._index += 1
            return move
        return self.fallback.choose(pos)
