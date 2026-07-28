"""蒙特卡洛树搜索（UCT）—— 不用评估函数也能下棋。

alpha-beta 有一个硬前提：**你得会给局面打分**。国际象棋能数子力，
围棋数不出来——盘上黑白多少子和谁会赢几乎没关系。这就是 MCTS 出现的原因：
它不问"这个局面值多少分"，只问"从这里随便下到底，我赢的比例是多少"。

四个步骤，每次模拟走一遍：

    选择（Selection）  从根往下走，每层挑 UCB 最高的孩子，直到碰上没展开完的节点
    扩展（Expansion）  给这个节点新长出一个孩子
    模拟（Simulation） 从新孩子开始随便乱下到终局，看谁赢
    回传（Backprop）   把这个结果沿路加回去，每上一层换一次手、翻一次符号

UCB 公式管的是"探索与利用"的平衡：

    分数 = 这个孩子目前的胜率  +  C × sqrt(ln(父节点访问次数) / 这个孩子的访问次数)

前一项让搜索多花时间在看起来好的分支上，后一项让访问次数少的分支也有机会被翻牌。
C 越大越爱探索。C = sqrt(2) 是理论上的经典取值（对应奖励落在 [0,1] 的情形）。

## 这一章的硬验收

MCTS 是个随机算法，没法像 alpha-beta 那样"逐位对答案"。但在能算穷的游戏上，
它有一个同样干净的验收：**模拟次数给足，它必须收敛到 alpha-beta 算出来的完美走法**。
收敛不了就是实现错了。S1 第 4 章那条"模拟次数 vs 与完美走法的一致率"曲线就是这么来的。

## 一个后面会反复用到的约定

每个节点存的胜率，都是**从这个节点轮到走棋的一方**看的。
所以父节点看孩子时要取负号——孩子眼里的好正是父亲眼里的坏。
S2 把随机模拟换成价值网络之后，这个约定一个字都不用改。
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any

from .types import MoveProvider

#: UCB 里探索项的系数。sqrt(2) 是奖励落在 [0,1] 时的经典取值；
#: 我们的胜负是 -1/0/+1（跨度 2），所以默认值按同样的道理放大一倍。
DEFAULT_EXPLORATION = math.sqrt(2.0) * 2.0


class Node:
    """搜索树上的一个节点。

    `value_sum` 是**从本节点轮到走棋的一方**看的累计得分，
    每次模拟加 +1（赢）/ 0（和）/ −1（输）。
    """

    __slots__ = ("move", "parent", "children", "untried", "visits", "value_sum")

    def __init__(self, move: Any, parent: "Node | None", untried: list[Any]) -> None:
        #: 从父节点走到这里的那一手。根节点是 None。
        self.move = move
        self.parent = parent
        self.children: list[Node] = []
        self.untried: list[Any] = untried
        self.visits = 0
        self.value_sum = 0.0

    @property
    def is_fully_expanded(self) -> bool:
        return not self.untried

    @property
    def mean_value(self) -> float:
        """本节点轮到走棋的一方的平均得分。没访问过时返回 0。"""
        if self.visits == 0:
            return 0.0
        return self.value_sum / self.visits

    def ucb_from_parent(self, exploration: float) -> float:
        """从**父节点**的角度给这个孩子打的 UCB 分数。

        注意 `-self.mean_value`：孩子的平均分是从孩子那一方看的，
        换到父亲这边要取负。少了这个负号，搜索会一路挑对自己最差的走法——
        这是 MCTS 最容易写错的一处，而且不报错。
        """
        if self.visits == 0:
            return float("inf")  # 没访问过的孩子优先翻牌
        assert self.parent is not None
        exploit = -self.mean_value
        explore = exploration * math.sqrt(math.log(self.parent.visits) / self.visits)
        return exploit + explore


@dataclass
class MctsStats:
    """一次搜索的统计。"""

    simulations: int = 0
    #: 树里一共长出多少节点
    nodes: int = 0
    #: 所有模拟走过的总步数（衡量随机模拟有多贵）
    rollout_plies: int = 0
    #: 根节点每个走法各被访问了多少次
    root_visits: dict[Any, int] = field(default_factory=dict)
    #: 根节点每个走法的平均得分（从根节点走棋方看）
    root_values: dict[Any, float] = field(default_factory=dict)

    def summary(self) -> str:
        ranked = sorted(self.root_visits.items(), key=lambda item: -item[1])
        head = "  ".join(
            f"{move}:{visits}({self.root_values.get(move, 0.0):+.2f})"
            for move, visits in ranked[:5]
        )
        return (
            f"模拟 {self.simulations:,}  树节点 {self.nodes:,}  "
            f"模拟总步数 {self.rollout_plies:,}\n  根节点访问分布（前五）：{head}"
        )


class MCTS:
    """UCT 版蒙特卡洛树搜索。

    参数
    ----
    simulations
        跑多少次模拟。这是它唯一的强度旋钮——次数越多越强，
        而且"想得越久越强"这条曲线是可以量出来的（S2 第 4 章那张图）。
    exploration
        UCB 里的 C。
    seed
        随机数种子。固定它，同样的输入跑两次必须给出完全一样的结果——
        随机算法也必须可复现，否则没法验证任何改动。
    final_choice
        最后选哪一手：
        `"visits"` 挑访问次数最多的（业界默认，抗噪声）；
        `"value"`  挑平均分最高的（更容易被少数几次幸运模拟带偏）。
    candidates
        候选点生成器（见 `search.types.MoveProvider`）。**树的展开和随机模拟都用它。**
        不给就用 `pos.legal_moves()` 的全部走法。

        ⚠️ 这个口子在五子棋上是生死攸关的：15×15 开局有 225 个合法点，
        2000 次模拟摊下去每个走法只轮到 **9 次**——统计上什么也分不出来。
        限制到已有棋子附近之后，同样的预算才落到有意义的少数点上。
        代价和 alpha-beta 那边一样：**它会漏解**，不是剪枝。
    """

    __slots__ = (
        "simulations",
        "exploration",
        "seed",
        "final_choice",
        "candidates",
        "_rng",
        "last_stats",
    )

    def __init__(
        self,
        simulations: int = 1_000,
        *,
        exploration: float = DEFAULT_EXPLORATION,
        seed: int = 0,
        final_choice: str = "visits",
        candidates: MoveProvider | None = None,
    ) -> None:
        if simulations < 1:
            raise ValueError(f"模拟次数至少是 1，收到 {simulations}")
        if final_choice not in ("visits", "value"):
            raise ValueError(f"final_choice 只能是 'visits' 或 'value'，收到 {final_choice!r}")
        self.simulations = simulations
        self.exploration = exploration
        self.seed = seed
        self.final_choice = final_choice
        self.candidates = candidates
        self._rng = random.Random(seed)
        self.last_stats = MctsStats()

    def reset(self) -> None:
        self._rng = random.Random(self.seed)

    # ---- 主循环 ------------------------------------------------------------

    def search(self, pos: Any) -> Any:
        """在 `pos` 上跑完全部模拟，返回选中的一手。

        ⚠️ 搜索期间会在 `pos` 上反复 make/unmake，**结束时保证还原**。
        """
        if pos.is_terminal():
            raise ValueError("终局局面没有可选的走法")

        stats = MctsStats(simulations=self.simulations)
        root = Node(move=None, parent=None, untried=list(self._moves(pos, 0)))
        stats.nodes = 1

        for _ in range(self.simulations):
            node = root
            depth = 0

            # 1. 选择：一路挑 UCB 最高的孩子，直到碰上还没展开完的节点或终局
            while node.is_fully_expanded and node.children and not pos.is_terminal():
                node = max(node.children, key=lambda c: c.ucb_from_parent(self.exploration))
                pos.make(node.move)
                depth += 1

            # 2. 扩展：长出一个新孩子
            if not pos.is_terminal() and node.untried:
                move = node.untried.pop(self._rng.randrange(len(node.untried)))
                pos.make(move)
                depth += 1
                child = Node(move=move, parent=node, untried=list(self._moves(pos, depth)))
                node.children.append(child)
                node = child
                stats.nodes += 1

            # 3. 模拟：从这里随便下到底
            if pos.is_terminal():
                value = float(pos.terminal_value())
            else:
                value, plies = self._rollout(pos)
                stats.rollout_plies += plies

            # 4. 回传：每上一层换一次手，翻一次符号
            while node is not None:
                node.visits += 1
                node.value_sum += value
                value = -value
                node = node.parent

            for _ in range(depth):
                pos.unmake()

        for child in root.children:
            stats.root_visits[child.move] = child.visits
            # 根节点走棋方看这一手的价值 = 孩子平均分取负
            stats.root_values[child.move] = -child.mean_value
        self.last_stats = stats

        return self._pick(root)

    def _pick(self, root: Node) -> Any:
        if not root.children:
            raise RuntimeError("根节点一个孩子都没有——模拟次数是不是给成 0 了？")
        if self.final_choice == "visits":
            best = max(root.children, key=lambda c: (c.visits, -c.mean_value))
        else:
            best = max(root.children, key=lambda c: (-c.mean_value, c.visits))
        return best.move

    def _moves(self, pos: Any, ply: int):
        """这一层愿意考虑的走法。不给候选点生成器时就是全部合法走法。"""
        if self.candidates is None:
            return pos.legal_moves()
        return self.candidates(pos, ply)

    def _rollout(self, pos: Any) -> tuple[float, int]:
        """从当前局面随便下到终局，返回 `(得分, 走了几步)`。

        得分是**从进入模拟时轮到走棋的一方**看的。做法：拿终局局面自己的
        终局分，再按走过的步数奇偶翻符号——走了奇数步就换了手，要取负。
        """
        plies = 0
        while not pos.is_terminal():
            moves = self._moves(pos, plies)
            pos.make(moves[self._rng.randrange(len(moves))])
            plies += 1
        value = float(pos.terminal_value())
        for _ in range(plies):
            pos.unmake()
        return (value if plies % 2 == 0 else -value), plies
