"""生成监督学习的训练数据 —— 让传统引擎自己跟自己下棋，把它的选择记下来。

S2 第 2 章的结论是：MCTS 的墙在**估值**那一侧，随机模拟看不见「必须挡」这种事。
所以第 3 章要造一个网络来代替随机模拟。但从零自对弈强化学习起步太慢，
先走一步**监督热启动**：拿一个已经会下棋的老师（第 1 章那个传统引擎），
让网络先学会模仿它。

⚠️ **这是"作弊"式的加速，不是 AlphaZero。** 真正的 AlphaZero 从随机权重开始、
不看任何人类或程序的棋谱。这一步的意义是：
  * 先把整条管线（数据格式、网络、训练、评估）跑通，bug 在这一层暴露干净；
  * 给后面的从零自对弈一个**对照组**——同样的算力，热启动能走多远、从零能走多远。
第 5 章会把这个对照做出来。

## 每条样本是什么

  * **局面**  —— 编码成几层棋盘平面（见 `encode`）
  * **老师的选择** —— 传统引擎在这个局面下选的那一手（策略头的学习目标）
  * **这盘棋的结果** —— 从当前走棋方看的 +1 / 0 / −1（价值头的学习目标）

⛔ 价值目标用的是**整盘棋的最终结果**，不是老师的评估分。理由：评估分是老师的主观
看法，学它等于学一个手写函数；而胜负是客观事实。这也是 AlphaZero 的做法。

⚠️ **但这里有一处必须说清的噪声。** 我们往对局里掺了四分之一的随机手（见 `play_teacher_game`
里 `exploration` 那段），而胜负标签是整盘棋的结果。于是完全可能出现这种事：
老师下了一手好棋、被标成 −1，只因为**后面某一手随机棋把棋输掉了**。
换句话说价值头的目标里带着一层和该局面无关的噪声，噪声量随扰动率上升。

不去修它，是因为两条路都更糟：扰动调小 → 棋谱重复、策略头学成背诵；
改用老师的评估分当目标 → 又回到"学一个手写函数"。
AlphaZero 里这个问题会自然消解，因为那时"随机手"来自网络自己的策略分布、
不是均匀乱下，且训练与对局同分布。第 5 章会回来看这一点。

## 落盘存的是棋谱，不是编码好的平面

存棋谱（一串走法 + 哪几手是老师下的 + 谁赢了）有两个好处：体积小几百倍；
**改了编码方式不用重新生成数据**——重放一遍棋谱就能得到新的平面。
生成一局要几秒（老师每手要搜索），重放一局是毫秒级。
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator, Sequence

from ..games.mnk.spec import BLACK, EMPTY, MnkSpec, opponent

#: 编码成几层平面。含义见 `encode`。
PLANES = 4


def encode(cells: Sequence[int], side_to_move: int, last_move: int | None, spec: MnkSpec):
    """把局面编码成 `PLANES × 行 × 列` 的浮点平面。

    四层分别是：
        0  我方的子（轮到走棋的那一方）
        1  对方的子
        2  上一手落在哪（只有一个 1；开局全 0）
        3  轮到谁走（全 1 表示黑走，全 0 表示白走）

    ⚠️ 第 0/1 层是**相对**的（"我方/对方"）而不是绝对的（"黑/白"），
    这样网络学到的东西对两种颜色通用，训练样本等于翻倍。
    第 3 层仍然给出绝对颜色，因为五子棋先手有实打实的优势
    （15×15 自由规则已被证明先手必胜），网络需要知道自己是哪一方。
    """
    size = spec.squares
    planes = [[0.0] * size for _ in range(PLANES)]
    other = opponent(side_to_move)
    for square in range(size):
        piece = cells[square]
        if piece == side_to_move:
            planes[0][square] = 1.0
        elif piece == other:
            planes[1][square] = 1.0
    if last_move is not None:
        planes[2][last_move] = 1.0
    if side_to_move == BLACK:
        planes[3] = [1.0] * size
    return planes


@dataclass
class Sample:
    """一条训练样本。"""

    planes: list[list[float]]
    #: 老师选的那一手（格子编号）——策略头的目标
    move: int
    #: 这盘棋的最终结果，从**这一手的走棋方**看：+1 赢 / 0 和 / −1 输
    outcome: float


@dataclass(frozen=True)
class GameRecord:
    """一局老师自对弈的完整棋谱。这是落盘的单位。"""

    #: 从空盘开始的全部走法（含开局和扰动的那几手）
    moves: tuple[int, ...]
    #: `moves` 里哪几个下标是老师下的——只有这些位置产生训练样本
    taught: tuple[int, ...]
    #: 赢家：BLACK / WHITE / EMPTY(和棋或走满)
    winner: int

    def to_json(self) -> dict:
        return {
            "moves": list(self.moves),
            "taught": list(self.taught),
            "winner": self.winner,
        }

    @staticmethod
    def from_json(blob: dict) -> "GameRecord":
        return GameRecord(
            moves=tuple(blob["moves"]),
            taught=tuple(blob["taught"]),
            winner=int(blob["winner"]),
        )


@dataclass
class GenerationStats:
    games: int = 0
    samples: int = 0
    black_wins: int = 0
    white_wins: int = 0
    draws: int = 0
    plies: list[int] = field(default_factory=list)

    def add(self, record: GameRecord) -> None:
        self.games += 1
        self.samples += len(record.taught)
        self.plies.append(len(record.moves))
        if record.winner == BLACK:
            self.black_wins += 1
        elif record.winner == EMPTY:
            self.draws += 1
        else:
            self.white_wins += 1

    def summary(self) -> str:
        average = sum(self.plies) / len(self.plies) if self.plies else 0.0
        return (
            f"{self.games} 局 / {self.samples:,} 条样本   "
            f"黑胜 {self.black_wins} 白胜 {self.white_wins} 和 {self.draws}   "
            f"平均 {average:.0f} 手"
        )


def play_teacher_game(
    spec: MnkSpec,
    teacher_factory,
    opening: Sequence[int],
    rng: random.Random,
    exploration: float,
    max_plies: int | None = None,
) -> GameRecord:
    """让老师自己跟自己下一盘，返回棋谱。

    参数
    ----
    exploration
        以这个概率不走老师的选择，改走一个随机的邻域点。

        ⚠️ **这个参数不是可有可无的。** 老师是确定性的（固定深度、不看时钟），
        同一个开局永远下出同一盘棋；不加扰动的话，几万条样本里全是那几十盘棋的重复，
        网络会把它们背下来而不是学会下棋。扰动过的那一手**不进训练集**
        （我们要学的是老师的判断，不是随机噪声），但它之后的局面会因此各不相同。
    """
    from ..engines.mnk_classic import neighbourhood
    from ..games.mnk.position import MnkPosition

    pos = MnkPosition(spec)
    for move in opening:
        pos.make(move)

    teacher = teacher_factory()
    taught: list[int] = []
    limit = max_plies if max_plies is not None else spec.squares

    while not pos.is_terminal() and pos.ply < limit:
        if rng.random() < exploration:
            area = neighbourhood(pos, 2) or pos.legal_moves()
            pos.make(rng.choice(area))  # 扰动的一手不记样本
            continue
        taught.append(pos.ply)
        pos.make(teacher.choose(pos))

    return GameRecord(
        moves=tuple(pos.history), taught=tuple(taught), winner=pos.winner
    )


def replay(record: GameRecord, spec: MnkSpec) -> list[Sample]:
    """把棋谱重放成训练样本。毫秒级，改了编码就重跑这一步。"""
    from ..games.mnk.position import MnkPosition

    pos = MnkPosition(spec)
    wanted = set(record.taught)
    out: list[Sample] = []
    for index, move in enumerate(record.moves):
        if index in wanted:
            side = pos.side_to_move
            last = record.moves[index - 1] if index else None
            if record.winner == EMPTY:
                outcome = 0.0
            else:
                outcome = 1.0 if record.winner == side else -1.0
            out.append(
                Sample(
                    planes=encode(pos.cells, side, last, spec),
                    move=move,
                    outcome=outcome,
                )
            )
        pos.make(move)
    return out


def replay_all(records: Iterable[GameRecord], spec: MnkSpec) -> list[Sample]:
    out: list[Sample] = []
    for record in records:
        out.extend(replay(record, spec))
    return out


def iter_batches(
    samples: Sequence[Sample], batch_size: int, rng: random.Random
) -> Iterator[tuple[list[Any], list[int], list[float]]]:
    """把样本打乱后切成批。返回 `(平面, 走法, 结果)` 三元组。"""
    order = list(range(len(samples)))
    rng.shuffle(order)
    for start in range(0, len(order), batch_size):
        chunk = order[start : start + batch_size]
        yield (
            [samples[i].planes for i in chunk],
            [samples[i].move for i in chunk],
            [samples[i].outcome for i in chunk],
        )
