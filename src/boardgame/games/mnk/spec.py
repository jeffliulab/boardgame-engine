"""m,n,k 棋类家族的规格定义。

「m,n,k 棋」是一个游戏家族：棋盘 m 行 n 列，谁先在横、竖、斜任一方向上
连成 k 个子谁就赢。井字棋是 (3, 3, 3)，五子棋是 (15, 15, 5)——
**它们是同一个游戏的两组参数，不是两个游戏**。

整个项目的 m,n,k 内核只有这一份代码，尺寸和连子数一律从这里的规格对象读，
不许在别处写死。这既是禁硬编码那条红线的要求，也是 S1 能用秒级的井字棋
把管线验干净、再原样放大到五子棋的前提。
"""

from __future__ import annotations

from dataclasses import dataclass

# ---- 格子上的三种取值 -------------------------------------------------------
EMPTY = 0
BLACK = 1
WHITE = 2

#: 黑先走。这是 m,n,k 家族的通用约定（井字棋的 X、五子棋的黑都是先手）。
FIRST_PLAYER = BLACK

#: 四个方向的步长，写成 (行增量, 列增量)：横、竖、右下斜、右上斜。
#: 只需要四个而不是八个——反方向由胜负判定里的"两头一起数"覆盖了。
DIRECTIONS: tuple[tuple[int, int], ...] = ((0, 1), (1, 0), (1, 1), (-1, 1))


def opponent(player: int) -> int:
    """换手。BLACK <-> WHITE。"""
    return WHITE if player == BLACK else BLACK


@dataclass(frozen=True, slots=True)
class MnkSpec:
    """一局 m,n,k 棋的规格。

    参数
    ----
    rows, cols
        棋盘的行数和列数。
    k
        连成几个算赢。
    allow_overline
        连超过 k 个算不算赢。

        自由规则（freestyle）下算赢，所以默认 True——仓里那份 294 行的传统
        五子棋引擎就是自由规则，我们要拿它当基准对手，规则必须对得上。
        连珠（Renju）的"长连禁手"要求恰好 k 个才算赢，那时传 False。

        ⚠️ 自由规则的 15×15 五子棋已被证明先手必胜（Allis, 1994），
        所以任何用自由规则统计的胜率都必须黑白轮换，否则数字没有意义。
    name
        人看的名字，只用于日志和报告，不参与任何逻辑。
    """

    rows: int
    cols: int
    k: int
    allow_overline: bool = True
    name: str = ""

    def __post_init__(self) -> None:
        if self.rows < 1 or self.cols < 1:
            raise ValueError(f"棋盘尺寸必须为正：rows={self.rows}, cols={self.cols}")
        if self.k < 1:
            raise ValueError(f"连子数必须为正：k={self.k}")
        if self.k > max(self.rows, self.cols):
            raise ValueError(
                f"连子数 k={self.k} 超过了棋盘的最长边 {max(self.rows, self.cols)}，"
                "这局棋永远分不出胜负"
            )

    @property
    def squares(self) -> int:
        """棋盘一共多少格。"""
        return self.rows * self.cols

    def square(self, row: int, col: int) -> int:
        """(行, 列) 转成一维格子编号。"""
        return row * self.cols + col

    def coords(self, square: int) -> tuple[int, int]:
        """一维格子编号转回 (行, 列)。"""
        return divmod(square, self.cols)

    def on_board(self, row: int, col: int) -> bool:
        return 0 <= row < self.rows and 0 <= col < self.cols

    def label(self) -> str:
        """用于日志/报告的短标签，例如 `3x3k3` 或 `15x15k5-exact`。"""
        tag = f"{self.rows}x{self.cols}k{self.k}"
        return tag if self.allow_overline else f"{tag}-exact"


# ---- 常用规格（具名常量，别在别处重新写这些数字）----------------------------

#: 井字棋。S1 全系列的实验载体：小到可以把整棵博弈树算穷，所以每一条结论都能被证明。
TIC_TAC_TOE = MnkSpec(rows=3, cols=3, k=3, name="井字棋")

#: 五子棋标准盘，自由规则（无禁手）。S2 的主战场。
GOMOKU_15 = MnkSpec(rows=15, cols=15, k=5, name="五子棋 15×15 自由规则")

#: 五子棋小盘。S2 主线先在这一档把训练管线跑通——小时级就能看出学没学会。
GOMOKU_9 = MnkSpec(rows=9, cols=9, k=5, name="五子棋 9×9 自由规则")
