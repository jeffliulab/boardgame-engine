"""m,n,k 棋的局面：落子、悔棋、胜负判定、Zobrist 指纹。

这是整个项目的第一块地基。井字棋和五子棋共用它，只是规格参数不同。

胜负判定的写法值得说一句：**只检查刚落的那一个子**。
因为落子之前的局面必然不是终局（否则游戏早就停了），所以任何新出现的
连子线必然穿过刚落的这一格。于是判定的代价从"扫全盘"降到"从这一格朝四个
方向各数一遍"，是 O(k) 而不是 O(rows × cols)。
"""

from __future__ import annotations

from typing import Any, Iterator, Sequence

from ...game import DRAW, LOSS, WIN
from .spec import BLACK, DIRECTIONS, EMPTY, FIRST_PLAYER, WHITE, MnkSpec, opponent
from .zobrist import ZobristTable, table_for


def wins_at(spec: MnkSpec, cells: Sequence[int], square: int, player: int) -> bool:
    """`player` 刚在 `square` 落下这个子，是否因此连成了。

    只看穿过 `square` 的四条线，所以是 O(k) 而不是 O(行×列×k)。
    之所以够用：落子之前的局面必然不是终局，任何**新出现**的连线必然穿过这一格。

    提成模块级函数（而不是只作为方法）是为了能被测试和参考实现直接调用，
    不必先造一个完整的局面对象。
    """
    rows, cols, k = spec.rows, spec.cols, spec.k
    allow_overline = spec.allow_overline
    row, col = divmod(square, cols)

    for d_row, d_col in DIRECTIONS:
        count = 1  # 刚落的这个子
        # 朝正反两头各数一遍，加起来才是这条线的总长度
        for sign in (1, -1):
            r, c = row + sign * d_row, col + sign * d_col
            while 0 <= r < rows and 0 <= c < cols and cells[r * cols + c] == player:
                count += 1
                r += sign * d_row
                c += sign * d_col
        # 自由规则：连到 k 个或更多都算赢。
        # 连珠的长连禁手：必须恰好 k 个，多了不算。
        if (count >= k) if allow_overline else (count == k):
            return True
    return False


class MnkPosition:
    """一个可搜索、可悔棋的 m,n,k 局面。

    走法就是格子编号（一个 int）。局面对象是可变的：`make` 往前、`unmake` 往回。
    """

    __slots__ = ("spec", "cells", "_zobrist_table", "_history", "_side", "_hash", "_winner")

    def __init__(self, spec: MnkSpec, zobrist_table: ZobristTable | None = None) -> None:
        self.spec = spec
        self.cells = bytearray(spec.squares)  # 全 EMPTY
        self._zobrist_table = zobrist_table or table_for(spec.squares)
        self._history: list[int] = []
        self._side: int = FIRST_PLAYER
        self._hash: int = 0
        # 谁赢了。EMPTY 表示还没分出胜负。
        self._winner: int = EMPTY

    # ---- 只读属性 ----------------------------------------------------------

    @property
    def side_to_move(self) -> int:
        return self._side

    @property
    def ply(self) -> int:
        return len(self._history)

    @property
    def winner(self) -> int:
        """赢家（BLACK / WHITE），还没分出胜负时是 EMPTY。"""
        return self._winner

    @property
    def history(self) -> Sequence[int]:
        """从开局起依次落的格子。"""
        return tuple(self._history)

    def zobrist(self) -> int:
        return self._hash

    # ---- 规则 --------------------------------------------------------------

    def legal_moves(self) -> list[int]:
        """所有空格。终局之后没有合法走法。

        ⛔ 这里故意不做任何裁剪。邻域裁剪那类"只看已有棋子附近"的取舍是引擎的
        判断，写在引擎里；规则层保持穷举可验证。
        """
        if self._winner != EMPTY:
            return []
        cells = self.cells
        return [sq for sq in range(len(cells)) if cells[sq] == EMPTY]

    def is_terminal(self) -> bool:
        return self._winner != EMPTY or len(self._history) == self.spec.squares

    def terminal_value(self) -> int:
        """终局分数，从轮到走棋的一方看。

        m,n,k 棋里赢棋的一定是**刚走完的那一方**，所以对轮到走棋的人来说
        只可能是输或和，永远不会是赢。返回值仍然保留 WIN 这个分支，
        是为了让接口对别的游戏（比如围棋的终局数子）也成立。
        """
        if self._winner == EMPTY:
            return DRAW
        return LOSS if self._winner != self._side else WIN

    # ---- 落子与悔棋 --------------------------------------------------------

    def make(self, square: int) -> None:
        """在 `square` 落一个当前方的子。

        调用方保证 square 合法（搜索都是从 `legal_moves()` 里取的）；
        为了不在热路径上白花时间，这里只做便宜的断言级检查。
        """
        cells = self.cells
        if cells[square] != EMPTY:
            raise ValueError(f"格子 {square} 上已经有子了")
        if self._winner != EMPTY:
            raise ValueError("这局已经结束了，不能继续落子")

        player = self._side
        cells[square] = player
        self._history.append(square)
        self._hash ^= self._zobrist_table.piece_key(square, player)
        self._hash ^= self._zobrist_table.side_key
        if self._wins_at(square, player):
            self._winner = player
        self._side = opponent(player)

    def unmake(self) -> None:
        """撤回最近一步，棋盘、轮次、哈希全部还原。"""
        if not self._history:
            raise ValueError("没有可以悔的棋")
        square = self._history.pop()
        player = self.cells[square]
        self.cells[square] = EMPTY
        self._hash ^= self._zobrist_table.piece_key(square, player)
        self._hash ^= self._zobrist_table.side_key
        self._side = player
        # 悔棋之后必然回到一个非终局的局面——终局局面根本不可能被走出下一步。
        self._winner = EMPTY

    def _wins_at(self, square: int, player: int) -> bool:
        return wins_at(self.spec, self.cells, square, player)

    # ---- 杂项 --------------------------------------------------------------

    def copy(self) -> "MnkPosition":
        """深拷一份独立的局面（对战裁判和自对弈会用到，搜索里不用）。"""
        clone = MnkPosition.__new__(MnkPosition)
        clone.spec = self.spec
        clone.cells = bytearray(self.cells)
        clone._zobrist_table = self._zobrist_table
        clone._history = list(self._history)
        clone._side = self._side
        clone._hash = self._hash
        clone._winner = self._winner
        return clone

    def key(self) -> tuple[bytes, int]:
        """局面的**精确**标识（棋盘 + 轮次）。

        和 zobrist() 的区别：这个不会撞，代价是贵。穷举统计里用它，搜索里用 zobrist。
        """
        return (bytes(self.cells), self._side)

    def rebuild_hash(self) -> int:
        """从棋盘现状从头算一遍哈希。

        只用于测试：拿它和增量维护的 `zobrist()` 对，一旦对不上就说明
        make/unmake 里的异或写漏了。
        """
        table = self._zobrist_table
        value = 0
        for square, piece in enumerate(self.cells):
            if piece != EMPTY:
                value ^= table.piece_key(square, piece)
        # 轮次键按已走步数的奇偶决定
        if len(self._history) % 2 == 1:
            value ^= table.side_key
        return value

    def rows_of_cells(self) -> Iterator[Sequence[int]]:
        cols = self.spec.cols
        for r in range(self.spec.rows):
            yield self.cells[r * cols : (r + 1) * cols]

    def __str__(self) -> str:
        glyph = {EMPTY: ".", BLACK: "X", WHITE: "O"}
        lines = ["".join(glyph[c] for c in row) for row in self.rows_of_cells()]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"<MnkPosition {self.spec.label()} ply={self.ply} "
            f"side={self._side} winner={self._winner}>"
        )


def from_stones(
    spec: MnkSpec,
    *,
    black: Sequence[Any] = (),
    white: Sequence[Any] = (),
    side_to_move: int = FIRST_PLAYER,
    last_move: Any = None,
) -> MnkPosition:
    """直接摆一个局面出来（测试和跑分用）。

    `black` / `white` 里可以写格子编号，也可以写 `(行, 列)`。

    ⚠️ **摆出来的局面没有真实的落子历史**。`_history` 只被填成「盘上这些格子」，
    次序是编造的（`last_move` 若给了就排在最后），目的只有两个：
    让 `ply` 数得对（终局判定要用），让「上一手」那层输入平面有个来源。
    ⛔ 所以在摆出来的局面上**不许 `unmake` 到 setup 之前**——搜索和模拟自己
    make 几步再 unmake 几步是安全的，往回退过头就会得到一个假局面。

    哈希和胜负是**重新算的**，不是抄来的：
    直接改 `cells` 而不同步这两样，是一个不报错但会毁掉置换表的 bug。
    """
    pos = MnkPosition(spec)
    squares: list[int] = []

    def to_square(item: Any) -> int:
        if isinstance(item, tuple):
            return spec.square(*item)
        return int(item)

    for group, piece in ((black, BLACK), (white, WHITE)):
        for item in group:
            square = to_square(item)
            if pos.cells[square] != EMPTY:
                raise ValueError(f"格子 {square} 被摆了两次")
            pos.cells[square] = piece
            squares.append(square)

    if last_move is not None:
        target = to_square(last_move)
        if target not in squares:
            raise ValueError(f"last_move={target} 不在摆好的子里")
        squares.remove(target)
        squares.append(target)

    pos._history = squares
    pos._side = side_to_move
    # ⚠️ 不能直接用 rebuild_hash()：它是按「已走步数的奇偶」推轮次的，
    #    而摆出来的局面里子数和轮次可以对不上（比如盘上只有黑子却轮到黑走）。
    #    这里按 side_to_move 显式算。
    table = pos._zobrist_table
    value = 0
    for square, piece in enumerate(pos.cells):
        if piece != EMPTY:
            value ^= table.piece_key(square, piece)
    if side_to_move != FIRST_PLAYER:
        value ^= table.side_key
    pos._hash = value
    # 胜负要按盘面重算：任何一方已经连成 k 个，这就是个终局局面
    pos._winner = EMPTY
    for square, piece in enumerate(pos.cells):
        if piece != EMPTY and wins_at(spec, pos.cells, square, piece):
            pos._winner = piece
            break
    return pos
