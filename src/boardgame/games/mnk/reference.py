"""m,n,k 规则的**参考实现**：怎么笨怎么写，只求一眼就能看出它是对的。

它存在的唯一理由是给 `position.py` 里那个快实现当对照。
快实现只检查刚落的那一个子（O(k)）；这里老老实实把全盘每一条线都扫一遍
（O(行×列×k)）。两个实现在几十万个局面上给出完全一致的答案，
才算证明了快的那个没写错。

⛔ 这份代码不许被搜索、引擎、训练管线引用。它只服务于测试和穷举验证。
"""

from __future__ import annotations

from typing import Iterator, Sequence

from .spec import DIRECTIONS, EMPTY, MnkSpec


def winner_by_full_scan(spec: MnkSpec, cells: Sequence[int]) -> int:
    """扫全盘找赢家。没有赢家时返回 EMPTY。

    做法：对每个格子、每个方向，数一条从这里起步、朝这个方向走的连续同色线。
    只从"线的起点"开始数（即反方向的上一格不是同色），这样每条极大连线
    只被数到一次，不会因为重复计数把长连误判成刚好 k 连。
    """
    rows, cols, k = spec.rows, spec.cols, spec.k
    for row in range(rows):
        for col in range(cols):
            player = cells[row * cols + col]
            if player == EMPTY:
                continue
            for d_row, d_col in DIRECTIONS:
                # 只从极大连线的起点开始数
                prev_r, prev_c = row - d_row, col - d_col
                if (
                    0 <= prev_r < rows
                    and 0 <= prev_c < cols
                    and cells[prev_r * cols + prev_c] == player
                ):
                    continue
                length = 0
                r, c = row, col
                while 0 <= r < rows and 0 <= c < cols and cells[r * cols + c] == player:
                    length += 1
                    r += d_row
                    c += d_col
                is_win = (length >= k) if spec.allow_overline else (length == k)
                if is_win:
                    return player
    return EMPTY


def count_winning_lines(spec: MnkSpec) -> int:
    """棋盘上一共有多少条"恰好 k 连"的位置——**闭式公式**算出来的。

    m 行 n 列、连 k 个：
        横        m × (n − k + 1)
        竖        (m − k + 1) × n
        右下斜    (m − k + 1) × (n − k + 1)
        右上斜    (m − k + 1) × (n − k + 1)
    每一项在算不出来时（棋盘那个方向放不下 k 个）记 0。

    例：15×15 连 5 → 15×11 + 11×15 + 11×11 + 11×11 = 165 + 165 + 121 + 121 = **572**。

    它和 `iter_winning_lines()` 枚举出来的条数必须一致——一个是纸上算的，
    一个是程序数的，两者对上才说明"我们真的把全部获胜位置都覆盖到了"。
    这就是 m,n,k 棋版本的 perft：不是"下几盘看着对"，是逐条枚举与公认答案对数。
    """
    rows, cols, k = spec.rows, spec.cols, spec.k
    fit_rows = max(0, rows - k + 1)
    fit_cols = max(0, cols - k + 1)
    horizontal = rows * fit_cols
    vertical = fit_rows * cols
    diagonal_down = fit_rows * fit_cols
    diagonal_up = fit_rows * fit_cols
    return horizontal + vertical + diagonal_down + diagonal_up


def iter_winning_lines(spec: MnkSpec) -> Iterator[tuple[int, ...]]:
    """逐条枚举棋盘上所有"恰好 k 连"的格子编号组合。

    每条线是一个长度为 k 的格子编号元组，按线的走向排好序。
    """
    rows, cols, k = spec.rows, spec.cols, spec.k
    for d_row, d_col in DIRECTIONS:
        for row in range(rows):
            for col in range(cols):
                end_r = row + (k - 1) * d_row
                end_c = col + (k - 1) * d_col
                if not (0 <= end_r < rows and 0 <= end_c < cols):
                    continue
                yield tuple(
                    (row + step * d_row) * cols + (col + step * d_col) for step in range(k)
                )


def replay(spec: MnkSpec, moves: Sequence[int]) -> list[int]:
    """把一串走法重放成一个棋盘数组（第一手是 BLACK，之后轮流）。

    不用 `MnkPosition`——参考实现要和被验证的实现彻底不共享代码。
    """
    from .spec import BLACK, WHITE

    cells = [EMPTY] * spec.squares
    player = BLACK
    for square in moves:
        if not (0 <= square < spec.squares):
            raise ValueError(f"走法 {square} 超出棋盘范围")
        if cells[square] != EMPTY:
            raise ValueError(f"走法 {square} 落在已经有子的格子上")
        cells[square] = player
        player = WHITE if player == BLACK else BLACK
    return cells
