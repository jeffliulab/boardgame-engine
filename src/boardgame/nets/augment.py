"""对称增广 —— 把一条样本变成八条。

五子棋的规则对棋盘的**旋转和翻转是不变的**：把整盘棋转 90 度，活三还是活三，
最好的一手也跟着转 90 度。正方形棋盘有八种这样的变换（转 0/90/180/270 度，
每种再配上翻不翻转），数学上叫二面体群 D4。

于是同一局棋可以当成八局用。这是 AlphaGo Zero 就在用的标准手段，
它解决的是一个很具体的问题：**样本不够，网络开始背题**。

## 为什么在每一批上现场做，而不是先把数据集撑大八倍

撑大八倍要 2.4 GB 显存，而且每一轮看到的是同样那八份。
在批上现场随机取一种变换的话，显存一点不涨，而且**每一轮看到的组合都不一样**——
等于一个不断变化的、更大的数据集。

## ⛔ 走法下标必须跟着一起变

这是这个文件里唯一容易写错、而且**错了不报错**的地方：棋盘转了，
"老师下在第 112 格"这个标签也得转成新盘面上对应的格子。
转漏了的话，网络学到的是「棋盘转了但答案不转」，损失会降不下去，
但看上去只是"效果不好"，不像有 bug。

所以 `tests/test_augment.py` 里那条对照测试是硬要求：
把棋盘变换之后**从平面里读出来的那个点**，必须和变换后的下标指向同一格。
"""

from __future__ import annotations

import torch

#: 正方形棋盘的八种对称变换：`(旋转几个 90 度, 要不要再左右翻)`。
SQUARE_TRANSFORMS = tuple((rot, flip) for flip in (False, True) for rot in range(4))

#: 长方形棋盘只有四种不改变形状的：转 0/180 度，各配翻不翻。
RECT_TRANSFORMS = tuple((rot, flip) for flip in (False, True) for rot in (0, 2))


def transforms_for(rows: int, cols: int):
    return SQUARE_TRANSFORMS if rows == cols else RECT_TRANSFORMS


def apply_planes(planes: torch.Tensor, rot: int, flip: bool) -> torch.Tensor:
    """对 `(批, 层, 行, 列)` 的张量做旋转/翻转。"""
    out = torch.rot90(planes, rot, dims=(-2, -1)) if rot else planes
    return torch.flip(out, dims=(-1,)) if flip else out


def index_map(rows: int, cols: int, rot: int, flip: bool, device) -> torch.Tensor:
    """返回一张表 `m`：原来的第 `i` 格，变换之后是第 `m[i]` 格。

    做法是拿一张「每格写着自己编号」的棋盘走一遍同样的变换。变换之后，
    新棋盘第 `j` 格上写的数字 `d[j]` 就是「新的第 j 格原来是第 d[j] 格」。
    我们要的是反过来的映射，所以对 `d` 求逆排列。
    """
    labels = torch.arange(rows * cols, device=device).reshape(1, 1, rows, cols)
    moved = apply_planes(labels, rot, flip).reshape(-1)
    inverse = torch.empty_like(moved)
    inverse[moved] = torch.arange(moved.numel(), device=device)
    return inverse


class Augmenter:
    """按棋盘尺寸预先算好八张下标映射表，之后每批只做张量变换。"""

    __slots__ = ("rows", "cols", "options", "_maps")

    def __init__(self, rows: int, cols: int, device) -> None:
        self.rows = rows
        self.cols = cols
        self.options = transforms_for(rows, cols)
        self._maps = [index_map(rows, cols, rot, flip, device) for rot, flip in self.options]

    def __len__(self) -> int:
        return len(self.options)

    def apply(self, choice: int, planes, legal, moves):
        """对一批样本施加第 `choice` 种变换，返回变换后的 `(平面, 掩码, 走法)`。

        ⚠️ 掩码和平面必须用**同一个**变换，走法必须用**同一张**映射表。
        三者里有一个走岔，训练目标就和输入对不上了。

        ⚠️ 掩码存的是**摊平的** `(批, 格数)`，不是 `(批, 行, 列)`。
        直接把它当二维图去转，`rot90` 会去转「批」和「格数」这两个轴——
        形状照样对得上、也不报错，但内容全乱。这里先摆回行列再转。
        （这个 bug 是被 `test_变换之后老师那一手仍然落在合法点上` 当场抓住的。）
        """
        rot, flip = self.options[choice]
        if rot == 0 and not flip:
            return planes, legal, moves
        mapping = self._maps[choice]
        square = legal.reshape(-1, 1, self.rows, self.cols)
        return (
            apply_planes(planes, rot, flip),
            apply_planes(square, rot, flip).reshape(legal.shape[0], -1),
            mapping[moves],
        )


__all__ = ["Augmenter", "RECT_TRANSFORMS", "SQUARE_TRANSFORMS", "apply_planes", "index_map"]
