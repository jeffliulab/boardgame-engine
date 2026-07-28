"""对称增广：棋盘转了，标签必须跟着转。

⛔ 这是整个训练管线里最容易写错、而且**错了完全不报错**的一处：
下标映射搞反或者转漏了，网络学到的是「输入转了但答案不转」，
表现只是"效果不太好"，不像有 bug。所以这里的测试是逐格对照的。
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch", reason="神经网络部分需要 torch")

from boardgame.games.mnk.spec import GOMOKU_9, MnkSpec  # noqa: E402
from boardgame.nets.augment import (  # noqa: E402
    RECT_TRANSFORMS,
    SQUARE_TRANSFORMS,
    Augmenter,
    apply_planes,
    index_map,
)

DEVICE = torch.device("cpu")
ROWS = COLS = GOMOKU_9.rows


def _one_hot(square: int, rows: int = ROWS, cols: int = COLS) -> torch.Tensor:
    """一张只有一个 1 的平面，形状 `(1, 1, 行, 列)`。"""
    flat = torch.zeros(rows * cols)
    flat[square] = 1.0
    return flat.reshape(1, 1, rows, cols)


@pytest.mark.parametrize("choice", range(len(SQUARE_TRANSFORMS)))
@pytest.mark.parametrize("square", [0, 1, 9, 40, 44, 80])
def test_下标映射和平面变换指向同一格(choice, square):
    """把一个只有单点的平面变换一下，那个 1 落在哪，映射表就必须指向哪。

    这是这个模块唯一有意义的验收——它把「张量怎么转」和「下标怎么转」
    两条独立的路子对在一起。
    """
    rot, flip = SQUARE_TRANSFORMS[choice]
    moved = apply_planes(_one_hot(square), rot, flip).reshape(-1)
    where = int(torch.argmax(moved))
    mapping = index_map(ROWS, COLS, rot, flip, DEVICE)
    assert int(mapping[square]) == where


def test_八种变换互不相同():
    """如果两种变换给出同一张映射表，那就是少了一种对称，增广的倍数是虚的。"""
    seen = {tuple(index_map(ROWS, COLS, rot, flip, DEVICE).tolist())
            for rot, flip in SQUARE_TRANSFORMS}
    assert len(seen) == 8


def test_恒等变换什么都不改():
    aug = Augmenter(ROWS, COLS, DEVICE)
    identity = aug.options.index((0, False))
    planes = torch.randn(3, 4, ROWS, COLS)
    legal = torch.rand(3, ROWS * COLS) > 0.5
    moves = torch.tensor([0, 40, 80])
    out = aug.apply(identity, planes, legal, moves)
    assert bool(torch.equal(out[0], planes))
    assert bool(torch.equal(out[1], legal))
    assert bool(torch.equal(out[2], moves))


@pytest.mark.parametrize("choice", range(len(SQUARE_TRANSFORMS)))
def test_变换之后老师那一手仍然落在合法点上(choice):
    """⛔ 最实际的一条：变换后的走法下标，在变换后的掩码里必须仍是 True。

    掩码和走法用了不同的变换时，这条会当场失败。
    """
    aug = Augmenter(ROWS, COLS, DEVICE)
    legal = torch.zeros(2, ROWS * COLS, dtype=torch.bool)
    moves = torch.tensor([13, 61])
    legal[0, 13] = True
    legal[1, 61] = True

    planes = torch.zeros(2, 4, ROWS, COLS)
    _, new_legal, new_moves = aug.apply(choice, planes, legal, moves)
    assert bool(new_legal[0, new_moves[0]])
    assert bool(new_legal[1, new_moves[1]])


def test_平面各层被一起变换():
    """四层必须转成同一个样子——只转其中一层是另一种不报错的错。"""
    aug = Augmenter(ROWS, COLS, DEVICE)
    choice = aug.options.index((1, False))
    planes = torch.zeros(1, 4, ROWS, COLS)
    for layer in range(4):
        planes[0, layer, 0, 1] = 1.0
    out, _, _ = aug.apply(choice, planes, torch.zeros(1, ROWS * COLS, dtype=torch.bool),
                          torch.tensor([0]))
    spots = {tuple(torch.nonzero(out[0, layer])[0].tolist()) for layer in range(4)}
    assert len(spots) == 1


def test_长方形棋盘只给四种():
    """转 90 度会把 9×15 变成 15×9，形状对不上，所以长方形上只有四种可用。"""
    rect = MnkSpec(rows=9, cols=15, k=5, name="测试用长方形")
    aug = Augmenter(rect.rows, rect.cols, DEVICE)
    assert len(aug) == len(RECT_TRANSFORMS) == 4
    planes = torch.randn(1, 4, rect.rows, rect.cols)
    for choice in range(len(aug)):
        out, _, _ = aug.apply(
            choice, planes, torch.zeros(1, rect.squares, dtype=torch.bool), torch.tensor([0])
        )
        assert out.shape == planes.shape


def test_变换是可逆的():
    """每一张映射表都必须是一个排列——有重复就是丢了格子。"""
    for rot, flip in SQUARE_TRANSFORMS:
        mapping = index_map(ROWS, COLS, rot, flip, DEVICE)
        assert sorted(mapping.tolist()) == list(range(ROWS * COLS))
