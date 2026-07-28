"""双头网络的形状与数值约束。

⚠️ 需要 torch，没装就整份跳过——S1 和 S2 前三章不该被一个可选依赖挡住。
装法见 README：`pip install -e ".[nn]"`。
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch", reason="神经网络部分需要 torch")

from boardgame.games.mnk import from_stones  # noqa: E402
from boardgame.games.mnk.spec import BLACK, GOMOKU_9, WHITE  # noqa: E402
from boardgame.nets.dataset import PLANES, encode  # noqa: E402
from boardgame.nets.model import (  # noqa: E402
    NetConfig,
    PolicyValueNet,
    masked_log_softmax,
)

CONFIG = NetConfig(rows=GOMOKU_9.rows, cols=GOMOKU_9.cols, channels=8, blocks=1)


def _net():
    torch.manual_seed(0)
    net = PolicyValueNet(CONFIG)
    net.eval()
    return net


def test_输出形状对得上棋盘():
    net = _net()
    x = torch.zeros(3, PLANES, CONFIG.rows, CONFIG.cols)
    policy, value = net(x)
    assert policy.shape == (3, CONFIG.squares)
    assert value.shape == (3,)


def test_价值头永远落在正负一之间():
    """tanh 保证的，但保证要有人验——换掉激活函数是很容易发生的事。"""
    net = _net()
    x = torch.randn(16, PLANES, CONFIG.rows, CONFIG.cols) * 50.0
    _, value = net(x)
    assert bool((value >= -1.0).all() and (value <= 1.0).all())


def test_屏蔽之后非法点的概率是0():
    logits = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    legal = torch.tensor([[True, False, True, False]])
    probs = masked_log_softmax(logits, legal).exp()
    assert float(probs[0, 1]) == 0.0
    assert float(probs[0, 3]) == 0.0
    assert float(probs[0].sum()) == pytest.approx(1.0)


def test_屏蔽不改变合法点之间的相对大小():
    """屏蔽只是把非法点拿掉，不该动合法点的排序。"""
    logits = torch.tensor([[1.0, 9.0, 3.0, 2.0]])
    legal = torch.tensor([[True, False, True, True]])
    probs = masked_log_softmax(logits, legal).exp()[0]
    assert float(probs[2]) > float(probs[3]) > float(probs[0])


def test_同样输入两次结果逐位相同():
    """⛔ eval 模式下必须是确定的。不确定说明忘了 `model.eval()` 或者留了 dropout。"""
    net = _net()
    x = torch.randn(4, PLANES, CONFIG.rows, CONFIG.cols)
    with torch.no_grad():
        a = net(x)
        b = net(x)
    assert bool(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]))


def test_训练模式和推理模式确实不同():
    """批归一化在两种模式下行为不同——这正是"忘了 eval() 就变傻"的来源。

    这条测试的意义是把这个差别**摆到明面上**，而不是等它在对打里咬人。
    """
    net = _net()
    x = torch.randn(8, PLANES, CONFIG.rows, CONFIG.cols)
    with torch.no_grad():
        net.eval()
        quiet = net(x)[1]
        net.train()
        noisy = net(x)[1]
    assert not bool(torch.allclose(quiet, noisy))


def test_残差块保住了通道数():
    net = _net()
    x = torch.zeros(1, PLANES, CONFIG.rows, CONFIG.cols)
    body = net.trunk(net.stem(x))
    assert body.shape == (1, CONFIG.channels, CONFIG.rows, CONFIG.cols)


def test_编码出来的平面能直接喂进网络():
    """⛔ 这是 dataset 和 model 之间唯一的契约：层数和棋盘尺寸必须对得上。"""
    pos = from_stones(GOMOKU_9, black=[40, 30], white=[41], side_to_move=WHITE, last_move=41)
    planes = encode(pos.cells, pos.side_to_move, pos.history[-1], GOMOKU_9)
    x = torch.tensor(planes, dtype=torch.float32).reshape(
        1, PLANES, GOMOKU_9.rows, GOMOKU_9.cols
    )
    policy, value = _net()(x)
    assert policy.shape == (1, GOMOKU_9.squares)


def test_参数量随宽度和深度增长():
    thin = PolicyValueNet(NetConfig(rows=9, cols=9, channels=8, blocks=1))
    thick = PolicyValueNet(NetConfig(rows=9, cols=9, channels=16, blocks=1))
    deep = PolicyValueNet(NetConfig(rows=9, cols=9, channels=8, blocks=3))
    assert thin.parameter_count() < thick.parameter_count()
    assert thin.parameter_count() < deep.parameter_count()


def test_换棋盘尺寸不用改网络():
    """9×9 和 15×15 用的是同一个类，只换配置——和 m,n,k 内核一个路子。"""
    small = PolicyValueNet(NetConfig(rows=9, cols=9, channels=8, blocks=1))
    large = PolicyValueNet(NetConfig(rows=15, cols=15, channels=8, blocks=1))
    assert small(torch.zeros(1, PLANES, 9, 9))[0].shape == (1, 81)
    assert large(torch.zeros(1, PLANES, 15, 15))[0].shape == (1, 225)
