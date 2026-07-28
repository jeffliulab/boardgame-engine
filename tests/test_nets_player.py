"""策略头对局者：它可以下得很差，但**绝不允许下出非法的一手**。

⚠️ 需要 torch，没装就整份跳过。
"""

from __future__ import annotations

import random

import pytest

torch = pytest.importorskip("torch", reason="神经网络部分需要 torch")

from boardgame.games.mnk import MnkPosition, from_stones  # noqa: E402
from boardgame.games.mnk.spec import BLACK, EMPTY, GOMOKU_9, WHITE  # noqa: E402
from boardgame.nets.model import NetConfig, PolicyValueNet  # noqa: E402
from boardgame.nets.player import PolicyNetPlayer, load_net  # noqa: E402

SPEC = GOMOKU_9
CONFIG = NetConfig(rows=SPEC.rows, cols=SPEC.cols, channels=8, blocks=1)


def _player(temperature: float = 0.0, seed: int = 0) -> PolicyNetPlayer:
    torch.manual_seed(7)
    model = PolicyValueNet(CONFIG)
    model.eval()
    return PolicyNetPlayer(
        SPEC, model, torch.device("cpu"), temperature=temperature, seed=seed
    )


def test_永远不下在有子的格子上():
    """⛔ 网络输出的是全盘 225 个 logit，其中大部分是非法点。
    屏蔽漏了的话它会往有子的格子上落，裁判会当场判负——而且很难看出是哪一层错了。"""
    agent = _player()
    rng = random.Random(3)
    pos = MnkPosition(SPEC)
    for _ in range(30):
        if pos.is_terminal():
            break
        move = agent.choose(pos)
        assert pos.cells[move] == EMPTY
        assert move in pos.legal_moves()
        pos.make(move)
        if pos.is_terminal():
            break
        pos.make(rng.choice(pos.legal_moves()))


def test_概率只落在合法点上():
    pos = from_stones(SPEC, black=[40, 30], white=[41], side_to_move=WHITE, last_move=41)
    probs, _ = _player().evaluate(pos)
    for square in (40, 30, 41):
        assert float(probs[square]) == 0.0
    assert float(probs.sum()) == pytest.approx(1.0, abs=1e-5)


def test_价值读数落在正负一之间():
    pos = from_stones(SPEC, black=[40], side_to_move=WHITE, last_move=40)
    _, value = _player().evaluate(pos)
    assert -1.0 <= value <= 1.0


def test_温度为0时是确定的():
    """测强度时必须确定：同一个局面两次给不出同一手，胜率就没法归因。"""
    pos = from_stones(SPEC, black=[40, 30], white=[41], side_to_move=WHITE, last_move=41)
    agent = _player()
    assert agent.choose(pos) == agent.choose(pos)


def test_温度大于0时会抽到不同的手():
    """自对弈造数据需要多样性，所以温度这条路也要能走通。"""
    pos = MnkPosition(SPEC)
    pos.make(40)
    agent = _player(temperature=1.0, seed=1)
    picks = {agent.choose(pos) for _ in range(40)}
    assert len(picks) > 1
    assert all(pos.cells[move] == EMPTY for move in picks)


def test_读回来的网络和原来的逐位相同(tmp_path):
    """⛔ 结构从 checkpoint 里读。存的时候是什么形状，读回来必须还是什么形状。"""
    from dataclasses import asdict

    torch.manual_seed(7)
    model = PolicyValueNet(CONFIG)
    path = tmp_path / "net.pt"
    torch.save({"config": asdict(CONFIG), "state_dict": model.state_dict()}, path)

    back, blob = load_net(path, torch.device("cpu"))
    assert back.config == CONFIG
    assert not back.training  # load_net 必须已经切到推理模式

    model.eval()
    x = torch.randn(2, CONFIG.planes, CONFIG.rows, CONFIG.cols)
    with torch.no_grad():
        a, b = model(x), back(x)
    assert bool(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]))


def test_屏蔽掉大半个棋盘也不出nan():
    """`masked_fill(-inf)` 加 softmax 是数值上的危险动作：全屏蔽会得到 0/0。

    实战里不会出现全屏蔽（终局就不会再问了），但只剩几个合法点是常态，
    这条把那个方向钉住。
    """
    agent = _player()
    rng = random.Random(11)
    pos = MnkPosition(SPEC)
    while not pos.is_terminal() and len(pos.legal_moves()) > 3:
        probs, value = agent.evaluate(pos)
        assert not bool(torch.isnan(probs).any())
        assert value == value  # nan 不等于自己
        pos.make(rng.choice(pos.legal_moves()))
