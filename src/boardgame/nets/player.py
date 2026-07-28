"""让网络自己下棋 —— 完全不搜索，只看策略头。

这是 S2 第 3 章的强度判据。**只有对打胜率算数，命中率不算数**：
网络和老师一致率再高，也可能在剩下那几手上恰好全是致命的。

⚠️ 这个对局者故意做得很弱：一次前向推理、挑合法点里概率最高的那个，走人。
它的意义是当**下限**——第 4 章把同一个网络接进搜索之后，
两者的胜率差就是「搜索贡献了多少」的直接测量。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .dataset import encode
from .model import NetConfig, PolicyValueNet


def load_net(checkpoint: Path, device: torch.device) -> tuple[PolicyValueNet, dict]:
    """读回一个存好的网络。⛔ 结构从 checkpoint 里读，不在这里重写一遍——
    否则改了网络形状就会静默读进一个对不上的模型。"""
    blob = torch.load(checkpoint, map_location=device, weights_only=False)
    config = NetConfig(**blob["config"])
    model = PolicyValueNet(config).to(device)
    model.load_state_dict(blob["state_dict"])
    model.eval()  # ⛔ 见 model.py 里批归一化那一段：忘了这句会静默变傻
    return model, blob


class PolicyNetPlayer:
    """只看策略头、不搜索的对局者。"""

    __slots__ = ("_name", "model", "device", "spec", "temperature", "_rng")

    def __init__(
        self,
        spec: Any,
        model: PolicyValueNet,
        device: torch.device,
        *,
        name: str | None = None,
        temperature: float = 0.0,
        seed: int = 0,
    ) -> None:
        self.spec = spec
        self.model = model
        self.device = device
        #: 0 = 永远挑概率最高的那个；>0 = 按概率抽样（数越大越随机）。
        #: 对打测强度时用 0，自对弈造数据时才需要 >0。
        self.temperature = temperature
        self._rng = torch.Generator().manual_seed(seed)
        self._name = name or "策略头贪心（不搜索）"

    @property
    def name(self) -> str:
        return self._name

    def reset(self) -> None:
        pass

    def evaluate(self, pos: Any) -> tuple[torch.Tensor, float]:
        """返回 `(合法点上的概率, 价值头读数)`。价值是从**当前走棋方**看的。"""
        last = pos.history[-1] if pos.ply else None
        planes = encode(pos.cells, pos.side_to_move, last, self.spec)
        x = torch.tensor(planes, dtype=torch.float32, device=self.device).reshape(
            1, len(planes), self.spec.rows, self.spec.cols
        )
        legal = torch.zeros(1, self.spec.squares, dtype=torch.bool, device=self.device)
        legal[0, pos.legal_moves()] = True
        with torch.no_grad():
            logits, value = self.model(x)
        probs = torch.softmax(logits.masked_fill(~legal, float("-inf")), dim=1)
        return probs[0], float(value[0])

    def choose(self, pos: Any) -> int:
        probs, _ = self.evaluate(pos)
        if self.temperature <= 0.0:
            return int(torch.argmax(probs))
        sharpened = probs.pow(1.0 / self.temperature)
        sharpened = sharpened / sharpened.sum()
        return int(torch.multinomial(sharpened.cpu(), 1, generator=self._rng))


class PolicyNetFactory:
    """可 pickle 的工厂：在子进程里现场把网络读进来。

    ⚠️ 网络本身不适合在进程间传——权重几兆，而且 CUDA 张量根本不能 pickle。
    传路径、到子进程里再读，是唯一干净的做法。

    ⛔ 子进程一律跑 CPU 且只给一个线程：对打的瓶颈在传统引擎那一侧（纯 Python），
    十几个进程各自开满线程只会互相抢核，实测更慢。
    """

    __slots__ = ("spec", "checkpoint", "name", "temperature")

    def __init__(
        self,
        spec: Any,
        checkpoint: Path,
        *,
        name: str | None = None,
        temperature: float = 0.0,
    ) -> None:
        self.spec = spec
        self.checkpoint = Path(checkpoint)
        self.name = name
        self.temperature = temperature

    def __call__(self, seed: int) -> PolicyNetPlayer:
        torch.set_num_threads(1)
        device = torch.device("cpu")
        model, _ = load_net(self.checkpoint, device)
        return PolicyNetPlayer(
            self.spec,
            model,
            device,
            name=self.name,
            temperature=self.temperature,
            seed=seed,
        )


__all__ = ["PolicyNetFactory", "PolicyNetPlayer", "load_net"]
