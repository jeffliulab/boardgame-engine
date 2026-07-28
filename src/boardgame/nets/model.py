"""双头网络 —— 一个看棋盘的卷积网，同时说「该下哪」和「谁占优」。

## 为什么棋盘该用卷积

棋盘上的知识几乎全是**局部**的：活三就是一条线上连着三个子，
它在左上角是活三，挪到右下角还是活三。卷积正好对上这两点——
每个卷积核只看一小片（局部性），而且整张盘用同一套核（平移不变）。
换成全连接的话，网络得把「左上角的活三」和「右下角的活三」当两件事分别学一遍。

⚠️ 但平移不变性在棋盘上**不是完全成立的**：边角是特殊的（活三顶到边上就不活了）。
网络靠什么知道自己在边上？靠 padding 补的那圈零——卷积核滑到边缘时会看到一片零，
这本身就是「这里是边界」的信号。这是个隐式的、有点脏的机制，
AlphaGo 那篇论文额外给了一层「是否在棋盘内」的输入平面来把它显式化。
我们先不加，第 5 章如果发现边角走法明显偏弱，再回来加这一层做消融。

## 残差块在干什么

朴素地把卷积层堆深，深到二三十层就会训不动——梯度传回前几层时已经衰减没了。
残差块的办法是让每一块学「在输入基础上加点什么」而不是「输出什么」：

    输出 = 输入 + 卷积(卷积(输入))

这样梯度有一条**直通的路**回到浅层。这是 ResNet（2015）的主意，AlphaGo Zero 照搬。

## 批归一化在干什么

把每一批数据在每个通道上拉回均值 0、方差 1，再用两个学出来的参数缩放平移。
好处是各层的输入分布不会随训练乱漂，学习率可以开大、收敛快得多。
⚠️ 它在训练和推理时行为不同（训练用当前批的统计量，推理用滑动平均），
所以推理前**必须 `model.eval()`**——忘了这一步是这一层最经典的坑，
表现是「训练时好好的，一对打就变傻」。

## 两个头

  * **策略头**：输出棋盘上每个点的 logit（未归一化的分数），softmax 之后就是落子概率。
    第 4 章会把它当 PUCT 的先验。
  * **价值头**：输出一个 −1 到 1 的数，表示**当前走棋方**的预期结果。
    tanh 把它压进这个区间，正好对上 +1 赢 / 0 和 / −1 输。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .dataset import PLANES

#: 主干宽度（每层多少个通道）。AlphaGo Zero 用 256，那是 19×19 围棋 + 几千 TPU 小时；
#: 15×15 五子棋 + 单卡的量级下 64 就够，第 6 章会做宽度消融。
DEFAULT_CHANNELS = 64

#: 主干堆几个残差块。MiniZero 的 9×9 围棋基线用 3 个，这里取 4。
DEFAULT_BLOCKS = 4

#: 策略头/价值头先降到几个通道再展平。降维是为了让头部的全连接层别太大：
#: 15×15 上 64 通道直接展平是 14400 维，降到 2 通道只剩 450 维。
POLICY_HEAD_CHANNELS = 2
VALUE_HEAD_CHANNELS = 1

#: 价值头中间那层的宽度。AlphaGo Zero 用 256，这里按主干宽度同比缩小。
VALUE_HIDDEN = 64


@dataclass(frozen=True)
class NetConfig:
    """网络形状。⛔ 所有尺寸都是参数，不许写死在层定义里——
    9×9 和 15×15 用的是同一个类，只换这几个数。"""

    rows: int
    cols: int
    channels: int = DEFAULT_CHANNELS
    blocks: int = DEFAULT_BLOCKS
    planes: int = PLANES

    @property
    def squares(self) -> int:
        return self.rows * self.cols


class ResidualBlock(nn.Module):
    """两层 3×3 卷积 + 一条直通的旁路。"""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        # ⚠️ 先相加再过激活，不是先激活再加——顺序反了旁路就不"直通"了
        return self.relu(out + x)


class PolicyValueNet(nn.Module):
    """AlphaZero 那种双头网络。

    输入 `(批大小, planes, 行, 列)`，输出 `(策略 logit, 价值)`。
    """

    def __init__(self, config: NetConfig) -> None:
        super().__init__()
        self.config = config
        channels = config.channels

        self.stem = nn.Sequential(
            nn.Conv2d(config.planes, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.trunk = nn.Sequential(
            *(ResidualBlock(channels) for _ in range(config.blocks))
        )

        self.policy_conv = nn.Sequential(
            nn.Conv2d(channels, POLICY_HEAD_CHANNELS, 1, bias=False),
            nn.BatchNorm2d(POLICY_HEAD_CHANNELS),
            nn.ReLU(inplace=True),
        )
        self.policy_fc = nn.Linear(
            POLICY_HEAD_CHANNELS * config.squares, config.squares
        )

        self.value_conv = nn.Sequential(
            nn.Conv2d(channels, VALUE_HEAD_CHANNELS, 1, bias=False),
            nn.BatchNorm2d(VALUE_HEAD_CHANNELS),
            nn.ReLU(inplace=True),
        )
        self.value_fc = nn.Sequential(
            nn.Linear(VALUE_HEAD_CHANNELS * config.squares, VALUE_HIDDEN),
            nn.ReLU(inplace=True),
            nn.Linear(VALUE_HIDDEN, 1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        body = self.trunk(self.stem(x))
        policy = self.policy_fc(self.policy_conv(body).flatten(1))
        value = self.value_fc(self.value_conv(body).flatten(1)).squeeze(-1)
        return policy, value

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def masked_log_softmax(logits: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
    """只在合法点上做 softmax。

    ⚠️ 为什么不能直接对全部 225 个点 softmax：网络会把一部分概率分给已经有子的点，
    那些概率全是浪费的。屏蔽的做法是把非法点的 logit 设成负无穷，
    softmax 之后自然是 0。

    ⛔ 用 `-inf` 而不是一个很大的负数，是因为很大的负数在 float16 下会溢出成 -inf 或 nan；
    而 `masked_fill` + `log_softmax` 的组合 PyTorch 内部处理过，是数值安全的。
    """
    return torch.log_softmax(logits.masked_fill(~legal, float("-inf")), dim=1)


__all__ = [
    "NetConfig",
    "PolicyValueNet",
    "ResidualBlock",
    "masked_log_softmax",
]
