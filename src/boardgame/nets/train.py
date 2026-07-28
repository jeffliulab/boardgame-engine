"""训练：让网络模仿传统引擎（监督热启动）。

跑法：

    python -m boardgame.nets.train                          # 默认数据、默认轮数
    python -m boardgame.nets.train data/raw/x.jsonl 30

## ⛔ 留出集必须按「局」切，不能按「样本」切

同一局棋里相邻的两个局面只差一个子，几乎是同一道题。按样本随机切的话，
留出集里每道题在训练集里都有一个近乎相同的孪生兄弟——**测出来的准确率是假的**，
而且假得很好看。所以这里先把 5000 局棋按局打乱，切出一批整局当留出集。

## 两个头怎么一起训

总损失 = 策略损失 + 价值权重 × 价值损失

  * **策略损失**：交叉熵。老师选了哪一手，就让那一手的概率往上走。
  * **价值损失**：均方误差。网络猜的胜负 和 这盘棋的真实结果 之间的差。

⚠️ 两个损失的量级差很多（交叉熵开局约 ln225 ≈ 5.4，均方误差最大是 4），
所以价值那一项要配一个权重。AlphaGo Zero 用 1.0 并加 L2 正则；
这里把权重做成参数，第 5 章会拿它做消融。

## 这一章的诚实标准

策略头的 top-1 命中率是**和老师一致的比例**，不是「下得多好」。
老师本身只有 depth 4，网络学得再像也只是像它。
⛔ 真正的棋力判据只有一个：**对打胜率**（见 `bench.policy_net`）。
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..baselines.legacy_gomoku import LEGACY_SPEC
from .augment import Augmenter
from .dataset import PLANES, Sample, replay_all
from .generate import DEFAULT_OUTPUT, load
from .model import NetConfig, PolicyValueNet, masked_log_softmax

#: 留出集占多少局。10% 在 5000 局上是 500 局、约 7000 条样本，
#: 足够把 top-1 命中率的抖动压到一个百分点以内。
HOLDOUT_SHARE = 0.10

DEFAULT_EPOCHS = 20
DEFAULT_BATCH = 512
DEFAULT_LR = 2e-3

#: 价值损失的权重（见模块头）。
VALUE_WEIGHT = 1.0

#: L2 正则强度。AlphaGo Zero 用 1e-4。
WEIGHT_DECAY = 1e-4

#: 切分和初始化的种子。固定它，**同一台机器、同一个设备上**两次训练给出同样的曲线。
#:
#: ⚠️ 跨设备不保证。打乱批次用的是 `torch.randperm`，它跑在张量所在的设备上，
#: 而 CPU 和 CUDA 是两套随机数发生器——同一个种子给出的排列不一样。
#: 卷积在 cuDNN 下的算法选择也可能不同。所以"可复现"这句话的准确说法是：
#: **同机同设备可复现**；跨机器要复现的是结论（命中率、胜率），不是逐位相同的曲线。
SEED = 20260728

DEFAULT_CHECKPOINT = Path("checkpoints/s2-ch3-policy-value.pt")
DEFAULT_HISTORY = Path("runs/s2-ch3-history.json")


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def pack(samples: list[Sample], rows: int, cols: int):
    """把样本列表打成张量。

    返回 `(平面, 合法点掩码, 老师的走法, 结果)` 四个张量，都在 CPU 上。
    合法点掩码从平面直接推出来：**两方都没子的格子就是空格**——
    不必额外存一份，也就不会和平面对不上。
    """
    count = len(samples)
    planes = np.zeros((count, PLANES, rows * cols), dtype=np.float32)
    moves = np.zeros(count, dtype=np.int64)
    outcomes = np.zeros(count, dtype=np.float32)
    for index, sample in enumerate(samples):
        planes[index] = np.asarray(sample.planes, dtype=np.float32)
        moves[index] = sample.move
        outcomes[index] = sample.outcome
    occupied = planes[:, 0] + planes[:, 1]
    legal = occupied == 0.0
    return (
        torch.from_numpy(planes.reshape(count, PLANES, rows, cols)),
        torch.from_numpy(legal),
        torch.from_numpy(moves),
        torch.from_numpy(outcomes),
    )


#: 整个数据集一次性搬上显存的上限（字节）。超过就留在内存里逐批搬。
#:
#: 为什么值得这么做：15×15 的四层平面一条样本是 3.6 KB，十万条也才 360 MB，
#: 显卡上放得下。放上去之后每一批都省掉一次主机到显存的搬运——
#: 这个网络很小，训练时间里搬数据的占比反而是大头。
#: 2 GB 这个门槛是拍的上限，只为防止将来数据集长大后把显存塞爆；
#: ⛔ 它不是调出来的性能参数，别把它当成能调优的旋钮。
MAX_RESIDENT_BYTES = 2 * 1024**3


def to_device(data, device):
    """数据集整体搬上设备；太大就原样留在内存里。"""
    total = sum(item.numel() * item.element_size() for item in data)
    if device.type != "cuda" or total > MAX_RESIDENT_BYTES:
        return data
    return tuple(item.to(device) for item in data)


@dataclass
class EpochReport:
    epoch: int
    train_policy: float
    train_value: float
    holdout_policy: float
    holdout_value: float
    top1: float
    top5: float
    #: 价值头预测和真实结果的平均绝对差（0 完美，1 等于瞎猜符号）
    value_mae: float
    seconds: float

    def line(self) -> str:
        return (
            f"第 {self.epoch:>2} 轮  "
            f"训练 策略 {self.train_policy:.4f} 价值 {self.train_value:.4f}  |  "
            f"留出 策略 {self.holdout_policy:.4f} 价值 {self.holdout_value:.4f}  "
            f"top1 {self.top1:6.2%} top5 {self.top5:6.2%} "
            f"价值误差 {self.value_mae:.3f}  {self.seconds:.0f}s"
        )


def evaluate(model: nn.Module, data, device, batch: int) -> tuple[float, float, float, float, float]:
    """在留出集上跑一遍，返回 `(策略损失, 价值损失, top1, top5, 价值误差)`。"""
    planes, legal, moves, outcomes = data
    model.eval()
    total_policy = total_value = 0.0
    hits1 = hits5 = 0
    value_error = 0.0
    count = planes.shape[0]
    with torch.no_grad():
        for start in range(0, count, batch):
            stop = min(start + batch, count)
            x = planes[start:stop].to(device)
            m = legal[start:stop].to(device)
            y = moves[start:stop].to(device)
            z = outcomes[start:stop].to(device)

            logits, value = model(x)
            log_probs = masked_log_softmax(logits, m)
            policy_loss = -log_probs.gather(1, y.unsqueeze(1)).mean()
            value_loss = torch.nn.functional.mse_loss(value, z)

            span = stop - start
            total_policy += float(policy_loss) * span
            total_value += float(value_loss) * span
            value_error += float((value - z).abs().sum())

            top5 = log_probs.topk(5, dim=1).indices
            hits1 += int((top5[:, 0] == y).sum())
            hits5 += int((top5 == y.unsqueeze(1)).any(dim=1).sum())
    return (
        total_policy / count,
        total_value / count,
        hits1 / count,
        hits5 / count,
        value_error / count,
    )


def train(
    records,
    spec,
    *,
    augment: bool = True,
    epochs: int = DEFAULT_EPOCHS,
    batch: int = DEFAULT_BATCH,
    lr: float = DEFAULT_LR,
    value_weight: float = VALUE_WEIGHT,
    seed: int = SEED,
    checkpoint: Path = DEFAULT_CHECKPOINT,
    history_path: Path = DEFAULT_HISTORY,
):
    torch.manual_seed(seed)
    rng = random.Random(seed)

    shuffled = list(records)
    rng.shuffle(shuffled)
    cut = max(1, int(len(shuffled) * HOLDOUT_SHARE))
    holdout_records, train_records = shuffled[:cut], shuffled[cut:]

    train_samples = replay_all(train_records, spec)
    holdout_samples = replay_all(holdout_records, spec)
    print(
        f"训练集 {len(train_records)} 局 / {len(train_samples):,} 条    "
        f"留出集 {len(holdout_records)} 局 / {len(holdout_samples):,} 条"
    )

    device = pick_device()
    train_data = to_device(pack(train_samples, spec.rows, spec.cols), device)
    holdout_data = to_device(pack(holdout_samples, spec.rows, spec.cols), device)

    config = NetConfig(rows=spec.rows, cols=spec.cols)
    model = PolicyValueNet(config).to(device)
    print(
        f"设备 {device}  "
        f"{'(' + torch.cuda.get_device_name(0) + ')' if device.type == 'cuda' else ''}  "
        f"参数量 {model.parameter_count():,}"
    )
    print(f"随手瞎猜的策略损失基线 = ln(棋盘格数) = {math.log(spec.squares):.3f}")

    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=epochs)

    planes, legal, moves, outcomes = train_data
    count = planes.shape[0]
    # 对称增广：每一批现场随机取一种旋转/翻转（见 augment.py）。
    # ⛔ 只作用在训练集上——留出集必须保持原样，否则量的是"变换后的题"，两次跑分不可比。
    augmenter = Augmenter(spec.rows, spec.cols, planes.device) if augment else None
    print(
        f"对称增广：{'开（每批随机取 ' + str(len(augmenter)) + ' 种之一）' if augmenter else '关'}"
    )
    history: list[EpochReport] = []
    best_top1 = -1.0

    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        model.train()
        order = torch.randperm(count, device=planes.device)
        sum_policy = sum_value = 0.0
        for start in range(0, count, batch):
            index = order[start : start + batch]
            x = planes[index].to(device, non_blocking=True)
            m = legal[index].to(device, non_blocking=True)
            y = moves[index].to(device, non_blocking=True)
            z = outcomes[index].to(device, non_blocking=True)
            if augmenter is not None:
                # 价值目标不受变换影响：转盘子不改变谁会赢
                choice = int(torch.randint(len(augmenter), (1,), device=x.device))
                x, m, y = augmenter.apply(choice, x, m, y)

            logits, value = model(x)
            log_probs = masked_log_softmax(logits, m)
            policy_loss = -log_probs.gather(1, y.unsqueeze(1)).mean()
            value_loss = torch.nn.functional.mse_loss(value, z)
            loss = policy_loss + value_weight * value_loss

            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()

            span = index.numel()
            # ⚠️ 要 detach：直接对带梯度的张量取 float 会让 PyTorch 警告，
            #    而且在别的写法下容易把整张计算图连着一路留住。
            sum_policy += float(policy_loss.detach()) * span
            sum_value += float(value_loss.detach()) * span
        schedule.step()

        h_policy, h_value, top1, top5, mae = evaluate(model, holdout_data, device, batch)
        report = EpochReport(
            epoch=epoch,
            train_policy=sum_policy / count,
            train_value=sum_value / count,
            holdout_policy=h_policy,
            holdout_value=h_value,
            top1=top1,
            top5=top5,
            value_mae=mae,
            seconds=time.perf_counter() - started,
        )
        history.append(report)
        print(report.line(), flush=True)

        # ⛔ 按留出集 top-1 存最好的那一版，不是最后一版——
        #    最后一版可能已经在过拟合了。
        if top1 > best_top1:
            best_top1 = top1
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "config": asdict(config),
                    "state_dict": model.state_dict(),
                    "epoch": epoch,
                    "top1": top1,
                    "top5": top5,
                    "value_mae": mae,
                },
                checkpoint,
            )

    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text(
        json.dumps([asdict(item) for item in history], ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    print(f"\n最好的一版：top1 {best_top1:.2%} → {checkpoint}")
    print(f"逐轮曲线 → {history_path}")
    return model, history


def main() -> None:
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUTPUT
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_EPOCHS
    # 第三个参数是消融开关：`noaug` 关掉对称增广，用来量它值多少。
    augment = not (len(sys.argv) > 3 and sys.argv[3] == "noaug")
    suffix = "" if augment else "-noaug"
    records = load(source)
    print(f"读入 {len(records)} 局棋谱 ← {source}")
    train(
        records,
        LEGACY_SPEC,
        augment=augment,
        epochs=epochs,
        checkpoint=DEFAULT_CHECKPOINT.with_stem(DEFAULT_CHECKPOINT.stem + suffix),
        history_path=DEFAULT_HISTORY.with_stem(DEFAULT_HISTORY.stem + suffix),
    )


if __name__ == "__main__":
    main()
