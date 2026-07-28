"""把训练曲线烘成一张可以内联进网页的静态 SVG。

## 为什么是"烘"而不是"渲染"

教程站是零构建的：只有 `window.LP_TREE` / `LP_CONTENT` 两个全局变量，
正文里不许引运行期图表库。训练已经跑完、数据是死的，所以正确做法是
**构建期一次性**把数据点算成 `<path d="...">` 输出完整 SVG，再内联进正文。

产物不留仓：真值是内联进内容文件的那一份，要改重跑即得。

跑法：

    python -m boardgame.tools.curve_svg runs/s2-ch3-history.json > 曲线.svg

## 画什么

两条纵轴：左边是**损失**（越低越好），右边是**留出集 top-1 命中率**（越高越好）。
把它们画在一张图上是有意为之——这一章最要紧的一句话是
「损失还在降，但命中率已经不动了」，两条线在同一张图上才看得见。

⛔ 颜色只用站点**真的定义过**的 CSS 变量，不写死色值：正文有明暗两个主题，
写死的颜色在其中一个下必然是错的。站点定义的是
`--ink` / `--ink-2` / `--ink-3` / `--rule` / `--accent` / `--pos` / `--neg` / `--run`。

⚠️ 用一个站点没定义的变量名（比如 `--fg`）不会报错，只会让 `fill` 掉回默认的**黑色**——
浅色主题下看不出来，深色主题下就是黑底黑字。S1 那三张图就犯过这个错
（写成了不存在的 `--ink-1`），已一并改掉。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

#: 画布尺寸。viewBox 固定，实际显示尺寸由 CSS 控制（响应式）。
WIDTH = 900
HEIGHT = 400

#: 四周留白：左右要放两条纵轴的刻度，下面要放横轴标签和图例。
PAD_LEFT = 62
PAD_RIGHT = 62
PAD_TOP = 28
PAD_BOTTOM = 56


def _scale(value, low, high, start, end):
    if high == low:
        return (start + end) / 2
    return start + (value - low) / (high - low) * (end - start)


def _path(points) -> str:
    return "M " + " L ".join(f"{x:.1f},{y:.1f}" for x, y in points)


def build(history: list[dict], title: str) -> str:
    epochs = [item["epoch"] for item in history]
    train = [item["train_policy"] for item in history]
    holdout = [item["holdout_policy"] for item in history]
    top1 = [item["top1"] for item in history]

    x_low, x_high = min(epochs), max(epochs)
    loss_low = min(min(train), min(holdout))
    loss_high = max(max(train), max(holdout))
    # 上下各留一成余量，曲线不贴边
    margin = (loss_high - loss_low) * 0.1 or 0.1
    loss_low -= margin
    loss_high += margin
    acc_high = max(top1) * 1.15 or 1.0

    left, right = PAD_LEFT, WIDTH - PAD_RIGHT
    top, bottom = PAD_TOP, HEIGHT - PAD_BOTTOM

    def px(epoch):
        return _scale(epoch, x_low, x_high, left, right)

    def py_loss(value):
        return _scale(value, loss_low, loss_high, bottom, top)

    def py_acc(value):
        return _scale(value, 0.0, acc_high, bottom, top)

    parts = [
        f'<svg viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-label="{title}">',
        "  <style>",
        "    .axis { stroke: var(--rule); stroke-width: 1; }",
        "    .grid { stroke: var(--rule); stroke-width: 1; opacity: .5; }",
        "    .tick { fill: var(--ink-3); font-size: 12px; }",
        "    .lab  { fill: var(--ink-2); font-size: 13px; }",
        "    .cap  { fill: var(--ink-2); font-size: 12px; }",
        "    .train   { fill: none; stroke: var(--accent); stroke-width: 2; }",
        "    .holdout { fill: none; stroke: var(--accent); stroke-width: 2;"
        " stroke-dasharray: 6 4; }",
        # 命中率那条要和损失那两条一眼分得开，所以换一个色相。
        # 用 --run（琥珀）而不是 --pos/--neg：那两个是状态语义色，命中率是指标不是状态。
        "    .top1    { fill: none; stroke: var(--run); stroke-width: 2.5; }",
        "  </style>",
    ]

    # 横向网格 + 左轴刻度（损失）
    for step in range(5):
        value = loss_low + (loss_high - loss_low) * step / 4
        y = py_loss(value)
        parts.append(f'  <line class="grid" x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}"/>')
        parts.append(
            f'  <text class="tick" x="{left - 8}" y="{y + 4:.1f}" text-anchor="end">{value:.2f}</text>'
        )

    # 右轴刻度（命中率）
    for step in range(5):
        value = acc_high * step / 4
        y = py_acc(value)
        parts.append(
            f'  <text class="tick" x="{right + 8}" y="{y + 4:.1f}">{value:.0%}</text>'
        )

    # 坐标轴
    parts.append(f'  <line class="axis" x1="{left}" y1="{top}" x2="{left}" y2="{bottom}"/>')
    parts.append(f'  <line class="axis" x1="{right}" y1="{top}" x2="{right}" y2="{bottom}"/>')
    parts.append(f'  <line class="axis" x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}"/>')

    # 横轴刻度
    for epoch in sorted({x_low, *epochs[:: max(1, len(epochs) // 5)], x_high}):
        x = px(epoch)
        parts.append(
            f'  <text class="tick" x="{x:.1f}" y="{bottom + 20}" text-anchor="middle">{epoch}</text>'
        )

    parts.append(
        f'  <text class="lab" x="{(left + right) / 2:.0f}" y="{HEIGHT - 22}"'
        ' text-anchor="middle">训练轮次</text>'
    )
    parts.append(
        f'  <text class="lab" x="16" y="{(top + bottom) / 2:.0f}"'
        f' text-anchor="middle" transform="rotate(-90 16 {(top + bottom) / 2:.0f})">策略损失（交叉熵）</text>'
    )
    parts.append(
        f'  <text class="lab" x="{WIDTH - 14}" y="{(top + bottom) / 2:.0f}"'
        f' text-anchor="middle" transform="rotate(90 {WIDTH - 14} {(top + bottom) / 2:.0f})">'
        "留出集 top-1 命中率</text>"
    )

    for name, values, mapper in (
        ("train", train, py_loss),
        ("holdout", holdout, py_loss),
        ("top1", top1, py_acc),
    ):
        points = [(px(e), mapper(v)) for e, v in zip(epochs, values)]
        parts.append(f'  <path class="{name}" d="{_path(points)}"/>')

    # 图例
    legend_y = top + 6
    for offset, (cls, text) in enumerate(
        (("train", "训练集 策略损失"), ("holdout", "留出集 策略损失"), ("top1", "留出集 top-1"))
    ):
        x = left + 12 + offset * 200
        parts.append(
            f'  <line class="{cls}" x1="{x}" y1="{legend_y}" x2="{x + 26}" y2="{legend_y}"/>'
        )
        parts.append(f'  <text class="cap" x="{x + 32}" y="{legend_y + 4}">{text}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs/s2-ch3-history.json")
    history = json.loads(source.read_text(encoding="utf-8"))
    title = (
        "监督热启动的训练曲线：训练集与留出集的策略损失（左轴，越低越好）"
        "和留出集 top-1 命中率（右轴，越高越好）随训练轮次的变化"
    )
    print(build(history, title))


if __name__ == "__main__":
    main()
