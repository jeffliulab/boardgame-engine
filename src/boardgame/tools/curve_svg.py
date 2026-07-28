"""把训练曲线烘成一张可以内联进网页的静态 SVG。

## 为什么是"烘"而不是"渲染"

教程站是零构建的：只有 `window.LP_TREE` / `LP_CONTENT` 两个全局变量，
正文里不许引运行期图表库。训练已经跑完、数据是死的，所以正确做法是
**构建期一次性**把数据点算成 `<path d="...">` 输出完整 SVG，再内联进正文。

产物不留仓：真值是内联进内容文件的那一份，要改重跑即得。

跑法（可以给一个也可以给两个 run，给两个就是消融对照图）：

    python -m boardgame.tools.curve_svg 开增广=runs/a.json 不增广=runs/b.json > 曲线.svg

## 画什么

一张图上放两样东西，共享横轴：

  * **留出集的策略损失**（左轴，越低越好）—— 过拟合与否就看它是走平还是往上跑
  * **留出集 top-1 命中率**（右轴，越高越好）

⛔ 画的是**留出集**不是训练集。训练损失一路降到 0 只说明网络背下来了，
把它画进这张图只会让"看上去在变好"这个错觉更强。训练损失的那个数字留给正文说。

给两个 run 时，第一个画实线、第二个画虚线，颜色按左右轴分。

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
HEIGHT = 420

#: 四周留白：左右各放一条纵轴的刻度，下面放横轴标签，上面放图例。
PAD_LEFT = 64
PAD_RIGHT = 64
PAD_TOP = 52
PAD_BOTTOM = 58


def _scale(value, low, high, start, end):
    if high == low:
        return (start + end) / 2
    return start + (value - low) / (high - low) * (end - start)


def _path(points) -> str:
    return "M " + " L ".join(f"{x:.1f},{y:.1f}" for x, y in points)


def _round_up(value: float, step: float) -> float:
    """把坐标轴上界抬到 `step` 的整数倍，刻度才是整数。"""
    return step * (int(value / step) + 1)


def build(runs: list[tuple[str, list[dict]]], title: str) -> str:
    epochs = sorted({item["epoch"] for _, history in runs for item in history})
    x_low, x_high = min(epochs), max(epochs)

    losses = [item["holdout_policy"] for _, history in runs for item in history]
    accs = [item["top1"] for _, history in runs for item in history]
    loss_low = 0.0
    loss_high = _round_up(max(losses), 1.0)
    acc_high = _round_up(max(accs), 0.2)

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
        "    .grid { stroke: var(--rule); stroke-width: 1; opacity: .55; }",
        "    .tick { fill: var(--ink-3); font-size: 12px; }",
        "    .lab  { fill: var(--ink-2); font-size: 13px; }",
        "    .cap  { fill: var(--ink-2); font-size: 12px; }",
        "    .loss { fill: none; stroke: var(--accent); stroke-width: 2.2; }",
        # 命中率换一个色相才和损失分得开。用 --run（琥珀）而不是 --pos/--neg：
        # 那两个按站点约定是状态语义色，而命中率是指标不是状态。
        "    .acc  { fill: none; stroke: var(--run); stroke-width: 2.2; }",
        "    .alt  { stroke-dasharray: 7 4; }",
        "  </style>",
    ]

    steps = 5
    for step in range(steps + 1):
        value = loss_high * step / steps
        y = py_loss(value)
        parts.append(f'  <line class="grid" x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}"/>')
        parts.append(
            f'  <text class="tick" x="{left - 8}" y="{y + 4:.1f}" text-anchor="end">{value:.1f}</text>'
        )
        acc = acc_high * step / steps
        parts.append(f'  <text class="tick" x="{right + 8}" y="{py_acc(acc) + 4:.1f}">{acc:.0%}</text>')

    parts.append(f'  <line class="axis" x1="{left}" y1="{top}" x2="{left}" y2="{bottom}"/>')
    parts.append(f'  <line class="axis" x1="{right}" y1="{top}" x2="{right}" y2="{bottom}"/>')
    parts.append(f'  <line class="axis" x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}"/>')

    for epoch in sorted({x_low, *range(10, x_high, 10), x_high}):
        parts.append(
            f'  <text class="tick" x="{px(epoch):.1f}" y="{bottom + 20}"'
            f' text-anchor="middle">{epoch}</text>'
        )

    middle = (top + bottom) / 2
    parts.append(
        f'  <text class="lab" x="{(left + right) / 2:.0f}" y="{HEIGHT - 20}"'
        ' text-anchor="middle">训练轮次</text>'
    )
    parts.append(
        f'  <text class="lab" x="16" y="{middle:.0f}" text-anchor="middle"'
        f' transform="rotate(-90 16 {middle:.0f})">留出集 策略损失（越低越好）</text>'
    )
    parts.append(
        f'  <text class="lab" x="{WIDTH - 14}" y="{middle:.0f}" text-anchor="middle"'
        f' transform="rotate(90 {WIDTH - 14} {middle:.0f})">留出集 top-1（越高越好）</text>'
    )

    for order, (label, history) in enumerate(runs):
        alt = " alt" if order else ""
        xs = [item["epoch"] for item in history]
        parts.append(
            f'  <path class="loss{alt}"'
            f' d="{_path([(px(e), py_loss(i["holdout_policy"])) for e, i in zip(xs, history)])}"/>'
        )
        parts.append(
            f'  <path class="acc{alt}"'
            f' d="{_path([(px(e), py_acc(i["top1"])) for e, i in zip(xs, history)])}"/>'
        )

    # 图例：两行，上面按线的含义、下面按 run
    entries = []
    for order, (label, _) in enumerate(runs):
        alt = " alt" if order else ""
        entries.append((f"loss{alt}", f"{label} · 策略损失"))
        entries.append((f"acc{alt}", f"{label} · top-1"))
    for index, (cls, text) in enumerate(entries):
        column, row = index % 2, index // 2
        x = left + 6 + column * 300
        y = 20 + row * 18
        parts.append(f'  <line class="{cls}" x1="{x}" y1="{y}" x2="{x + 28}" y2="{y}"/>')
        parts.append(f'  <text class="cap" x="{x + 34}" y="{y + 4}">{text}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    if len(sys.argv) > 1:
        runs = []
        for item in sys.argv[1:]:
            label, _, path = item.partition("=")
            runs.append((label, json.loads(Path(path).read_text(encoding="utf-8"))))
    else:
        runs = [("", json.loads(Path("runs/s2-ch3-history.json").read_text(encoding="utf-8")))]

    title = (
        "监督热启动的训练曲线：留出集策略损失（左轴，越低越好）与 top-1 命中率"
        "（右轴，越高越好）随训练轮次的变化；实线与虚线分别是开与关对称增广的两次训练"
    )
    print(build(runs, title))


if __name__ == "__main__":
    main()
