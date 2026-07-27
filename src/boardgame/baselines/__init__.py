"""基准对手 —— 把外部的、尚未纳入本项目架构的引擎包成能进对战裁判的对局者。

这个包是 `legacy/` 目录**唯一**被允许的消费方，理由见 `legacy/README.md`：
它不是在那些代码上继续搭建，而是拿它们当**参照物**去量新写的东西。
`boardgame` 的其它任何模块都不许 import `legacy/`。
"""

from .legacy_gomoku import LegacyGomokuPlayer, legacy_module

__all__ = ["LegacyGomokuPlayer", "legacy_module"]
