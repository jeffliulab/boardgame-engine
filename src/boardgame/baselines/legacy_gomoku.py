"""把 `legacy/gomoku_engine.py` 那份 294 行的传统五子棋引擎包成对局者。

它是 S2 的**基准对手**：后面每一版神经网络引擎，都要回来和它对打出胜率。
所以这份适配器只做一件事——把我们的局面翻译成它认识的形式、把它的落点翻译回来，
**一个字都不改它的算法**。

为什么不直接 import：`legacy/` 不是 `src/` 下的包，它是「拷进来当参照物、还没纳入架构」
的代码。用按路径加载的方式，是为了让这层桥接**显眼**——谁读到这里都能立刻看出
这是在跨过一条边界，而不是一次普通的依赖。

⚠️ 它只会下 15×15 的自由规则五子棋（棋盘边长写死在那份代码的模块常量里），
所以适配器会显式检查规格，对不上就报错，而不是默默下错棋。
"""

from __future__ import annotations

import importlib.util
import sys
import threading
from pathlib import Path
from types import ModuleType
from typing import Any

from ..games.mnk.spec import BLACK, MnkSpec

#: 这份引擎能下的唯一规格：15×15 连 5、自由规则（长连算赢）。
LEGACY_SPEC = MnkSpec(rows=15, cols=15, k=5, allow_overline=True, name="五子棋 15×15 自由规则")

#: 仓库根目录下的 legacy 文件位置。
_LEGACY_FILE = Path(__file__).resolve().parents[3] / "legacy" / "gomoku_engine.py"

_MODULE_NAME = "boardgame_legacy_gomoku_engine"
_load_lock = threading.Lock()


def legacy_module() -> ModuleType:
    """按路径加载那份 legacy 引擎，并缓存。

    加载失败时报一个能直接照做的错，而不是丢一个 ImportError 让人猜。
    """
    cached = sys.modules.get(_MODULE_NAME)
    if cached is not None:
        return cached
    with _load_lock:
        cached = sys.modules.get(_MODULE_NAME)
        if cached is not None:
            return cached
        if not _LEGACY_FILE.exists():
            raise FileNotFoundError(
                f"找不到 legacy 引擎：{_LEGACY_FILE}。"
                "它应该随仓库一起存在；如果是从别处拷贝了本文件，请把 legacy/ 目录也带上。"
            )
        spec = importlib.util.spec_from_file_location(_MODULE_NAME, _LEGACY_FILE)
        if spec is None or spec.loader is None:
            raise ImportError(f"无法从 {_LEGACY_FILE} 加载 legacy 引擎")
        module = importlib.util.module_from_spec(spec)
        sys.modules[_MODULE_NAME] = module
        spec.loader.exec_module(module)
        return module


class LegacyGomokuPlayer:
    """让那份 294 行引擎能进对战裁判。

    参数
    ----
    max_depth, branch, time_limit
        原样透传给它的 `AI`。默认值就是那份代码自己的默认值——
        ⛔ 基准对手的参数不许随手改，改了之后所有历史胜率都不可比。
        真要换档位，请新起一个名字（比如「传统引擎 depth6」），两个都留着。
    name
        显示在对局记录和天梯上的名字。默认会把档位写进去，免得两个不同强度的
        实例在天梯上被当成同一个对手。
    """

    __slots__ = ("_name", "max_depth", "branch", "time_limit", "_ai", "_module")

    def __init__(
        self,
        *,
        max_depth: int = 4,
        branch: int = 10,
        time_limit: float = 4.0,
        name: str | None = None,
    ) -> None:
        self._module = legacy_module()
        self.max_depth = max_depth
        self.branch = branch
        self.time_limit = time_limit
        self._name = name or f"传统引擎 depth{max_depth}/branch{branch}"
        # AI 的构造函数要求指定执哪一方，但对战裁判会让同一个对局者轮流执黑执白，
        # 所以这里先随便给一个，每次选点前按当前局面改写。
        self._ai = self._module.AI(
            player=self._module.BLACK,
            max_depth=max_depth,
            branch=branch,
            time_limit=time_limit,
        )

    @property
    def name(self) -> str:
        return self._name

    def reset(self) -> None:
        """它没有跨局的内部状态，什么都不用清。"""

    def choose(self, pos: Any) -> int:
        """在 `pos` 上选一手，返回格子编号。"""
        spec = pos.spec
        if (spec.rows, spec.cols, spec.k, spec.allow_overline) != (
            LEGACY_SPEC.rows,
            LEGACY_SPEC.cols,
            LEGACY_SPEC.k,
            LEGACY_SPEC.allow_overline,
        ):
            raise ValueError(
                f"这份 legacy 引擎只会下 {LEGACY_SPEC.label()}，收到的是 {spec.label()}。"
                "它的棋盘边长写死在自己的模块常量里，改规格必须换引擎。"
            )

        game = self._mirror(pos)
        # 每手都按当前轮次改写它的执子方——裁判会让同一个对局者轮流执黑执白
        side = pos.side_to_move
        self._ai.player = side
        self._ai.opp = self._module.WHITE if side == BLACK else self._module.BLACK

        row, col = self._ai.best_move(game)
        return spec.square(row, col)

    def _mirror(self, pos: Any) -> Any:
        """按走法历史重建一个 legacy 的局面对象。

        每手重建而不是增量同步：重建是 O(已走步数)，而它一次搜索是几百毫秒，
        这点开销可以忽略；换来的是**不可能出现两边棋盘不一致**这类隐蔽 bug。
        """
        game = self._module.Gomoku()
        cols = pos.spec.cols
        for square in pos.history:
            row, col = divmod(square, cols)
            game.place(row, col, pos.cells[square])
        return game
