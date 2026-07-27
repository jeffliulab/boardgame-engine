# legacy/ —— 从 ANIMA 拷过来的起点代码

这两个文件是本项目开工时的**起点**，不是成品，也**还没有**纳入 `src/boardgame/` 的架构。

| 文件 | 行数 | 来历 | 什么时候被吸收 |
|---|---|---|---|
| `gomoku_engine.py` | 294 | 拷自 `anima-zero/services/boardgame_engine/gomoku_engine.py`，一字未改 | S2 第 0–1 章：拆成规则层（并入 `games/mnk`）+ 引擎层（棋型评估、邻域裁剪、VCF 算杀） |
| `go_engine.py` | 407 | 拷自 `anima-zero/services/boardgame_engine/go_engine.py`，一字未改 | S4 第 0 章：先给它补测试，再改 |

## 几件必须说清楚的事

**为什么是拷贝而不是搬移。** 这两份代码在 ANIMA 仓里的状态是「就位待接」——写好了但没有消费方，
一直闲置。本项目不改 `anima-zero` 的任何文件（那是另一条线的事），所以只拷不搬。
ANIMA 那边要不要删掉它们，由 ANIMA 自己决定。

**授权。** 两份都只依赖 Python 标准库，作者是 Jeff Liu 本人，所以可以按 MIT 重新发布。
`chess_engine.py` **没有**拷过来，因为它 `import chess`（python-chess 是 GPL-3.0）——
国际象棋这条线（S3）会直接用 MIT 的 `anima-chess` 走子生成器起步。

**⛔ 不要修 legacy 里的 bug。** 已知它有缺陷（比如五子棋引擎在对手同时存在两个"下一步就赢"的点时
不做堵截，直接落进搜索）。这些缺陷是 S2 第 0 章的教材——先用测试把它钉住、量出它有多差，
再在新架构里修好，然后让新旧两版对打出胜率。**在这里直接改掉，就把那一章的对照组毁了。**

**⛔ 不要 import legacy 里的东西。** `src/boardgame/` 下的代码一律不许依赖 `legacy/`。
它是参照物，不是依赖。
