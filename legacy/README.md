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

**⛔ 不要改动 legacy 里的代码。** 它是 S2 全程的**基准对手**——后面每一版神经网络引擎都要
回来和它对打出胜率。它一旦被改过，所有历史胜率就不可比了。参数（`max_depth` / `branch` /
`time_limit`）同理：要换档位就新起一个名字，两个都留着。

**⚠️ 一条被更正过的记录（2026-07-27）。**
本文件最初写着「已知缺陷：对手同时有两个『下一步就赢』的点时它不堵，直接落进搜索」。
**实测之后确认这不是缺陷。** 白方形成活四之后（两端都能成五），把黑方 225 格的每一手都试一遍，
没有任何一手能让白方失去即杀点、也没有任何一手能让黑方自己先成五——这个局面本来就已经输了，
堵不堵结果一样。所以那份代码里 `len(threats) == 1` 的写法是对的。
这条结论现在由 `tests/test_baseline_gomoku.py::test_two_immediate_threats_are_already_lost`
守着，免得将来有人（包括我们自己）又把它当成 bug 去「修」。

已经量过的能力边界（`tests/test_baseline_gomoku.py`）：自己一步杀会赢、对手单个即杀点会堵、
对手活三会应；对随机对局者零败；三套规则实现（它自己的、我们的快实现、我们的参考实现）
在 43,980 步随机对局上零分歧。

**⛔ 不要 import legacy 里的东西——只有一个例外。**
`src/boardgame/baselines/` 是唯一被允许跨过这条边界的包，它按文件路径加载而不是普通 import，
就是为了让这层桥接显眼。除它之外，`src/boardgame/` 下的任何模块都不许依赖 `legacy/`：
它是参照物，不是依赖。
