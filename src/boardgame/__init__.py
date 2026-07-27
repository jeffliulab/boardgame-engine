"""Boardgame Series —— 从井字棋到围棋的博弈算法学习项目。

包的分层（S1 建成，之后所有系列复用）：
    boardgame.game        通用局面协议 + 胜负常量
    boardgame.games.*     各游戏的规则内核（m,n,k / 国际象棋 / 围棋）
    boardgame.search      搜索：minimax、alpha-beta、置换表、MCTS
    boardgame.arena       对战裁判、Elo / SPRT 统计
    boardgame.bench       跑分基准
"""

__version__ = "0.1.0"
