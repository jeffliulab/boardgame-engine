"""对战裁判与统计 —— 项目里所有"变强了"这类说法的唯一依据。

    referee   让两个对局者下完一盘 / 一场，先后手轮换、成对统计
    elo       把胜负记录变成带置信区间的强度差；多方战绩拟合成天梯
    sprt      一边打一边判，够显著了就停
    player    对局者接口和几个基础实现
"""

from .elo import (
    EloEstimate,
    elo_to_score,
    estimate_elo,
    fit_elo_ladder,
    games_needed,
    score_to_elo,
)
from .player import PerfectPlayer, Player, RandomPlayer, ScriptedPlayer, SearchPlayer
from .referee import (
    GameRecord,
    MatchResult,
    play_game,
    play_match,
    random_openings,
    round_robin,
)
from .sprt import SprtConfig, SprtDecision, SprtResult, calibrate, sprt

__all__ = [
    "EloEstimate",
    "GameRecord",
    "MatchResult",
    "PerfectPlayer",
    "Player",
    "RandomPlayer",
    "ScriptedPlayer",
    "SearchPlayer",
    "SprtConfig",
    "SprtDecision",
    "SprtResult",
    "calibrate",
    "elo_to_score",
    "estimate_elo",
    "fit_elo_ladder",
    "games_needed",
    "play_game",
    "play_match",
    "random_openings",
    "round_robin",
    "score_to_elo",
    "sprt",
]
