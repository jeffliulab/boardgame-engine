"""并行对打 —— 把一场比赛摊到多个进程上跑。

为什么需要它：S1 第5章那张表给出的结论是「检出 20 Elo 要一千多局」。
五子棋一局要几十秒，一千局串行跑就是几个小时——一天验证不了几个想法。
本机有 16 个核，摊开之后是十几倍的差别。

## 为什么传的是「怎么造对局者」而不是对局者本身

对局者身上挂着搜索引擎、置换表、随机数发生器，这些东西**不一定能被 pickle**，
就算能，把一个几十兆的置换表在进程间搬来搬去也纯属浪费。
所以这里要的是一个**工厂**：一个能在子进程里现场造出对局者的可调用对象。
工厂本身必须可 pickle——模块级的函数或类，不能是 lambda、也不能是闭包。

## ⚠️ 可复现性：取决于对局者，不取决于并行

每一局由 `(开局, 谁执黑, 局号)` 唯一决定，工厂拿到局号当种子，任务之间互不影响。
所以**并行本身不引入任何随机性**。

但这不等于结果可复现，因为**时限控制的引擎本身就不可复现**：
迭代加深是按墙上时间停的，机器一忙就停在更浅的一层，走出来的棋就不一样。
实测：同样的三个开局、同样的引擎、**连着串行跑两次**，分色战绩就从
执黑 (3,0,0) 变成了 (2,0,1)——和并行没有关系。

要拿到逐局可复现的结果，就得把预算换成**确定性的**：固定深度或固定节点数
（把时限设得高到永远触发不了即可）。时限对打仍然有意义——它是实战口径——
但它的结果只在统计意义上可比，**不要指望两次跑出同一张账**。

⛔ 报结论时必须说清用的是哪种预算。混着比等于什么都没比。
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Sequence

from ..games.mnk.spec import BLACK, EMPTY, WHITE, MnkSpec
from .referee import MatchResult, play_game

#: 对局者工厂：拿到一个种子，造一个对局者。必须可 pickle。
PlayerFactory = Callable[[int], Any]


def default_workers() -> int:
    """默认用多少个进程：留两个核给系统和别的活。"""
    return max(1, (os.cpu_count() or 2) - 2)


@dataclass(frozen=True)
class _Task:
    index: int
    opening: tuple[Any, ...]
    a_is_black: bool


@dataclass(frozen=True)
class _Outcome:
    index: int
    a_is_black: bool
    winner: int
    plies: int
    forfeit_reason: str | None


# 子进程里用的全局：工厂只在每个进程里各造一次，避免反复构造引擎。
_worker_state: dict[str, Any] = {}


def _init_worker(spec: MnkSpec, factory_a: PlayerFactory, factory_b: PlayerFactory) -> None:
    _worker_state["spec"] = spec
    _worker_state["factory_a"] = factory_a
    _worker_state["factory_b"] = factory_b


def _run_task(task: _Task) -> _Outcome:
    spec: MnkSpec = _worker_state["spec"]
    # 种子取局号：并行和串行会得到完全一样的一批对局
    player_a = _worker_state["factory_a"](task.index)
    player_b = _worker_state["factory_b"](task.index)
    black = player_a if task.a_is_black else player_b
    white = player_b if task.a_is_black else player_a
    record = play_game(spec, black, white, task.opening)
    return _Outcome(
        index=task.index,
        a_is_black=task.a_is_black,
        winner=record.winner,
        plies=record.plies,
        forfeit_reason=record.forfeit_reason,
    )


def play_match_parallel(
    spec: MnkSpec,
    factory_a: PlayerFactory,
    factory_b: PlayerFactory,
    openings: Iterable[Sequence[Any]] | None = None,
    *,
    name_a: str = "甲",
    name_b: str = "乙",
    workers: int | None = None,
) -> MatchResult:
    """并行版的 `play_match`。账本口径和串行版完全一致。

    ⛔ 先后手仍然强制轮换、成对统计——并行只改变"在哪个核上跑"，
    不改变任何一条统计规矩。
    """
    opening_list = [tuple(o) for o in (openings if openings is not None else [()])]
    tasks = [
        _Task(index=index, opening=opening, a_is_black=a_is_black)
        for index, opening in enumerate(opening_list)
        for a_is_black in (True, False)
    ]
    if not tasks:
        raise ValueError("没有对局可打")

    count = workers if workers is not None else default_workers()
    count = max(1, min(count, len(tasks)))

    if count == 1:
        _init_worker(spec, factory_a, factory_b)
        outcomes = [_run_task(task) for task in tasks]
    else:
        with ProcessPoolExecutor(
            max_workers=count,
            initializer=_init_worker,
            initargs=(spec, factory_a, factory_b),
        ) as pool:
            outcomes = list(pool.map(_run_task, tasks))

    return _tally(outcomes, spec, name_a, name_b)


def _tally(
    outcomes: Sequence[_Outcome], spec: MnkSpec, name_a: str, name_b: str
) -> MatchResult:
    result = MatchResult(name_a, name_b, spec.label())
    black_w = black_d = black_l = 0
    white_w = white_d = white_l = 0

    # 按局号和执子顺序排一遍，保证账目和串行版逐条对应
    for outcome in sorted(outcomes, key=lambda o: (o.index, not o.a_is_black)):
        if outcome.forfeit_reason:
            result.forfeits.append(outcome.forfeit_reason)
        seat_of_a = BLACK if outcome.a_is_black else WHITE
        if outcome.winner == EMPTY:
            result.draws += 1
            if outcome.a_is_black:
                black_d += 1
            else:
                white_d += 1
        elif outcome.winner == seat_of_a:
            result.wins += 1
            if outcome.a_is_black:
                black_w += 1
            else:
                white_w += 1
        else:
            result.losses += 1
            if outcome.a_is_black:
                black_l += 1
            else:
                white_l += 1

    result.as_black = (black_w, black_d, black_l)
    result.as_white = (white_w, white_d, white_l)
    return result
