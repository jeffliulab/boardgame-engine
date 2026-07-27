"""并行对打的验收。

核心要证明的是一件事：**并行本身不引入随机性**。
只要对局者是确定性的，并行跑和串行跑必须给出逐条相同的账。

⚠️ 反过来说，如果对局者不确定（比如按墙上时间停的迭代加深），
那么串行跑两次都不一样——那是对局者的性质，不是并行的锅。
这一点也有测试守着，免得将来有人把非确定性归咎于并行。
"""

from __future__ import annotations

import pytest

from boardgame.arena.parallel import default_workers, play_match_parallel
from boardgame.arena.player import RandomPlayer, SearchPlayer
from boardgame.arena.referee import play_match, random_openings
from boardgame.games.mnk import TIC_TAC_TOE, MnkSpec


class RandomFactory:
    """模块级的工厂——lambda 和闭包都不能被 pickle，进不了子进程。"""

    __slots__ = ("offset", "label")

    def __init__(self, offset: int, label: str) -> None:
        self.offset = offset
        self.label = label

    def __call__(self, seed: int):
        return RandomPlayer(seed * 1000 + self.offset, name=self.label)


class SearchFactory:
    __slots__ = ("depth", "label")

    def __init__(self, depth: int, label: str) -> None:
        self.depth = depth
        self.label = label

    def __call__(self, seed: int):
        return SearchPlayer(self.depth, seed=seed, name=self.label)


SPEC: MnkSpec = TIC_TAC_TOE


def _tally(result):
    return (result.wins, result.draws, result.losses, result.as_black, result.as_white)


def test_parallel_matches_serial_for_deterministic_players() -> None:
    """⭐ 同一批对局，跑在 1 个进程和跑在 4 个进程上，账目必须逐条相同。"""
    openings = random_openings(SPEC, plies=1, count=9, seed=3)
    serial = play_match_parallel(
        SPEC, RandomFactory(1, "甲"), SearchFactory(3, "乙"), openings, workers=1
    )
    parallel = play_match_parallel(
        SPEC, RandomFactory(1, "甲"), SearchFactory(3, "乙"), openings, workers=4
    )
    assert _tally(serial) == _tally(parallel)


def test_parallel_is_repeatable() -> None:
    """同样的输入跑两遍并行，结果也必须一样。"""
    openings = random_openings(SPEC, plies=1, count=9, seed=11)
    first = play_match_parallel(
        SPEC, SearchFactory(2, "甲"), SearchFactory(4, "乙"), openings, workers=4
    )
    second = play_match_parallel(
        SPEC, SearchFactory(2, "甲"), SearchFactory(4, "乙"), openings, workers=4
    )
    assert _tally(first) == _tally(second)


def test_colours_still_alternate_in_pairs() -> None:
    """并行只改变"在哪个核上跑"，不改变任何统计规矩。"""
    openings = random_openings(SPEC, plies=1, count=5, seed=7)
    result = play_match_parallel(
        SPEC, RandomFactory(1, "甲"), RandomFactory(2, "乙"), openings, workers=3
    )
    assert result.games == len(openings) * 2
    assert sum(result.as_black) == sum(result.as_white) == len(openings)


def test_default_workers_leaves_headroom() -> None:
    """默认不吃满所有核——机器上通常还有别的活在跑。"""
    import os

    cores = os.cpu_count() or 2
    assert 1 <= default_workers() <= max(1, cores - 2)


def test_rejects_an_empty_schedule() -> None:
    with pytest.raises(ValueError):
        play_match_parallel(SPEC, RandomFactory(1, "甲"), RandomFactory(2, "乙"), [])


def test_serial_referee_and_parallel_agree_on_the_same_players() -> None:
    """并行版和 S1 那个串行裁判，对同一组确定性对局者要给出同样的账。

    这条把新写的并行链路和已经验过的串行链路对上，防止并行版自成一套。
    """
    openings = random_openings(SPEC, plies=1, count=9, seed=5)
    reference = play_match(SPEC, RandomPlayer(1005, name="甲"), SearchPlayer(3, seed=1, name="乙"), openings)
    # 串行裁判每局都用同一个对局者实例，并行版每局现造——
    # 所以这里用「和种子无关」的工厂，让两条链路真正可比
    class FixedRandom:
        __slots__ = ()

        def __call__(self, seed: int):
            return RandomPlayer(1005, name="甲")

    class FixedSearch:
        __slots__ = ()

        def __call__(self, seed: int):
            return SearchPlayer(3, seed=1, name="乙")

    # 局部定义的类不能被 pickle，所以这条只跑单进程路径
    parallel = play_match_parallel(SPEC, FixedRandom(), FixedSearch(), openings, workers=1)
    assert _tally(reference) == _tally(parallel)
