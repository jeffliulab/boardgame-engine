"""搜索的时间闸门。

## 为什么需要它

迭代加深的标准写法是「搜完一层就把结果留下，时间到了就用上一层的」。
这要求搜索能在**任意深处**被打断——只在两层之间检查时间是不够的，
因为一层里的某一个子树就可能跑上几小时。

S2 第 1 章实测踩到过：一场 400 局的对打，7 个进程 40 分钟就做完了各自那份，
剩下 1 个在**同一手棋上烧了将近 3 小时**。当时三个地方都没有时限——
主搜索只在根节点两个走法之间看表、递归内部完全不看、VCF 算杀更是只有深度上限。

## 怎么用

调用方算出一个截止时刻（`time.perf_counter()` 的绝对值），一路传下去；
搜索在**每个节点入口**看一眼，过了就抛 `SearchTimeout`。
调用方接住它，用上一层已经完成的结果。

⚠️ **抛异常穿过搜索时，`make` 必须配 try/finally 的 `unmake`**，
否则局面会停在半路上——而且不会报错，之后所有搜索都在一个脏局面上进行。
这一条在 `alphabeta_tt` 和引擎的算杀里都已经落实。

⛔ `deadline=None` 时一行开销都不加，S1 那些精确到个位的节点数断言不受影响。
"""

from __future__ import annotations

import time


class SearchTimeout(Exception):
    """搜索超时。调用方应当接住它，并使用上一次完整搜索的结果。"""


class NodeLimitReached(SearchTimeout):
    """节点数用完了。

    ## 为什么要有一个「不看钟」的闸门

    时限闸门有一个致命的副作用：**它让搜索不可复现**。机器忙一点，搜索就停在
    更浅的地方，走出来的棋就不一样。对打测强度时这是可以接受的（那本来就是实战口径），
    但**造训练数据时不行**——同一个局面两次给出两手棋，训练集里就混进了噪声，
    而且这份数据谁也复现不了。

    于是需要第二种闸门：数节点，数满就停。它同时满足两件事——
    **有上限**（不会像 S2 第 1 章那样在一手棋上烧几小时）、
    **可复现**（和机器忙不忙没关系）。

    它是 `SearchTimeout` 的子类，所以已有的 `except SearchTimeout` 全都接得住，
    不用改一行；想分开统计两种原因时再单独接这一个。
    """


def deadline_after(seconds: float) -> float:
    """从现在起 `seconds` 秒之后的截止时刻。"""
    return time.perf_counter() + seconds


def expired(deadline: float | None) -> bool:
    """时间到了没有。`deadline` 为 None 表示不限时。"""
    return deadline is not None and time.perf_counter() >= deadline


def check(deadline: float | None) -> None:
    """时间到了就抛 `SearchTimeout`。"""
    if deadline is not None and time.perf_counter() >= deadline:
        raise SearchTimeout
