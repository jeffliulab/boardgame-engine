[![Language: English](https://img.shields.io/badge/Language-English-2f81f7?style=flat-square)](README.md) [![语言: 简体中文](https://img.shields.io/badge/语言-简体中文-e67e22?style=flat-square)](README_zh.md)

# Boardgame Engine

> 🤖 **如果你是 AI agent，请先读 [AGENTS.md](AGENTS.md)** —— 那是面向机器的入口：
> 分层规则、每个事实住在哪、以及各条命令。

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square&logo=python&logoColor=white)](pyproject.toml) [![PyTorch](https://img.shields.io/badge/PyTorch-optional-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)](pyproject.toml) [![Tests](https://img.shields.io/badge/tests-280%20passing-2ea043?style=flat-square)](tests/) [![Status](https://img.shields.io/badge/status-in%20progress-e67e22?style=flat-square)](#课程) [![License](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)

棋类 AI 历史上走出过两条路。一条是**想得深**——alpha-beta 搜索配上越来越好的局面评估函数，
国际象棋走通的路，终点是 NNUE；另一条是**猜得准**——蒙特卡洛树搜索配上自对弈学出来的网络，
围棋走通的路，终点是 AlphaZero。这个仓把两条路一章一章各走一遍，最后在五子棋上让它们正面对打。

这里每一句结论背后都有一个你能自己跑出来的数字。因为这门学问真正难的地方不是"写个会下棋的程序"，
而是**怎么证明这一版真的比上一版强**。

## 主要特点

- **一套内核，多个游戏。** 井字棋是 (3,3,3)、五子棋是 (15,15,5)——同一套 m,n,k 代码换组参数，
  所以棋盘尺寸从来不是写死的。
- **正确性靠对拍，不靠肉眼。** alpha-beta 必须和纯 minimax 逐位相同；置换表不许改变任何一个答案；
  增量哈希走一万步之后必须和从头重算完全一致。
- **量具先自检再用。** Elo 区间和 SPRT 都先喂过已知答案的数据——承诺 α=5%，实测 4.0%。
- **失败留在记录里。** 一个作废的 +75 Elo、一次押错的消融嫌疑、一个骗了人的聚合指标，都写下来了。

## 实测数字

完整表格连同每张表背后的跑分命令，在 **[docs/RESULTS_zh.md](docs/RESULTS_zh.md)**。几个能定调的：

井字棋被穷举解出来，和公开答案完全对上——5,478 个可达局面、549,946 个博弈树节点、博弈值是和棋。
置换表关掉校验键之后，**一百万槽、占用率只有 0.2%，仍有 0.5% 的局面算错**，而且不报错。
以及一个**完全不搜索**的五子棋策略网络——每手只做一次前向推理——
对那个把纯 MCTS 剃成 200-0 的传统引擎拿到了 19.0%。

## 课程

各章的教程正文写在 [yanshirobotics.com](https://yanshirobotics.com) 的「棋类博弈」大类下。

| 系列 | 焦点 | 状态 |
|---|---|---|
| S1 · 地基 | 博弈搜索的基本功，全在井字棋和小棋盘上讲透 | 六章完成 |
| S2 · 五子棋 | 自对弈强化学习，AlphaZero 从零到有 | 第 0–3 章完成 |
| S3 · 国际象棋 | 把搜索深度和评估精度推到极限，终点 NNUE | 计划中 |
| S4 · 围棋 | 规模与效率 | 计划中 |
| SS1 · 对决 | 知识蒸馏与跨范式选型 | 计划中 |

## 安装

只要 Python 3.10+，别的什么都不用——S1 全部只依赖标准库。

```bash
git clone https://github.com/jeffliulab/boardgame-engine.git
cd boardgame-engine
python -m pytest -q                    # 280 个测试，约 35 秒
python -m pytest -q -m slow            # 4 个全量对拍，约 13 秒
```

神经网络那几章要装 PyTorch：

```bash
python3 -m venv .venv
# 显卡是 RTX 50 系（Blackwell / sm_120）时必须走 cu128 的轮子——
# PyPI 上的默认包不带 sm_120，装上了会悄悄退回 CPU。
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cu128 torch
.venv/bin/pip install -e ".[nn,dev]"
.venv/bin/python -c "import torch; print(torch.cuda.get_arch_list())"
```

没有显卡也能跑完——网络很小，约 41.5 万参数。

## 跑跑分

每条命令打印的就是 [docs/RESULTS_zh.md](docs/RESULTS_zh.md) 里的表。

```bash
PYTHONPATH=src python -m boardgame.bench.ordering        # 走法排序对节点数的影响
PYTHONPATH=src python -m boardgame.bench.transposition   # 表大小，以及省掉校验键的代价
PYTHONPATH=src python -m boardgame.bench.mcts            # MCTS 收敛曲线
PYTHONPATH=src python -m boardgame.bench.arena           # Elo 区间覆盖率、SPRT 错误率
PYTHONPATH=src python -m boardgame.bench.baseline        # 五子棋基准对手的能力卡
PYTHONPATH=src python -m boardgame.bench.mcts_wall 200 8 # 纯 MCTS 为什么撞墙（约 40 分钟）
PYTHONPATH=src python -m boardgame.bench.gomoku_match 128 8 equal-time
```

神经网络那几章：

```bash
PYTHONPATH=src python -m boardgame.nets.generate 5000              # 造自对弈数据，纯 CPU，约 25 分钟
PYTHONPATH=src .venv/bin/python -m boardgame.nets.train            # 训练双头网络
PYTHONPATH=src .venv/bin/python -m boardgame.bench.policy_net 200  # 跑分
```

## 这个仓的规矩

结论必须有可复现的数字，「下几盘看着对」不算验收。规则的正确性只认穷举或和独立实现对拍，
搜索的正确性只认两份实现逐位相同，强度只认带置信区间的对打胜率。
凡是置信区间盖不住的提升，一律写成「未能证明变强」。

棋盘尺寸、连几个算赢、长连算不算赢、随机种子，全都是具名参数或具名常量，
不许散落成裸数字。规则层不做取舍：`legal_moves()` 只回答规则允许什么，
这样它才保持可穷举验证，而裁剪那类判断住在引擎里。

没做成的实验进 `ARCHIVES/`，只留实验卡和证据，代码删掉、卡里记 commit。

## 和 ANIMA 的关系

本仓会出现第三份国际象棋代码，所以边界写死在这里：顾问引擎和 sim-chess 世界的对手都住在
`anima-zero`，⛔ **有意不做去重合并**；本仓这份是教程用的**教学版**。
教学版**不回流** ANIMA；S3 的走子生成直接消费 MIT 的 `anima-chess`，本仓不再写一份。
`legacy/` 下另有两份冻结的起点代码，说明见 [legacy/README.md](legacy/README.md)。
