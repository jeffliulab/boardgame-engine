[![Language: English](https://img.shields.io/badge/Language-English-2f81f7?style=flat-square)](README.md) [![语言: 简体中文](https://img.shields.io/badge/语言-简体中文-e67e22?style=flat-square)](README_zh.md)

# Boardgame Engine

> 🤖 **If you are an AI agent, read [AGENTS.md](AGENTS.md) first** — the machine-facing entry
> point: the layering rule, where each fact lives, and the commands.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square&logo=python&logoColor=white)](pyproject.toml) [![PyTorch](https://img.shields.io/badge/PyTorch-optional-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)](pyproject.toml) [![Tests](https://img.shields.io/badge/tests-280%20passing-2ea043?style=flat-square)](tests/) [![Status](https://img.shields.io/badge/status-in%20progress-e67e22?style=flat-square)](#course) [![License](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)

Board-game AI took two different roads. One is **searching deeper** — alpha-beta
with a steadily better evaluation function, the road chess took, ending at NNUE.
The other is **guessing better** — Monte Carlo tree search with a network trained
by self-play, the road Go took, ending at AlphaZero. This repository walks both,
one chapter at a time, and finishes by playing them against each other on gomoku.

Every claim here is backed by a number you can reproduce, because the interesting
part of this subject is not that an engine plays chess — it is *how you prove one
version is stronger than the last*.

## Key features

- **One kernel, many games.** Tic-tac-toe is (3,3,3) and gomoku is (15,15,5) —
  the same m,n,k code with different parameters, so board size is never hardcoded.
- **Correctness by cross-check, not by eyeballing.** Alpha-beta must equal plain
  minimax bit for bit; the transposition table must not change a single answer;
  incremental hashes must equal a full recompute after ten thousand moves.
- **Instruments calibrated before use.** Elo intervals and SPRT were fed data with
  known answers first — measured α of 4.0% against a promised 5%.
- **Failures stay in the record.** A withdrawn +75 Elo result, a wrong suspect in
  an ablation, and a metric that turned out to be misleading are all written up.

## Measured results

Full tables, including the bench command behind each one, are in
**[docs/RESULTS.md](docs/RESULTS.md)**. A few that set the tone:

Tic-tac-toe is solved exhaustively and agrees with the published figures — 5,478
reachable positions, 549,946 game-tree nodes, game value a draw. Turning off the
transposition table's verification key gets 0.5% of positions wrong even with a
million slots at 0.2% occupancy, silently. And a gomoku policy network that does
no search at all — one forward pass per move — scores 19.0% against the classic
engine that shut out pure MCTS 200-0.

## Course

Chapters are written up as a tutorial series on
[yanshirobotics.com](https://yanshirobotics.com) under 棋类博弈.

| Series | Focus | Status |
|---|---|---|
| S1 · Foundations | Search fundamentals, all on tic-tac-toe and small boards | 6 chapters done |
| S2 · Gomoku | Self-play reinforcement learning, AlphaZero from scratch | chapters 0–3 done |
| S3 · Chess | Search depth and evaluation accuracy, ending at NNUE | planned |
| S4 · Go | Scale and efficiency | planned |
| SS1 · Showdown | Knowledge distillation and cross-paradigm comparison | planned |

## Installation

Python 3.10+ and nothing else — S1 uses only the standard library.

```bash
git clone https://github.com/jeffliulab/boardgame-engine.git
cd boardgame-engine
python -m pytest -q                    # 280 tests, about 35 seconds
python -m pytest -q -m slow            # 4 exhaustive cross-checks, about 13 seconds
```

The neural-network chapters need PyTorch:

```bash
python3 -m venv .venv
# On RTX 50-series (Blackwell / sm_120) the cu128 wheel is required — the default
# PyPI package has no sm_120 and will silently fall back to CPU.
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cu128 torch
.venv/bin/pip install -e ".[nn,dev]"
.venv/bin/python -c "import torch; print(torch.cuda.get_arch_list())"
```

A GPU is not required — the network is small (about 415k parameters).

## Running the benchmarks

Each command prints the tables in [docs/RESULTS.md](docs/RESULTS.md).

```bash
PYTHONPATH=src python -m boardgame.bench.ordering        # move ordering vs node count
PYTHONPATH=src python -m boardgame.bench.transposition   # table sizes, and the cost of skipping verification
PYTHONPATH=src python -m boardgame.bench.mcts            # MCTS convergence curve
PYTHONPATH=src python -m boardgame.bench.arena           # Elo coverage, SPRT error rates
PYTHONPATH=src python -m boardgame.bench.baseline        # gomoku baseline opponent capability card
PYTHONPATH=src python -m boardgame.bench.mcts_wall 200 8 # why pure MCTS fails (~40 min)
PYTHONPATH=src python -m boardgame.bench.gomoku_match 128 8 equal-time
```

Neural-network chapters:

```bash
PYTHONPATH=src python -m boardgame.nets.generate 5000              # self-play data, CPU only, ~25 min
PYTHONPATH=src .venv/bin/python -m boardgame.nets.train            # train the two-headed net
PYTHONPATH=src .venv/bin/python -m boardgame.bench.policy_net 200  # evaluate it
```

## House rules

Conclusions need reproducible numbers; "I played a few games and it looked fine"
is not acceptance. Rule correctness is settled by exhaustive enumeration or
cross-checking against an independent implementation, search correctness by two
implementations agreeing bit for bit, and strength only by win rates with
confidence intervals. Any improvement the interval cannot separate from zero gets
written up as *not shown to be stronger*.

Board size, k-in-a-row, overline rules and random seeds are named parameters or
named constants, never literals scattered through the code. The rules layer makes
no tradeoffs: `legal_moves()` answers only what the rules permit, so it stays
exhaustively verifiable, and pruning heuristics live in the engines.

Experiments that did not work go to `ARCHIVES/` with their experiment card and
evidence; the code is deleted and the card records the commit.

## Relationship to ANIMA

A third copy of chess code appears here, so the boundary is written down: the
advisor engine and the sim-chess opponent both live in `anima-zero` and are
deliberately **not** deduplicated, while the teaching version in this repository
is the one used by the tutorials. The teaching version never flows back into
ANIMA, and S3 consumes the MIT-licensed `anima-chess` rather than writing another
move generator. Two frozen starting-point engines under `legacy/` are documented
in [legacy/README.md](legacy/README.md).
