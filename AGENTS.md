# AGENTS.md — agent entry point for Boardgame Engine

Read this file first, then jump to the section your task needs. It is an index, not a manual:
`README.md`, `docs/RESULTS.md` and the house rules are the authority.

> **This file is public.** Local working notes — dev logs, in-flight chapter drafts, unreleased
> measurements, absolute paths — belong in `CLAUDE.md`, which is not in git.

## Inherited rules

This repository inherits shared rules from `agent-rules`.

- `agent-rules` version: `v0.4.0`
- upstream machine entry: [agent-rules/AGENTS.md](https://github.com/jeffliulab/agent-rules/blob/v0.4.0/AGENTS.md)
- upstream manifest: [reading-order.yaml](https://github.com/jeffliulab/agent-rules/blob/v0.4.0/manifests/reading-order.yaml)

Read this file first for project-local overrides, then the pinned upstream entry, then follow
exactly one matching upstream path — do not sweep the whole upstream repository. Never pin
`main`. Where a rule here conflicts with `agent-rules`, this file wins.

## What this is (and is not)

**A board-game AI codebase that exists to be taught from.** It walks the two roads the field
took — *searching deeper* (alpha-beta with a better evaluation, ending at NNUE) and *guessing
better* (MCTS with a self-play network, ending at AlphaZero) — one chapter at a time, and
finishes by playing them against each other on gomoku. MIT licensed, Python 3.10+, PyTorch
optional, 280 tests.

The chapters are published as a tutorial series on [yanshirobotics.com](https://yanshirobotics.com)
under 棋类博弈: S1 Foundations (6 chapters done), S2 Gomoku (0–3 done), S3 Chess, S4 Go, SS1
Showdown.

It is **not**:

- a competitive engine — the goal is a claim you can reproduce, not the strongest program;
- a general game framework — the kernel is m,n,k games plus what each series needs;
- the source of ANIMA's chess. See the boundary below before touching anything chess-shaped.

## Where a fact belongs (the layering rule)

Two questions decide it. First: **would this still be true for a different board size?**
Tic-tac-toe is (3,3,3) and gomoku is (15,15,5) running the same code — a literal `15` in the
kernel is a bug. Second: **is this what the rules permit, or what a good player would do?**
Those are different layers and the split is load-bearing.

| Layer | What may live here |
| --- | --- |
| `src/boardgame/games/` | The rules, and only the rules. `legal_moves()` answers what is *permitted* — never what is *promising* — which is what keeps it exhaustively verifiable |
| `src/boardgame/engines/`, `search/` | Everything that trades completeness for speed: pruning, ordering, transposition, heuristics |
| `src/boardgame/nets/` | Self-play data generation, the two-headed network, training |
| `src/boardgame/arena/` | Elo, SPRT, and the machinery that decides whether a difference is real |
| `src/boardgame/baselines/` | Frozen opponents. A baseline that drifts silently invalidates every number measured against it |
| `src/boardgame/bench/` | One module per table in `docs/RESULTS.md` |

## Task → where to look

| If your task is… | Start at |
| --- | --- |
| Add or change a game's rules | `src/boardgame/games/` — then extend the exhaustive cross-check, not the eyeball test |
| Make search faster | `src/boardgame/search/` — it must still agree with plain minimax bit for bit |
| Report a result | `src/boardgame/bench/` for the command, `docs/RESULTS.md` (and `_zh`) for the table |
| Judge whether a change helped | `src/boardgame/arena/` — win rate with an interval, never a vibe |
| Work on a chapter | the series table in `README.md`; the write-ups live on the tutorial site, not here |
| Anything involving chess | read § Relationship to ANIMA below **first** |

## Repo map

| Path | What is in it |
| --- | --- |
| `src/boardgame/` | The library: games, engines, search, nets, arena, baselines, bench, tools |
| `tests/` | 280 tests, ~35s; `-m slow` adds 4 exhaustive cross-checks |
| `docs/RESULTS.md`, `docs/RESULTS_zh.md` | Every measured number, with the command that produces it |
| `ARCHIVES/` | Experiments that did not work: the experiment card and its evidence stay, the code does not |
| `legacy/` | Two frozen starting-point engines, documented in `legacy/README.md` |

## How to run it

```bash
python -m pytest -q                    # 280 tests, about 35 seconds
python -m pytest -q -m slow            # 4 exhaustive cross-checks, about 13 seconds

# benchmarks — each one prints a table from docs/RESULTS.md
PYTHONPATH=src python -m boardgame.bench.ordering
PYTHONPATH=src python -m boardgame.bench.arena
```

The neural-network chapters need PyTorch in `.venv`. On RTX 50-series (Blackwell / sm_120) the
**cu128 wheel is required** — the default PyPI package has no sm_120 and silently falls back to
CPU. A GPU is not required; the network is about 415k parameters.

## Red lines

- **A conclusion needs a reproducible number.** "I played a few games and it looked fine" is not
  acceptance. Rules correctness is settled by exhaustive enumeration or an independent
  implementation; search correctness by two implementations agreeing bit for bit; strength only
  by win rates with confidence intervals. An improvement whose interval cannot be separated from
  zero is written up as *not shown to be stronger*.
- **The rules layer makes no tradeoffs.** Pruning heuristics belong in the engines. The moment
  `legal_moves()` starts being clever, it stops being verifiable.
- **No literals for board size, k-in-a-row, overline rules, or seeds** — named parameters or
  named constants, never scattered through the code.
- **Failures stay in the record.** An experiment that did not work goes to `ARCHIVES/` with its
  card and evidence; the code is deleted and the card records the commit.

## Relationship to ANIMA

⛔ There are three copies of chess code across these projects and the boundary is deliberate.
The advisor engine and the sim-chess opponent both live in `anima-zero` and are **not** to be
deduplicated. The teaching version here is the one the tutorials use, and it **never flows back
into ANIMA**. S3 consumes the MIT-licensed `anima-chess` package rather than writing another
move generator.

Details: `README.md` § House rules and § Relationship to ANIMA, plus the pinned upstream rules.
