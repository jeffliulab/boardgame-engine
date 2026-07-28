# Measured results

> **English** · [简体中文](RESULTS_zh.md)
>
> Every table here comes from a reproducible bench command in this repository;
> the commands are listed in the [README](../README.md).
> House rule: any improvement a confidence interval cannot separate from zero is
> written up as *not shown to be stronger*, not as a win.

---

## Tic-tac-toe, exhaustively

`pytest tests/test_mnk_census.py`

| Quantity | Measured | Published |
|---|---|---|
| Reachable positions | 5,478 | 5,478 ✅ |
| Complete games | 255,168 | 255,168 ✅ |
| Game-tree nodes | 549,946 | 549,946 ✅ |
| Terminal positions | 958 (626 / 316 / 16) | 958 ✅ |
| Game value | **0 — a draw**, from all nine openings | draw ✅ |
| Fast vs reference implementation | **0 disagreements** | — |

## What move ordering does to alpha-beta

`python -m boardgame.bench.ordering`

| Ordering | Nodes | Leaves | vs plain search | First-move cutoffs |
|---|---|---|---|---|
| Plain minimax | 549,946 | 255,168 | 1/1 | — |
| Board order | 20,866 | 8,453 | 1/26 | 60.3% |
| Random (3 seeds) | 16,078–17,895 | 6,347–6,978 | ~1/33 | ~70% |
| **Perfect (cheating)** | **1,892** | **641** | **1/291** | **100.0%** |

With perfect ordering the leaf count should approach the square root of the plain
search: √255,168 ≈ 505 against 641 measured — the same order of magnitude. All
four rows return game value 0, so pruning changed no answer.

## Zobrist hashing does not behave like a random hash when truncated

Across all 5,478 tic-tac-toe positions there are zero collisions at the full 64
bits, against a theoretical expectation of 8×10⁻¹³. Truncating the fingerprint
produces a result worth keeping:

| Bits | Zobrist | vs theory | SHA-256 control | vs theory |
|---|---|---|---|---|
| 12 | 2,604 | 1.06 | 2,484 | 1.01 |
| 14 | 972 | 1.18 | 842 | 1.02 |
| 16 | 102 | **0.46** | 230 | 1.03 |
| 20 | 31 | **2.17** | 16 | 1.12 |

Zobrist's low bits do not follow the birthday model and swing violently with the
seed — at 16 bits, five seeds move the measured/theoretical ratio from 0.46 to
3.38. The same positions hashed with SHA-256 sit near 1.0 throughout. The cause
is that Zobrist is XOR-linear: if some subset of the random keys happens to XOR
to a value ending in zeros, a whole cluster of positions collides at once.

This determines how the transposition table is built: **the low bits may select a
slot but may never decide whether two positions are the same, so a separate
verification key taken from the high bits is mandatory.**

## Transposition table

`python -m boardgame.bench.transposition`

| Configuration | Nodes | vs no table | Useful hit rate | Slot collisions |
|---|---|---|---|---|
| Plain minimax | 549,946 | — | — | — |
| Alpha-beta, no table | 20,866 | 1/1 | — | — |
| 4,096 slots | 6,167 | 1/3.4 | 27.7% | 21.6% |
| 1,048,576 slots | 5,473 | **1/3.8** | 31.5% | 0.1% |

Growth stops once the table can hold all 5,478 positions, which is what "how big
should the table be" actually means.

**How wrong it goes without a verification key** — all 5,478 positions checked
against the no-table answer:

| Table size | Key on | Key off |
|---|---|---|
| 256 | 0 (0.0%) | 3,999 (**73.0%**) |
| 4,096 | 0 (0.0%) | 2,298 (**41.9%**) |
| 65,536 | 0 (0.0%) | 131 (2.4%) |
| 1,048,576 | 0 (0.0%) | 29 (**0.5%**) |

Look at the last row: a million slots at 0.2% occupancy still gets 0.5% of
positions wrong with verification off. "The table is big enough that collisions
cannot happen, so the check is redundant" is false. Nothing crashes and most
positions are still right, which is exactly why this class of bug is hard to find.

## MCTS convergence

`python -m boardgame.bench.mcts` — 300 non-terminal positions

| Simulations | Strictly optimal (incl. distance to mate) | **Game result unchanged** |
|---|---|---|
| 10 | 78.7% | 88.3% |
| 200 | 96.0% | 98.7% |
| 3,000 | 98.0% | **100.0%** |

The gap between the columns is a real property, not a bug: MCTS carries only a
−1/0/+1 signal with no notion of distance, so when it wins it does not necessarily
pick the fastest win. Split by position type, "result unchanged" is 100% across
winning, drawn and losing positions, while "strictly optimal" is 100% only on the
drawn ones — where there is no distance to compare. So the acceptance criterion
for MCTS is *never make the game result worse*, not *match the solved table exactly*.

One position exposes the weakness cleanly (`. . . / O . X / . X .`, O to move):
only moves 2 and 8 hold the draw and the centre point 4 loses. Across eight seeds,
200 simulations find it 1 time in 8, 1,000 simulations 2 in 8, and 3,000
simulations 8 in 8. At 1,000 the visit counts across six moves are nearly flat
(223/213/197/131/131/105) — the rollout signal is too weak to separate "lost" from
"drawn". This is the reason S2 needs a value network.

## Gomoku baseline opponent

`python -m boardgame.bench.baseline`

| Check | Result |
|---|---|
| Three rule implementations cross-checked | **43,980 plies, zero disagreements** over 400 games |
| Wins in one when it can | ✅ |
| Blocks a single immediate threat | ✅ |
| Answers an open three | ✅ |
| Against a random player | 8/8 (4 as each colour) |
| Time per move | median **0.24 s** |

**A correction worth recording.** Early on, "it does not block when the opponent
has two immediate winning points" was filed as a defect to fix. Exhaustive search
says otherwise: once White has an open four, every one of Black's 225 replies was
tried, and none removes White's winning point or produces a Black five first. The
position is already lost, so blocking or not makes no difference. The original
`len(threats) == 1` was correct. A named test now guards this so it does not get
"fixed" later.

## Classic engine vs the baseline

`python -m boardgame.bench.gomoku_match`

The pattern table, the scores and the attack/defence weighting were copied from
the baseline unchanged; only the search side differs (incremental evaluation,
transposition table, move ordering, VCF). That is what makes the win rate
attributable.

Wall-clock at equal depth:

| Depth | New engine | Baseline | Ratio |
|---|---|---|---|
| 4 | 0.20 s | 0.36 s | 1.8× |
| 6 | 0.55 s | 3.07 s | **5.6×** |
| 8 | 0.56 s (converged early) | 22.76 s | — |

Two protocols, same time limit, same openings, colours alternated in pairs:

| Protocol | Games | Record | Score | Draws | 95% interval | Verdict |
|---|---|---|---|---|---|---|
| Equal depth (both capped at 4) | 400 | 161-89-150 | 51.4% | 22% | [−20, +40] | No difference shown |
| **Equal time** (1 s, cap 8) | **400** | **247-4-149** | **62.3%** | 1% | **[+53, +123]** | **+87 Elo** |

Both rows together are the answer. The equal-depth interval is already down to
±30, so "no difference" there is a meaningful null result rather than too few
games. The engineering is worth almost nothing when depth is pinned, and +87 Elo
when the same time budget is allowed to buy depth.

An earlier +75 Elo figure was **withdrawn**: the engine's mate search was not
bounded by the clock and quietly overran one second on about 1.4% of moves, in a
match that claimed to be equal-time. After the fix the whole match ran in 22
minutes instead of 134 (6× faster) and the engine came out *stronger*
(+75 → +87) — those unbounded searches were wasting time, not using it.

**The first experiment design was wrong.** With both engines capped at depth 4,
the faster engine had nowhere to spend the time it saved; it simply finished early
and stopped. The entire speed advantage was discarded by the protocol. Raising the
cap to 8 let speed become depth. The code was correct throughout — the experiment
was not.

First-player advantage, measured on the same engine: 76% as Black against 49% as
White at equal time over 400 games, 61% against 42% at equal depth — 19 to 27
points, in all five independent measurements. Without alternating colours, a few
extra games as Black can manufacture any improvement you like.

## Pure MCTS hits a wall

`python -m boardgame.bench.mcts_wall`

The S1 MCTS moved unchanged to 15×15 beats a random player 6-0-0 and loses to the
classic engine **0-0-200**. Two suspects, pointing at completely different repairs:

| Suspect | The argument | Ablation result |
|---|---|---|
| ① The board is too wide | 225 legal points; 2,000 simulations leave **9.1 visits** per root move | Fixed (9.1 → 55.6 visits), score **unchanged at 0.0%** |
| ② The rollouts carry no signal | Random play to the end says little about the current position | True value [0,100] reads back as **[26, 77]** |

I backed the first and was wrong. A real problem, properly fixed, indicators up
six-fold, and the score did not move — which means there is an earlier wall. The
game records show it best:

```
classic (white)  (11,10) (10,11) (9,12) (8,13) (7,14)   one diagonal, five moves
MCTS    (black)  ( 8, 8) (14, 8) (11, 6) ( 8, 9) ( 5, 2)  scattered
```

None of MCTS's five moves lands on the line it is losing to. Both variants play
completely different games yet both end at ply 12 — the length is set entirely by
the opponent. MCTS cannot even interfere.

The wall is in evaluation, not in search. That is exactly what AlphaZero changes:
the four steps stay, and "play randomly to the end and count" is replaced by a
learned judgement.

## The supervised warm start

`python -m boardgame.bench.policy_net 200`

Training data is the chapter 1 classic engine (depth 4, 1 s, unchanged) playing
itself: **5,000 games / 92,737 samples**, 26.6 minutes on 14 CPU processes,
877 KB on disk because game records are stored rather than encoded planes. The
network is 4 residual blocks × 64 channels, 414,570 parameters.

**Greedy policy head, 200 games each, colours alternated, freestyle rules. No
search at all — one forward pass per move:**

| Opponent | Record | Score | 95% interval | Wall clock |
|---|---|---|---|---|
| Random | 200-0-0 | 100.0% | [+727, +∞) | 0 s |
| **Chapter 2's pure MCTS (2,000 sims)** | **200-0-0** | 100.0% | [+727, +∞) | 109 s |
| Classic engine, depth 4 / 1 s | **38-0-162** | **19.0%** | [−322, −196] | 117 s |

Chapter 2 scored 0.0% against the classic engine and won nothing; this scores
19.0% and wins 38 games outright, without searching. The match also took 117
seconds against chapter 2's forty minutes.

**Symmetry augmentation ablation** — same 60 epochs, same data and seed:

| | Augmentation off | Augmentation on |
|---|---|---|
| Best top-1 | 54.44% (epoch 10) | **61.85%** (epoch 51) |
| Top-5 at that epoch | 86.48% | **93.60%** |
| Holdout policy loss, min → epoch 60 | 1.660 → **5.061** (diverging) | 1.191 → 1.198 (flat) |
| Training loss at epoch 60 | 0.0006 (memorised) | 0.892 |

**A headline number that misleads.** The value head's mean absolute error on the
holdout is 0.855, against 1.000 for the stupidest possible baseline of always
predicting zero — which reads as having learned nothing. But on chapter 2's four
known-value positions it reads a forced win at **100.0%** where rollouts read
77.1%, and a forced loss at **17.3%** where rollouts read 26.4%. The squashed
range chapter 2 complained about is gone.

Both are true because the metric is wrong. Labels are ±1, but an opening
position's true value is near zero, so a perfectly calibrated head is charged 1.0
for being right. Switching to sign accuracy and splitting by whether any perturbed
ply follows the sample:

| | Samples | Sign accuracy | Mean absolute error |
|---|---|---|---|
| No perturbation after | 1,157 | **88.2%** | **0.295** |
| At least one after | 8,446 | 55.9% | 0.932 |

That split is confounded — late positions have fewer plies left in which a
perturbation could occur, and late positions are easier to judge — so the same
comparison was repeated inside each ply band. The gap survives everywhere:
94.8 / 93.9 / 90.9 / 76.7 against 59.0 / 58.5 / 52.5 / 47.5. The value head is
good; the aggregate 0.855 was almost entirely label noise.

## Calibrating the instruments

`python -m boardgame.bench.arena`

Before measuring engines with Elo and SPRT, both were fed data with known answers.

Confidence interval coverage (claimed 95%, 600 matches × 400 games per cell):

| True Elo gap | 0% draws | 30% draws |
|---|---|---|
| 0 | 95.0% | 94.0% |
| 20 | 95.5% | 93.3% |
| 50 | 94.7% | 95.2% |
| 150 | 95.8% | 95.2% |

SPRT error rates (`SPRT[0, 10]`, α=β=0.05, 30% draws, 400 simulations per row):

| True Elo | Accept H1 | Accept H0 | Mean games | Median |
|---|---|---|---|---|
| 0 (H0 holds) | **4.0%** ← α promised 5% | 96.0% | 4,281 | 3,414 |
| 5 (middle of the indifference region) | 48.0% | 52.0% | 7,525 | 6,112 |
| 10 (H1 holds) | **95.8%** ← 1−β promised 95% | 4.2% | 4,843 | 3,797 |
| 50 | 100.0% | 0.0% | 544 | 534 |

Games needed at 95% confidence and 80% power:

| Target | 0% draws | 30% draws | 60% draws |
|---|---|---|---|
| 100 Elo | 93 | 63 | 33 |
| 50 Elo | 377 | 262 | 146 |
| 20 Elo | 2,367 | 1,654 | 942 |
| 5 Elo | 37,896 | 26,525 | 15,154 |

This sets the discipline for the whole project: **the customary "play 200 games
and look at the score" only resolves gaps above about 50 Elo** — at 200 games with
30% draws the error bar is ±40 Elo. Anything smaller needs SPRT, or an honest
"not shown to be stronger".
