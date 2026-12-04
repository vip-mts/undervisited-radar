# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/vip-mts/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/vip-mts/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the [Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/competitions/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) bounty ($500).

## What it does

`main.py` (Python 3.13, stdlib only) reads one snapshot JSON from
`/input/<id>.in` and writes a ranked list of at most 10 eligible game ids
(visits < 25,000) to `/output/<id>.out`, predicting which games pass
100,000 visits within the next 30 days.

## How it works

1. **Week-type detection.** The median per-game ratio of recent-3-day to
   first-3-day daily visits separates the four week kinds cleanly in the
   public practice data (no-breakout ~0.80, quiet ~0.93, normal ~1.05,
   viral ~1.39). A no-breakout week gets an **empty list**, which is the
   only way to score on it.
2. **Breakout probability.** A logistic regression on 37 engineered
   features per game: recent level and growth (log-linear slopes over
   all / last-7 / last-4 days, split for new vs established games),
   staying power (favorites share, session length capped at 25 min),
   launch shape (faded-spike ratio, one-day-spike flag, acceleration,
   consistency, last-day jump), the age sweet spot, flat-projection
   coverage of the 100k target, and week-type interactions (new launches
   behave differently in viral weeks). Coefficients were fitted on the
   12 public practice snapshots (2,325 eligible games, 68 breakouts).
3. **List length.** The length is chosen to maximise the expected NDCG
   score under the model's own probabilities, with the expected
   breakout count per week type (quiet 2, normal 5, viral 10) as the
   denominator baseline. Only picks with p >= 0.02 are listed.

## Results on the public examples (kit checker)

| case | type | score | bar | result |
| ---- | ---- | ----: | --: | ------ |
| ex1 | example | 1.000 | 1.0 | pass |
| p01 | quiet | 0.613 | 0.4 | pass |
| p02 | quiet | 0.613 | 0.4 | pass |
| p03 | quiet | 0.765 | 0.4 | pass |
| p04 | normal | 0.723 | 0.4 | pass |
| p05 | normal | 0.684 | 0.4 | pass |
| p06 | normal | 0.555 | 0.4 | pass |
| p07 | viral | 0.710 | 0.4 | pass |
| p08 | viral | 0.936 | 0.4 | pass |
| p09 | viral | 0.857 | 0.4 | pass |
| p10 | no-breakout | 1.000 | 0.4 | pass |
| p11 | no-breakout | 1.000 | 0.4 | pass |
| p12 | no-breakout | 1.000 | 0.4 | pass |

**100/100 dev points.** Leave-one-snapshot-out validation (refit without
each snapshot): 96/96 practice points, raw NDCG sum 9.125/12, with 7 of
9 breakout weeks scoring >= 0.6.

Deterministic (byte-identical outputs across runs), ~0.06 s per snapshot
(cap 2 s), no network, no randomness.
