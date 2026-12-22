# Stage 4 follow-up: completion versus spread (EXPLORATORY plan, 2026-12-21)

**Status: exploratory, post-hoc.** Written on 2026-12-21, after the Stage 4 results
(`results/stage4_worst_position/summary/tables.md`) and before any number below existed. Nothing here
changes or adds to the Stage 4 confirmatory answers (H1 supported; H2, H3 not supported). No hypothesis
test, no YES/NO rule: every result is reported as an estimate with a 95% bootstrap interval and labelled
exploratory. The plan, the two scripts and the launcher are hashed in `configs/stage4_decomp.frozen.json`
before the GPU run.

## Question

Stage 4 showed that B3's per-image-oracle gain over B1 is not reached by widening B1 (W-width, W-hedge).
Laptop checks on the stored Stage 4 scores (exploratory) showed that B3 is better than B1 on the hardest
squares and worse on the easiest, and that its extra width varies mostly by image and position. Which part
of B3 carries the gain: **its completions (centre)** or **its spread**, and within the spread, **its size or
its shape**?

## Data and draws

- Seeds 1–6, the Stage 4 trained B1 and B3 of each seed, and **one image per person** from each seed's
  Stage 4 evaluation set (2,419 images in all; chosen with stream 33000 + seed, before any scoring).
- The same 16 search and 200 scoring draws as Stage 4: noise is keyed per image id (streams 21000 / 22000),
  so B1, B3, W-width and W-hedge rescore to the stored Stage 4 values. That is checked per seed
  (relative ES difference at most 1e-3; it is a reproduction check, not a result).

## Predictors

At each image and position, from the B1 draws X1 and B3 draws X3 (shared noise): m = mean over draws,
D = X − m, r = B3's mean 90%-interval width over B1's at that image and position.

| name | draws | reads as |
|---|---|---|
| B1 | m1 + D1 | reference |
| B3 | m3 + D3 | reference |
| C3S1 | m3 + D1 | B3's centre, B1's spread |
| C1S3 | m1 + D3 | B1's centre, B3's spread |
| W_adapt | m1 + r·D1 | B1 widened to B3's width at every image and position |
| C1S3n | m1 + D3 / r | B1's centre, B3's spread shape at B1's width |
| W_width, W_hedge | Stage 4 widening of B1 | reference (Stage 4 fit.json) |

All are proper predictive draws: none uses the hidden truth. For the search draws, r is computed from the
16 search draws in the same way.

## Measures

Per seed and predictor, exactly as Stage 4: per-image oracle (PIW, each predictor attacked at the square
that maximises its own search ES), worst position (WP), average (AVG) and the three regions; 90% coverage
and width at all positions and at the oracle square. Changes are in % of B1, with 95% percentile intervals
from 2,000 bootstrap resamples of people (stream 34000 + seed).

**Decomposition of B3 − B1** (for PIW, WP and AVG; in points of % of B1). The 2×2 centre × spread
factorial gives
- centre effect = ½[(C3S1 − B1) + (B3 − C1S3)];
- spread effect = ½[(C1S3 − B1) + (B3 − C3S1)];
- their sum is exactly B3 − B1. The interaction (B3 − C1S3) − (C3S1 − B1) is reported too.

The spread is split further into size (W_adapt − B1) and shape at B3's width (C1S3 − W_adapt). The shape at
B1's width (C1S3n − B1) is reported as a check.

**By difficulty.** Squares are ranked within each position by symmetric difficulty: the mean of B1's and B3's
search ES, each divided by its position mean. The hardest 10%, the middle 10% (45–55%) and the easiest 10%
are reported. For each band: every predictor's mean scoring ES against B1, B3's centre error over B1's
(mean squared error of m against the truth), and the mean of r.

## Reading (stated in advance)

- "**Mainly completions**": the centre effect is more than half of B3's PIW gain, and its interval excludes 0.
- "**Mainly spread**": the same for the spread effect. Then size versus shape says whether a per-square
  adaptive widening of B1 (W_adapt) would already do it.
- Anything else is reported as "mixed".
- The same three readings are applied to the hardest 10% band.

These readings describe; they are not tests, and the report labels them exploratory.

## Run

`scripts/run_stage4_decomp.py` (draws, scores), `scripts/analyze_stage4_decomp.py` (tables),
`scripts/launch_stage4_decomp.sh` (the server, one card). The run uses card 0 (PCI 00000000:2A:00.0) on
severus, as Zahra approved on 2026-12-21. It takes about 1.5 h.
- Outputs: `results/stage4_decomposition/seed*/`, then `summary/{results.json, tables.md}`.
- The runner refuses to start unless the Stage 4 freeze and this plan's hashes match.
