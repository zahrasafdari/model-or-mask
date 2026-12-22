# Stage 4 protocol: is the "robust" expert robust, or does it hedge? (FROZEN 2026-12-21)

> **Status: FROZEN, 2026-12-21** (drafted 2026-12-20; approved by Zahra on 2026-12-21, before any Stage 4
> quantity existed). Frozen with `scripts/freeze_stage4.py`; the hashes are in `configs/stage4.frozen.json`.
> Any change from now on is a dated amendment, and the results it affects are labelled non-confirmatory.

## Why this stage exists

- Stages 3 and 3b reported robustness under a **per-image oracle**: for each image, the square that
  scores worst against the true hidden pixels. That criterion is improper and rewards over-dispersed
  forecasts.
- Two post-hoc, exploratory analyses on the already-used test images motivate this stage:
  - `scripts/posthoc_worst_position.py`, on the cached test arrays: on the proper **worst-position score**,
    B3 is no better than B1 in five of six seeds, while it looks 9–15% better on the per-image oracle. B3's
    90% intervals are 6–53% wider than B1's at random squares, and it over-covers (0.91–0.97).
  - `scripts/posthoc_gaussian_face.py`, an exact-conditional Gaussian face model: the per-image oracle
    prefers a forecast 1.5× too wide, while every proper criterion prefers the truth.
- This stage tests these findings **confirmatorily**, on images never used before, together with
  widening-only versions of B1 that cannot be more accurate than B1 by construction.

## Data
- **Seeds 1–6:** the trained Stage 3 models (seeds 1–3, `results/inpainting_full/`) and Stage 3b models
  (seeds 4–6, `results/inpainting_stage3b/`). No model is retrained.
- **Evaluation images:** for each seed, the people in that seed's test split who were **never used** in
  any Stage 3 / 3b test evaluation. Their identity count:

  | seed | people |
  |---|---|
  | 1 | 414 |
  | 2 | 415 |
  | 3 | 407 |
  | 4 | 401 |
  | 5 | 397 |
  | 6 | 385 |

  - At most 5 images per person are used, chosen at random by stream 31000 + seed.
  - That gives 1,804 / 1,779 / 1,724 / 1,679 / 1,694 / 1,646 images for seeds 1–6, 10,326 in total. No image of
    these people has been scored before.
- **Fitting images (for the widening factors only):** 500 images of the seed's gate-fitting subset (people
  held out of expert training), chosen by stream 32000 + seed. These images were used before, to fit the
  gates, never for evaluation.

## Predictors (all per seed)

| name | definition |
|---|---|
| B1 | the standard expert, unchanged |
| B3 | the mined-training ("robust") expert, unchanged |
| LOOKUP | the frozen, validation-selected Stage 3 / 3b lookup mixture of B1 and B3 (64 weights). Seed 6 fell back to B1, so it has no LOOKUP |
| W-width | B1 widened **per position** to B3's interval width: s_m = (mean 90% width of B3 at m) / (mean 90% width of B1 at m), on the fitting images. It is not tuned on any score |
| W-hedge | B1 widened by one factor per region (corner / border / interior), chosen to **minimise the per-image-oracle score** on the fitting images |
| W-recal | B1 widened by one factor per region, chosen to **minimise the average energy score over that region's positions** on the fitting images (a proper recalibration) |

- **Widening** of a set of draws X_1..X_S at one (image, position): X_i' = X̄ + s (X_i − X̄), where X̄ is
  that set's own mean.
  - The mean completion is unchanged, so a widened B1 cannot be more accurate than B1. It can only be wider.
  - Each draw set is widened about its own mean. With 16 draws the deviations from the sample mean are about
    3% smaller than with 200 draws; this applies equally to every widened predictor.
  - Factors are searched on the grid 0.80, 0.85, …, 2.50. W-hedge uses a joint search over its three
    factors. Ties go to the smallest factor. A factor on the grid boundary is reported.

## Draws and scoring
- **Every predictor, every evaluation image, all 64 positions:**
  - 16 search draws (stream 21000 + seed);
  - 200 scoring draws (stream 22000 + seed).

  B1 and B3 share noise within each stream, as in Stage 3's attack search.
- **Fitting images:** 64 draws per expert and position (stream 24000 + seed).
- **LOOKUP:**
  - its energy score is computed exactly in the weight, from the paired B1/B3 terms (as in Stage 3);
  - its interval coverage and width use Bernoulli mixture draws (coins from stream 23000 + seed).
- **Score:** the fair energy score (ES) over the 192 hidden values. Also recorded: per-pixel 90% coverage
  and width, from empirical quantiles of the 200 scoring draws.

## Quantities (per seed, per predictor P)
- **PIW(P), the per-image-oracle score.** The mean over images of P's 200-draw ES at the square that
  maximises P's own 16-draw ES. This is the Stage 3 "worst" regime, recomputed against each predictor.
- **WP(P), the worst-position score.** The maximum over the 64 positions of P's mean 200-draw ES over images.
  It is proper.
- **AVG(P):** the mean ES over all images and positions.
- **Region means:** the corner, border and interior means of the per-position mean ES.

## Hypotheses (confirmatory)

All three are tested per seed, with intervals from 95% percentile bootstraps over people (2,000 resamples,
stream 26000 + seed; the same resamples for all quantities of a seed, so they are paired).

- **H1, criterion gap.** B3's change against B1 on the worst-position score minus its change on the
  per-image-oracle score:
  - gap = 100·(WP(B3)/WP(B1) − 1) − 100·(PIW(B3)/PIW(B1) − 1), in percentage points;
  - **YES** if the lower end of the interval is above **5 points**.
- **H2, widening alone reproduces B3's oracle gain.** The share of B3's per-image-oracle gain that the
  untuned W-width reaches:
  - share = (PIW(B1) − PIW(W-width)) / (PIW(B1) − PIW(B3));
  - **YES** if the lower end of the interval is above **0.5**.
  - If B3 does not improve PIW in a seed (point estimate of the denominator ≤ 0), H2 is NO for that seed.
- **H3, a fitted hedge reproduces it.** The same share, for W-hedge. **YES** if the lower end of the interval
  is above **0.5**.

**Summary rule.**
- A hypothesis is **supported** if it is YES in every analysed seed. Otherwise it is not supported, and the
  per-seed answers are reported plainly.
- Seeds are run and analysed in the order 1, 2, 3, 4, 5, 6.
- If compute runs out, only complete seeds are analysed. No claim is made unless seeds 1–3 are complete.
- There is no multiplicity correction. The all-seeds rule is conservative.

## Secondary (reported, labelled secondary, not tested)
1. WP(B3) − WP(B1), and B3's corner-region mean against B1's.
2. For every predictor: its change against B1 on PIW, WP, AVG and the region means.
3. Coverage and width at random positions (the mean over all 64), and at the per-image-oracle square.
4. W-recal against B1 on AVG, which shows whether B1 is under- or over-dispersed by region.
5. LOOKUP against B1 on PIW and WP.
6. Per-position maps (8×8) of mean ES and coverage for B1 and B3.
7. A diagnostic: a cross-fitted WP, with the position chosen on one random half of the people and scored on
   the other.

## Compute and order of events
1. **Draft (this file), runner, analysis and freeze scripts;** a laptop smoke run (software check only,
   never reported).
2. **Zahra approves the protocol.** Run `python scripts/freeze_stage4.py` to write
   `configs/stage4.frozen.json`. It holds the hashes of this protocol, `configs/stage4.yaml`, both Stage 4
   scripts and `src/*.py`.
3. **Run on the one booked L40S card, after checking it is idle:**
   `python scripts/run_stage4.py configs/stage4.yaml --seed S`, for S = 1…6 in order.
   - The estimate, from Stage 3's measured L40S speed (about 13,600 VAEAC draws per second), is about 285
     million draws, so about 6 h in total. The first chunk's timing is checked before leaving it to run.
   - The runner refuses to start if any frozen file changed.
   - If the card is not available, the run may instead go on the laptop. In that case only seeds 1–3, with
     at most 1 image per person. This choice depends only on compute, never on results.
4. **Analysis:** `python scripts/analyze_stage4.py`. Then an independent recomputation of every reported
   number.

## What this stage cannot show
- It reuses the trained models. Training-seed variation enters only through the six seeds.
- The oracle and the worst-position criterion both measure squares of one fixed size on one dataset.
- "Hedging" here means wider forecasts that do not improve proper scores. It does not rule out that B3
  learned something else that these criteria miss.
