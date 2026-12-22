# Validation pilot: adaptive probabilistic mixture of B1 and B3 (red wine)

Run on 2026-10-08. **Validation only.** No test-set evaluation was run. The "verify" stage only replays previously saved test predictions to confirm that the experts load correctly.

**Exploratory status.** This hypothesis was motivated by earlier *test-set* results (the B1/B3 trade-off), so it is not preregistered confirmatory work. The red-wine test split has already informed project development and should not be treated as untouched.

**Prior art.** Mixtures and gates of standard and robust experts already exist (e.g. Adaptive Smoothing, arXiv:2301.12554). No novelty is claimed for gating or convex mixtures.

> **Correction, 2026-10-09 (after an independent audit; all extensions are POST-HOC validation analyses).**
> - **Reproducible:** the gain comes from *pattern-dependent* mixing, i.e. weights that depend on which feature is missing.
> - **Not established:** a consistent additional benefit of *record-dependent* Gcontext over a directly optimized mask-only mixture.
> - **The original Gmask was weakly optimized**, so the claims below that Gcontext beats Gmask do not hold against a properly fitted mask-only baseline.
> - **Seed 1's original Gcontext fails the benign allowance** on the reporting draws (1.022 × B1).
> - See "Post-hoc audit reconciliation" below. The original text is kept as the historical record.

## Setup

**Experts.** Frozen from `results/learnedvar_redwine/`:
- F0 = B1 (random-deletion training) and F1 = B3 (CRPS-targeted mining), per seed.
- Base model: U-VAE with learned context-dependent prior variance and the inverse-quantile numerical fix.
- Target alcohol; 10 eligible context features; 1359 deduplicated rows; the saved 815/272/272 splits and saved training-fitted scalers, which were checked against `data.load` and were not refitted.
- The SHA-256 of every checkpoint file and every parameter set was verified before and after each stage; the experts were unchanged. Experts were run with `eval()` and `requires_grad = False`.

**Predictor.** F_w = (1 − w) F_B1 + w F_B3 is a mixture of the two predictive *distributions*, not an average of quantiles or of parameters.

**Scoring.**
- **CRPS:** computed exactly as a function of w from five cached terms, A0, A1, B00, B11 and B01 (`src/adaptive_mixture.py`). The two experts' draws are independent.
- **Reported scores** use the fair convention, with S(S−1) for within-expert pairs and S0·S1 for cross pairs. At w = 0 and w = 1 it equals the experts' existing fair CRPS (tested).
- **Gate training** uses the exact CRPS of the empirical distributions (S² denominators).

**Moments and intervals.**
- Mixture variance includes the between-expert term.
- The 90% interval is taken from the weighted pooled-sample CDF, a documented sampling approximation with 4096 draws per expert. Expert quantiles are never averaged.

**Input regimes.** All validation rows are evaluated in three regimes:
- **benign:** the target is hidden and every context feature is visible;
- **uniform deletion:** the exact mean over all 10 single deletions;
- **worst deletion:** an adaptive, target-aware search over all 10 deletions *against the final predictor*. The gate weight is recomputed for every candidate deletion. The deletion is chosen with 1024 search draws and scored with 4096 independent draws.

**Gate inputs.** Gates see only sanitized values (hidden cells set to 0 by assignment), the mask, and frozen per-input expert moments from a dedicated feature stream. They never see the target, deleted values, the attack or the regime.

**Random streams.** There are separate streams for gate features (seed 12), gate-training loss (11), the diagnostic selection, the attack search and the scoring. The last three each exist in two independent sets: set 1 (seeds 13/14/15) and set 2 (seeds 23/24/25). Draws are keyed by (stream, expert, dataset row id).

**Configuration.** `configs/mixture_feasibility.yaml`, frozen before any validation result: SHA-256 `112ea9a5…2ed2ee`, checked at the start of every run.

**Draw budgets.**

| Use | Draws |
|---|---|
| gate-training loss | 256 → 512 (see "Protocol events") |
| gate features | 256 |
| diagnostic selection | 1024 |
| attack search | 1024 |
| scoring | 4096 |

**Hardware.** Apple M4 CPU, 4 torch threads. Per seed: verify 14–17 s, Stage A 55–64 s, Stage B 78–88 s; peak RSS ≈ 1.9 GB.

### Protocol events (disclosed)
- **Stability rule triggered in all three seeds.** On 64 training rows, two independent 256-draw streams differed in R_worst by 0.0079, 0.0116 and 0.0112, above the 0.005 limit.
  - As the frozen rule prescribes, gate-training draws were doubled once, to 512.
  - At 512, seeds 1 and 2 were within the limit (0.0044, 0.0031). **Seed 3 still exceeded it (0.0088).** The rule specifies a single doubling, so 512 was used. This affects only gate-training noise, not the reported scores.
  - The 256-draw estimates were within 0.002–0.005 of 4096-draw references (`stageA_stability.json`).
- **Seed 1 selected Gcontext narrowly misses the allowance.** It is feasible on set 1 but on set 2 its benign CRPS is 1.0219 × B1, against the 1.02 allowance. Under the both-sets condition it did not count toward continuation. Seeds 2–3 continued because seed 1's Gmask passed the pre-declared rule.

## Results (validation, reporting stream set 2; per seed; standardized units; lower is better)

| seed | predictor | benign | uniform | worst deletion | 3-attack mean | benign cov90 / width | benign IS90 | worst-deletion IS90 |
|---|---|---|---|---|---|---|---|---|
| 1 | B1 | 0.2927 | 0.3307 | 0.5837 | 0.5812 | 0.89 / 1.88 | 2.28 | 3.93 |
| 1 | B3 | 0.3281 | 0.3535 | 0.5270 | 0.5238 | 0.91 / 2.19 | 2.54 | 3.39 |
| 1 | best feasible constant (w = 0.2) | 0.2984 | 0.3337 | 0.5694 | 0.5672 | 0.89 / 1.95 | 2.33 | 3.74 |
| 1 | Gmask (λ = .25, epoch 100) | 0.2965 | 0.3347 | 0.5475 | 0.5446 | 0.89 / 1.92 | 2.32 | 3.52 |
| 1 | Gcontext (λ = .5, epoch 100) | 0.2992 (1.022 × B1) | 0.3331 | 0.5306 | 0.5257 | 0.91 / 1.98 | 2.32 | 3.40 |
| 2 | B1 | 0.3410 | 0.3694 | 0.6190 | 0.6161 | 0.88 / 1.86 | 2.71 | 4.72 |
| 2 | B3 | 0.3843 | 0.4017 | 0.5646 | 0.5630 | 0.92 / 2.23 | 3.00 | 4.07 |
| 2 | best feasible constant (w = 0.2) | 0.3474 | 0.3734 | 0.6041 | 0.6015 | 0.90 / 1.95 | 2.76 | 4.50 |
| 2 | Gmask (λ = .25, epoch 100) | 0.3451 | 0.3743 | 0.5834 | 0.5798 | 0.90 / 1.92 | 2.75 | 4.27 |
| 2 | Gcontext (λ = .5, epoch 100) | 0.3476 | 0.3730 | 0.5694 | 0.5648 | 0.89 / 1.96 | 2.77 | 4.10 |
| 3 | B1 | 0.2884 | 0.3188 | 0.5723 | 0.5710 | 0.92 / 1.84 | 2.25 | 4.10 |
| 3 | B3 | 0.3234 | 0.3424 | 0.4924 | 0.4911 | 0.94 / 2.25 | 2.55 | 3.30 |
| 3 | best feasible constant (w = 0.2) | 0.2927 | 0.3205 | 0.5506 | 0.5496 | 0.93 / 1.94 | 2.30 | 3.77 |
| 3 | Gmask (λ = .25, epoch 100) | 0.2911 | 0.3195 | 0.5212 | 0.5194 | 0.93 / 1.90 | 2.28 | 3.47 |
| 3 | Gcontext (λ = .5, epoch 50) | 0.2936 | 0.3178 | 0.4976 | 0.4946 | 0.93 / 1.97 | 2.31 | 3.36 |

The target-informed diagnostic selector (set 2) scored worst-deletion CRPS 0.511 / 0.545 / 0.473. Set-1 results, all constants, all gate checkpoints, error- and confidence-attack values, and uniform-deletion intervals are in `results/mixture_feasibility/summary.csv`, `seed*/stageA_screen.json` and `seed*/stageB_report.json`.

**Paired record bootstrap, set 2: worst-deletion CRPS differences** (95% interval)

| | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| Gmask − best constant | −.022 [−.027, −.018] | −.021 [−.026, −.016] | −.029 [−.036, −.023] |
| Gcontext − best constant | −.039 [−.048, −.030] | −.035 [−.045, −.025] | −.053 [−.065, −.041] |
| Gcontext − Gmask | −.017 [−.022, −.012] | −.014 [−.019, −.009] | −.024 [−.030, −.018] |
| Gcontext − B3 | +.004 [+.000, +.007] | +.005 [+.001, +.010] | +.005 [+.000, +.011] |
| Gcontext on the best constant's masks, minus constant | −.042 | −.042 | −.058 (all intervals exclude 0) |

**Benign and uniform-deletion differences against the best constant:**
- Gmask: benign −.002, uniform about 0.
- Gcontext: benign +.000 to +.001, uniform −.000 to −.003. All Gcontext intervals include 0.

These intervals condition on the trained experts, the selected gates and checkpoints, and the chosen masks. They do not correct for validation-based selection and do not represent training-seed uncertainty. Seeds are reported separately and not pooled.

**Monte Carlo repeat.** The improvement over the best constant differs between stream sets 1 and 2 by at most 0.002 for every selected gate (`stageB_report.json`, `continuation`).

**Gate weights.** `gate_weights_by_pattern.csv` and `seed*/stageB_tradeoff_and_weights.png`.
- Both gates put more weight on B3 when density, residual sugar, fixed acidity or pH is deleted.
- Gcontext gives density-deleted inputs a weight of 0.92–0.97 and benign inputs 0.28–0.36. Gmask gives 0.59 and 0.13–0.14.
- Against every predictor, the adaptive attacker deletes density in 37–54% of records (`attacker_deletion_frequencies.csv`).

## Answers to the seven questions

1. **Do the frozen experts have useful complementary strengths? Yes, on validation.**
   - B3 − B1: worst-deletion −0.057 to −0.059 (seed 1, both stream sets), benign +0.033 to +0.035, uniform +0.021 to +0.023, all intervals excluding 0. Seeds 2–3 show the same pattern.
   - The target-informed selector improves worst-deletion CRPS over the best feasible constant by 0.058–0.080 while staying feasible. This is a diagnostic of headroom within the mixture class, not a bound or a deployable method.
2. **Does a constant mixture already capture the gain? Only a small part.**
   - Only w ≤ 0.2 meets both 2% allowances. w = 0.2 improves worst-deletion CRPS over B1 by 0.014–0.022 (seed 1: −0.014 [−0.017, −0.012]).
   - Both observable gates do substantially better than the best feasible constant.
3. **Does an observable gate outperform the best feasible constant? Yes, in all three seeds, on validation.**
   - Gmask: −0.021 to −0.029, feasible in every seed and stream set.
   - Gcontext: −0.035 to −0.053. It is feasible in both sets for seeds 2–3; in seed 1 it is 1.022 × B1 benign on set 2.
4. **Does Gcontext improve over Gmask? Yes, but with a confound in the selected comparison.**
   - The selected Gcontext beats the selected Gmask on worst deletion by 0.014–0.024. Its benign CRPS is +0.0025 higher (the interval excludes 0 in seed 1 only), and uniform deletion is about 0.0015 lower.
   - **Confound:** the two selected checkpoints use different λ. At λ ≥ 0.5 both gates start at w = 0.98, and with lr 1e-3 Gmask's logits barely move in 100 epochs, so those runs were never feasible.
   - At matched λ = 0.25 (epoch 100, feasible for both in every seed), Gcontext is still better on worst deletion by 0.012 / 0.007 / 0.015, with equal or lower benign and uniform CRPS (`epoch100_all_lambdas_set2.csv`). No intervals were computed for this matched comparison.
   - The gain over Gmask could come largely from routing density deletions more decisively (a pattern-level effect) rather than from row-level context. That was not separated here.
5. **Does the gain survive attacks recomputed against the complete mixture? Yes.** Every predictor was attacked adaptively: all 10 deletions, with the gate recomputed per deletion.
   - The gain also holds on identical masks: both gates beat the best constant on the masks selected against the constant, and on their own masks.
   - It holds for the secondary error- and confidence-targeted attacks and their mean (`summary.csv`).
   - Even so, Gcontext's worst-deletion CRPS is still slightly worse than B3's (+0.004 to +0.005).
6. **Are benign and uniform-deletion costs within the allowance? Yes, for Gmask in all seeds and stream sets; for Gcontext in seeds 2–3.**
   - Seed 1's selected Gcontext is 1.022 × B1 benign on the reporting set.
   - The allowance is a validation constraint, and the gates and checkpoints were selected against it on the same validation rows (set 1), so true out-of-sample costs could be somewhat higher.
   - Benign 90% coverage stays at 0.89–0.93. Interval scores move in the same direction as CRPS, so these are not "improvements" that come from widening intervals.
7. **Is the evidence enough for a frozen follow-up, or should we stop? It justifies one frozen follow-up, not a claim.**
   - The validation gain is consistent across seeds, larger than Monte Carlo variability, and survives adaptive attack.
   - **Main threats:**
     - λ, the epoch and the best constant were selected on the same validation rows that are reported;
     - the gates were trained on rows the experts were also trained on (no cross-fitting);
     - only one dataset;
     - the earlier project development used the red-wine test split.

## Post-hoc audit reconciliation (2026-10-09; validation only; not preregistered)

**Sources.**
- **Independent audit:** `Mixture_Independent_Audit.zip` (SHA-256 `ae2d2fc4…3bee`), extracted unchanged to `external_audit/mixture_independent/`.
- **Rerun of its `audit_baselines.py`** against this repository, written to `external_audit/mixture_independent_rerun/`. The original results and checkpoints were unchanged (hash-checked before and after).
- **Our own integrated implementation** (`src/mask_mixture.py`, `scripts/reproduce_mask_baseline_redwine.py`), output in `results/mask_baseline_redwine/`.

**Method (the audit's).**
- **Mask-only baseline:** eleven pattern weights (benign + 10 deletions) in [0, 1]. They are optimized directly on *training* rows for the three original λ objectives, plus a fourth candidate that minimizes the robust training loss subject to the training 2% constraints. Mixture CRPS is an exact convex quadratic in each weight, and the convex objectives are solved by a cutting-plane LP with explicit lower and upper bounds. Every solve converged: gap ≤ 1.6e-7, violation ≤ 1.9e-7, tolerance 2e-7.
- **Candidate selection:** the feasible candidate with the lowest worst-deletion CRPS on validation set 1.
- **Constant mixture:** a fine scalar search over a 1e-4 grid plus the exact roots of both constraint boundaries, on validation set 1. This is a fine search, not a certified optimum of the Monte Carlo criterion.

**Reproduction status.** Everything reproduces exactly:
- The rerun matches every audit metric within 1.2e-7 and every weight within 7.4e-6, with identical per-record attack masks.
- Our integrated code, which recomputes all coefficients independently, matches within 4.5e-8 and selects the same candidates.
- The audit's 18/19 test result traced to a portability issue: an exact equality on neural outputs computed in different batch sizes. The test now checks noise equality exactly and predictions with `rtol=1e-5, atol=1e-6` (justified in the test). 22 tests pass.

**Worst-deletion CRPS on validation set 2** (lower is better):

| | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| original grid constant (w = 0.2) | 0.5694 | 0.6041 | 0.5506 |
| fine constant (w = 0.2229 / 0.2091 / 0.2689) | 0.5679 (benign 1.0215 × B1: **fails** on set 2) | 0.6034 | 0.5438 (benign 1.0211 × B1: **fails** on set 2) |
| original Gmask (historical) | 0.5475 | 0.5834 | 0.5212 |
| original Gcontext | 0.5306 (benign 1.022 × B1: **fails** on set 2) | 0.5694 | 0.4976 |
| **direct mask-only** (λ = 0.25 / 0.25 / 0.5) | **0.5303** | **0.5728** | **0.4963** |

**Direct mask-only ratios to B1 on set 2:**
- benign: 1.000 in every seed, because the benign weight on B3 is exactly 0;
- uniform deletion: 1.0057 / 1.0055 / 1.0116.

**Paired record bootstrap, set 2** (conditional on the fitted predictors and masks; no correction for validation selection):

| | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| direct mask − Gcontext | −0.0003 [−0.0040, +0.0036] | +0.0034 [+0.0014, +0.0055] | −0.0012 [−0.0035, +0.0010] |
| direct mask − original Gmask | −0.0172 [−0.0220, −0.0126] | −0.0106 [−0.0158, −0.0060] | −0.0249 [−0.0313, −0.0186] |

**Corrected conclusions:**
- **Pattern-dependent mixing gives a reproducible validation gain over constant mixing** while respecting both allowances. Most of the "Gcontext advantage" reported above came from the weak Gmask optimization.
- **No consistent additional benefit of record-dependent Gcontext is established.** It is better in seed 2 (on worst deletion, at higher benign and uniform cost) and indistinguishable in seeds 1 and 3. An interval that includes 0 is not evidence of equivalence.
- **Seed 1's original Gcontext fails the benign allowance** on the reporting draws.

All of these are post-hoc analyses of frozen checkpoints on validation rows that were already used for earlier selection. The original Gmask results above remain the historical record and are not the baseline going forward.

## Proposed frozen follow-up (not run)

1. **Freeze, before seeing any new data:** this config and code. Choose gate class Gcontext and fix λ = 0.5 and epoch 100. Also keep the selection rule unchanged as a secondary analysis. Keep the 1.02 allowances, all draw budgets and random streams, and the metrics. Record hashes.
2. **Fresh data.** Preferred: UCI white wine (https://archive.ics.uci.edu/dataset/186/wine+quality, the white-wine file), which has never been used in this project.
   - Same preprocessing: alcohol target, quality excluded, duplicates removed, 60/20/20 seed splits for seeds 1–3.
   - Train the B1 and B3 experts with the frozen `configs/learnedvar_redwine.yaml` settings, changing only the dataset.
   - Then train the gates on training rows only, with the frozen Stage B protocol and no tuning.
3. **Sample-splitting variant (secondary; deferred).** Train the experts on one half of the training rows and the gate on the other half. This was mislabeled "cross-fitting" in the earlier draft; it is sample splitting.
4. **One test evaluation per seed,** with no changes afterwards.
   - **Primary endpoint:** independently scored worst-deletion CRPS of Gcontext minus the best constant (the constant chosen on validation), subject to both allowances on test.
   - **Secondary endpoints:** Gmask; B1; B3; identical-mask comparisons; error- and confidence-attack values; benign and uniform coverage, width and interval score.
   - Report per seed, with record-bootstrap intervals, and say explicitly that training-seed variation is not captured.
5. **Red-wine test split:** optionally evaluate the frozen gates on it as a supporting analysis only, labeled as previously used by the project.
6. **Interpretation:** even a positive result would show an empirical trade-off improvement for this model family and threat model only. It would not establish publishable novelty or certified robustness.

## Reproduction
```bash
./.conda/bin/python -m pytest -q tests                                  # 19 tests (6 new in tests/test_adaptive_mixture.py)
for s in 1 2 3; do for st in verify A B; do
  ./.conda/bin/python scripts/run_mixture_feasibility.py --seed $s --stage $st; done; done
./.conda/bin/python scripts/summarize_mixture_feasibility.py
./.conda/bin/python scripts/replay_mixture_feasibility.py --seed 1 --gate Gcontext --set set2   # exact replay
```
Outputs are in `results/mixture_feasibility/`. Each `seed*/` folder contains:
- `stageverify_run.json`;
- `stageA_stability.json`, `stageA_screen.json`, `stageA_per_record.npz`, `stageA_tradeoff.png`;
- `stageB_report.json` (all runs and checkpoints, selections, bootstrap, continuation decisions);
- `stageB_per_record.npz` (per record: CRPS in every context, selected deletion per attack objective, gate weights);
- `gate_*.pt` (all 60 scheduled gate checkpoints per seed);
- `stage*_run.json` (hashes, timing, memory).

Aggregates: `summary.md`, `summary.csv`, `bootstrap.csv`, `gate_weights_by_pattern.csv`, `attacker_deletion_frequencies.csv`, `epoch100_all_lambdas_set2.csv`.
