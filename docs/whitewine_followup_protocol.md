# Frozen protocol: white-wine follow-up of the B1/B3 mixture findings

Written on 2026-10-09 before any white-wine model was trained or any white-wine outcome was computed. Hashes of this file, the configurations, the runner and all source files are recorded in `configs/whitewine_followup.frozen.json`. The runner refuses to run if any of them changes.

**Status.** This is a related-domain replication: same feature schema, a different wine variety. It is not evidence of broad generalization. The design was motivated by red-wine results, including red-wine test and validation outcomes. No red-wine tuning was done for this follow-up.

## Data
- **Source:** UCI Wine Quality, white (`winequality-white.csv`, SHA-256 `76c3f809…b169836`).
- **Preprocessing:** 4898 rows; target alcohol; quality excluded; exact duplicate feature rows removed before splitting (3961 rows).
- **Splits:** seeds 1–3, 60/20/20 (2376/792/793), with training-fitted standardization (`src.data.load("whitewine", seed)`). The splits and scalers are saved by the expert run.

## Experts
- **Config:** `configs/learnedvar_whitewine_experts.yaml`. It is the frozen red-wine expert configuration with only three changes: dataset whitewine, arms B1 and B3, and expert-run evaluation on validation only.
- **Training:** from scratch, with no red-wine weights. Per seed: a shared warm-up (1000 epochs, batch 64), then B1 and B3 fine-tuned for 40 epochs from the same warm-up checkpoint and optimizer state.
- **Command:** `python scripts/run_experiment.py configs/learnedvar_whitewine_experts.yaml --out results/learnedvar_whitewine`.

## Predictors and selection (validation only)
All rules are fixed in `configs/whitewine_followup.yaml`:
- **B1 (w = 0) and B3 (w = 1).**
- **Constant mixture:** fine scalar search on validation, over a 1e-4 grid plus the exact constraint boundaries, minimizing worst-deletion CRPS subject to benign and uniform-deletion CRPS ≤ 1.02 × B1. w = 0 is always feasible.
- **Mask-only mixture:**
  - Candidates: eleven pattern weights fitted on training rows by the convex cutting-plane solver (`src/mask_mixture.py`), for λ ∈ {0.25, 0.5, 0.75} plus the training-constrained candidate.
  - Selection: the validation-feasible candidate with the lowest validation worst-deletion CRPS. Ties go to the smaller λ, with the constrained candidate last.
  - Fallback: if no candidate is feasible, B1, reported explicitly.
- **Gcontext:** λ = 0.5 and epoch 100, fixed. It is trained exactly as in the red-wine Stage B; the runner reproduced the red-wine seed-1 gate bit-for-bit in a pre-freeze smoke check. Its validation constraint status is reported, and it is tested unchanged even if it fails.

## Freezing and test
- **Freezing:** `--stage select` writes `validation_selection.json` and `frozen_selection.json`, which hold the chosen weights and the gate hash.
- **Test:** `--stage test` refuses to run unless those hashes match and no test result exists yet. It evaluates every predictor once on the test rows.
  - Every predictor gets an adaptive attack over all 10 deletions, with weights or gate recomputed for each deletion. The search uses stream 34 with 1024 draws, and the scoring uses the independent stream 35 with 4096 draws.
- **All three seeds** are evaluated regardless of earlier seeds' results.
- **Never done:** model or weight selection on test data, threshold changes, retuning.

## Questions and reporting
- **Primary:** per seed, does the mask-only mixture improve test worst-deletion CRPS over the selected constant (paired-record 95% interval entirely below 0), while its test benign and uniform-deletion ratios to B1 are both ≤ 1.02?
- **Secondary:** Gcontext − mask-only worst-deletion CRPS, and Gcontext's test ratios to B1.
- **Reported:**
  - benign, uniform-deletion and worst-deletion CRPS;
  - both ratios to B1;
  - 90% coverage, width and interval score in each regime;
  - error- and confidence-attack secondary results;
  - identical-mask comparisons;
  - paired-record bootstrap intervals (2000 resamples). These are conditional on the trained experts, frozen selections and selected masks, and do not represent training-seed variation.
- Seeds are reported separately and not pooled.
- No novelty, publication-readiness or broad-generalization claim follows from either outcome.

## Deferred
Sample splitting and cross-fitting of expert and gate training rows; other datasets; τ or λ tuning; recalibration.
