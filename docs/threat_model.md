# Threat model, notation and protocol

## Notation
For a record x ∈ R^d:
- **N**: features that are naturally unavailable. Empty in the pilot, because records are complete.
- **H**: the fixed evaluation target. Synthetic: `y`. Red wine: `alcohol`. Its ground truth is used only for controlled scoring and for oracle-knowledge attack selection.
- **O**: the initially observed features, i.e. all features except H.
- **A ⊆ R ⊆ O**: features the attacker hides. R is the set of removable features (all of O in the pilot).
- **C = O \ A**: the context the imputer actually sees.

**Mask convention.** `observed_mask[j] = True` means feature j is visible. Hidden cells are overwritten with 0 by upstream `input_masking` (by assignment) and come with a missingness indicator. Values are never multiplied by the mask.

**Prediction.** The imputer outputs p_θ(x_H | x_C, C) from the **conditional prior** only. It never receives x_H or x_A, and the values in C are left unchanged. Scores are always computed on H alone, which stays fixed across attacks, candidates and training arms.

## Budget
- **Pilot budget:** b = 1. The attacker hides **exactly** one feature of R. With d − 1 = 5 (synthetic) or 10 (wine) context features, at least 4 visible features remain (we require `min_visible = 1`). No features are declared non-removable.
- **b = 0** ("none") is the benign control.
- **random:** one uniformly random feature is hidden. These are the same masks for every arm of a seed.
- b = 2 and "at most b" budgets are supported by `src/masks.py` but **were not run**.

## Attacker (oracle-knowledge, white-box)
- The attacker knows the model, the full record and **the true target value**, and it enumerates all legal masks.
- This is an upper-bound stress test. It is **not** a model of a practical attacker who cannot see the hidden value. No target-blind or transfer attack was run.
- An attacker who knows a person's full record and chooses which fields to submit is plausible in some settings. That is an assumption, not a general fact.

**Objectives (maximized, train-standardized units, τ = 0.1)**:
- J_error = (μ_A − y)²
- J_score = CRPS(F_A, y)
- J_conf = (μ_A − y)² / (v_A + τ²)

μ_A and v_A are the exact mean and variance of the S-component latent mixture. Each component is a linear-spline quantile distribution, so no extra quantile-level noise enters these moments. CRPS during search is the fair estimator on S draws.

**Search.**
- Exhaustive enumeration over K = C(|R|, b) masks.
- Common random numbers: the same latent noise and quantile levels are used for every candidate of a record.
- S = 16 search draws, from the search generator (seed 3000+s). A stability re-run uses S = 64 (seed 3100+s).
- The selected masks are scored again with 1000 **fresh** draws from an independent generator (seed 4000+s). Selection-time objective values are never reported.
- Attacks are **recomputed against every checkpoint**.

## Interpretation controls (synthetic)
- **Exact conditional.** y | x_C ~ N(Σ_{k∈C} a_k c_k, 0.2² + Σ_{k∉C} a_k²).
- **ORACLE rows.** The same five attack types are applied to that exact conditional. This shows how much a perfect model loses from (i) deleting useful context and (ii) target-aware selection.
- **`oracle_same_masks_*` columns.** The exact conditional for a fixed mask is scored on the masks chosen *against the learned model*. This is a benchmark, not a decomposition. Because the attacker chose those masks using y, the selection itself carries information about y. `crps − oracle_same_masks_crps` therefore does **not** isolate (iii). Only for predetermined masks (benign, random, or each single deletion; see `scripts/diagnose_uncertainty.py`) is the oracle the exact conditional.
- **Coverage under selection.** Lower coverage under target-aware selection is **not** evidence of miscalibration by itself. The oracle's coverage also drops when masks are chosen with knowledge of y. Marginal coverage is not conditional coverage.
- **Variance after deletion.** We do not assume each prediction's variance must rise when a feature is hidden.

## Training arms
- All arms start from the same warm-up checkpoint and optimizer state, then keep their own optimizer state.
- They use the same batches, the same number of updates and the same global RNG stream for the upstream base loss.
- Every arm draws all auxiliary random streams (benign/deleted split, random mask, mining noise, score noise), whether it uses them or not.

**Loss.** L = L_UVAE(upstream re-masking, unchanged) + λ · 0.5 · fair-CRPS(prior-predictive of H | x_C), with λ = 1 and S = 8 draws.
- The 0.5 factor matches the per-cell gradient scale of upstream `continuous_CRPS`, which equals 0.5·(CRPS + y).
- Each row gets C = O (probability 0.5) or C = O \ A (probability 0.5). Both kinds of rows are in one mixed batch with one forward pass.

| Arm | Robust term | Choice of A |
|---|---|---|
| B0 | none | n/a |
| B0S | yes | none (A = ∅ always) |
| B1 | yes | uniform random |
| B2 | yes | argmax J_error |
| B3 | yes | argmax J_score |
| P | yes | argmax J_conf |

**Mining.** Masks are mined under `torch.no_grad` with S = 8 common-random-number draws, then detached. The training objective is then evaluated with fresh noise. Target truth enters mining only through the objective's argmax, which is not differentiated.

**Selection rule.** The final epoch is fixed in advance (40). Validation curves are diagnostic only, and the test set is evaluated once per checkpoint.
