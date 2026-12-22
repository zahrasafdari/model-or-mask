# White-wine follow-up: results (frozen protocol, one test evaluation per seed)

Run on 2026-10-09 under `docs/whitewine_followup_protocol.md` and `configs/whitewine_followup.yaml`. The freeze manifest `configs/whitewine_followup.frozen.json` (SHA-256 `b61dcde0…cfdd`) was checked at every runner start.

**Status.** This is a related-domain replication (white wine, same schema as red wine). It does not establish novelty, publication readiness or broad generalization.

**Order of events, verified from file times and hashes:**
1. Experts were trained.
2. Validation selections were frozen for all seeds (last at 00:52:46).
3. The test evaluation ran once per seed (first at 00:54:05).

No selection, threshold or setting was changed after the test evaluation. All three seeds were evaluated.

## Experts
- **Training:** B1 and B3 per seed, from scratch with the frozen red-wine settings: a shared warm-up checkpoint and optimizer state, 1000 warm-up epochs plus 40 fine-tuning epochs, batch 64. No red-wine weights were transferred.
- **Data:** 3961 deduplicated rows; splits 2376/792/793.
- **Run:** `results/learnedvar_whitewine/`, 1774 s on the Apple M4 CPU, peak RSS 5.1 GB. The run reported validation only.
- **Expert trade-off on test** (per seed, all intervals exclude 0):

| B3 − B1 | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| worst deletion | −0.080 | −0.105 | −0.098 |
| benign | +0.034 | +0.056 | +0.055 |
| uniform deletion | +0.019 | +0.031 | +0.031 |

## Validation selections (frozen before test)
| seed | constant w | mask-only candidate selected (feasible candidates) | Gcontext validation-feasible |
|---|---|---|---|
| 1 | 0.1958 | training-constrained (λ = 0.25, 0.5, constrained) | yes (benign 1.0064, uniform 0.9849) |
| 2 | 0.1143 | training-constrained (all four) | yes (1.0025, 0.9701) |
| 3 | 0.1386 | training-constrained (λ = 0.25, 0.5, constrained) | yes (1.0045, 0.9789) |

- **No fallback to B1 was needed.** All 12 solves converged (gap ≤ 1.8e-7, violation ≤ 1.3e-7).
- **The selected mask-only weights put benign weight 0 on B3**, so its benign predictions equal B1's. It put full weight on B3 when fixed acidity, residual sugar, density or pH was deleted (pH: 0.989 in seed 3).
- **Both selected predictors sat close to the validation allowance boundary:**
  - mask-only uniform-deletion ratio 1.0185 / 1.0101 / 1.0188;
  - constant benign ratio 1.0200 in every seed, because the search selects the boundary root.

## Test results (standardized units; lower is better)

| seed | predictor | benign | uniform | worst deletion | benign ratio | uniform ratio | benign cov90 / width / IS | worst cov90 / IS |
|---|---|---|---|---|---|---|---|---|
| 1 | B1 | 0.2242 | 0.2661 | 0.5415 | 1 | 1 | 0.93 / 1.47 / 1.81 | 0.75 / 3.50 |
| 1 | B3 | 0.2581 | 0.2847 | 0.4611 | 1.151 | 1.070 | 0.94 / 1.75 / 2.08 | 0.86 / 2.97 |
| 1 | constant | 0.2293 | 0.2679 | 0.5204 | **1.022** | 1.007 | 0.93 / 1.53 / 1.86 | 0.78 / 3.28 |
| 1 | mask-only | 0.2242 | 0.2730 | 0.4608 | 1.000 | **1.026** | 0.93 / 1.47 / 1.81 | 0.85 / 2.97 |
| 1 | Gcontext | 0.2254 | 0.2626 | 0.4602 | 1.005 | 0.987 | 0.94 / 1.52 / 1.82 | 0.86 / 2.95 |
| 2 | B1 | 0.1884 | 0.2382 | 0.5461 | 1 | 1 | 0.93 / 1.26 / 1.54 | 0.70 / 3.83 |
| 2 | B3 | 0.2440 | 0.2695 | 0.4413 | 1.295 | 1.132 | 0.93 / 1.66 / 1.99 | 0.86 / 3.06 |
| 2 | constant | 0.1922 | 0.2393 | 0.5292 | **1.020** | 1.005 | 0.93 / 1.32 / 1.58 | 0.75 / 3.60 |
| 2 | mask-only | 0.1884 | 0.2427 | 0.4417 | 1.000 | 1.019 | 0.93 / 1.26 / 1.54 | 0.86 / 3.04 |
| 2 | Gcontext | 0.1896 | 0.2336 | 0.4449 | 1.007 | 0.981 | 0.93 / 1.28 / 1.57 | 0.85 / 3.03 |
| 3 | B1 | 0.1739 | 0.2244 | 0.5312 | 1 | 1 | 0.96 / 1.28 / 1.45 | 0.70 / 3.48 |
| 3 | B3 | 0.2288 | 0.2558 | 0.4336 | 1.316 | 1.140 | 0.96 / 1.67 / 1.90 | 0.89 / 2.87 |
| 3 | constant | 0.1783 | 0.2257 | 0.5125 | **1.025** | 1.006 | 0.96 / 1.35 / 1.52 | 0.76 / 3.23 |
| 3 | mask-only | 0.1739 | 0.2307 | 0.4340 | 1.000 | **1.028** | 0.96 / 1.28 / 1.45 | 0.89 / 2.84 |
| 3 | Gcontext | 0.1765 | 0.2209 | 0.4343 | 1.015 | 0.984 | 0.97 / 1.33 / 1.51 | 0.88 / 2.82 |

Bold marks a test ratio above the 1.02 allowance. The constant's printed benign ratio of 1.020 in seed 2 is 1.0204.

## Paired-record bootstrap on test
Values are 95% intervals within each seed. They are conditional on the trained experts, the frozen selections and the attack-selected masks; they do not represent training-seed variation and include no multiple-comparison correction. Seeds are not pooled.

| comparison | metric | seed 1 | seed 2 | seed 3 |
|---|---|---|---|---|
| mask-only − constant | worst deletion | −0.060 [−0.066, −0.053] | −0.088 [−0.096, −0.079] | −0.079 [−0.087, −0.070] |
| mask-only − constant | same masks (constant's) | −0.070 | −0.102 | −0.092 (all exclude 0) |
| mask-only − constant | benign | −0.005 | −0.004 | −0.004 (all exclude 0) |
| mask-only − constant | uniform | +0.005 | +0.003 | +0.005 (all exclude 0) |
| Gcontext − mask-only | worst deletion | −0.0006 [−0.0025, +0.0009] | +0.0032 [+0.0019, +0.0046] | +0.0003 [−0.0008, +0.0014] |
| Gcontext − mask-only | benign | +0.0012 [−0.0001, +0.0024] | +0.0012 [+0.0003, +0.0027] | +0.0026 [+0.0011, +0.0041] |
| Gcontext − mask-only | uniform | −0.0104 [−0.0117, −0.0091] | −0.0092 [−0.0109, −0.0075] | −0.0098 [−0.0112, −0.0084] |
| mask-only − B3 | worst deletion | −0.0003 | +0.0004 | +0.0004 (all include 0) |
| Gcontext − constant | worst deletion | −0.060 | −0.084 | −0.078 (all exclude 0) |

All other comparisons, including identical-mask diagnostics and the error/confidence-attack means, are in `results/whitewine_followup/comparisons.csv` and `seed*/test_results.json`.

## Answers

**Primary question.** Does the optimized mask-only mixture improve test worst-deletion CRPS over the selected constant while keeping both ratios ≤ 1.02 × B1?

**Answer, per the frozen rule: seed 1 NO, seed 2 YES, seed 3 NO.**
- **The worst-deletion improvement is large and clear in every seed** (−0.060 to −0.088, all intervals below 0, also on identical masks). Mask-only reaches B3's worst-deletion CRPS (difference ≤ 0.0004, n.s.) while its benign CRPS equals B1's exactly.
- **But its uniform-deletion cost exceeds the allowance on test in seeds 1 and 3** (1.026, 1.028). The selection rule picks the validation-feasible candidate with the lowest worst-deletion CRPS, which in practice lands close to the validation constraint boundary (1.019 in seeds 1 and 3), and the ratio drifted above 1.02 on test.
- **The selected constant also violates its allowance on test in every seed** (benign 1.020–1.025), for the same reason: it is chosen at the boundary root.
- **Interpretation (not tested):** a validation constraint enforced at its boundary does not carry over to test with these sample sizes. A margin or a held-out calibration of the constraint would be needed. That is a protocol issue for future work, not something adjusted here.

**Secondary question.** Does Gcontext add improvement over mask-only, and at what ordinary-risk cost?
- **No additional worst-deletion improvement.** It is worse in seed 2 (+0.003, interval excludes 0) and indistinguishable in seeds 1 and 3.
- **It has a better ordinary-risk profile than mask-only.**
  - Uniform-deletion CRPS is lower in every seed (−0.009 to −0.010, intervals exclude 0), and *below B1's* (ratios 0.981–0.987).
  - Benign CRPS is slightly higher (+0.001 to +0.003), with benign ratios 1.005–1.015.
  - **Gcontext met both allowances on test in all three seeds**, with the λ and epoch fixed in advance; mask-only did not.

**Overall.**
- **Replicates on white wine:** pattern- or context-dependent mixing of B1 and B3 again recovers almost all of B3's adaptive worst-deletion robustness at close to B1's benign cost, much better than any constant mixture.
- **Does not replicate:** a reliable ordinary-risk guarantee for the validation-selected mask-only and constant predictors (they overshoot 1.02 on test), and any worst-deletion advantage of record-dependent Gcontext over mask-only.
- **Unexpected:** Gcontext's advantage appears on uniform deletion, not worst deletion. This was not a pre-declared endpoint and should be treated as a hypothesis.
- Three seeds and one related dataset; experts and gates were trained on the same rows.

## Reproduction
```bash
python scripts/run_experiment.py configs/learnedvar_whitewine_experts.yaml --out results/learnedvar_whitewine   # ~30 min
for s in 1 2 3; do python scripts/run_whitewine_followup.py --seed $s --stage select; done            # freezes selections
for s in 1 2 3; do python scripts/run_whitewine_followup.py --seed $s --stage test; done              # one test evaluation
python scripts/summarize_whitewine_followup.py
```
- The runner refuses to run if any frozen file changed, re-selects if a frozen selection exists, or re-tests if a test result exists. To reproduce, run into a fresh `--out-root`.
- Select stage: about 115 s per seed. Test stage: about 80 s per seed. Peak RSS about 4.7 GB.

Outputs (`results/whitewine_followup/seed*/`):
- `validation_selection.json`: all candidates with solver diagnostics, plus validation metrics;
- `frozen_selection.json`: chosen weights and hashes;
- `gate_Gcontext_l0.5_e100.pt`;
- `validation_per_record.npz` and `test_per_record.npz`: per record, CRPS in every context, selected deletions for each attack, and weights;
- `test_results.json`;
- `select_run.json`.

Aggregates: `summary.md`, `summary.csv`, `comparisons.csv`. Logs: `experts.log`, `select_s*.log`, `test_s*.log`.
