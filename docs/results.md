# Pilot results (2026-10-08)

All numbers below come from `results/pilot/` (config `configs/pilot.yaml`, run once on the test split). The full tables are in `results/pilot/summary.md`. Per-record predictions are in `results/pilot/predictions/`. Paired bootstrap results are in `results/pilot/bootstrap.csv`.

- **Units.** Values are in train-standardized target units unless noted. Lower CRPS is better.
- **CRPS estimator.** Learned models: fair estimator with 1000 fresh draws, each with its own latent draw and quantile level. ORACLE: exact Gaussian CRPS.
- **`adv_mean`.** The mean over the three attacks (error, score, conf). Each attack was recomputed against that checkpoint.

## What was run

| Item | Value |
|---|---|
| Model | Upstream U-VAE @ 19cf305 + runtime patch only; upstream architecture and objective; latent 64; prior var 0.1 (fixed) |
| Warm-up | 1000 epochs, upstream objective, batch 64, shared by all arms of a seed |
| Arms | B0, B0S, B1, B2, B3, P. Each: 40 fine-tuning epochs, batch 64; 1160 (synthetic) / 520 (wine) updates per arm |
| Data | synthetic (1800/600/600 rows), red wine (815/272/272); seeds 1, 2, 3 |
| Budget | b = 1 (exactly one extra feature hidden) and b = 0 |
| Attacks | Exhaustive, oracle-knowledge (uses target truth), S = 16 common-random-number search draws; 1000 fresh evaluation draws |
| Checkpoints | 42 (6 warm-ups + 36 fine-tuned) in `results/pilot/checkpoints/` |
| Hardware | Apple M4 (10 cores), 24 GB RAM, macOS 26 (Darwin 25.6), CPU only (4 torch threads). Python 3.11.17, torch 2.14.1 |
| Wall time | 1081 s for the whole pilot. Warm-up 61 s (synthetic) / 41 s (wine). Fine-tuning 5–10 s per arm, of which mask mining 2–3 s (B2/B3/P). Evaluation 9–16 s per checkpoint (5 attacks + S=64 re-search + 1000-draw scoring). Peak process RSS 1.7 GB |

**Not run:** b = 2, target-blind or transfer attacks, the numerical-patch ablation, a second target (volatile acidity), mixed-type data, tuning of τ or λ, and any second generative model family.

## Main tables (mean ± sd over 3 training seeds; per-seed values in `summary.md`)

### Synthetic (exact oracle available)

| method | CRPS none | CRPS random | CRPS adv_mean | cov90 none | cov90 adv_mean | width90 none | width90 adv_mean | RMSE none | RMSE adv_mean |
|---|---|---|---|---|---|---|---|---|---|
| ORACLE | 0.054±0.001 | 0.178±0.007 | 0.518±0.019 | 0.898 | 0.813 | 0.31 | 2.42 | 0.095 | 0.933 |
| W (warm-up) | 0.198±0.012 | 0.277±0.011 | 0.564±0.027 | 0.998 | 0.767 | 2.27 | 2.27 | 0.258 | 0.963 |
| B0 | 0.192±0.013 | 0.272±0.011 | 0.559±0.025 | 0.998 | 0.778 | 2.28 | 2.29 | 0.230 | 0.957 |
| B0S | **0.130**±0.001 | **0.233**±0.009 | 0.589±0.028 | 1.000 | 0.600 | 1.69 | 1.66 | 0.118 | 0.953 |
| B1 | 0.138±0.001 | 0.237±0.008 | 0.582±0.029 | 0.998 | 0.640 | 1.78 | 1.77 | 0.126 | 0.953 |
| B2 | 0.161±0.001 | 0.252±0.007 | 0.562±0.026 | 0.998 | 0.737 | 2.07 | 2.11 | 0.151 | 0.952 |
| B3 | 0.161±0.001 | 0.251±0.006 | 0.563±0.026 | 0.998 | 0.734 | 2.06 | 2.10 | 0.151 | 0.952 |
| P | 0.161±0.001 | 0.252±0.007 | 0.563±0.027 | 0.998 | 0.734 | 2.07 | 2.11 | 0.151 | 0.952 |

### Red wine, target alcohol (no oracle)

| method | CRPS none | CRPS random | CRPS adv_mean | cov90 none | cov90 adv_mean | width90 none | width90 adv_mean | RMSE none | RMSE adv_mean |
|---|---|---|---|---|---|---|---|---|---|
| W | 0.407±0.017 | 0.423±0.016 | 0.543±0.020 | 0.912 | 0.842 | 2.51 | 2.57 | 0.758 | 0.971 |
| B0 | 0.406±0.019 | 0.422±0.016 | 0.542±0.026 | 0.908 | 0.838 | 2.45 | 2.51 | 0.757 | 0.969 |
| B0S | **0.312**±0.024 | **0.343**±0.013 | 0.608±0.012 | 0.920 | 0.759 | 2.16 | 2.26 | 0.574 | 1.046 |
| B1 | 0.321±0.026 | 0.347±0.016 | 0.585±0.012 | 0.922 | 0.775 | 2.17 | 2.28 | 0.591 | 1.016 |
| B2 | 0.355±0.027 | 0.374±0.023 | **0.520**±0.014 | 0.926 | 0.856 | 2.41 | 2.50 | 0.658 | 0.936 |
| B3 | 0.354±0.026 | 0.372±0.022 | 0.521±0.014 | 0.929 | 0.856 | 2.40 | 2.48 | 0.657 | 0.937 |
| P | 0.354±0.026 | 0.373±0.022 | **0.520**±0.014 | 0.936 | 0.859 | 2.42 | 2.50 | 0.657 | 0.937 |

In original units (g/L alcohol), the wine CRPS values are: B3 benign 0.378 / conf attack 0.557; P 0.379 / 0.556; B1 0.343 / 0.626 (`summary.md`, "Other metrics").

### Primary comparison: P − B3, CRPS, paired record bootstrap within each seed (95% CI)

| dataset, seed | benign | adv_mean |
|---|---|---|
| synthetic 1 | +0.0009 [+0.0007, +0.0011] | −0.0003 [−0.0009, +0.0004] |
| synthetic 2 | +0.0001 [−0.0000, +0.0003] | −0.0015 [−0.0027, −0.0004] |
| synthetic 3 | +0.0007 [+0.0005, +0.0009] | +0.0006 [−0.0003, +0.0016] |
| redwine 1 | +0.0009 [−0.0006, +0.0024] | −0.0011 [−0.0031, +0.0009] |
| redwine 2 | +0.0011 [−0.0001, +0.0023] | +0.0016 [−0.0002, +0.0033] |
| redwine 3 | −0.0006 [−0.0034, +0.0021] | −0.0022 [−0.0064, +0.0017] |

The differences are at most 0.003 CRPS, below 1% of the attacked CRPS, and the sign is not consistent across seeds. These CIs cover test-record resampling only, not training-seed variation. **No significance claim is made.**

### Why the attacks coincide: the model's SD varies much less across masks than its error does

From `results/pilot/attack_overlap.csv` (`scripts/attack_overlap.py`). The SD ratio here compares only the conf-attack mask with the benign mask:

| | same mask: conf vs error attack | median SD ratio (conf attack / benign) | median abs-error ratio (conf attack / benign) |
|---|---|---|---|
| synthetic, learned models (all arms) | 0.994–0.998 | 0.99–1.01 | 4.2–9.8 |
| synthetic, ORACLE | 0.61 | 4.12 | 10.0 |
| red wine, learned models | 0.92–0.93 | 1.01–1.02 | 1.3–2.0 |

A broader check (`scripts/diagnose_uncertainty.py`; seed-1 P checkpoints, first 128 validation records, 1024 draws) asks how much each record's predictive SD varies across the benign context and **every** single-feature deletion. The median max/min SD ratio is **1.03 on synthetic** (IQR 1.01–1.05) and **1.15 on wine** (IQR 1.09–1.27). An external reviewer reported the same values (1.029, 1.154).

- On synthetic, uncertainty is nearly constant across contexts.
- On wine, it varies more than the attack-vs-benign medians above suggest.
- These numbers come from one seed and one checkpoint per dataset.

## Findings

### Observed (completed experiments)

1. **RQ1, attack vs random deletion.** One strategically hidden feature hurts much more than one random one:
   - Synthetic W: CRPS 0.198 → 0.277 (random) → 0.564 (attack).
   - Wine W: 0.407 → 0.423 → 0.543.
   - Wine coverage under attack falls from 0.91 to about 0.84.
   - Mask choice is broadly stable: search with 16 vs 64 draws picks the same mask for 76–93% of records (per checkpoint and attack). However, final CRPS changes by up to 0.011 in a single run (≤ 0.006 in seed means). **That is larger than every P − B3 difference**, so differences that small cannot be interpreted without stronger search.
2. **On synthetic, the learned U-VAE's predictive spread changes little with which features are visible. On wine it changes more, though still much less than the error does.**
   - The 90% interval width is essentially the same benign and attacked (synthetic W: 2.27 vs 2.27). The exact oracle's width runs from 0.31 benign to 2.42 under attack.
   - Benign intervals heavily over-cover on synthetic (99.8% nominal-90 coverage), and attacked intervals under-cover (0.73–0.78, compared with the oracle's 0.81 on its own attacks and 0.84 on the same masks).
   - The confident-error rate (|err| > 0.5 and SD < 0.5) is about 0 for B0–P on synthetic only because predictive SD is almost never below 0.5. This threshold diagnostic is uninformative for this model.
3. **Oracle comparison (synthetic).**
   - **Benign (predetermined mask).** Here the oracle is the exact conditional, so the model's benign excess CRPS of 0.08–0.14 over the oracle's 0.054 is a genuine model shortfall: heavy over-dispersion.
   - **Under attack.** Scoring the oracle on the masks the attacker chose against each model gives about 0.52, against the model's about 0.56. This is a **benchmark, not a lower bound**. The oracle's distribution is correct for a mask fixed in advance. Here the attacker chose the mask using the target, so the choice itself carries information about y, and the conditional distribution given the context *and the fact that this mask was selected* is different. The 0.52 therefore does **not** show that most of the attacked CRPS is irreducible information loss, and the small gap does not show that the model has little excess vulnerability.
   - **Oracle under its own attacks.** The oracle's coverage drops to 0.756 under the target-aware confidence attack, so target-aware selection lowers coverage even for the exact conditional.
4. **RQ2, ordinary adversarial training.**
   - Mined deletions (B2, B3, P) beat random deletion (B1) under attack on every seed and dataset. P − B1 adv_mean CRPS: synthetic −0.016 to −0.021, wine −0.048 to −0.083, with every per-seed CI excluding 0.
   - They are worse benign: +0.022 to +0.037, every CI excluding 0.
   - The prior-predictive score term with no or random deletion (B0S, B1) gives the best benign CRPS and the worst attacked CRPS, because it narrows intervals without making them context-sensitive.
   - Against plain U-VAE fine-tuning (B0), the mined arms:
     - on wine are better benign (−0.045 to −0.059) and better under attack (−0.013 to −0.037; the CI excludes 0 for seed 1 only);
     - on synthetic are neutral to slightly worse under attack (P − B0 adv_mean −0.000, +0.004, +0.007; only seed 3's CI excludes 0) and better benign.
5. **RQ3, the candidate (P).** P is indistinguishable from B3 and B2 on every metric. This is consistent with the table above, though not proven by it:
   - Across candidate masks, v_A varies much less than the squared error does, so J_conf = err/(v_A + τ²) ranks masks almost like J_error.
   - The confidence and error attacks pick the same mask for 92–99.8% of records.
   - Training-time mining picked nearly the same features (synthetic: c₁ about 70%, c₂ about 23% for both B3 and P), so P had no distinct training signal.
6. **Upstream inverse-quantile sign flip (audit G).** In all 42 trained checkpoints, 537 of 19,211 above-support reconstruction cells (≈ 2.8%) had α̃ flipped. That is 0.05% of reconstruction cells on average, at most 0.17%. It is rare, but it does occur during training. Its effect on results was not measured.

### Tentative interpretation (hypotheses, not tested)
- **Possible cause of the weak context sensitivity: an untested hypothesis.**
  - A fixed latent variance does **not** mathematically force a fixed predictive spread. Context changes the prior mean, and the nonlinear decoder can map different latent regions to spline distributions of different widths.
  - Whether the fixed prior variance (0.1) is responsible is therefore an empirical question.
  - The appendix describes a learned prior variance σ²(x_m), which the code does not implement. That is one candidate to test, not an established cause or fix. See the diagnostic below.
- A confidence-targeted objective can only differ from error-targeted mining when the base model's variance varies across masks. This pilot cannot test RQ3 meaningfully with this base model.

### Caveats
- Short fixed budgets: the benign validation CRPS of the mined arms was still decreasing slowly at epoch 40, and wine seed 2's warm-up had not plateaued (`results/pilot/figures/curves_*.png`). This is not a converged comparison.
- Three seeds and one target per dataset.
- The attacker is oracle-strength, so these results do not describe a realistic attacker.
- The warm-up batch size (64, not upstream's 1024) was chosen on validation benign CRPS before any test evaluation.
- Marginal coverage is not conditional coverage.

## Follow-up diagnostic: base-model variants (validation only)

Run on 2026-10-08 in response to two rounds of external review.

**Setup.**
- Synthetic data, seed 1, all 600 validation records.
- Each variant trained from scratch with the upstream objective (1000 epochs, batch 64), one variant per process.
- Scored on fixed, predetermined contexts (benign, and each feature hidden on its own), so the oracle is the exact conditional.
- 4096 predictive draws per record.
- Output: `results/diag_uncertainty/` (`scripts/diagnose_uncertainty.py`); per-context results for every variant are in `combined_contexts.csv`.

**Initialization (corrected after review).**
- The first learned-variance run (`v3_..._OLDINIT`) set only the variance-head bias to log 0.1. Its weights stayed random, so initial variances ranged from about 0.02 to 0.35, not a constant 0.1.
- In that run, only the prior output layer's biases differed from the fixed-variance model. The rest of that layer matched, as did the encoder, decoder and prior hidden layer.
- The patch now zeroes the variance-head weights. The variants marked "matched init" copy every shared initial parameter from the fixed-variance model (`UVAEImputer.init_from`).
- `tests/test_variants.py` checks that all variants start with variance exactly 0.1, give the same predictions at initialization, and are leak-free.

| variant (seed 1) | benign CRPS | benign cov90 | benign PIT KS | hide c₁: CRPS / cov90 | hide c₂: CRPS / cov90 | median max/min SD across contexts |
|---|---|---|---|---|---|---|
| v1: runtime only (pilot baseline) | 0.218 | 0.997 | 0.24 | 0.588 / 0.735 | 0.261 / 0.993 | 1.018 |
| v2: + numerical fix | 0.206 | 0.997 | 0.25 | 0.584 / 0.730 | 0.264 / 0.993 | 1.012 |
| v3: + fix + learned **context-dependent** prior variance, matched init | **0.096** | 1.000 | 0.29 | 0.558 / 0.853 | 0.222 / 0.898 | **2.53** |
| v4: + fix + learned **context-independent** prior variance, matched init (control) | 0.200 | 0.998 | 0.26 | 0.580 / 0.725 | 0.263 / 0.993 | 1.015 |
| exact oracle | 0.054 | 0.907 | 0.03 | 0.557 / 0.878 | 0.218 / 0.907 | 10.05 |

**Absolute predictive SD** (mean over records, standardized units):

| context | v2 fixed variance | v3 learned context-dependent variance | oracle | v3 / oracle |
|---|---|---|---|---|
| benign | 0.695 | 0.355 | 0.095 | **3.7×** |
| hide c₁ | 0.696 | 0.883 | 0.952 | **0.93×** |
| hide c₂ | 0.696 | 0.394 | 0.391 | **1.01×** |
| hide c₃–c₅ | 0.695 | 0.356 | 0.095 | 3.7× |

The uncorrected-init v3 run gave the same picture: 0.309 / 0.903 / 0.361, i.e. 3.3× / 0.95× / 0.92× the oracle.

**What this shows (one seed, one dataset):**
- **The inverse-quantile fix removes the flips but does not change context sensitivity.** The flip count is a post-training check on sampled training reconstructions, not a count recorded during optimization.
- **A learned variance that ignores context (v4) does not help.** In this run the gain in v3 comes from context-*dependent* variance, not from learning a better overall variance level.
- **v3's error pattern is not uniform across contexts:**
  - Benign uncertainty is far too large: 3.7× the oracle SD, 100% nominal-90 coverage, PIT KS 0.29.
  - With an informative feature hidden, its spread is close to the oracle's or slightly too small (0.93× for c₁, 1.01× for c₂).
  - Its small *relative* increase on deletion comes mostly from the inflated benign spread, so "the response is too weak" was the wrong description.
- **Benign calibration remains the main uncertainty problem.**
- **Convergence is unclear.** Validation CRPS was not consistently falling at epoch 1000. In the uncorrected-init run it was 0.0930 / 0.0929 / 0.0947 at epochs 800 / 900 / 1000. In the matched-init run it was 0.108 / 0.104 / 0.097. Longer training is not established to fix calibration.

**Mask selection now differs between objectives.**
- The reviewer measured, on the uncorrected-init v3 checkpoint: confidence vs error attack choose the same mask for 72.2% of validation records, and confidence vs CRPS for 63.5%. On the pilot base model the conf/error agreement was about 99%.
- So, unlike the pilot base model, this model can give P a different selection signal.

**Mining budget.** On v3 training rows (`mining_stability_v3_train.csv`), relative to a 1024-draw reference:
- With 8 draws, the pilot's mining budget, conf and error mining lose about 10% of the achievable objective on average, and 15–17% of records lose more than 10%.
- With 64 draws, the loss is about 2.5% (agreement with the reference 93%).
- The pilot's mining budget was therefore noisy.

## Learned-variance comparison: B2 / B3 / P (synthetic, 3 seeds, test split)

**Setup.**
- Config `configs/learnedvar_synthetic.yaml`, frozen before test evaluation. Output `results/learnedvar_synthetic/` (`summary.md`, `bootstrap.csv`, `attack_overlap.csv`, predictions, 12 checkpoints).
- Base model: U-VAE with the runtime patch, the numerical fix and the learned context-dependent prior variance (corrected init).
- Per seed: a 1000-epoch warm-up with the upstream objective, then B2, B3 and P, each fine-tuned for 40 epochs from that shared checkpoint. Everything else is as in the pilot.
- Draw budgets were raised after the stability checks:

| | pilot | this run |
|---|---|---|
| mining | 8 | 64 |
| evaluation search | 16 | 256 |
| search stability check | 64 | 1024 |
| final scoring | 1000 | 4096 |

- Arms not run: B0, B0S and B1, and red wine.
- Runtime: 1477 s on the Apple M4 CPU; peak RSS 3.9 GB.
- Column naming: in this run's `metrics.csv` and original `summary.md`, the columns `agree_with_S64` and `crps_with_S64_masks` refer to the `search_draws_check` budget, which is 1024 here, not 64. The original `summary.md` also says "1000 fresh draws" and "S=16 vs S=64"; the actual budgets were 4096 and 256 vs 1024.
  - **Fixed (2026-10-08):** `scripts/summarize.py` now reads draw budgets from `config.json`, and new runs name these columns `*_check_*`. `summary_relabeled.md`, generated alongside, has the corrected labels with identical numbers, and its `bootstrap_relabeled.csv` is byte-identical to `bootstrap.csv`. The original `summary.md` is kept unchanged.
- **Manifest repair (2026-10-08):** the old pipeline overwrote the per-dataset manifest entry each seed, so `manifest.json` kept split hashes for seed 3 only.
  - The pipeline now accumulates them.
  - `scripts/repair_manifest_split_hashes.py` restored seeds 1–2 in `results/learnedvar_synthetic/manifest.json` and `results/pilot/manifest.json`. Hashes were recomputed from `splits/*.npz` and verified equal to the split hashes stored in every checkpoint of that seed.
  - The originals are kept as `manifest_original.json`, and each repaired manifest has a `repairs` field. No other field changed.

**CRPS (lower is better) and calibration, per seed**

| | seed | benign CRPS | adv_mean CRPS | conf attack | error attack | score attack | adv cov90 | adv width90 | adv interval score | benign PIT KS | adv PIT KS |
|---|---|---|---|---|---|---|---|---|---|---|---|
| W (warm-up) | 1/2/3 | .128/.089/.112 | .549/.510/.571 | .540/.479/.553 | .552/.521/.578 | .555/.531/.583 | .82/.82/.76 | 2.36/2.43/2.28 | 3.72/3.47/4.09 | .32/.28/.31 | .18/.13/.20 |
| B2 | 1/2/3 | .093/.076/.084 | .527/.502/.547 | .492/.457/.512 | .541/.518/.561 | .550/.532/.569 | .85/.82/.84 | 2.67/2.53/2.59 | 3.44/3.42/3.63 | .31/.22/.26 | .13/.10/.14 |
| B3 | 1/2/3 | .094/.075/.083 | .533/.508/.553 | .504/.472/.525 | .543/.520/.564 | .551/.531/.571 | .82/.80/.82 | 2.53/2.39/2.45 | 3.47/3.45/3.72 | .32/.23/.25 | .16/.11/.14 |
| **P** | 1/2/3 | .094/.076/.085 | **.523/.498/.540** | **.481/.441/.499** | .538/.517/.556 | .551/.535/.567 | **.87/.89/.89** | 2.87/2.95/2.88 | 3.44/3.45/3.57 | .31/.23/.26 | **.12/.08/.12** |
| ORACLE | 1/2/3 | .054/.053/.054 | .518/.499/.537 | .463/.449/.481 | .541/.520/.561 | .549/.529/.569 | .81/.80/.83 | 2.45/2.33/2.49 | 3.35/3.31/3.56 | .04/.03/.06 | .14/.13/.15 |

**Paired record bootstrap, CRPS difference within each seed** (negative favors P; 95% CI from test-record resampling only)

| | seed | adv_mean | conf | error | score | benign |
|---|---|---|---|---|---|---|
| P − B3 | 1 | −0.0094 [−0.0124, −0.0065] | −0.022 | −0.005 | −0.001 (n.s.) | −0.0002 (n.s.) |
| | 2 | −0.0100 [−0.0142, −0.0059] | −0.031 | −0.003 (n.s.) | +0.003 (n.s.) | +0.0014 |
| | 3 | −0.0128 [−0.0161, −0.0097] | −0.026 | −0.008 | −0.004 | +0.0023 |
| P − B2 | 1 | −0.0041 [−0.0064, −0.0018] | −0.010 | −0.003 | +0.001 (n.s.) | +0.0016 |
| | 2 | −0.0045 [−0.0079, −0.0014] | −0.016 | −0.001 (n.s.) | +0.003 | +0.0009 |
| | 3 | −0.0072 [−0.0093, −0.0053] | −0.014 | −0.005 | −0.003 | +0.0014 |

Per-record **worst case** over the three attacks (each record's maximum CRPS):

| | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| P − B3 | −0.001 [−0.003, +0.002] | +0.004 [−0.000, +0.007] | −0.004 [−0.007, −0.001] |
| P − B2 | +0.000 [−0.001, +0.002] | +0.003 [+0.000, +0.006] | −0.002 [−0.004, −0.001] |

Exact CIs for the own-mask rows above (per attack, adv_mean, benign) are in `results/learnedvar_synthetic/bootstrap.csv`. **That file does not contain the worst-case rows.** Those were computed separately for this report and are not saved there. Independently scored worst-deletion intervals, from the post-hoc audit below, are in `results/learnedvar_synthetic/mask_audit/comparisons.csv`.

**Observed:**
1. **The attacks now differ.** Confidence and error attacks choose the same mask for 67–73% of records (pilot base model: about 99%). Training-time mining therefore gave P a distinct signal.
2. **Mean over the three attacks.** P has lower CRPS than B3 in all three seeds (−0.009 to −0.013, about 2% of attacked CRPS) and than B2 (−0.004 to −0.007). Every per-seed CI excludes 0.
   - Search noise is now small: at most 0.003 per run, comparing 256- with 1024-draw search masks.
   - Recomputed on the 1024-draw-search masks, P − B3 is −0.008 to −0.012.
3. **The advantage is concentrated in the confidence attack**, the objective P is trained against. It is small on the error attack and absent on the CRPS attack.
   - The CRPS attack is the strongest attack for every method.
   - On the per-record worst case over attacks, P is not consistently better than B3 or B2 (signs differ across seeds).
4. **Coverage and width.** Attacked 90% coverage rises to 0.87–0.89 for P, against 0.80–0.82 for B3 and 0.82–0.85 for B2, mostly through wider attacked intervals (2.9 vs 2.4–2.7; oracle 2.3–2.5).
   - The attacked interval score, which penalizes width, favors P over B3 in two seeds and is about equal in the third. Against B2 it is mixed.
   - Attacked PIT KS is lowest for P in every seed.
5. **Benign cost is small but mostly real:** CRPS +0.001 to +0.002 versus B3 and B2 (CIs exclude 0 in 5 of 6 comparisons), with slightly wider benign intervals.
   - Benign over-dispersion is unchanged in every arm: about 100% nominal-90 coverage and PIT KS 0.22–0.32.
6. **Oracle benchmark on the selected masks.** The attacks against P select masks on which the oracle scores slightly better (0.522 vs B3's 0.527 in seed 1). Part of P's advantage may therefore come from steering the attacker toward less damaging deletions. That is a legitimate defensive effect under this threat model, but it differs from predicting better on the same masks. Because the masks are target-selected, the oracle remains a benchmark, not a decomposition.

**Interpretation (tentative).** On a base model whose uncertainty responds to context, confidence-targeted mining gives a small, seed-consistent improvement on the mean attacked score and on attacked calibration. The improvement comes mostly against the attack it trains for and partly from wider attacked intervals. It does not improve the worst case over attacks.

This is enough to justify the next controlled step, but not to claim a contribution.

**Next steps, in order:**
1. Red wine with the same configuration.
2. B1 on this base model, as the random-deletion reference.
3. Make the per-record worst case over attacks a predeclared primary metric next to adv_mean.
4. A width-matched comparison: for example, compare at equal attacked interval width, or recalibrate benign spread on validation for all arms.
5. The τ-sensitivity of P, on validation only.

## Post-hoc analyses of the frozen synthetic checkpoints (independent audit + reproduction)

**Status: post-hoc.** These are evaluations of the nine frozen B2/B3/P checkpoints from `results/learnedvar_synthetic/`. They were not preregistered endpoints, and no model was trained or tuned for them.

**Sources:**
- **Independent audit** by an external reviewer (`LearnedVariance_Independent_Audit.zip`, SHA-256 `7145e340…cdcc`). Extracted unchanged to `external_audit/learnedvar_independent/`, with its script `reproduce_audit.py`.
- **Our rerun of that script** in isolated mode against this project: `external_audit/learnedvar_independent_rerun/`. All 60 comparisons reproduce within 2.5e-8, and the per-candidate arrays agree within 4e-6.
- **Our generalized implementation** `scripts/mask_audit.py`, output in `results/learnedvar_synthetic/mask_audit/`. It reproduces the 36 overlapping audit comparisons within 2.4e-8, and its replay of the saved per-record CRPS is exact (difference 0.0).

**Method.**
- Every checkpoint is scored on all five eligible single-feature deletions of each test record, with 4096 draws (seed 4000+seed, the original final-evaluation noise). The same draws are used for every candidate mask and model.
- **Identical-mask comparisons:** both models are scored on the error/score/conf masks that were selected against one source model.
- **Worst deletion:** per record, the argmax of CRPS over the five deletions, estimated with 1024 separate search draws (seed 8200+seed) and scored with the independent 4096-draw estimates. The enumeration is exhaustive, but the ranking is a Monte Carlo estimate, so this is not a certified worst case.
- **Uniform deletion:** the mean over all five deletions.
- **Intervals:** paired test-record bootstrap within each seed (2000 resamples). They condition on the trained models and selected masks and are **not** training-seed uncertainty.

**P − B3, CRPS (negative favors P):**

| | Seed 1 | Seed 2 | Seed 3 |
|---|---|---|---|
| Own attack masks, mean of 3 attacks | −0.0094 | −0.0100 | −0.0128 |
| Identical masks selected against B3 | −0.0052 | −0.0054 | −0.0086 |
| Identical masks selected against P | −0.0044 | −0.0036 | −0.0079 |
| Worst deletion (independent scoring) | −0.0011 [−0.0039, +0.0013] | +0.0035 [−0.0004, +0.0071] | −0.0041 [−0.0072, −0.0010] |
| Uniform over the 5 deletions | −0.0007 | +0.0020 | +0.0009 |

**P − B2:**

| | Seed 1 | Seed 2 | Seed 3 |
|---|---|---|---|
| Identical masks selected against B2 | −0.0022 | −0.0033 | −0.0052 |
| Worst deletion | −0.0000 | +0.0032 | −0.0024 |
| Uniform over the 5 deletions | +0.0010 | +0.0015 | +0.0006 |

All intervals are in `mask_audit/comparisons.csv`. Every identical-mask attack-mean interval excludes 0, against both B3 and B2. The uniform-deletion intervals against B2 exclude 0 on the unfavorable side in every seed.

**Reading:**
- On identical masks, P predicts somewhat better on attack-selected inputs, so its advantage is not only the result of steering the attacker.
- Different mask selection accounts for the remaining part of the own-mask advantage, about −0.004 per seed against B3. That figure is an accounting identity that depends on the reference model, not a causal decomposition.
- There is no consistent worst-deletion advantage.
- With all deletions weighted equally, P is slightly worse than B2.
- The improvement is specific to attack-selected inputs, not an overall improvement in imputation.

## Red-wine comparison: B1 / B2 / B3 / P on the learned-variance base model (3 seeds, test split)

**Setup.**
- Config `configs/learnedvar_redwine.yaml`, frozen before the run: SHA-256 `e6996a85…c288`, recorded in `configs/learnedvar_redwine.yaml.sha256` and unchanged after the run.
- Identical to the synthetic comparison except for the dataset and the added B1 arm. Same base model (runtime + numerical + learned context-dependent prior variance), architecture, hyperparameters, τ = 0.1, λ = 1, training budget (1000 warm-up epochs, 40 fine-tuning epochs, batch 64) and draw budgets (mining 64, search 256, check 1024, scoring 4096).
- Target alcohol; quality excluded; duplicates removed (1359 rows); the same seed-based 60/20/20 splits as the pilot (815/272/272).
- Within each seed, all four arms start from the same warm-up checkpoint and optimizer state.
- Post-run evaluation with `scripts/mask_audit.py`, with settings fixed in the config comment before running: all 10 eligible single-feature deletions; worst deletion selected with 1024 draws and scored with independent 4096 draws; uniform mean over deletions; identical-mask comparisons with each arm as mask source.
- Output: `results/learnedvar_redwine/` (`metrics.csv`, `summary.md`, `bootstrap.csv`, `attack_overlap.csv`, `mask_audit/`, predictions, splits, 15 checkpoints).
- Runtime: 861 s for training and evaluation on the Apple M4 CPU, plus the mask audit. Peak RSS 5.0 GB.
- Saved predictions replay within 1e-6 in the mask audit. The 256- vs 1024-draw search changes run-level attacked CRPS by at most 0.001.
- No τ tuning, recalibration or expansion was done.

**Per-method results** (standardized units; lower is better; values for seeds 1 / 2 / 3)

| method | own-mask attack mean | worst deletion (independent) | uniform over 10 deletions | benign CRPS | benign cov90 | benign width90 | benign interval score | attacked cov90 | attacked interval score |
|---|---|---|---|---|---|---|---|---|---|
| W (warm-up) | .576/.547/.549 | — | — | .416/.386/.407 | .87/.86/.89 | 2.12/2.00/2.22 | 3.07/2.96/2.97 | .76/.77/.79 | 3.97/3.97/3.73 |
| B1 (random) | .593/.598/.612 | .596/.599/.615 | **.355/.334/.333** | **.323/.307/.297** | .89/.91/.92 | 1.88/1.79/1.95 | **2.54/2.41/2.32** | .74/.74/.74 | 4.16/4.41/4.18 |
| B2 (error) | **.545/.523/.525** | **.548/.524/.526** | .382/.357/.370 | .360/.341/.349 | .90/.93/.93 | 2.22/2.13/2.35 | 2.85/2.61/2.75 | .83/.86/.86 | 3.64/3.64/3.41 |
| B3 (CRPS) | .546/.523/.524 | .550/.525/.526 | .382/.358/.369 | .359/.342/.348 | .90/.93/.93 | 2.20/2.13/2.34 | 2.84/2.62/2.74 | .83/.86/.86 | 3.66/3.64/3.40 |
| P (conf) | .547/.524/.524 | .551/.525/.526 | .381/.357/.369 | .358/.340/.348 | .89/.93/.93 | 2.21/2.13/2.36 | 2.84/2.62/2.75 | .84/.86/.87 | 3.67/3.65/3.40 |

**Paired differences, P − baseline** (negative favors P; 95% within-seed record-bootstrap interval)

| | P − B3, s1 | s2 | s3 | P − B2, s1 | s2 | s3 |
|---|---|---|---|---|---|---|
| own-mask attack mean | +.0016 [−.0006, +.0039] | +.0004 [−.0018, +.0027] | +.0005 [−.0021, +.0029] | +.0028 [−.0001, +.0058] | +.0007 [−.0009, +.0024] | −.0002 [−.0023, +.0019] |
| identical masks from B3 / B2 | −.0001 [−.0022, +.0020] | −.0001 [−.0024, +.0022] | −.0005 [−.0029, +.0018] | +.0013 [−.0013, +.0042] | +.0003 [−.0012, +.0019] | −.0009 [−.0029, +.0011] |
| identical masks from P | +.0009 [−.0013, +.0031] | +.0004 [−.0019, +.0026] | +.0004 [−.0022, +.0027] | +.0027 [−.0001, +.0056] | +.0008 [−.0008, +.0023] | −.0002 [−.0022, +.0019] |
| worst deletion | +.0014 [−.0008, +.0037] | +.0005 [−.0017, +.0027] | +.0004 [−.0021, +.0027] | +.0026 [−.0002, +.0055] | +.0008 [−.0008, +.0025] | −.0001 [−.0022, +.0019] |
| uniform deletion | −.0011 [−.0023, +.0001] | −.0010 [−.0027, +.0007] | −.0003 [−.0018, +.0010] | −.0012 [−.0025, +.0001] | −.0007 [−.0019, +.0004] | −.0011 [−.0025, −.0000] |
| benign CRPS | −.0014 [−.0027, −.0002] | −.0016 [−.0034, +.0004] | −.0005 [−.0021, +.0009] | −.0019 [−.0033, −.0006] | −.0013 [−.0026, +.0000] | −.0013 [−.0028, +.0001] |
| benign interval score | −.0005 [−.0162, +.0150] | +.0007 [−.0169, +.0204] | +.0039 [−.0134, +.0161] | −.0075 [−.0217, +.0080] | +.0047 [−.0107, +.0170] | −.0044 [−.0230, +.0115] |

**Mined vs random deletion** (P − B1, the same pattern holds for B2 − B1 and B3 − B1):
- own-mask attack mean −.046 / −.074 / −.088;
- worst deletion −.045 / −.074 / −.089;
- uniform deletion +.025 / +.022 / +.036;
- benign CRPS +.035 / +.034 / +.051;
- benign interval score +.30 / +.21 / +.43.

All of these intervals exclude 0. The full table, with every arm as mask source, is in `mask_audit/comparisons.csv`.

**Negative findings:**
1. **The synthetic P advantage does not replicate on red wine.**
   - P − B3 on the own-mask attack mean is +0.0004 to +0.0016 and P − B2 is −0.0002 to +0.0028; every interval includes 0.
   - On identical masks, P − B3 is −0.0005 to +0.0009 and P − B2 is −0.0009 to +0.0027; all intervals include 0.
   - The worst-deletion differences are also indistinguishable from 0.
2. **The three mining objectives behave almost identically on wine.** B3 − B2 lies within ±0.002 on every metric.
   - The base model's spread responds weakly to deletion here: the median SD ratio between the conf attack and benign is 1.05–1.08.
   - Confidence and error attacks select the same mask for 84–87% of records (synthetic: 67–73%), so P gets less distinct signal.
   - This is one plausible reason for the null result, not a tested explanation.
3. **Adversarial mining costs benign and average-case accuracy.** Compared with random deletion (B1), all mined arms are worse on benign CRPS (+0.034 to +0.052), on benign interval score, and on the uniform average over deletions (+0.022 to +0.038).

**Positive findings:**
1. **Mining helps under attack and in the worst case.** All mined arms clearly beat random deletion on the attack mean (P − B1: −0.046 to −0.088), on the independently scored worst deletion (−0.045 to −0.089), and on attacked coverage and interval score.
   - On wine, the mined arms' worst-deletion advantage over B1 is about as large as their attack-mean advantage. B1 was not run on the synthetic learned-variance base model, so no comparable synthetic number exists.
   - The cost is benign accuracy (finding 3 above).
2. **P is slightly better than B2/B3 on benign CRPS** (−0.0005 to −0.0019; the interval excludes 0 in 1 of 3 seeds against B3 and 1 of 3 against B2). It is also slightly better on uniform-deletion CRPS (−0.0003 to −0.0012; only one of six intervals excludes 0, and only marginally: P − B2, seed 3, upper bound −0.00001). These effects are about an order of magnitude smaller than the cost of mining relative to B1, and the benign interval score shows no difference.
3. **Benign calibration on wine is better than on synthetic.** Nominal-90 coverage is 0.89–0.93 and PIT KS 0.05–0.10 for the fine-tuned arms. The heavy synthetic over-dispersion is not seen here.

**Uncertainty statement.** Intervals are within-seed paired record bootstraps that condition on the trained models and selected masks. Training-seed variation appears only as the spread across the three per-seed values. No pooled-seed significance test or multiple-comparison correction was done.

## Validation pilot: adaptive mixture of B1 and B3 (exploratory)

See [mixture_feasibility.md](mixture_feasibility.md). This was run on validation only; no test evaluation was done.

On red wine, an observable gate that mixes the predictive distributions of B1 and B3 improved worst-deletion CRPS over the best feasible constant mixture in all three seeds, under adaptive attacks recomputed against the full mixture, while keeping benign and uniform-deletion CRPS within 2% of B1:
- Gmask: −0.021 to −0.029;
- Gcontext: −0.035 to −0.053 (seed 1 narrowly exceeds the benign allowance on the reporting streams).

These figures carry validation-selection optimism and come from gates trained without cross-fitting. A frozen follow-up on fresh data is proposed in that document; no contribution is claimed.

## Audit reconciliation and frozen white-wine follow-up (2026-10-09)

**Red wine, post-hoc.** An independent audit, reproduced exactly here, showed that a directly optimized mask-only mixture matches record-dependent Gcontext on validation. The supported red-wine finding is therefore pattern-dependent mixing; see the reconciliation section in [mixture_feasibility.md](mixture_feasibility.md).

**White wine, frozen protocol, one test evaluation per seed.** See [whitewine_followup_results.md](whitewine_followup_results.md).
- Mask-only mixing improved worst-deletion CRPS over the selected constant by 0.060–0.088 in all seeds. However, its uniform-deletion ratio exceeded 1.02 on test in seeds 1 and 3, so the pre-declared primary answer is yes for seed 2 only.
- Gcontext (λ and epoch fixed in advance) gave no additional worst-deletion benefit, but met both allowances in all seeds, with lower uniform-deletion CRPS.

## Evidence that hidden truth does not reach the inference path
- **Code path.** All predictions go through `UVAEImputer.predict_target`/`sample`, which call `input_masking` (assigns 0 to hidden cells), then `model.get_prior`, `quantile_parameter` and `quantile_function`. The posterior encoder is called only in `base_loss` on training rows.
- **Tests** (`tests/test_uvae_inference_and_attacks.py`, all passing):
  - Setting hidden cells, including the target, to NaN or 1e3 leaves the knots and samples bit-identical.
  - Changing target truth leaves every candidate's predictive mean and variance bit-identical, so truth affects only which mask the attacker selects.
  - b = 0 reproduces the benign predictor exactly.
  - Brute-force per-candidate scoring matches the batched enumeration.
  - Final evaluation is unaffected by running a search beforehand.
  - Checkpoint reload reproduces predictions exactly.
  - All six arms update parameters, keep `requires_grad`, and produce finite losses.
- **Mining.** Masks are mined under `torch.no_grad`; the chosen mask is a detached boolean tensor; the training loss then uses fresh noise.
- **Splits.** Row-disjoint after removing exact duplicates; scalers are fitted on training rows only (tested).

## Recommendation: **revise** (do not proceed with P as it stands; do not claim a benefit)

*Updated after the red-wine comparison. The original recommendation below concerned the pilot base model.*
- **Synthetic:** on the learned-variance base model, P showed a small, seed-consistent gain on attack-selected inputs, including on identical masks, but no worst-case or uniform-deletion gain.
- **Red wine:** with the configuration frozen in advance, that gain did **not** replicate. P is indistinguishable from B2 and B3 under attack, on identical masks, and in the worst case.
- **Defensible claim:** confidence-targeted mining gave a small, attack-specific improvement on one synthetic benchmark that did not carry over to the real dataset tested.
- **Status: do not claim P as a contribution.** The robust finding is the tradeoff between adversarial mining (error, CRPS or confidence objective alike) and random-deletion training: large attacked and worst-case gains in exchange for benign and average-case accuracy.
- **Against B3.** P matches B3 (and B2) to within ±0.003 CRPS, with inconsistent sign. There is no evidence of an additional benefit, and the pilot shows *why*: with this U-VAE the confidence objective collapses to the error objective.
- **Before any further comparison of P:**
  1. Run the base-model ablation that targets the mechanism: a U-VAE whose prior variance depends on context (as appendix A.7 describes), labeled as a model change, with and without the numerical patch.
  2. Check on validation whether predictive SD then responds to deletion, using the SD-ratio and oracle-same-mask diagnostics.
  3. Only if it does, rerun B2/B3/P (and b = 2) on that base model.
- **If no stable base model represents the change in uncertainty correctly,** stop P as a standalone contribution. The defensible project result would then be the diagnosis (weak context sensitivity of U-VAE uncertainty; benign over-dispersion) and the tradeoff from error- and score-targeted adversarial training.
- **Attack strength.** Any future P-vs-B3 comparison needs attack search strong enough that the search-noise effect (up to 0.011 here) is well below the differences being compared.
