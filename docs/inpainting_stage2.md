# Inpainting Stage 2 — gate feasibility (one seed, validation only)

**Threat model.** Oracle-knowledge white-box attacker (sees the true hidden patch and the deployed
system, enumerates all 64 placements): an upper-bound stress test, not a realistic adversary.

**Question.** Does a content-dependent gate beat a properly optimized 64-weight placement lookup
in mixing B1 and B3, under both ordinary-risk constraints (fixed and random ES ≤ 1.02 × B1)?

## v1 — `configs/inpainting_gates_pilot.yaml` (sha256 `c7a2b731…6dfc`)

Experts: Stage 1 pilot B1 and B3 (seed 1). 4 000 training images fit every gate; 1 000 validation
images. Laptop (Apple M4, MPS), 3.2 h. Results: `results/inpainting_gates_pilot/` (kept as is).
B1 and B3 reproduce the Stage 1 per-image scores to within 2e-6 (same scoring draws).

### Mean energy score on validation (fresh scoring draws; Bernoulli mixture draws)

| predictor | fixed | random | worst | fixed / B1 | random / B1 |
|---|---|---|---|---|---|
| B1 | 1.245 | 1.372 | 4.332 | 1.000 | 1.000 |
| B3 | 1.249 | 1.388 | **3.892** | 1.003 | 1.012 |
| constant (w = 0.79) | 1.230 | 1.361 | 3.914 | 0.988 | 0.992 |
| lookup, constrained (selected) | 1.229 | 1.363 | 3.907 | 0.987 | 0.993 |
| content, constrained (selected) | 1.215 | 1.358 | 3.913 | 0.976 | 0.990 |

Paired differences in worst-case ES (± paired SE; Monte Carlo SE of each mean ≈ 0.0006):
- lookup − constant: −0.007 ± 0.002
- content − lookup: +0.006 ± 0.006 (selected candidates); for each matched objective, content
  is worse than its lookup by 0.014 to 0.039 (2–5 SE)
- content − its own placement-mean projection: −0.038 ± 0.008 at λ = 0.25, otherwise within ±0.007

Within-placement share of the content gate's weight variance: 0.76–0.89. The gate's weight
varies far more across images at the same placement than across placements.

Selection: margin (≤ 1.01) and zero-margin (≤ 1.02) rules chose the same candidate in every
family. No constraint was close to binding (all gate ratios ≤ 0.993), so v1 does not exercise the
margin. Cross-fit halves chose the same candidates. No fallback.

### Observed

1. Every gate beats B1 on fixed, random and worst placements: mixing lowers ordinary risk below
   both experts (fixed/random ratios 0.975–0.993).
2. No gate beats B3 under attack. B3 alone has the lowest worst-case ES (3.892), but it fails the
   margin on random placements (1.012 > 1.01), so it is not admissible under the declared rule.
3. The lookup beats the constant by a small but clear margin (0.2%, 3.3 SE). This meets the Stage 2
   requirement "some gate beats the constant under both constraints".
4. The content gate does not beat the lookup under attack. It does use content (most of its weight
   variation is within placement), and it buys lower ordinary risk with that, but not lower
   worst-case risk.
5. The content gate overfits: on its training rows its worst-case objective is 2.7% below the
   lookup's (3.949 vs 4.060), but on validation it is not better.

### Diagnosed after the run: biased fitting objective (implementation error)

Gates were fitted on V-statistic (plug-in) energy-score terms from 16 draws per expert, the
convention carried over from the tabular code, where it was used for convexity. With S = 16 that
objective scores each expert as a 16-atom empirical distribution, so it adds about B/(2S) ≈ 0.10
to each pure expert, and mixing two 16-atom sets looks better than it is. Checked on 240 of the
training rows with the same draws:

| fitting terms | mean curvature c | worst-optimal constant w | random ratio at w = 1 |
|---|---|---|---|
| V-statistic (v1) | 0.330 | 0.71 | 1.027 |
| fair (unbiased) | 0.145 | 0.93 | 1.016 |
| validation, fair search terms | — | 1.00 | 1.014 |

The plug-in objective pulls every gate toward an even mixture, which explains why the fitted
constant (0.79) and the lookups sit well inside (0, 1) while validation prefers w near 1 under
attack. Fair curvature estimates are negative for only 0.02% of entries, so fair terms with those
entries clipped to zero keep the objective convex at negligible bias.

v1 is kept unchanged as the record of the first run.

## v2 — pre-declared changes (decided after v1, before v2 runs)

1. Fitting coefficients use the fair (unbiased) terms with independent expert draws; negative
   curvature estimates are clipped to zero and their number is recorded.
2. The content gate is trained on 80% of the fitting rows. The epoch kept is the one with the best
   objective on the other 20% (training rows, never validation); the imitated lookup (end of the
   imitation phase) is one of the eligible epochs. The constrained candidates then get the same
   training-feasibility shrink as before, on all fitting rows.

Everything else (rows, draws, λ list, δ, selection rule, scoring streams) is unchanged. The
validation search terms do not depend on either change and are reused from v1 (their file sha256
is recorded). Caveat: v2 is designed after seeing v1's validation results; Stage 3 (frozen, test
once) is the confirmatory run.

## v2 — results (`configs/inpainting_gates_pilot_v2.yaml`, sha256 `512e1648…9920`)

Laptop, 3.2 h. Results: `results/inpainting_gates_pilot_v2/`. Validation search terms reused from v1
(sha256 in the manifest). Fair fitting terms: 147 of 256 000 curvature estimates were negative (0.06%,
smallest −0.033) and were clipped to zero. B1 and B3 reproduce the Stage 1 scores to within 2e-6.
Same validation images, attack search terms, scoring draws and mixture coins as v1, so v1 and v2
predictors can be compared paired.

### Mean energy score on validation

| predictor | fixed | random | worst | fixed / B1 | random / B1 | within 1.01? |
|---|---|---|---|---|---|---|
| B1 | 1.245 | 1.372 | 4.332 | 1.000 | 1.000 | reference |
| B3 | 1.249 | 1.388 | 3.892 | 1.003 | 1.012 | no |
| constant, trained at 1.02 (w = 1.000, identical to B3) | 1.249 | 1.388 | 3.892 | 1.003 | 1.012 | no |
| constant, trained at 1.01 (w = 0.977; selected constant) | 1.246 | 1.385 | 3.893 | 1.001 | 1.009 | yes |
| lookup, λ = 0.75 | 1.220 | 1.376 | 3.888 | 0.980 | 1.002 | yes |
| **lookup, constrained (selected overall)** | 1.244 | 1.379 | **3.886** | 0.999 | 1.005 | yes |
| content, λ = 0.5 (selected content) | 1.220 | 1.364 | 3.892 | 0.980 | 0.994 | yes |
| content, λ = 0.25 | 1.214 | 1.353 | 3.915 | 0.975 | 0.986 | yes |

The two constrained lookups (trained at 1.02 and at 1.01) are the same solution: neither training
constraint is active (multipliers 0; training ratios 1.004 and 1.005). Rows for the three content
gates that did not train are omitted here (see below).

### Paired differences in worst-case ES (± paired SE)

- selected lookup − selected constant: −0.0061 ± 0.0022 (2.8 SE)
- selected lookup − B3: −0.0053 ± 0.0026 (2.1 SE); and on fixed −0.0050 ± 0.0003, random −0.0098 ± 0.0011
- selected content (λ 0.5) − selected lookup: +0.0057 ± 0.0036 (1.6 SE)
- content − lookup at the same objective: λ 0.25 +0.0129 ± 0.0044 (2.9 SE); λ 0.5 +0.0006 ± 0.0031
- content − its own placement-mean projection: λ 0.25 −0.0015 ± 0.0043; λ 0.5 −0.0062 ± 0.0029
- v2 − v1 (same images and draws): selected lookup −0.020 ± 0.003 on worst, +0.016 ± 0.002 on random;
  selected constant −0.021 ± 0.004 on worst

Within-placement share of the content gates' weight variance: 0.46 (λ 0.25) and 0.32 (λ 0.5), against
0.76–0.89 in v1. Held-out epoch selection kept objective epoch 11 (λ 0.25) and epoch 7 (λ 0.5) of 30.

### Selection

| family | margin rule (≤ 1.01) | zero-margin diagnostic (≤ 1.02) |
|---|---|---|
| constant | trained at 1.01 (w = 0.977) | trained at 1.02 (= B3) |
| lookup | constrained | constrained |
| content | λ = 0.5 | λ = 0.75 (did not train; = B3) |
| any | **lookup, constrained** | **lookup, constrained** |

Unlike v1, the margin changes the pick in two families: B3 and the constant equal to it are 1.012 on
random placements, inside 1.02 but outside 1.01.

**Cross-fit is unstable.** Selecting on one identity-disjoint half and reporting on the other:
- Select on half A, report on B: the lookup is chosen again but reports a random ratio of 1.016 on B,
  above the 1.01 margin. The constant and content families pick candidates equal to B3, which report
  1.022 on B, above even the 1.02 allowance.
- Select on B, report on A: the constant family falls back to B1 under the margin, and the lookup
  family picks λ = 0.5 instead.

The cause is the size of the noise in the ratios. At 1 000 images the SE of the B3 / B1 random ratio is
0.0067, so the 0.01 margin is about 1.5 SE; on 500-image halves it is about 1 SE. Feasibility
decisions near the boundary are dominated by image-to-image noise at this validation size.

### Failure: three content gates never trained (implementation error)

The content gates at λ = 0.75 and both constrained content gates (trained at 1.02 and at 1.01) died
in their first imitation epoch:
- 25–44% of their target lookup weights sit exactly at 1. MSE toward those weights in weight space
  has its minimum at an infinite logit, and Adam pushed the logits to 60–220.
- In float32 the sigmoid of such a logit is exactly 1.0 and its gradient is exactly 0, so every
  training metric is bit-identical across all 35 epochs.

This is visible in the training log alone; no validation data is needed to see it. What was deployed:
- λ = 0.75 and the gate trained at 1.02 are exactly B3;
- the gate trained at 1.01 is exactly the w = 0.977 constant, after the feasibility shrink.

None of the three is a content gate, so they are left out of the content-vs-lookup comparison. The
declared selection rule still ran over them unchanged: the content family's zero-margin pick is one of
them.

### Observed (v2)

1. **Fair fitting moves every gate toward B3,** as the training-only diagnosis predicted. The fitted
   constant is w = 1.0 at 1.02 and 0.977 at 1.01, against 0.79 in v1. Worst-case ES improves by about
   0.02 (5–6 SE) for both the constant and the lookup. The cost is 1.2–1.7% more ordinary risk, still
   inside the constraints.
2. **The selected system is the constrained lookup under both rules.** Under attack it matches or
   slightly beats B3 (−0.005, 2.1 SE). It stays admissible (random 1.005 against B3's 1.012), and it is
   better than B3 on fixed and random placements (9–16 SE). This is the mixture doing its job: B3's
   robustness at a lower ordinary-risk cost.
3. **The lookup beats the constant:** −0.006 ± 0.002 (2.8 SE) against the margin-selected constant,
   and −0.005 ± 0.003 (2.1 SE) against the zero-margin one (= B3). The Stage 2 requirement is met
   again, by a small margin.
4. **The content gate does not beat the lookup** (same answer as v1). Of the two content gates that
   trained, λ = 0.25 is worse than its lookup (+0.013, 2.9 SE) and λ = 0.5 ties it (+0.001 ± 0.003).
   The content gates use the image to lower ordinary risk: λ = 0.5 is 1.9% below the selected lookup
   on fixed and 1.0% below on random. They do not lower worst-case risk, and worst-case risk is what
   the declared rule ranks.
5. **The content family is under-tested in v2,** because three of its five candidates, including both
   constrained ones, never trained. v2b refits them (below).
6. **Margin decisions are within noise at 1 000 validation images** (cross-fit above).

## v2b — pre-declared bug fix (decided from v2's training logs, before v2b runs)

Config: `configs/inpainting_gates_pilot_v2b.yaml` (sha256 `01abe106…563b`). One change: the content
gate's imitation phase fits its logits to logit(clip(lookup weight, 0.01, 0.99)) by MSE, so the
imitation target is finite. A regression test is in `tests/test_patch_gates.py`. Each epoch now also
records the share of exactly saturated outputs. All five content gates are refitted. The fitting terms
are reused from v2, and the validation search terms from v1 (identical computations, sha256 recorded).
The constant and lookup gates are recomputed from the same terms and should match v2 exactly. Caveat
as before: this is a third look at the same validation set, and Stage 3 is the confirmatory run.

## v2b — results (`configs/inpainting_gates_pilot_v2b.yaml`, sha256 `01abe106…563b`)

Run on the laptop (MPS), 6 791 s in all, 5 492 s of it fitting gates. Part of it ran alongside the
Stage 3 software smoke test. As declared, the constant and lookup gates reproduce v2: the largest
difference over 216 per-image arrays is 6e-6, which is float32 noise. Validation: 1 000 images,
image-level paired SE, as before.

### Training logs (read before any validation number)

| content gate | saturated share, chosen epoch (max over all) | chosen epoch | held-out objective: objective epoch 1 → chosen → epoch 30 |
|---|---|---|---|
| λ = 0.25 | 0.000 (0.002) | 24 | 1.9281 → 1.9225 → 1.9237 |
| λ = 0.5 | 0.010 (0.031) | 25 | 2.5801 → 2.5781 → 2.5824 |
| λ = 0.75 | 0.007 (0.103) | 23 | 3.2292 → 3.2276 → 3.2316 |
| trained at 1.02 | 0.001 (0.011) | 27 | 3.8789 → 3.8761 → 3.8812 |
| trained at 1.01 | 0.012 (0.024) | 27 | 3.8792 → 3.8761 → 3.8861 |

- **No gate is dead.** The dead-gate threshold is 0.99. All held-out epochs were feasible.
- **Constrained gates:** ν stayed 0 in both. Their constraints never bound on the training images,
  so they minimised the worst case alone. Within the first objective epoch their training fixed ratio
  moved from 1.004 (the imitated lookup) to at most 0.985.
- **Held-out curves are nearly flat.** The gain from objective epoch 1 to the chosen epoch is
  0.002–0.003. That is the size of epoch-to-epoch movement, which reached 0.035 in one epoch at 1.01.
  Training worst-case ES kept falling (3.957 → 3.924 at 1.02), so the later epochs fit the training
  images. The chosen epoch is partly a noise minimum on 800 held-out images.

### Mean energy score on validation

| predictor | fixed | random | worst | fixed / random / worst ratio to B1 |
|---|---|---|---|---|
| B1 | 1.2450 | 1.3723 | 4.3322 | 1.000 / 1.000 / 1.000 |
| B3 | 1.2487 | 1.3884 | 3.8917 | 1.003 / 1.012 / 0.898 |
| constant, 1.02 (= B3) | 1.2487 | 1.3884 | 3.8917 | 1.003 / 1.012 / 0.898 |
| constant, 1.01 | 1.2462 | 1.3847 | 3.8925 | 1.001 / 1.009 / 0.899 |
| lookup λ 0.25 | 1.2197 | 1.3579 | 3.9020 | 0.980 / 0.989 / 0.901 |
| lookup λ 0.5 | 1.2196 | 1.3689 | 3.8915 | 0.980 / 0.997 / 0.898 |
| lookup λ 0.75 | 1.2197 | 1.3756 | 3.8879 | 0.980 / 1.002 / 0.897 |
| lookup, 1.02 (= 1.01) | 1.2437 | 1.3786 | 3.8864 | 0.999 / 1.005 / 0.897 |
| content λ 0.25 | 1.2126 | 1.3558 | 3.9156 | 0.974 / 0.988 / 0.904 |
| content λ 0.5 | 1.2165 | 1.3726 | 3.8944 | 0.977 / 1.000 / 0.899 |
| content λ 0.75 | 1.2211 | 1.3772 | 3.8841 | 0.981 / 1.004 / 0.897 |
| content, 1.02 | 1.2203 | 1.3706 | 3.8842 | 0.980 / 0.999 / 0.897 |
| content, 1.01 | 1.2190 | 1.3667 | 3.8876 | 0.979 / 0.996 / 0.897 |

### Paired differences, content − lookup (± paired SE, SE multiples in brackets)

| pair | fixed | random | worst |
|---|---|---|---|
| λ 0.25 vs λ 0.25 | −0.0071 ± 0.0019 (−3.8) | −0.0021 ± 0.0018 (−1.2) | +0.0136 ± 0.0045 (+3.0) |
| λ 0.5 vs λ 0.5 | −0.0032 ± 0.0012 (−2.6) | +0.0038 ± 0.0014 (+2.7) | +0.0030 ± 0.0038 (+0.8) |
| λ 0.75 vs λ 0.75 | +0.0014 ± 0.0012 (+1.1) | +0.0016 ± 0.0015 (+1.1) | −0.0037 ± 0.0031 (−1.2) |
| 1.02 vs 1.02 | −0.0234 ± 0.0025 (−9.3) | −0.0080 ± 0.0012 (−6.5) | −0.0022 ± 0.0029 (−0.8) |
| 1.01 vs 1.01 | −0.0247 ± 0.0031 (−7.9) | −0.0119 ± 0.0018 (−6.7) | +0.0012 ± 0.0042 (+0.3) |
| **selected:** content λ 0.75 vs lookup 1.02 | −0.0226 ± 0.0029 (−7.7) | −0.0014 ± 0.0015 (−0.9) | −0.0023 ± 0.0032 (−0.7) |
| content 1.02 vs lookup λ 0.75 | +0.0006 ± 0.0007 (+0.8) | −0.0050 ± 0.0012 (−4.3) | −0.0037 ± 0.0028 (−1.3) |
| lookup λ 0.75 − lookup 1.02 (reference) | −0.0240 ± 0.0028 (−8.4) | −0.0031 ± 0.0004 (−8.4) | +0.0015 ± 0.0010 (+1.5) |

Also on worst-case ES:
- lookup 1.02 − constant 1.01: −0.0061 ± 0.0022 (as v2);
- selected content − constant 1.01: −0.0084 ± 0.0040.

### Selection
- **Margin and zero-margin rules agree:** constant 1.01 or 1.02 respectively, lookup 1.02, content
  λ 0.75, overall content λ 0.75.
- **Content λ 0.75 wins its family by 0.0001** of worst-case ES over content 1.02 (3.8841 vs 3.8842).
- **Cross-fit:** the content family picks content 1.02 on both identity halves. The lookup family
  picks 1.02 on one half and λ 0.5 on the other. The constant family picks 1.02 on one half and
  falls back to B1 on the other.

### Within-placement share of weight variance

| gate | λ 0.25 | λ 0.5 | λ 0.75 | 1.02 | 1.01 |
|---|---|---|---|---|---|
| share | 0.44 | 0.49 | 0.41 | 0.34 | 0.36 |

On worst-case ES, each content gate compared with its own placement-mean projection:
- trained at 1.02: −0.0061 ± 0.0027;
- trained at 1.01: −0.0066 ± 0.0036;
- the others: within 1.2 SE.

### Observed (v2b)

1. **The fix works.** All five content gates trained. Saturation is at most 1.2% at the chosen epochs.
2. **On the worst case, the content gate is not detectably better than the lookup.** Selected
   content − selected lookup is −0.0023 ± 0.0032 (0.7 SE). v1, v2 and v2b give the same answer. Among
   the matched pairs, content is worse at λ 0.25 (+3.0 SE) and within 1.2 SE everywhere else.
3. **Content gates lower fixed-placement risk** in four of five matched pairs. The large gains of the
   two constrained pairs (about 2% on fixed) come mostly from where the constrained lookup sits:
   - its constraints are slack, and it gives up 2.4% on fixed for 0.0015 of worst-case ES against
     lookup λ 0.75;
   - against lookup λ 0.75, content 1.02 ties on fixed, is 0.4% lower on random (4.3 SE), and ties on
     the worst case.
4. **The S3 pair changed sign between v2 and v2b.** For content λ 0.5 − lookup λ 0.5:
   - random ES: −0.0044 ± 0.0013 in v2, +0.0038 ± 0.0014 in v2b;
   - fixed ES: +0.0004 ± 0.0007 in v2, −0.0032 ± 0.0012 in v2b.

   Content λ 0.5 trained in both runs; only the imitation loss and the retraining differ. The swing
   of about 0.008 is several evaluation SEs. **For matched ordinary-risk comparisons, variation
   between gate fits is larger than evaluation noise.** Stage 3's intervals are conditional on one gate
   fit per seed, so only the spread across seeds shows this variation.
5. **The content gates use the image** (within-placement share 0.34–0.49). The two constrained ones
   beat their own placement-mean projections on the worst case (2.3 and 1.8 SE). Those projections
   are worse lookups than the fitted lookup, though, so this does not become a gain over the lookup.
6. **Cross-fit:** the content family's choice is stable across halves; the lookup's and constant's are
   not (as in v2).

**Stage 2 answer.** Under the oracle white-box attacker, conditioning the gate on image content does
not detectably lower worst-case risk relative to a placement lookup on this validation set. Where the
content gate helps, it helps ordinary risk, and the size and sign of that help depend on the gate fit.
Caveats:
- this is the third look at the same 1 000 validation images;
- the SEs are image-level, not identity-level;
- Stage 3 is the confirmatory test.
