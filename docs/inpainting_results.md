# Inpainting Stage 3 results: three seeds, test once (2026-11-13)

**Threat model.** The attacker is an oracle-knowledge white-box adversary. It sees the deployed system and
the whole image, including the true hidden patch, and tries all 64 placements of the 8×8 patch. This is an
upper-bound stress test, not a model of a realistic adversary.

**Status of each result.**
- **Seeds 1 and 2:** confirmatory. Run exactly as frozen in `docs/inpainting_protocol.md`, with test
  evaluated once.
- **Seed 3:** its arm results (S4, and the B3 − B1 rows of S5) are confirmatory. Its gate results are
  labelled **Amendment 1** and are non-confirmatory, as the protocol requires. These are the constrained
  lookups, the content gates, the selection, and every comparison involving a gate.

All numbers come from `results/inpainting_full/seed{1,2,3}/test_results.json`. The cross-seed tables are in
`results/inpainting_full/summary/tables.md` and the figures in `results/inpainting_full/summary/figures/`.

## What was run

| item | value |
|---|---|
| Data | CelebA aligned, centre-cropped and resized to 64×64. Per seed, four identity-disjoint subsets: 20 000 expert-training images, 4 000 gate-fitting images (identities held out of expert training), 4 000 validation images and 4 000 test images (1 621–1 629 test identities) |
| Model | VAEAC (upstream `tigvarts/vaeac` at `80110ba5…`, vendored unmodified, hashed runtime patches) |
| Arms | W (20-epoch warm-up), then B0 (base loss only), B1 (random-placement robust term), B2 (J_error-mined) and B3 (J_score-mined), 5 epochs each from the same checkpoint and optimizer state. Robust term 1.0 × ES/√192; 8 of 64 placements mined per step |
| Gates (mixtures of B1 and B3) | constant (one weight); lookup (one weight per placement, 64 weights); content (a small CNN that reads the masked image). Five candidates each: λ ∈ {0.25, 0.5, 0.75} and training-constrained at 1.02 and 1.01 (two for the constant) |
| Selection | on validation: fixed and random ES ≤ 1.01 × B1 (allowance 1.02 minus margin 0.01), then the lowest worst-case ES |
| Scoring | fair energy score (ES) over the 192 hidden values, 200 draws, plus a second 200-draw pass for Monte Carlo error. Attack search: 16 draws, all 64 placements, recomputed against every deployed predictor |
| Uncertainty | paired 95% percentile bootstrap, 2 000 resamples, resampling identities. Conditional on the trained models; training-seed variation is not included. Seeds are not pooled |
| Hardware | one NVIDIA L40S per seed; TF32 off (full float32) |
| Wall time per seed (GPU) | experts 85–90 min, gates 27 min (seed 3: 49 min, including the fallback solver), selection 22–24 min, test 90–96 min. About 3.8–4.1 h per seed and 12.0 h in total, including seed 3's failed first gate attempt (12 min) |

**Order of events (server clock, EST).**
- **2026-11-08:**
  - 05:36: Stage 3 started under the original freeze (`c7d4a35c…`).
  - 07:55: seed 1's selection frozen.
  - 10:10: seed 2's selection frozen.
  - 11:46: seed 3's gate stage stopped on a solver certificate failure.
- **2026-11-12:**
  - Amendment 1 frozen (`e8e94a44…`).
  - 09:00: seed 3's selection frozen.
  - 09:01: first test stage started. Seed 1 was tested first, then seed 2 and seed 3; test was evaluated
    once per seed.

### Deviations from the frozen protocol
1. **Amendment 1 (lookup-solver fallback).** On seed 3, both training-constrained lookups failed their
   optimality certificate. The cause was an implementation error that only shows when both training
   constraints bind. The amendment added a fallback solver that runs only when the original path fails.
   - The certificate tolerance was unchanged.
   - Seed 3's gate results carry the Amendment 1 label.
   - Full account: the "Amendment 1" section of the protocol.
2. **Card used on 2026-11-12 (scheduling, no effect on results).** The amendment text says the run
   continues "on the same single L40S". Card 0 was occupied by another user, so the run used card 2 of the
   same server, also an NVIDIA L40S. This was done with Zahra's approval.
   - Each seed's test stage ran on one card, and its `device.json` records `cuda`, `NVIDIA L40S`.
   - Seeds 1 and 2's experts, gates and selections ran on card 0 on 2026-11-08. Their test stages and all
     of seed 3's remaining stages ran on card 2.
   - The runner checks one device type per seed. It does not check which card.

Nothing else was changed. No threshold, candidate or setting was adjusted after any validation or test
quantity was seen.

### Verification
`scripts/verify_inpainting_stage3.py` re-derives the recorded results from the cached arrays on the laptop
(CPU only) and compares them with the run's records. **122 checks, 0 failures.** The report and the
checksums of all 151 result files are in `results/inpainting_full/summary/verification.json`. The script
checks the following:
- **Provenance:**
  - the freeze chain;
  - TF32 off in every manifest, one device per seed;
  - each selection made under the expected freeze, with the 17 files hashed at selection unchanged;
  - every selection frozen before the first test stage started.
- **Data:** subsets recomputed from the identity file match the frozen hashes; the four subsets are
  identity-disjoint.
- **Gates:**
  - training risks recomputed from the fitting terms for every lookup and constant;
  - certificates within tolerance;
  - no saturated content gate.
- **Selection:** re-derived from the validation arrays with the declared rule; it matches the frozen choices
  in all seeds, for the margin and zero-margin rules.
- **Test:**
  - deployed weights equal the frozen ones;
  - every worst placement re-derived as the argmax over all 64 placements, for 19 predictors per seed;
  - all arrays finite;
  - ES tables, ratios and every YES/NO answer recomputed;
  - every reported interval reproduced exactly from the arrays, and within 0.26 bootstrap SD by an
    independently written bootstrap;
  - the Monte Carlo rule holds for all 73 comparisons per seed;
  - gate-path and arm-path scoring agree to 3.8e-6.

A CPU recomputation of B1's worst-case scores for five test images (`scripts/figure_inpainting_examples.py`)
matches the stored GPU scores to 2.9e-6.

## Main tables

ES is the mean fair energy score over the 192 hidden values; lower is better. Ratios are to B1 on the same
images and placements. Intervals are 95%.

### Selections (validation)

| seed | constant | lookup | content | any family |
|---|---|---|---|---|
| 1 | con1.01 | con1.02 | λ0.5 | lookup con1.02 |
| 2 | **B1 (fallback: no constant was feasible)** | con1.02 | λ0.75 | content λ0.75 |
| 3 (Amendment 1) | con1.01 | con1.01 | con1.01 | content con1.01 |

### Primary: selected content gate − selected lookup, worst-case ES (test)

YES requires the interval entirely below 0 and both of the content gate's test ratios ≤ 1.02.

| seed | content − lookup [95% CI] | content fixed / random ratio | answer |
|---|---|---|---|
| 1 | +0.0013 [−0.0003, +0.0028] | 0.972 / 0.987 | **NO** |
| 2 | −0.0027 [−0.0049, −0.0005] | 0.995 / 1.005 | **YES** |
| 3 (Amendment 1) | −0.0205 [−0.0268, −0.0143] | 0.990 / 1.009 | **YES** (non-confirmatory) |

For scale, B3 − B1 under the same attack is −0.37 to −0.47 (S4). The content gate's gain over the lookup is
under 1% of that in seeds 1–2 and about 4.5% in seed 3.

### S1: selected lookup − selected constant, worst-case ES

| seed | lookup − constant [95% CI] | lookup fixed / random ratio | answer |
|---|---|---|---|
| 1 | −0.0150 [−0.0183, −0.0116] | 0.983 / 0.990 | **YES** |
| 2 | −0.4738 [−0.4982, −0.4490] (constant fell back to B1) | 1.005 / 1.005 | **YES** |
| 3 (Amendment 1) | −0.2280 [−0.2416, −0.2126] | 1.010 / 1.010 | **YES** |

### S2: ordinary-risk ratios of the selected predictors on test (allowance 1.02)

All 12 selections made with the margin rule (4 families × 3 seeds) have test fixed and random ratios
≤ 1.02. The largest is seed 3's lookup at 1.0102 on random.

The zero-margin rule is a diagnostic only, never used to choose. One of its 12 choices exceeds the
allowance on test: seed 3's lookup con1.02, at 1.0197 fixed and **1.0207** random (95% CI 1.0149–1.0265).
Its other choices stay within 1.02, the closest being 1.0197. Full table: `summary/tables.md`.

### S3: content λ0.5 − lookup λ0.5 (ordinary risk at a matched objective)

The hypothesis (random-ES interval below 0) **fails in all three seeds**. On random placements the content
gate is *worse*:

| seed | random ES | worst-case ES (margin ≈ 0.020) | fixed ES | answer |
|---|---|---|---|---|
| 1 | +0.0024 [+0.0017, +0.0030] | −0.0024 [−0.0038, −0.0010] | −0.0083 [−0.0098, −0.0069] | **NO** |
| 2 | +0.0011 [+0.0000, +0.0022] | −0.0031 [−0.0059, −0.0001] | −0.0040 [−0.0057, −0.0023] | **NO** |
| 3 (Amendment 1) | +0.0043 [+0.0019, +0.0066] | −0.0203 [−0.0276, −0.0137] | −0.0080 [−0.0110, −0.0051] | **NO** |

This is the answer the pilot note in the protocol expected after Stage 2 v2b.

### S4: the arms (each attacked by its own exhaustive search; confirmatory in all seeds)

| seed | arm | fixed | random | worst | worst / random |
|---|---|---|---|---|---|
| 1 | B1 | 1.195 | 1.337 | 4.291 | 3.21 |
| 1 | B3 | 1.231 | 1.336 | 3.920 | 2.93 |
| 2 | B1 | 1.180 | 1.289 | 4.375 | 3.39 |
| 2 | B3 | 1.210 | 1.302 | 3.907 | 3.00 |
| 3 | B1 | 1.247 | 1.384 | 4.440 | 3.21 |
| 3 | B3 | 1.390 | 1.466 | 3.981 | 2.72 |

| seed | B3 − B1 fixed | B3 − B1 random | B3 − B1 worst | B2 − B1 worst | B3 − B2 worst |
|---|---|---|---|---|---|
| 1 | +0.036 [+0.027, +0.045] | −0.001 [−0.010, +0.007] | −0.371 [−0.392, −0.350] | −0.361 [−0.381, −0.339] | −0.010 [−0.020, −0.001] |
| 2 | +0.030 [+0.025, +0.035] | +0.013 [+0.005, +0.021] | −0.468 [−0.494, −0.442] | −0.463 [−0.487, −0.439] | −0.005 [−0.016, +0.006] |
| 3 | +0.143 [+0.135, +0.151] | +0.082 [+0.072, +0.091] | −0.458 [−0.483, −0.432] | −0.487 [−0.512, −0.460] | +0.028 [+0.017, +0.039] |

- **Worst case vs random.** A strategically placed patch costs about 3× a random one, for every arm. The
  corner and border cells take most of the worst placements (`figures/attack_maps.png`).
- **Surrogate agreement.** J_score and J_error pick the same worst placement for 88–94% of images.
- **Mining.** Measured on seed 1 (256 images), the trainer's 8-of-64 subsample finds the reference worst
  placement for only 9.8% of images. Its mean relative regret is 34%.
- **B3's ordinary cost varies across seeds:** +3.0% / −0.1% (fixed / random) in seed 1, +2.5% / +1.0% in
  seed 2, and **+11.5% / +5.9% in seed 3**. In seed 3, B3's 90% intervals are also much wider on the
  fixed placement (0.58 vs 0.44 for B1).

### S5: transfer attack (B0's worst placements, applied to every predictor)

| seed | B3 − B1 | lookup − constant | primary pair | S3 pair |
|---|---|---|---|---|
| 1 | −0.394 [−0.416, −0.372] | −0.035 [−0.038, −0.032] | +0.0038 [+0.0023, +0.0053] | −0.0040 [−0.0055, −0.0026] |
| 2 | −0.532 [−0.559, −0.503] | −0.521 [−0.548, −0.494] | −0.0004 [−0.0024, +0.0015] | +0.0004 [−0.0023, +0.0031] |
| 3 | −0.412 [−0.436, −0.387] | −0.210 [−0.222, −0.198] | −0.0284 [−0.0338, −0.0232] | −0.0324 [−0.0388, −0.0266] |

Seed 3's gate columns are Amendment 1.

### Diagnostics (reported, not tested)

**Every content gate − its matching lookup, worst-case ES** (`figures/content_minus_lookup.png`):

| seed | λ0.25 | λ0.5 | λ0.75 | con1.02 | con1.01 |
|---|---|---|---|---|---|
| 1 | −0.0017 [−0.0044, +0.0010] | −0.0024 [−0.0038, −0.0010] | +0.0003 [−0.0000, +0.0006] | +0.0042 [+0.0015, +0.0072] | +0.0004 [+0.0001, +0.0007] |
| 2 | −0.0006 [−0.0027, +0.0015] | −0.0031 [−0.0059, −0.0001] | −0.0035 [−0.0056, −0.0013] | −0.0009 [−0.0023, +0.0005] | −0.0008 [−0.0023, +0.0007] |
| 3 (Amendment 1) | −0.0179 [−0.0249, −0.0109] | −0.0203 [−0.0276, −0.0137] | −0.0254 [−0.0318, −0.0192] | −0.0210 [−0.0272, −0.0152] | −0.0205 [−0.0268, −0.0143] |

- **How much each content gate reads the image** (within-placement share of the weight variance, on test):
  - seed 1: 0.00–0.47. The λ0.75 and con1.01 gates collapsed to a pure lookup (share 0.000), so their
    rows above are about 0 by construction.
  - seed 2: 0.15–0.32.
  - seed 3: 0.33–0.52.
- **Content gate − its own placement-mean projection, worst-case ES.** This isolates the part of the gate
  that reads the image:
  - seed 1: −0.002 to +0.002;
  - seed 2: −0.002 to −0.003;
  - seed 3: −0.023 to −0.041.
- **Seed 3's constrained lookups have active constraint multipliers**, ν = (0.012, 0.282) at 1.02 and
  (0.018, 0.638) at 1.01. Seeds 1 and 2's are 0.
- **Every content gate's saturated share is ≤ 1.3%**; no gate failed.

### Post hoc (not declared in the protocol; descriptive)

These comparisons were computed after seeing the results, with the same bootstrap.

**Selected lookup − B3:**

| seed | fixed | random | worst | transfer |
|---|---|---|---|---|
| 1 | −0.056 [−0.060, −0.052] | −0.012 [−0.013, −0.010] | −0.004 [−0.007, −0.001] | +0.005 [+0.002, +0.008] |
| 2 | −0.024 [−0.026, −0.023] | −0.006 [−0.007, −0.005] | −0.006 [−0.009, −0.003] | +0.011 [+0.009, +0.013] |
| 3 (Amendment 1) | −0.131 [−0.137, −0.125] | −0.068 [−0.071, −0.064] | +0.002 [−0.007, +0.012] | +0.028 [+0.020, +0.037] |

**Selected content gate − B3 in seed 3 (Amendment 1):** worst −0.018 [−0.027, −0.010], transfer −0.000
[−0.009, +0.008].

## Figures
- `figures/tradeoff.png`: worst-case ES against ordinary cost, both relative to B1, for every candidate
  and both experts, per seed.
- `figures/content_minus_lookup.png`: the primary pair and every matched content − lookup pair under
  attack, per seed, with B3's ordinary cost in each panel title.
- `figures/attack_maps.png`: where the attacker hides the patch, for B1, B3 and the selected lookup and
  content gate.
- `figures/lookup_weights.png`: the selected lookup's 64 weights, per seed.
- `figures/examples_seed1.png`: five random test images (seed 1). Each shows the patch the attacker picks
  against B1, and both experts' mean completion and one draw there.

## Findings

### Observed
1. **A strategically placed patch is about three times as damaging as a random one**, in every arm and
   seed (worst / random ES 2.7–3.4). The attacker mostly picks the corners and borders.
2. **Robust training helps a lot under attack (S4).**
   - B3 cuts worst-case ES by 8.6–10.7% against B1 (−0.37 to −0.47), and B2 by a similar amount.
   - This also holds under the transfer attack (−0.39 to −0.53).
   - Its cost on ordinary placements varies across seeds: from about 0% (seed 1, random) to +11.5%
     (seed 3, fixed).
3. **Mixing B1 and B3 per placement keeps B3's robustness without B3's ordinary cost (S1, S2, post hoc).**
   - In every seed, the selected lookup beats the selected constant under attack (S1 YES in all seeds).
   - Its ordinary-risk ratios to B1 stay ≤ 1.0102.
   - Post hoc, its worst-case ES is equal to or slightly below B3's own, at 0.004–0.006 lower in
     seeds 1–2 and level in seed 3, while it is clearly better than B3 on fixed and random placements.
   - Under the transfer attack, B3 alone keeps a small edge over the lookup (+0.005 to +0.028).
4. **The constant mixture is much weaker when B3 is costly.**
   - In seed 2, no constant met the validation limit, so the constant family fell back to B1.
   - In seed 3, the selected constant reaches only half of the lookup's worst-case gain (−5.1% vs −10.3%).
5. **The margin did what it was meant to (S2).**
   - All 12 margin-rule selections stayed within the 1.02 allowance on test.
   - The one choice made at the validation boundary without a margin went over (seed 3 zero-margin
     lookup, random 1.0207). The same drift happened on white wine, where no margin was used.
6. **Content gate vs lookup under attack (primary): NO in seed 1, a small YES in seed 2 (−0.0027), and a
   clear YES in seed 3 (−0.0205, Amendment 1).**
   - Across all five matched candidate pairs, the difference is small and of mixed sign in seeds 1–2
     (−0.0035 to +0.0042).
   - In seed 3 it is −0.018 to −0.025 in every pair.
   - In seed 3 the gain comes from the part of the gate that reads the image: the gate beats its own
     placement-mean projection by 0.023–0.041.
7. **Content gates do not lower ordinary risk at a matched objective (S3: NO in all seeds).** On random
   placements they are slightly worse (+0.001 to +0.004). On the fixed centre placement they are better
   (−0.004 to −0.008).
8. **Some content gates do not use the image at all.** Two of seed 1's five content gates converged to a
   pure lookup (within-placement share 0.000).

### Interpretation (hypotheses, not tested)
- **Reading the image may help mainly when the robust expert is costly.** Seed 3 is the only seed where
  B3's ordinary cost is large (+11.5% / +5.9%). It is also the only seed where the training constraints
  bind (non-zero multipliers). It is also the only seed where the lookup can give B3 only a moderate weight:
  its mean weight on B3 over random placements is 0.64, against 0.87 and 0.94 in seeds 1–2
  (`figures/lookup_weights.png`). When the lookup can already lean on B3 almost everywhere, a per-image
  decision has little left to gain.
  - This pattern was noticed after seeing the test results, in three seeds, one of them amended. It is a
    hypothesis for a new pre-registered test, not a finding.
  - Seed 3's λ-candidate lookups were certified by the original solver path; the fallback was not needed
    for them. Their matched content − lookup gaps (−0.018 to −0.025) are as large as those of the
    constrained candidates. So the size of the effect does not seem to depend on the new solver code,
    though the label stays.
- **Why B3 is so costly in seed 3 is not known.** Its intervals are much wider there than B1's (fixed
  width 0.58 vs 0.44, coverage 0.96 against a nominal 0.90). One possible explanation is that the mined
  term pushed B3 toward over-dispersion in this seed. It was not tested.
- **The tabular findings on white wine repeat on images.** Mask-dependent mixing recovers B3's
  worst-case robustness at close to B1's ordinary cost, and a content-dependent gate adds no consistent
  worst-case gain on top.

### Caveats
- **Attacker.** The attacker is an oracle with full knowledge, which gives an upper bound on harm. The
  transfer attack (S5) relaxes only the "knows the deployed system" part.
- **Scope.**
  - One dataset at 64×64 and one backbone (VAEAC); one patch of fixed size on an 8×8 grid.
  - Three training seeds. The intervals are conditional on each seed's trained models and do not include
    training variation.
- **Weak mining.** B2 and B3 are trained against a much weaker attacker than the one used for evaluation
  (8 of 64 placements, 9.8% agreement with the reference worst placement). B3 − B2 is small and changes
  sign across seeds.
- **Seed 3's labels.** Seed 3's gate results are non-confirmatory (Amendment 1). The primary answer stands
  at one confirmatory NO and one confirmatory YES, plus one amended YES.
- **No multiplicity correction.** The secondary questions are uncorrected, as declared; the diagnostics
  and post-hoc rows are not tests.
- **Effect size.** The confirmatory content-gate gain in seed 2 is small: 0.0027 ES, about 0.07% of the
  worst-case score.

## Recommendation
- **Defensible claims:**
  - Under an oracle patch attacker on CelebA 64×64, mining-based robust training cuts worst-case energy
    score by about 9–11%.
  - A per-placement mixture of a standard and a robust VAEAC keeps that gain at an ordinary-risk cost of
    at most about 1%. A fixed-weight mixture does not.
  - This replicates the tabular result on images.
- **Not supported:** a consistent worst-case benefit from conditioning the gate on image content. Report the
  primary as mixed (NO, small YES, amended YES), not as a success.
- **Next step, if pursued:** a new pre-registered test on new seeds of the hypothesis above, that the
  content gate beats the lookup when the robust expert is costly (protocol:
  `docs/inpainting_stage3b_protocol.md`). Stage 3 stays as reported.

## Reproduce
```bash
# verify the recorded results against the cached arrays (CPU, a few minutes)
python scripts/verify_inpainting_stage3.py
# tables and figures
python scripts/summarize_inpainting_stage3.py
python scripts/figure_inpainting_examples.py --seed 1 --n 5
# the run itself (GPU; refuses to run if any frozen file changed or a result exists)
python scripts/run_inpainting_stage3.py configs/inpainting_full.yaml --frozen configs/inpainting_full.amend1.frozen.json --seed S --stage experts|gates|select|test
```
The verified review archive (fresh directory, checksums, full test suite, replay of one seed's test
evaluation) is still to be built.
