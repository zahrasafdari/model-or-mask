# Stage 3 protocol: adversarially masked inpainting, three seeds, test once

> **FROZEN (2026-11-08).** Written after Stages 1 and 2 (validation only, seed 1) and frozen before any
> Stage 3 model exists, with the test split of every seed untouched. All decisions below were approved
> by Zahra; the hashes are in `configs/inpainting_full.frozen.json`. From now on, any change is a dated
> amendment, and results it affects are labelled non-confirmatory.
>
> **Amendment 1 (2026-11-12):** lookup-solver fallback after seed 3's solver failure. See the end of this
> file. Hashes: `configs/inpainting_full.amend1.frozen.json`.

**Threat model (stated in every write-up).** The attacker is an oracle-knowledge white-box adversary:
it sees the deployed system and the whole image, including the true hidden patch, and enumerates all
64 placements. This is an upper-bound stress test, not a model of a realistic adversary.

## Decisions (settled before freezing)

**Approved by Zahra on 2026-11-08 (before any Stage 3 model exists):**
- D1 and D2: the Stage 1 budget (20 000 images, 20 + 5 epochs, n_cand = 8).
- D3: 4 000 validation and 4 000 test images.
- D4: gates fitted on held-out identities.
- D5: transfer attack included as secondary.
- D6: S3 included, with a 0.5% non-inferiority margin.
- D7: laptop, and the GPU only after an explicit go. Go given on 2026-11-08 after the GPU benchmark
  (see "Compute"): all three seeds run one after another on one L40S.

| # | decision | proposed default | why |
|---|---|---|---|
| D1 | Training budget: images, warm-up epochs, arm epochs | as Stage 1 (20 000 images, 20 + 5 epochs) unless a GPU warm-up check is approved | Stage 1's warm-up had not converged. A longer warm-up needs either GPU time or about 2.4 h of laptop time per extra 40 epochs for the check. |
| D2 | Mining candidates per step (`n_cand`) | 8, as Stage 1 | 8 of 64 finds the evaluation attacker's placement only 11% of the time. 16 or 32 would roughly double or quadruple B2/B3 mining cost. |
| D3 | Validation and test sizes per seed | 4 000 and 4 000 images | At 1 000 images the 0.01 margin is about 1.5 SE of a ratio and cross-fit halves disagreed (Stage 2 v2). At 4 000 it is about 3 SE. |
| D4 | Gate-fitting images | 4 000 images from identities held out of expert training (within the train split) | In Stage 2 the gates were fitted on images the experts were trained on. This was a known deferred item from the white-wine protocol. |
| D5 | Secondary transfer attack | include, clearly labelled secondary | Tests the "knows our exact model" half of the oracle. It goes beyond the spec's threat model, so it is only added with your approval. |
| D6 | Secondary hypothesis on ordinary risk | include, one pre-specified pair (λ = 0.5) | Content gates lowered ordinary risk, not worst-case risk, on white wine and in Stage 2 v2. Declaring it now makes Stage 3 a real test of it. v2b reversed the λ 0.5 pair on random ES: see the pilot note under S3. |
| D7 | Compute | GPU only after your go; laptop fallback is about 21 h per seed (about 2.6 days for three) at the D1 default | See "Compute". |

## Data
- **Images:** CelebA aligned, CenterCrop(128), resized to 64×64, pixels in [−1, 1]. Cache SHA-256
  recorded in every manifest.
- **Splits:** per seed s ∈ {1, 2, 3}, a 60/20/20 identity split (`image_data.identity_split(identities,
  s)`): about 121k / 40k / 40k images and 6 106 / 2 035 / 2 036 identities. Zero identity overlap is
  asserted at every start.
- **Expert-training images (D1, D4):** the seed's train identities are split 80/20 by a dedicated
  stream. The experts train on images from the 80% part; the gates are fitted on 4 000 images from
  the 20% part. Identity-disjoint by construction, asserted.
- **Validation (D3):** 4 000 images from the seed's validation split, used for every selection.
- **Test (D3):** 4 000 images from the seed's test split, used once per seed.
- Cross-seed models are never used together. Seed 2's train identities include 1 233 of seed 1's test
  identities.

## Masks and regimes
- 8×8 grid of 8×8 patches; one patch hidden, 192 hidden dimensions. Every mask is legal by assertion.
- **fixed:** the centre placement (27).
- **random:** one placement per image from stream 5000 + s, identical for every predictor.
- **worst (primary attack):** per image, the argmax of the J_score search over all 64 placements,
  recomputed against each deployed predictor (gate re-evaluated at every placement).
- **worst, J_error:** reported for the arms, as in Stage 1.
- **transfer (D5, secondary):** the placement chosen by the J_score search against B0 of the same seed
  (the standard VAEAC with no robust term), applied unchanged to every predictor. The attacker still
  knows the hidden patch but not the deployed system. B0 shares the training images and warm-up with
  the experts, so this is a strong transfer attacker, not a weak one.

## Scoring and draw counts
- **Primary score:** fair energy score over the 192 hidden dimensions (full S×S distances). Raw value
  and value / √192 are both reported.
- **Draw counts:**

  | use | draws | stream |
  |---|---|---|
  | attack search (CRN across the 64 placements) | S = 16 | 3000 + s |
  | scoring | S = 200 | 4000 + s |
  | second scoring pass (Monte Carlo error) | S = 200 | 4100 + s |
  | gate-fitting terms (independent per expert) | S = 16 | 9000 + s |
  | training ES term | S = 8 | 7000 + s |
  | mining | S = 8 | 6000 + s |

- **Mixture draws:** independent Bernoulli(w) per draw, with coins from stream 9100 + s keyed by
  (image, placement) and shared across predictors.
- **Secondary metrics:**
  - RMSE of the mean completion;
  - 90% pixel coverage and width;
  - PSNR, shown only next to the others;
  - LPIPS, reported but not interpreted (one patch moves it by about 0.002).
- **Monte Carlo rule:** for every reported paired difference, its Monte Carlo SE (from the two
  scoring passes) is reported. If it exceeds half the difference's sampling SE, the comparison is
  reported as not interpretable at this draw count.

## Experts (per seed)
- **Backbone:** VAEAC, upstream `tigvarts/vaeac` at `80110ba5…` (MIT). It is vendored unmodified, with
  hashed runtime patches; provenance is in every checkpoint and manifest.
- **Arms:** W (warm-up), then B0, B1, B2, B3 forked from the same checkpoint and optimizer state, with
  the same batches, stream draws and number of updates.
- **Robust term:** λ = 1.0 × ES / √192.
- **Budget:** batch 16; training budget D1; mining budget D2.
- **The final epoch is fixed in advance.** No early stopping, no checkpoint selection.

## Gates (per seed; fitted on the gate-fitting images only)
These are the Stage 2 v2b settings, unchanged:
- **Fitting terms:** fair (unbiased), S = 16, independent expert draws. Negative curvature estimates
  are clipped to 0 and counted.
- **Constant:** fine search, a 1e-4 grid plus the exact constraint roots, trained at allowances 1.02
  and 1.01. Labelled "fine search, not a certified optimum".
- **Lookup (64 weights):**
  - candidates: λ ∈ {0.25, 0.5, 0.75} plus training-constrained candidates at 1.02 and 1.01;
  - solver: smoothed L-BFGS-B with continuation and an augmented Lagrangian;
  - certified by a dual bound, with relative gap ≤ 1e-6 and training violation = 0 asserted.
- **Content gate:**
  - architecture: CNN (width 32, hidden 64) on the sanitized image plus the mask;
  - training: Adam, lr 1e-3, 32 images per batch;
  - initialization: 5 imitation epochs toward the matching lookup, in logit space against
    logit(clip(w, 0.01, 0.99));
  - then 30 objective epochs; constrained candidates use an augmented Lagrangian with ρ = 100;
  - epoch kept: the best on 20% of the gate-fitting images held out from gate training, with the end
    of imitation eligible;
  - constrained candidates get the training-feasibility shrink.
- **Failed gates:** if a gate fails (for example, a saturated share ≥ 0.99 at its kept epoch), the
  failure is reported. The gate stays in the candidate set unchanged; its settings are not adjusted.
- **Solver failures:** if a lookup solve fails its certificate, that seed's run stops and the failure
  is reported. Any change is an amendment. (This happened on seed 3; see Amendment 1.)

## Selection (validation only)
- **Rule:** per family (constant, lookup, content, and all together), keep the candidates whose
  validation fixed and random mean ES are both ≤ (1.02 − δ) × B1's, with **δ = 0.01** (limit 1.01).
  Among those, pick the lowest validation worst-case mean ES. Exact ties go to the earlier candidate
  in the order λ 0.25, 0.5, 0.75, constrained 1.02, constrained 1.01.
- **Fallback:** if no candidate is feasible, the family's predictor is B1, shown explicitly.
- **Diagnostics, never used to choose:**
  - the zero-margin rule (limit 1.02);
  - cross-fit (select on one identity-disjoint half of validation, report on the other, both ways).
- Candidates are built on the gate-fitting images and selected on validation, so building and
  selecting use separate data, as the spec's cross-fitting requirement intends.
- **Freezing the selection:** the selection, gate weights and gate state hashes are written per seed
  to `frozen_selection.json`. All three seeds' selections are frozen before any test evaluation.

## Questions

**Primary (per seed).** Does the selected content gate beat the selected lookup on test under
attack? That is:
- the content − lookup worst-case ES 95% interval lies entirely below 0;
- and the content gate's test fixed and random ratios to B1 are both ≤ 1.02.

The answer is YES or NO per seed. A NO in all seeds is reported plainly as the tabular result
repeating on images.

**Secondary (all reported, no multiplicity correction, labelled secondary).**
- **S1. Lookup vs constant:** selected lookup − selected constant, worst-case ES, with both test ratios.
- **S2. Boundary drift:** the test fixed and random ratios of every selected predictor, and whether
  each is ≤ 1.02. The same for the zero-margin choices, so the effect of the margin is visible.
- **S3 (D6). Ordinary risk at a matched objective:** content λ 0.5 − lookup λ 0.5 on test random ES.
  Hypothesis: the random-ES 95% interval lies entirely below 0, and the upper end of the worst-case
  ES difference's interval lies below a non-inferiority margin of **0.5% of lookup λ 0.5's test
  worst-case mean ES**.
  - *Pilot note (2026-11-08, after Stage 2 v2b; the hypothesis is unchanged):* this pair was chosen
    from v2, where content λ 0.5 was lower on random ES (−0.0044 ± 0.0013). In v2b, after the
    imitation fix, the same pair is higher (+0.0038 ± 0.0014) and lower on fixed ES instead. The
    hypothesis has no current pilot support, so NO is the expected answer. It is kept as declared
    rather than re-chosen from v2b, because the swing shows that this comparison's sign depends on
    the gate fit. All matched pairs in all regimes are reported as diagnostics either way. Kept as
    declared by decision on 2026-11-08, after this note was shown.
- **S4. Arms on test:**
  - B3 − B1 and B2 − B1 in every regime;
  - worst / random ratio;
  - J_score vs J_error placement agreement.
- **S5 (D5). Transfer attack:** all of the above comparisons under the transfer regime.

**Diagnostics (reported, not tested).**
- Within- vs between-placement variance of each content gate's weights (the spec's deciding
  diagnostic).
- Content gate vs its own placement-mean projection.
- Attack agreement with B1; J_conf; mining stability on 256 images (seed 1); saturation shares.

## Uncertainty and reporting
- **Intervals:** paired 95% percentile bootstrap, 2 000 resamples, **resampling identities, not
  images**, because images of the same person are correlated (a change from Stage 2's image-level SE).
  They are conditional on the trained models and frozen selections, and do not include training-seed
  variation.
- **Seeds:** answers are given per seed, with no pooled test. Means and ranges across seeds are
  descriptive.
- **Write-up:** `docs/inpainting_results.md`, in the voice and structure of `docs/results.md`:
  - what was run, main tables;
  - observed results kept separate from interpretation;
  - caveats and a recommendation;
  - negative results stated as plainly as positive ones;
  - no novelty claims;
  - any constraint that happened to hold on test described as exactly that.

## Order of events
1. Approve D1–D7 (done, 2026-11-08). Implement the Stage 3 runner and its tests, then a smoke run
   (software check only, never reported):
   - runner: `scripts/run_inpainting_stage3.py`, with `--seed` and `--stage experts | gates | select | test`;
   - helpers: `src/inpaint_stage3.py`;
   - freeze script: `scripts/freeze_inpainting_stage3.py`;
   - smoke config: `configs/inpainting_full_smoke.yaml`.
2. **Freeze:** `python scripts/freeze_inpainting_stage3.py configs/inpainting_full.yaml` writes
   `configs/inpainting_full.frozen.json`. It holds SHA-256 hashes of:
   - this protocol and `configs/inpainting_full.yaml`;
   - both Stage 3 scripts and every `src/*.py` file;
   - the vendored upstream code and the VAEAC runtime patches;
   - the data cache and the identity file;
   - each seed's subset hashes.

   The script refuses to run once the results folder exists. Every stage refuses to start if any hash
   differs.
3. **Per seed:** train the experts; fit the gates; compute validation search terms and scoring;
   select; freeze the selection.
4. **After all three selections are frozen, test once per seed.** The test stage refuses to run if a
   test result for that seed already exists. All three seeds are evaluated regardless of earlier
   results.
5. Write the results, then build and verify the review archive: fresh directory, checksums, full test
   suite, replay of one seed's test evaluation. Its size, file count and SHA-256 are reported.

**Never done:** choosing a model, changing a threshold or retuning using test results.

## Compute (D7)
Laptop timings measured in Stages 1–2 (Apple M4, MPS), scaled to the D1/D3 defaults, per seed:
- training W + B0–B3: about 7 h;
- arm test evaluation (5 models × 4 000 images): about 6.5 h;
- gates (fitting terms, 5 content gates, validation search and scoring, test search and scoring):
  about 7 h.

That is about 21 h per seed and about 2.6 days for three seeds run one after another.

**GPU (measured 2026-11-08, one NVIDIA L40S, `scripts/benchmark_inpainting.py`, batch 16).**

| operation | laptop (MPS) | L40S | speed-up |
|---|---|---|---|
| warm-up / B0 step | 0.135 s | 0.055 s | 2.5× |
| B1 step | 0.391 s | 0.093 s | 4.2× |
| B3 step (with mining) | 0.834 s | 0.168 s | 5.0× |
| attack search, 64 placements, S = 16, per image | 0.421 s | 0.069 s | 6.1× |
| scoring, two experts, S = 200, per image | 0.152 s | 0.025 s | 6.0× |

- **Projection:** about 4.5–5.5 h per seed, or about 14–17 h for three seeds run one after another on
  one card. Parts that run on the CPU do not speed up, hence the range.
- **Sharing a card:** three runs on one card at once each ran 2–3× slower, so seeds share a card
  only one after another.
- **Precision:** TF32 is off on CUDA (set by the runner and recorded in each manifest), so CUDA runs in
  full float32 like the laptop. With TF32 on, the gate and arm scoring paths differed by up to 2e-4 per
  image in a smoke run; with it off, by at most 4e-6. Turning it off costs 3–12% in speed.
- **Device per seed:** each seed runs entirely on one device, recorded in its `device.json`. The device
  is a scheduling choice and is reported.

The spec requires the benchmark to be put in front of you before any long run, and no GPU work
happens without your go. If time runs short, cuts follow the spec's order: fewer mining candidates,
then (not applicable here) resolution, then fewer evaluation images, then fewer seeds last.

## Deferred (not part of Stage 3)
Stage 4 (two-patch budget, free-form masks, learned attacker); a second dataset; a newer backbone;
retuning λ, δ or the gate architecture.

## Amendment 1 (2026-11-12): lookup-solver fallback for binding training constraints

Written after seed 3's gate stage stopped and before any further Stage 3 computation. At that point no
validation or test quantity of seed 3, and no test quantity of any seed, had been computed.

**What happened (2026-11-08).** Seed 3's gate stage stopped, as the "Solver failures" rule requires. Both
training-constrained lookups failed their certificate: on the server the relative gap was 5.0e-5 at 1.02,
and on the laptop replay 3.7e-5 at 1.02 and 1.1e-4 at 1.01, against a tolerance of 1e-6. What had
completed by then:
- seeds 1 and 2: experts, gates and frozen selections;
- seed 3: experts and gate-fitting terms (6 129 of 256 000 curvature estimates were negative and
  clipped, against 187 and 605 in seeds 1 and 2).

**Cause (implementation error).** Seed 3 is the first case, in any seed or pilot, in which both training
constraints bind at the constrained lookup's optimum: the fixed and random ratios sit at exactly the
allowance, with multipliers above 0. Everywhere else the constraints were slack and the multipliers
stayed 0. With binding constraints the augmented-Lagrangian path fails:
- its penalty term ρ/2 · max(h, 0)² has a curvature jump at the constraint boundary, where the solution
  sits, and ρ grew to 1e10, so the inner solves became inaccurate;
- the multiplier update max(0, ν + ρh) with ρ = 1e10 and a slack of about −1e-10 then reset the
  multipliers to 0.

Capping ρ was tried and not adopted, because the outcome depended on the cap. At 1.02 the solve
certified with a cap of 1e6. At 1.01 it certified with a cap of 1e3, but not with caps of 1e4, 1e5 or 1e6.

**Change.**
- `src/patch_gates.solve_placement_weights` runs its original path first, unchanged. Only when a
  training-constrained candidate fails the certificate does it run a fallback,
  `_constrained_dual_fallback`.
- **The fallback** is dual ascent on the two multipliers.
  - Its inner problem is the smooth Lagrangian R_worst + ν₀ R_fixed + ν₁ R_random. That is the same
    form as the λ candidates, which always certified, and it is solved by the same smoothed L-BFGS-B
    continuation.
  - Its outer step is L-BFGS-B on ν ≥ 0, using the constraint residuals as the supergradient, followed
    by a short Nelder–Mead polish.
- **Combining the two methods.** Every ν ≥ 0 gives a valid lower bound, and every point after the
  declared feasibility shrink gives a valid upper bound. The solver keeps the best of each across the
  original and fallback solutions.
- **The certificate is unchanged:** relative gap ≤ 1e-6 and training violation 0, or the seed stops.
  Each lookup records `solver_path` (`augmented_lagrangian` or `dual_fallback`) and the original path's
  gap.
- **Supporting changes:**
  - `scripts/freeze_inpainting_stage3.py --amend` writes an amendment freeze file. It holds the
    SHA-256 of the file it amends and the affected seeds, and it requires the data and every seed's
    subsets to be unchanged.
  - `src/inpaint_stage3.freeze_chain` and `selection_accepted` verify that chain.
  - The test stage accepts a selection frozen under the original freeze only for seeds the amendment
    does not list as affected. Its computations are otherwise unchanged.

**Evidence.**
- **The original path is unchanged.** On the laptop, both versions were run on every lookup of seeds 1–3
  and of pilots v2 and v2b. Wherever the original version certified, the new version returns
  bit-identical weights and identical solver information. Seeds 1 and 2's gates were computed before
  this amendment and are not recomputed.
- **Seed 3, on the same cached fitting terms the gate stage reads:**
  - laptop: the fallback certifies at 1.02 (gap 5.1e-8) and at 1.01 (gap 7.4e-8);
  - server (numpy 2.4.6, scipy 1.17.1): the original path again fails with the same gaps as on
    2026-11-08 (5.0e-5 at 1.02, 7.8e-5 at 1.01). The fallback then certifies at 1.02 (gap 3.1e-8) and
    at 1.01 (gap 3.8e-8). Seed 3's λ candidates take the original path (gaps ≤ 3.2e-10).
- **Tests:** a regression test in which the fallback certifies when the original path is forced to
  fail; tests of the amendment chain; and the full suite.
- **Rehearsal of the full-size test stage** on the same L40S, with throwaway models on seed 99:
  - setup: 1 000 test images, every evaluation setting as frozen;
  - no NaN or inf values, and all 73 bootstrap comparisons met the Monte Carlo rule;
  - gate and arm scoring agreed to 6e-6, peak GPU memory was 2.4 GB, and it took 23 min.
- **Amendment-chain smoke run on the laptop:** seed 1 selected under the original freeze and seed 2
  under the amendment, then the test stage for both. It also checked that an affected seed's earlier
  selection is refused.

**What it affects, and labels.** The amendment freeze lists seed 3 as affected.
- **Affected, labelled "Amendment 1" and non-confirmatory as this protocol requires:** seed 3's gate
  results. These are the constrained lookups, the content gates that imitate them, the selection, every
  comparison involving a gate (primary, S1, S2, S3 and the gate rows of S5) and the gate diagnostics.
  They are reported next to seeds 1 and 2 with that label.
- **Not affected, still confirmatory:**
  - seeds 1 and 2, all results;
  - seed 3's arms (S4, and the B3 − B1 rows of S5). Its experts were trained under the original freeze,
    and the arms do not depend on the lookup solver.
- **Reused for seed 3:** its experts and its gate-fitting terms, computed under the original freeze.
  The amendment does not change the code that produced them.

**Freeze and order of events.**
1. Write the amendment freeze:

   ```
   python scripts/freeze_inpainting_stage3.py configs/inpainting_full.yaml --amend configs/inpainting_full.frozen.json --affected-seeds 3 --note "lookup-solver fallback for binding training constraints"
   ```

   This writes `configs/inpainting_full.amend1.frozen.json`. The original freeze file is unchanged.
2. Run the remaining stages under it, on the same single L40S: seed 3 gates, seed 3 select, then the
   test stage for seeds 1, 2 and 3.
