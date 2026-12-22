# Stage 3b results: does reading the image help when the robust expert is costly? (seeds 4–6)

**Short answer: no.** The hypothesis is **not supported** under the summary rule declared in advance.

**Threat model (unchanged from Stage 3).** The attacker is an oracle-knowledge white-box adversary. It sees
the deployed system and the whole image, including the true hidden patch, and tries all 64 placements. This
is an upper-bound stress test, not a model of a realistic adversary.

**Sources.** Every number below comes from `results/inpainting_stage3b/seed{4,5,6}/test_results.json` and
`validation_selection.json`, and from `results/inpainting_stage3b_pilot/pilot.json`.
- Protocol, frozen before any Stage 3b model was trained: `docs/inpainting_stage3b_protocol.md`. Its header
  still reads "not yet frozen" because it was frozen byte-for-byte as written. The freeze record is
  `configs/inpainting_stage3b.frozen.json`.
- In the presentation, seeds 4, 5 and 6 are called **runs 4, 5 and 6**.

## What was run

| item | value |
|---|---|
| Hypothesis (H) | When B3 is costly on ordinary placements, the selected content gate has a lower worst-case ES than the selected lookup on test |
| Only change from Stage 3 | B3's robust-term weight λ_B3. B1 and B2 keep λ = 1.0 |
| Pilot (validation only, seed 101, no Stage 3b test identity) | B3's validation cost was 8.7% at λ = 2 and 9.7% at λ = 4. The rule picks the smallest λ with at least 5% cost, so **λ_B3 = 2.0** |
| Seeds | 4, 5, 6 (never used before) |
| Everything else | as Stage 3 under Amendment 1: data sizes, arms, gates, candidates, selection rule (allowance 1.02, margin 0.01), scoring, attack, bootstrap |
| Hardware | one NVIDIA L40S per seed, about 4 GPU-hours per seed |
| Verification | `python scripts/verify_inpainting_stage3.py --stage 3b`: **134 checks, 0 failures**, with 149 result files checksummed (`results/inpainting_stage3b/summary/verification.json`) |

## Manipulation check (validation, frozen with the selection)

A seed counts toward H only if B3 costs at least 5% against B1 on validation, in the worse of its fixed and
random ratios.

| seed | B3 fixed ratio | B3 random ratio | cost | passes |
|---|---|---|---|---|
| 4 | 1.082 | 1.057 | 8.2% | yes |
| 5 | 1.099 | 1.029 | 9.9% | yes |
| 6 | 1.017 | 1.051 | 5.1% | yes |

All three seeds count, so H needed YES in all three seeds.

## Selections (validation, margin rule: fixed and random ratios ≤ 1.01)

| seed | constant | lookup | content | any family |
|---|---|---|---|---|
| 4 | con1.01 | con1.01 | con1.01 | lookup con1.01 |
| 5 | **B1 (fallback)** | λ0.75 | con1.01 | content con1.01 |
| 6 | **B1 (fallback)** | **B1 (fallback)** | λ0.25 | content λ0.25 |

**Seed 6 fallback.** All five lookup candidates had a validation random ratio of 1.013–1.036, above the 1.01
limit, so the lookup family fell back to B1, the safe default. Both constants also failed (1.014 and 1.024).
- One content gate, λ0.25, passed at 1.008. It became the overall selection.
- **A diagnostic, not a test.** That gate's own placement-mean projection, a pure position lookup, also
  scored 1.009 on validation. It would have passed the limit, but projections are not selection candidates.
  So the seed-6 failure is in how the lookup candidates were fitted, not evidence that position-only
  weighting cannot meet the limit.

## Primary: selected content gate − selected lookup, worst-case ES (test)

YES requires the 95% interval entirely below 0 and both of the content gate's test ratios ≤ 1.02.

| seed | content − lookup [95% CI] | content fixed / random ratio | answer |
|---|---|---|---|
| 4 | +0.0012 [+0.0005, +0.0021] | 1.006 / 1.014 | **NO** (the content gate is slightly worse) |
| 5 | +0.0016 [−0.0023, +0.0054] | 0.979 / 1.010 | **NO** |
| 6 | −0.4906 [−0.5140, −0.4688] | 0.956 / 1.007 | **YES, but degenerate**: the "lookup" is B1 after the fallback, so this compares a robust mixture with the standard model |

**Summary rule → H is not supported.** It needed YES in every seed that passed the manipulation check
(seeds 4, 5 and 6). Seeds 4 and 5 are NO.

## Matched candidate pairs (diagnostic): each content gate − its matching lookup, worst-case ES

| seed | λ0.25 | λ0.5 | λ0.75 | con1.02 | con1.01 |
|---|---|---|---|---|---|
| 4 | −0.0014 [−0.0050, +0.0022] | +0.0099 [+0.0053, +0.0146] | +0.0021 [−0.0011, +0.0055] | +0.0016 [+0.0004, +0.0031] | +0.0012 [+0.0005, +0.0021] |
| 5 | +0.0080 [+0.0026, +0.0134] | −0.0037 [−0.0085, +0.0012] | −0.0053 [−0.0094, −0.0010] | +0.0070 [+0.0053, +0.0088] | −0.0049 [−0.0084, −0.0012] |
| 6 | +0.0027 [−0.0011, +0.0066] | −0.0041 [−0.0065, −0.0015] | −0.0086 [−0.0112, −0.0060] | +0.0032 [+0.0017, +0.0050] | +0.0107 [+0.0079, +0.0135] |

Small and of mixed sign: −0.0086 to +0.0107. Seed 3's pattern of about −0.02 in every pair did not come back.

## Secondary results (labelled secondary, no multiplicity correction)

**S4, the arms.** Each arm is attacked by its own exhaustive search. Values are test ES; lower is better.

| seed | B1 fixed / random / worst | B3 fixed / random / worst | B3 − B1 worst [95% CI] | B3 worst vs B1 | B3 normal cost |
|---|---|---|---|---|---|
| 4 | 1.198 / 1.325 / 4.282 | 1.299 / 1.412 / 3.634 | −0.647 [−0.671, −0.624] | −15.1% | +8.4% |
| 5 | 1.222 / 1.385 / 4.335 | 1.348 / 1.440 / 3.737 | −0.598 [−0.621, −0.576] | −13.8% | +10.3% |
| 6 | 1.249 / 1.316 / 4.313 | 1.274 / 1.378 / 3.777 | −0.536 [−0.561, −0.513] | −12.4% | +4.7% |

"Normal cost" is the worse of B3's fixed and random test ratios to B1, minus 1.
- **Worst / random ES** is 2.57–3.28 across all arms and seeds.
- **Transfer attack** (B0's worst placements): B3 − B1 is −0.630, −0.604 and −0.378.
- **Mining stability (seed 4).** The trainer's 8-of-64 subsample finds the reference worst placement for
  16.4% of images, with a mean relative regret of 33%.

**S1: selected lookup − selected constant, worst-case ES.**
- Seed 4: −0.1817 [−0.1941, −0.1706], **YES**.
- Seed 5: −0.5787 [−0.6001, −0.5584], **YES**. The constant fell back to B1.
- Seed 6: both fell back to B1, so the difference is 0 and the answer is **NO** (degenerate).

**The selected lookup against B1 on test:**
- seed 4: −13.8% under attack, at +1.4% normal cost;
- seed 5: −13.4% under attack, at +1.8%;
- seed 6: fell back to B1, so 0 / 0.

**The overall selection in seed 6** (content λ0.25): −11.4% under attack, with fixed 0.956 and random 1.007.

**S2: ordinary risk on test.**
- Every margin-rule selection stayed within the 1.02 allowance on test. The largest ratio is seed 5's
  lookup λ0.75 at 1.018 on random.
- Three zero-margin choices (a diagnostic only) went over: seed 4's lookup λ0.5 (1.024) and content con1.02
  (1.024), and seed 5's content λ0.75 (1.022). As in Stage 3, the margin did its job.

## Interpretation
- **The run-3 pattern was most likely seed-specific.** Making B3 costly on purpose did not make the content
  gate beat the lookup. This is the reading the protocol declared in advance for a NO.
- **The mixture result itself replicates.** In seeds 4 and 5 the lookup keeps almost all of B3's robustness
  (within 1.3 points) at at most 1.8% normal cost.
- **Seed 6 is the exception.** The lookups were fitted slightly too aggressively and missed the validation
  limit. The selection rule then did what it was designed to do and fell back to the standard model.
- **Not yet done.** The descriptive plot the protocol lists, content − lookup gain against B3's validation
  cost across all six seeds, has not been made.

## Caveats
- New seeds, not new data. The test images of seeds 4–6 overlap with images used under other seeds' splits
  in Stage 3. The models are new, and nothing was chosen from those images.
- The lever (λ_B3) changes B3 in other ways besides its cost, for example the width of its intervals.
- Intervals are conditional on each seed's trained models and do not include training variation.
- The attacker is an oracle with full knowledge: an upper bound, not a realistic threat.
