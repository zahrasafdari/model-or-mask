# Stage 3b protocol: does reading the image help when the robust expert is costly?

> **Status: final (2026-11-13), not yet frozen.**
> - **Decisions.** The decisions below were settled on 2026-11-13. Zahra left them to Claude ("you can do
>   whatever you think is the best for the project"), and Claude adopted the defaults proposed that day.
> - **Freeze.** This file is frozen together with `configs/inpainting_stage3b.yaml` *after* the
>   validation-only pilot chooses λ_B3 and *before* any Stage 3b model exists
>   (`scripts/freeze_inpainting_stage3b.py`). After the freeze, any change is a dated amendment, and the
>   results it affects are labelled non-confirmatory.
> - **Stage 3 is unaffected.** `docs/inpainting_protocol.md` and `docs/inpainting_results.md` stay as
>   reported.

**Threat model (unchanged).** The attacker is an oracle-knowledge white-box adversary: it sees the deployed
system and the whole image, including the true hidden patch, and tries all 64 placements. This is an
upper-bound stress test, not a model of a realistic adversary.

## Why this stage exists
In Stage 3 the selected content gate beat the selected lookup under attack clearly in only one seed. That
was seed 3, labelled Amendment 1, with a difference of −0.0205. In seed 1 it did not (+0.0013), and in
seed 2 the gain was small (−0.0027). Seed 3 is also the only seed where:
- the robust expert B3 was costly on ordinary placements (+11.5% fixed, +5.9% random against B1, compared
  with at most +3.0% elsewhere);
- the lookup's training constraints bound, with non-zero multipliers;
- the lookup gave B3 only a moderate weight (mean 0.64 over random placements, against 0.87 and 0.94).

**The hypothesis came from looking at the Stage 3 test results.** It therefore needs new seeds and a frozen
protocol to be tested. Stage 3b makes B3 costly by design, on three new seeds, and otherwise repeats
Stage 3 exactly.

## Hypothesis and answers
**H.** When the robust expert is costly on ordinary placements, the selected content gate has a lower
worst-case ES than the selected lookup on test. The YES condition per seed is the one Stage 3's primary
question used:
- the 95% interval of content − lookup worst-case ES lies entirely below 0;
- and the content gate's test fixed and random ratios to B1 are both ≤ 1.02.

**Manipulation check (validation only, decided before test).** For a seed to count toward H, its B3 must
cost at least 5% against B1 on validation, in the worse of its fixed and random ES ratios.
- The check is computed at the selection stage and frozen with the selection.
- A seed that fails it is still tested and reported, but does not count toward H.

**Summary rule, declared in advance:**
- H is **supported** if the answer is YES in every seed that passes the manipulation check, with at least
  two such seeds.
- It is **partly supported** if YES in all but one of them, with at least two YES.
- It is **not supported** otherwise.
- Each seed's answer is reported on its own; there is no pooled test.

**Secondary (reported, labelled secondary, no multiplicity correction):** Stage 3's S1, S2, S4 and S5, with
the same definitions. S3 is still computed by the shared code but is reported only as a diagnostic.
**Diagnostics:** as Stage 3: every matched content − lookup pair, each content gate against its own
placement-mean projection, within-placement weight variation, constraint multipliers, attack agreement
and saturation. **Descriptive only:** content − lookup gain against B3's validation cost, across all six
seeds of Stages 3 and 3b.

## Decisions (settled 2026-11-13)

| # | decision | choice | why |
|---|---|---|---|
| E1 | Run Stage 3b | yes, on GPUs Zahra books; every GPU step needs a booked, idle card and an explicit go | Tests the one lead from Stage 3 before the progress presentation |
| E2 | How to make B3 costly | raise **B3's robust-term weight only**, from λ = 1.0 to λ_B3. B1 and B2 keep λ = 1.0 | The most direct lever on how far B3 trades ordinary for worst-case accuracy. Rejected alternative: more mining candidates, which also changes B3's attacker and makes training slower |
| E3 | Choosing λ_B3 | validation-only pilot (below), λ_B3 ∈ {2, 4} | Avoids spending about 12 GPU-hours on seeds where B3 is not costly |
| E4 | Seeds | 4, 5, 6 | Never used before. If only one GPU-day is available, seeds 4 and 5, with the summary rule above |
| E5 | Everything else | exactly as Stage 3 under Amendment 1 | So that B3's training weight is the only change |
| E6 | Secondary questions | as above | Continuity with Stage 3 |

## What is identical to Stage 3
Everything in `docs/inpainting_protocol.md` (including Amendment 1) not listed under "What changes":
- **Data:** the same cache and identity file, and the same subset construction and sizes. Per seed:
  20 000 expert-training, 4 000 gate-fitting, 4 000 validation and 4 000 test images, identity-disjoint.
- **Experts:** masks and regimes; arms W, B0–B3 and their budgets.
- **Gates:** constant, lookup and content, with the same five candidates, solver, certificate and fallback.
- **Selection:** allowance 1.02, margin δ = 0.01, the selection rule and its fallback.
- **Scoring and analysis:** scoring and draw counts, attack search, transfer regime, identity-cluster
  bootstrap, the Monte Carlo rule, TF32 off, one device per seed, test once.

The code is the same, unchanged `src/` (the Amendment 1 version). The runner `scripts/run_inpainting_stage3b.py`
is a copy of `scripts/run_inpainting_stage3.py`.

## What changes
1. **B3 trains with λ_B3.** The config key `lambda_arm: {B3: λ_B3}` is passed to the unchanged training
   code through `scripts/stage3b_lib.arm_cfg`; no other arm changes.
2. **Seeds 4, 5, 6.** Mining stability is computed on seed 4.
3. **The manipulation check** is computed at selection and written to `frozen_selection.json` and
   `test_results.json`.
4. **The Stage 3b freeze.** `scripts/stage3b_lib.verify_frozen` covers this protocol, the config, the four
   Stage 3b scripts, every `src/*.py` file, the upstream code, the patches, the data, each seed's subsets
   and the pilot record. No file in `src/` is added or changed, so Stage 3's freeze stays verifiable.

## Pilot (chooses λ_B3; validation only)
`scripts/pilot_inpainting_stage3b.py configs/inpainting_stage3b.yaml`, run with `lambda_arm.B3` unset.
- **Seed and images.** Pilot seed 101 (not a Stage 3b seed). Expert-training and validation images come
  from seed 101's identity split, using **only identities that are in no Stage 3b test split**, so the
  pilot sees no future test person. The sizes are the same as the main run: 20 000 and 4 000.
- **Training.** W (20 epochs), then B1 at λ = 1 and B3 at λ = 2 and at λ = 4 (5 epochs each), from the same
  warm-up checkpoint and optimizer state, with the same batches and draws.
- **Evaluation.** B1 and both B3s on the pilot's validation images, in every regime.
- **Rule.** λ_B3 is the smallest λ whose B3 costs at least 5% against B1, in the worse of its fixed and
  random ES ratios. If neither does, λ_B3 = 4, and this is reported; seeds may then fail the manipulation
  check.
- **Output.** `results/inpainting_stage3b_pilot/pilot.json`. The freeze requires the config's λ_B3 to equal
  its choice, the rest of the config to be unchanged, and `src/` and the data to be unchanged since the
  pilot.
- **Compute.** About 1.5–2 h on one L40S.

## Order of events
1. Implement on the laptop: the Stage 3b scripts, tests and a smoke run on a tiny config (a software check
   only, never reported). Done before any GPU step.
2. **Pilot**, on a booked, idle card after an explicit go. Write the chosen λ_B3 into the config.
3. **Freeze:** `python scripts/freeze_inpainting_stage3b.py configs/inpainting_stage3b.yaml` writes
   `configs/inpainting_stage3b.frozen.json`.
4. **Main run**, on booked cards after an explicit go. Experts, gates and selection for every seed. After
   all selections are frozen, test once per seed. Each seed stays on one card.
   - With two cards: card A runs seeds 4 and 6, card B seed 5; about 8 h.
   - With one card: about 12 h.
5. Verify, adapting `scripts/verify_inpainting_stage3.py` to Stage 3b. Then write
   `docs/inpainting_stage3b_results.md`, with observed results kept separate from interpretation, in the
   style of `docs/inpainting_results.md`.

**Never done:** choosing λ_B3, a seed or any setting from test results; rerunning a test stage; adjusting
anything after a validation or test quantity is seen, other than by the pilot rule above.

## Caveats, declared now
- **New seeds, not new data.** The test images of seeds 4–6 overlap with images used in Stage 3 under other
  seeds' splits. The models are new, and nothing in Stage 3b is chosen from those images.
- **The lever is not neutral.** A larger λ_B3 changes B3 in other ways besides its ordinary cost, for
  example the width of its intervals. A YES would show that the content gate helps with *this kind* of
  costly robust expert. It would not show that cost alone is the cause.
- **A NO is a result.** If the content gate does not beat the lookup even when B3 is costly, the seed 3
  pattern was most likely seed-specific, and the write-up says so.
