# Glossary

The words used in the code, the docs and the slides, with where each one lives in the code. The slides use
plain words (left); the code and docs use short names (in brackets).

## Names that differ between the slides and the code

| slides | code and docs |
|---|---|
| run 1 … run 6 | seed 1 … seed 6 (`results/inpainting_full/seed{1,2,3}`, `results/inpainting_stage3b/seed{4,5,6}`) |
| standard model | **B1** |
| robust model | **B3** |
| lookup mix, position-based mix | **lookup** gate (`lookup_*` candidates) |
| content gate, reading the image | **content** gate (`content_*` candidates) |
| constant mix | **constant** gate (`constant_*` candidates) |
| normal-use cost, normal cost | ordinary risk: fixed and random ES ratios to B1, minus 1 |
| under attack | the **worst** regime (the oracle attacker's placement) |
| the attacker's square | the worst **placement** |
| follow-up | **Stage 3b** |

## The task
- **Inpainting.** Filling in a hidden part of an image. Here the hidden part is one 8×8 patch of a 64×64
  CelebA face.
- **Placement.** Which patch is hidden. There are 64 placements on an 8×8 grid; placement `p` is grid cell
  (row `p // 8`, column `p % 8`). One hidden patch is 8×8×3 = **192 hidden values**. Code:
  `src/patch_masks.py`.
- **Regimes.** The four ways a placement is chosen at evaluation:
  - **fixed:** the centre placement 27, cell (3, 3);
  - **random:** one random placement per image, the same for every model;
  - **worst:** the oracle attacker's choice, searched separately against each deployed model;
  - **transfer:** the placement the attacker picked against B0, reused for every model (a secondary
    attack that does not know the deployed system).
- **Oracle attacker (white-box, oracle knowledge).** It sees the model and the true hidden patch, tries all
  64 placements, and keeps the one with the worst score. It is an upper bound, not a realistic threat. It
  uses 16 draws per placement. Code: `src/patch_gates.py` (`attack`) and `src/inpaint_eval.py`.
- **J_score, J_error, J_conf.** The attacker's objectives:
  - J_score: the energy score (the primary objective);
  - J_error: the error of the mean filling;
  - J_conf: an error-over-confidence ratio, a diagnostic only.

## The model
- **VAEAC.** Variational autoencoder with arbitrary conditioning (Ivanov et al., ICLR 2019). It takes an
  image with a hidden region and samples many plausible fillings. The upstream code is in
  `third_party/vaeac`, our runtime patches in `patches/vaeac_runtime`, and the adapter in
  `src/vaeac_adapter.py`.
- **Draws.** Samples of the hidden patch from a model:
  - **200** for scoring (plus a second pass of 200 to measure Monte Carlo error);
  - **16** for the attack search;
  - **8** in training.

## Scoring
- **Energy score (ES), fair version.** A proper scoring rule for a set of draws X₁…X_S against the truth y:
  ES = mean‖Xᵢ − y‖ − ½ · mean over i≠j of ‖Xᵢ − Xⱼ‖. The first term rewards being close to the truth; the
  second rewards honest spread. **Lower is better.** "Fair" means the pair average excludes i = j, which
  makes the estimate unbiased. Code: `src/energy_scores.py`.
- **Ratio to B1.** Results are reported as a predictor's ES divided by B1's on the same images and
  placements. For example, 0.862 means 13.8% better than B1.
- **CRPS.** The one-dimensional version of the energy score, used in the tabular (wine) phase.
- **Secondary metrics.** RMSE of the mean filling; 90% pixel coverage and width; PSNR; LPIPS. LPIPS is
  reported but not interpreted.

## Training arms (the experts)
All arms are forked from the same warm-up checkpoint and optimizer state, with the same batches.
- **W:** the warm-up (20 epochs).
- **B0:** 5 more epochs with the base VAEAC loss only.
- **B1:** base loss + robust term on a **random** placement (the standard model).
- **B2:** base loss + robust term on the J_error-worst of 8 tried placements.
- **B3:** base loss + robust term on the J_score-worst of 8 tried placements (the robust model).
- **Robust term.** λ × ES / √192, with λ = 1.0. In Stage 3b only, B3 uses λ_B3 = 2.0.
- **Mining.** Training-time search for a bad placement: 8 of the 64 placements per image, 8 draws each. It
  is much weaker than the evaluation attacker. It finds the true worst placement for only 10–16% of images
  (measured on seeds 1 and 4).
- **Experts.** B1 and B3, the two models the gates mix.

## Gates (the defense)
A gate outputs **w**, the share of the 200 draws that come from B3; the rest come from B1. w = 0 is pure B1
and w = 1 is pure B3. Each draw flips a Bernoulli(w) coin. Code: `src/patch_gates.py`.
- **constant:** one w for everything.
- **lookup:** one w per placement, 64 weights in total, solved directly with a certified optimum.
- **content:** a small CNN that reads the visible (masked) image and outputs w for that image and placement.
- **Mixture ES, exact in w.** For fixed expert draws, the mixture's expected ES is a quadratic in w:
  a + b·w + c·w². This lets the attacker and the fitting evaluate any w exactly. Code: `paired_terms`,
  `mixture_es`.
- **Candidates.** Five per family, fitted on the gate-fitting images:
  - **λ0.25, λ0.5, λ0.75:** minimize (1 − λ)·½(R_fixed + R_random) + λ·R_worst;
  - **con1.02, con1.01:** minimize R_worst subject to R_fixed and R_random ≤ 1.02 (or 1.01) × B1's on
    the fitting images.
  - The constant family has only the two constrained candidates.
- **Placement-mean projection.** A content gate's average w at each placement. It is a lookup derived from
  the content gate. Comparing the two isolates the part of the gate that actually reads the image.
- **Within-placement share.** How much of a content gate's weight variation comes from the image rather
  than from the placement. A share of 0 means the gate collapsed to a pure lookup.
- **Saturated gate.** A gate whose w is stuck at 0 or 1. A gate counts as failed if its saturated share is
  ≥ 0.99.

## Selection and statistics
- **Splits.** For each seed, four identity-disjoint sets: 20,000 expert-training, 4,000 gate-fitting,
  4,000 validation and 4,000 test images. Identity-disjoint means no person appears in two sets. Code:
  `src/image_data.py`.
- **Allowance 1.02, margin δ = 0.01.** Normal use may cost at most 2% against B1. Selection on validation
  uses a stricter 1.01 limit, so that test drift stays under 1.02.
- **Selection rule.** On validation, keep the candidates whose fixed and random ratios are both ≤ 1.01, and
  pick the lowest worst-case ES. This is done per family and over all families together ("any").
- **Fallback.** If no candidate passes, the family's predictor is B1. This happened for the constant in
  seeds 2, 5 and 6, and for the lookup in seed 6.
- **Zero-margin rule.** The same rule at 1.02. It is a diagnostic only, never used to choose.
- **Test once.** Each seed's test set is evaluated exactly once, after every selection is frozen.
- **Identity-cluster bootstrap.** 95% intervals from 2,000 resamples of **people**, not images, because one
  person can appear in several images. The intervals do not include training-seed variation.
- **Monte Carlo rule.** If a difference's Monte Carlo error (from the two scoring passes) is more than half
  its sampling SE, the difference is reported as "not interpretable". Every reported comparison passed.

## Research hygiene
- **Pre-registration, freeze.** Before training, the protocol, configs, code and data are hashed into a
  `*.frozen.json` file. The run scripts refuse to run if anything changed. Files:
  `configs/inpainting_full.frozen.json`, `configs/inpainting_full.amend1.frozen.json` and
  `configs/inpainting_stage3b.frozen.json`.
- **Amendment 1.** A solver bug found on seed 3, in the lookup certificate when both training constraints
  bind. It was fixed with a fallback solver, documented with a date. Seed 3's gate results are labelled
  **non-confirmatory**.
- **Confirmatory / non-confirmatory.** A confirmatory result came from the frozen plan unchanged. A
  non-confirmatory result was affected by an amendment.
- **Manipulation check (Stage 3b).** A seed counts toward the Stage 3b hypothesis only if B3 costs ≥ 5%
  against B1 on validation.
- **Primary / secondary / diagnostic / post hoc.**
  - Primary: the one main question per stage.
  - Secondary: declared in advance, with no multiplicity correction.
  - Diagnostic: reported, not tested.
  - Post hoc: computed after seeing results; descriptive only.

## Tabular phase (wine), for the history
- **U-VAE.** The tabular generative imputer (Lim et al., AAAI 2026). The upstream code is in
  `third_party/uvae`.
- **Feature hiding / deletion.** The tabular version of the attack: hide one more feature at prediction
  time.
- **P arm.** The confidence-targeted mining arm from the tabular pilot. It turned out to be
  indistinguishable from B3.
- **Gmask / Gcontext.** The tabular names for the lookup (mask-only) and content gates.
