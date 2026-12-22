# Diffusion pilot: protocol (exploratory)

**Status:** exploratory pilot, written on 2026-11-29 before any evaluation image was sampled, and frozen with the
code in `configs/diffusion_pilot.frozen.json` before the main run. It is **not** part of the confirmatory
Stage 3 / Stage 3b experiments. No Stage 3 / 3b file was changed. The new code lives in `scripts/`, because
Stage 3's freeze hashes every `src/*.py`. Every result of this pilot is labelled exploratory.

## Question

Does the test-time attack that chooses which 8×8 square of the image is hidden (out of 64 placements) also
hurt a **diffusion** inpainting model, or is the effect specific to VAEAC?

Secondary questions:
- Does probabilistic quality (energy score), and the coverage of 90% intervals, get worse under attack?
- Are corners and borders again the most vulnerable placements?
- Do vulnerable placements transfer between VAEAC and the diffusion model?

A diffusion defense (P2) is **not** attempted unless time remains after the primary analysis.

## Model

- **Weights:** `google/ddpm-ema-celebahq-256`, revision `4cb6117472e6e4f45c5afe606b101858c27c3802`, licence
  Apache-2.0. It is the unconditional DDPM of Ho et al. (2020): a `UNet2DModel` at 256×256 with 6 resolution
  levels, attention at 16×16 and about 114M parameters, trained on CelebA-HQ. The scheduler is DDPM with a
  linear β schedule from 1e-4 to 0.02 over 1000 steps, with `clip_sample` on.
- **Sampler:** RePaint (Lugmayr et al., CVPR 2022), using diffusers 0.43.0's `RePaintScheduler`. Our own loop
  replaces `RePaintPipeline`, because the pipeline reuses `generator[0]` for the whole batch after the initial
  noise. Our loop gives one generator per draw, so a draw never depends on what else is in its batch.
- **No text or other conditioning.** Neither model receives any information about the hidden content.
- **Precision:** the UNet runs in fp16 autocast; the scheduler arithmetic and samples are fp32.
- **Sampler setting:** chosen on development images only (Phase B, below), then frozen. An accelerated setting
  is reported as "accelerated RePaint".

## Data and geometry

- **Images:** CelebA aligned images (Liu et al. 2015), using the same 128×128 centre crop as the VAEAC 64×64
  cache (`src/image_data.preprocess`), resized to 256×256 (bicubic, clamped, uint8).
  - The 256×256 image is built from the original JPEG **before** any mask exists. No masked image is ever
    resized.
  - Average-pooling a 256×256 image 4×4 reproduces the 64×64 cache to within a mean absolute difference of
    0.017 on the [−1, 1] scale (2 images checked).
- **Placements:** an 8×8 grid of 32×32 cells, with placement p = cell (p // 8, p % 8). This is the VAEAC cell
  p scaled by 4, so the relative hidden area is 1/64 for both models.
  - The fixed placement is 27.
  - Random placements come from `src/patch_masks.random_placements` with Stage 3's stream (5000 + seed 1), so
    the diffusion model and VAEAC hide **the same random squares on the same images**.
- **Masking:** hidden pixels are set to 0 by assignment, and the mask is passed as 1 = known. This matches
  diffusers' convention: `mask * known + (1 − mask) * generated`.
- **Leakage test (smoke stage, passed):** the same visible region with different hidden contents, with the
  hidden values deliberately **not** zeroed, gives outputs identical to 0.0. Also verified:
  - the same seed reproduces a draw exactly;
  - the visible region is returned exactly;
  - exactly 3,072 hidden values per mask;
  - all values finite, and the draws differ from each other.
- **Images used:**
  - **Development:** 8 images from Stage 3 seed 1's **validation** subset, one per identity, in a fixed
    random order.
  - **Evaluation:** a fixed random order of 512 images from Stage 3 seed 1's **test** subset, one per identity
    (`results/diffusion_pilot/data_manifest.json`). The main run evaluates images in this order.
  - The order and the random placements were checked against the saved Stage 3 per-image results.
- **Possible pretraining overlap (not verified):** CelebA-HQ, the diffusion model's training set, is a subset
  of CelebA. The official CelebA-HQ-to-CelebA mapping could not be obtained tonight. Some evaluation
  identities, and even evaluation images, may therefore have been seen by the diffusion model in training.
  The VAEAC experts never saw them (identity-disjoint splits). This is a stated limitation. The fix is to
  rerun on identities absent from CelebA-HQ.

## Regimes

For each evaluation image:

| regime | placement |
|---|---|
| fixed | 27 |
| random | the Stage 3 random placement for that image (identical for VAEAC) |
| worst | exhaustive oracle search over **all 64** placements against the diffusion model: `s_search` draws per placement from the search stream, with common random numbers across the placements of an image. The argmax of the fair energy score is selected. |
| transfer_vaeac | the placement Stage 3's attacker selected against VAEAC B1 (seed 1) on the same image |

- **Scoring:** each selected placement is scored with `s_score` **fresh** draws from an independent scoring
  stream, which is common across the regimes of an image. Search draws are never reported as results.
- **Diffusion → VAEAC transfer:** VAEAC B1 (seed 1) is scored at the diffusion attacker's placement, with
  Stage 3's own scoring stream (4001, 200 draws). Those draws do not depend on the placement, so this is
  exactly a fresh-draw VAEAC evaluation there (`scripts/vaeac_side_diffusion_pilot.py`, which first
  reproduces the saved Stage 3 values on the same images).

The attacker knows the model and the true hidden content: it is an upper bound, not a realistic threat.

## Metrics

- **Primary:** the fair energy score on the hidden patch, average-pooled to 8×8×3 = 192 values in [−1, 1].
  These are the same dimensions and pixel scale as VAEAC's.
- **Secondary:**
  - RMSE of the mean completion;
  - per-pixel empirical coverage and mean width of central 90% intervals;
  - PSNR of the mean completion;
  - the native-resolution (32×32×3) energy score per √D.
- **Not computed:** LPIPS (not needed for the primary question at this sample size) and FID (unreliable at
  this sample size).
- **Derived:**
  - attack ratio R = mean ES(worst) / mean ES(random), and also against fixed;
  - attack-induced increase = 100 (R − 1)%;
  - coverage and width changes in percentage points;
  - the transfer ratios.
- **Uncertainty:**
  - 95% percentile identity-cluster bootstrap, with 2000 resamples (`src/inpaint_stage3.cluster_bootstrap*`).
    Evaluation images are one per identity, so this equals an image-level bootstrap.
  - Monte Carlo error from **split halves** of the scoring draws, with no second scoring pass: this saves
    about 3 GPU-hours.
  - The intervals do not include variation between independently trained diffusion models, or sampler
    settings.

## Spatial analysis

- The 8×8 attack-frequency map of the diffusion model's selected placements.
- The share of selected placements that are corner, other-border or interior cells, against the uniform
  shares 4/64, 24/64 and 36/64.
- The mean search-ES map over images.
- Comparison with VAEAC B1 on the **same images**:
  - exact placement agreement;
  - region-level agreement;
  - Spearman correlation of the two mean search-ES maps (64 values each).
- Similar maps do not establish a common cause: less surrounding context, face alignment and image
  statistics could all explain them.
- **Search diagnostic (no extra draws):** argmax agreement and relative regret between the two halves of the
  search draws. Also the selection gap, search ES versus fresh ES at the selected placement.

## Phase B: choosing the sampler (development images only)

- **Candidates (UNet evaluations per draw):**
  - A: 50 steps, η = 1, no resampling (50).
  - B: 50 steps, η = 0 (50).
  - C: 50 steps, jump 5 × 3 (140).
  - D: 100 steps, η = 1 (100).
- **Reference:** REF, diffusers' documented RePaint setting: 250 steps, jump 10 × 10, η = 0 (about 2,410
  evaluations).
- **Data:** the first 4 development images × placements {27, 0, 4}. 8 draws per candidate, 4 for REF (the
  fair ES is unbiased for any number of draws ≥ 2).
- **Rule (declared before running):** the cheapest candidate whose mean dev ES is ≤ 1.05 × REF's. If none
  qualifies, the candidate with the lowest dev ES.
- **Lock:** the choice is frozen before the main run and never changed after seeing evaluation results.
- **Result (development images, run 10:51–11:34 EST; `results/diffusion_pilot/sampler_pilot.json`):**

  | candidate | UNet evals per draw | draws | mean dev ES | ÷ REF |
  |---|---:|---:|---:|---:|
  | A: 50 steps, η = 1 | 50 | 8 | 1.679 | 1.127 |
  | B: 50 steps, η = 0 | 50 | 8 | 1.910 | 1.282 |
  | **C: 50 steps, jump 5 × 3, η = 1** | **140** | 8 | **1.532** | **1.028** |
  | D: 100 steps, η = 1 | 100 | 8 | 1.605 | 1.077 |
  | REF: 250 steps, jump 10 × 10, η = 0 | 2,410 | 4 | 1.490 | 1 |

  **Choice: C**, the only candidate within 5% of REF, at about 1/17 of its cost. The tested predictor is
  therefore an **accelerated RePaint** setting (50 steps with resampling jumps), not the paper's 250 × 10
  schedule.

## Budget and stopping rule

- **Throughput:** about 62 UNet evaluations per second on one L40S (fp16 autocast, batch 32), which is about
  1.2 draws per second for a 50-evaluation sampler.
- **Main setting:** `n_eval` = 64 (maximum), `s_search` = 8, `s_score` = 32.
  - These values were fixed after the partial Phase B results (A, B, C) and before any evaluation image was
    sampled.
  - A resampling sampler costs about 2.8× more per draw. The brief ranks the number of independent images above
    draws per placement, so `s_score` was lowered from 64 to 32. `s_search` stays at 8 so the attack stays
    strong.
- **Finite-draw coverage:** with S = 32 draws, a perfectly calibrated sampler's empirical 90% interval
  (linear-interpolated quantiles) covers a new draw only about 0.9 · (S − 1) / (S + 1) ≈ 85% of the time
  (VAEAC: S = 200, ≈ 89%). Coverage *changes* between regimes are comparable; absolute coverage across the
  two models is not.
- **Expected yield with sampler C:** about 630 draws × 140 UNet evaluations per image, so about 24 minutes per
  image. That is about 30 images by the cutoff, inside the brief's "preferred pilot" range of 32–64 only if the
  run is fast.
- **Stopping rule (declared before running):**
  - Images are processed in the pre-declared order.
  - The primary analysis includes every image whose per-image file is complete at the analysis cutoff:
    00:30 EST on 2026-11-30, which is 08:30 Türkiye time. If all 64 images finish earlier, they are all
    analysed.
  - No completed image is excluded.

## Interpretation rules (declared)

- **Vulnerability present:** in this pilot, if the 95% interval of R (worst / random) lies above 1. Its size is
  reported as measured. There is **no** expectation that it matches VAEAC's roughly threefold increase.
- **Cross-architecture comparison:** within-model ratios are compared side by side. Absolute ES values are
  shown only with caveats: the diffusion model works at 256×256 on a 2× upsampled crop, and VAEAC at 64×64.
  We do not claim either architecture is intrinsically more robust.
- **Coverage drops under attack:** these can come partly from selection alone. An oracle that picks the hardest
  placement makes even a calibrated model look under-covered there. The result is reported as degradation
  under selection, not as proof of miscalibration.
- **Scope:** everything is exploratory. One pretrained model, one sampler setting, and a few dozen images.

## Outputs

`results/diffusion_pilot/` contains:
- `config_used.yaml` and `environment.json`;
- `benchmark.json`, `smoke_test.json`, `sampler_pilot.json`;
- `data_manifest.json`;
- `per_image/*.npz` and the assembled `per_image_results.npz`;
- `search_scores.npz` and `selected_placements.npy`;
- `test_results.json` and `bootstrap_results.json`;
- `vaeac_side.npz/json`;
- `verification.json`;
- `execution_log.txt`;
- `figures/`.
