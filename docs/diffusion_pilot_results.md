# Diffusion pilot: results

**Status:** EXPLORATORY. This pilot is not part of the confirmatory Stage 3 / 3b experiments, which it does
not change. It used one pretrained diffusion model, one accelerated sampler and 29 test images. Every number
here is generated from `results/diffusion_pilot/test_results.json`; the full table is
`results/diffusion_pilot/summary_tables.md`. Protocol: `docs/diffusion_pilot_protocol.md`, frozen at
2026-11-29 19:45 Türkiye time, before any evaluation image was used.

## 1. What was run

| item | value |
|---|---|
| Model | RePaint on `google/ddpm-ema-celebahq-256` @ `4cb61174`, diffusers 0.43.0, fp16 autocast |
| Sampler | C: 50 steps, resampling jumps 5 × 3, η = 1, 140 network evaluations per draw (chosen on 4 dev images by the declared rule; ES 1.028 × the full 250-step RePaint setting) |
| Images | 29 test images, 29 identities, the first 29 of the pre-declared order (VAEAC run 1 test split) |
| Placements | 64 (8×8 grid of 32×32 cells at 256×256 = 1/64 of the image, as for VAEAC) |
| Draws | 8 search draws per placement (stream 13000), 32 fresh scoring draws per regime (stream 14000) |
| Score | fair energy score on the hidden patch, 4×4 average-pooled to 8×8×3 = 192 values in [−1, 1] |
| Intervals | 95% identity-cluster bootstrap, 2000 resamples |
| Compute | one L40S (card 0), about 27 min per image |
| Independent verification | 27 checks, 0 failed (`results/diffusion_pilot/verification.json`) |

**Stopping rule, as executed.** The declared rule analyses every image whose file was complete at the cutoff,
00:30 EST = 05:30 UTC = 08:30 Türkiye time. Image 29 (89471) was completed at 05:28:44 UTC. The job was
stopped late, shortly after 06:50 UTC (about 09:50 Türkiye time), because the laptop-side wake-up that was meant to stop
it fired late. Three images completed after the cutoff (192181, 63479, 95543). Under the rule they are **not**
analysed. They are kept, unopened by the analysis, in `results/diffusion_pilot/after_cutoff_not_analysed/`.
No completed image before the cutoff was excluded.

## 2. Primary result: the attack transfers to diffusion inpainting

Same 29 images for both models. Absolute ES values are not comparable across the two models (different
resolution and model); the within-model ratios are.

| model | fixed ES | random ES | attacked ES | attacked / random [95% CI] | random coverage | attacked coverage |
|---|---:|---:|---:|---|---:|---:|
| VAEAC B1 (64×64, 200 draws) | 1.349 | 1.432 | 4.539 | 3.17 [2.43, 4.15] | 90.8% | 65.7% |
| Diffusion, RePaint C (256×256, 32 draws) | 1.633 | 1.758 | 4.797 | 2.73 [2.06, 3.74] | 63.9% | 42.3% |

- **Vulnerability present** (declared rule: the 95% interval of attacked / random lies above 1). For
  diffusion the interval is [2.06, 3.74].
- **Per image:** the attacked square scores worse than the random square on 28 of 29 images. The median
  per-image ratio is 3.22.
- **Against the fixed square** (cell 27): 2.94 [2.47, 3.46]. Random vs fixed: 1.08 [0.72, 1.56], so no
  difference between the two non-adversarial regimes.
- **Native resolution** (3,072 values, ES / √D): 2.68 [2.06, 3.61], so the pooling does not drive the result.
- **The two models' ratios overlap widely.** The pilot cannot say whether diffusion is more or less robust
  than VAEAC, and does not claim either.

## 3. Uncertainty degradation (diffusion unless stated)

| regime | ES | RMSE | coverage 90% | width 90% | PSNR (dB) | native ES / √D |
|---|---:|---:|---:|---:|---:|---:|
| fixed | 1.633 | 0.157 | 56.1% | 0.225 | 22.71 | 0.1231 |
| random | 1.758 | 0.170 | 63.9% | 0.287 | 24.08 | 0.1330 |
| attacked | 4.797 | 0.435 | 42.3% | 0.453 | 13.72 | 0.3566 |
| VAEAC's square (transfer) | 3.622 | 0.346 | 50.8% | 0.494 | 15.90 | 0.2726 |

- **Coverage:** −21.6 pp [−27.9, −15.3] under attack. VAEAC on the same images: −25.1 pp [−31.3, −18.4].
- **Width:** the intervals widen, 1.58× [1.27, 2.01]. The errors grow faster, so coverage still falls:
  RMSE 2.56× [1.99, 3.40].
- **Diffusion is already under-covered at random squares.** With 32 draws a calibrated model would cover
  about 85%; RePaint C covers 63.9% at random squares and 56.1% at the fixed square. The draws are too
  concentrated even without an attacker. Whether this comes from the 50-step accelerated sampler or from the
  model was not measured (the sampler pilot compared ES only). VAEAC is close to calibrated at random
  squares (90.8% against about 89% expected with 200 draws).
- **Part of the drop under attack is selection** (declared rule). The oracle picks the square where the truth
  is least predictable, so this is reported as degradation under selection, not proof of miscalibration.

## 4. Spatial vulnerability (P1)

| | corner | other border | interior |
|---|---:|---:|---:|
| uniform (random squares) | 6% | 38% | 56% |
| diffusion attacker | 28% | 34% | 38% |
| VAEAC attacker (same images) | 38% | 41% | 21% |

- **Both attackers favour corners**, at about 5–6× the uniform rate.
- **The diffusion attacker also picks interior squares far more often than VAEAC's** (38% vs 21%). In the
  mean search-ES map (figure 3), diffusion's hardest cells are rows 3–4, columns 2 and 5, and row 6,
  columns 3–4. On the standard CelebA alignment those are **the eyes and the mouth**. VAEAC's hardest cells
  are the corners (0,0), (0,7) and (7,6), then the left eye.
- **The two vulnerability maps still agree.** Spearman ρ = 0.80 (p = 2e-15) between the two mean search-ES
  maps over 64 squares. Median per-image ρ = 0.66. The two attackers pick the same square on 48% of images,
  and the same region on 62%.

**Post hoc** (not in the protocol; no selection involved). Mean ES at every square, by region:

| model, unselected | corner | other border | interior | corner ÷ interior |
|---|---:|---:|---:|---:|
| diffusion, 8 search draws | 1.609 | 1.211 | 1.306 | 1.23 |
| diffusion coverage, 8 draws (calibrated ≈ 70%) | 48% | 52% | 50% | |
| VAEAC B1, 200 fresh draws | 1.964 | 1.397 | 1.236 | 1.59 |

- Corners are intrinsically harder for both models, more so for VAEAC.
- Diffusion's under-coverage is about the same in every region (48–52% against about 70% expected), so it
  is not specific to edges.

## 5. Transfer between architectures (P1)

| target | own attacker | other model's attacker | transfer / own |
|---|---|---|---|
| diffusion | 2.73 [2.06, 3.74] | VAEAC's square: 2.06 [1.38, 3.05] | 0.76 [0.64, 0.87] |
| VAEAC B1 | 3.17 [2.43, 4.15] | diffusion's square: 2.49 [1.81, 3.32] | 0.78 [0.68, 0.88] |

- The worst square found on one model raises the other model's ES to about 2–2.5× its random-square level.
  That is about three quarters of the damage its own attacker does, in both directions.
- **This is not a black-box attack.** The source attacker still knows the hidden content. Part of the
  transfer may be content difficulty that any model shares, such as a corner square with background clutter.

## 6. Diagnostics

- **Search stability:** two independent half-searches (4 draws each) pick the same square for 52% of images.
  The mean relative regret is 12.2%. With 8 search draws the argmax is noisy, so an oracle with exact scores
  would probably find somewhat worse squares. **The reported attack is therefore not the exact worst case.**
- **Selection gap:** search ES at the chosen square 4.670 vs fresh ES 4.797. No sign of winner's-curse
  inflation at this sample size; fresh draws are used regardless.
- **Monte Carlo error is small next to image-to-image variation.** The SE of the mean ES from the finite
  scoring draws is 0.015–0.041, against a sampling SE of 0.12–0.36.
- **Hygiene checks (before the main run):**
  - leakage test: the output is identical whether or not the hidden pixels are passed in (difference 0.0);
  - the same seed gives identical draws;
  - visible pixels are unchanged;
  - VAEAC-side search ES recomputed on the laptop reproduces the saved Stage 3 placements exactly.

## 7. Defense (P2)

**Not attempted.** The single booked GPU was fully used by the attack evaluation (about 27 min per image), so
figure 6 (the defense trade-off) was not produced.

## 8. What the pilot does and does not show

**Shows, as a preliminary result:**
- An oracle choice of the hidden square degrades a pretrained diffusion inpainter's predictive distribution on
  CelebA faces substantially (2.73× ES, −21.6 pp coverage). This is of the same order as for VAEAC on the
  same images.
- Vulnerable squares overlap strongly across the two architectures (ρ = 0.80, transfer about 0.76–0.78 of the
  own attack). Diffusion is relatively more exposed at the eyes and mouth.

**Does not show:**
- That diffusion models in general are vulnerable. There is one model, one sampler, one dataset and
  29 images.
- That either architecture is more robust.
- That the coverage drop is miscalibration rather than selection.
- That a realistic attacker, one who cannot see the hidden content, can do this.
- That the effect holds for people absent from the DDPM's training data (possible pretraining overlap,
  unverified).
- Anything about defenses for diffusion.

## 9. Files

`results/diffusion_pilot/`:
- `per_image/` (29 files), `per_image_results.npz`, `search_scores.npz`, `selected_placements.npy`;
- `test_results.json`, `bootstrap_results.json`, `verification.json`, `summary_tables.md`;
- `figures/fig1_attack_ratio`, `fig2_coverage`, `fig3_spatial`, `fig4_examples`, `fig5_transfer`
  (.png and .pdf);
- `config_used.yaml`, `execution_log.txt`, `main_run.log`;
- the pre-run records: `data_manifest.json`, `sampler_pilot.json`, `smoke_test.json`, `benchmark*.json`,
  `environment.json`, `vaeac_side.*`.

Reproduce the analysis with `sh scripts/pull_and_analyze_diffusion_pilot.sh`, or run the four scripts
`analyze_`, `verify_`, `plot_` and `report_diffusion_pilot.py` on the existing per-image files.
