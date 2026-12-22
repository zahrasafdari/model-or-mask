# Diffusion pilot: summary tables (EXPLORATORY; generated from test_results.json)

- **Images:** 29 test images, 29 identities (Stage 3 seed 1 test subset).
- **Diffusion sampler:** {'C': {'steps': 50, 'jump_length': 5, 'jump_n_sample': 3, 'eta': 1.0}}.
- **Draws:** 8 search draws per placement, 32 fresh scoring draws.
- **Intervals:** 95% identity-cluster bootstrap, 2000 resamples.
- **Independent verification:** 27 checks, 0 failed.

## Main table (same images; absolute ES not comparable across models)

| model | fixed ES | random ES | attacked ES | attack ratio (attacked / random) [95% CI] | random coverage | attacked coverage |
|---|---:|---:|---:|---|---:|---:|
| VAEAC B1 (64×64, 200 draws) | 1.349 | 1.432 | 4.539 | 3.171 [2.426, 4.155] | 90.8% | 65.7% |
| Diffusion, RePaint C (256×256, pooled to 192 values, 32 draws) | 1.633 | 1.758 | 4.797 | 2.728 [2.065, 3.740] | 63.9% | 42.3% |

## Diffusion: secondary metrics

| regime | ES | RMSE | coverage 90% | width 90% | PSNR (dB) | native ES / √D |
|---|---:|---:|---:|---:|---:|---:|
| fixed | 1.633 | 0.157 | 56.1% | 0.225 | 22.71 | 0.1231 |
| random | 1.758 | 0.170 | 63.9% | 0.287 | 24.08 | 0.1330 |
| worst | 4.797 | 0.435 | 42.3% | 0.453 | 13.72 | 0.3566 |
| transfer_vaeac | 3.622 | 0.346 | 50.8% | 0.494 | 15.90 | 0.2726 |

## Changes under attack (diffusion unless stated)

- **Attacked vs random ES:** +172.8% [+106.5, +274.0]; attacked vs fixed +193.8% [+147.0, +246.1].
- **Native-resolution ES, attacked vs random:** +168.2% [+105.7, +261.0].
- **Coverage change:** -21.6 pp [-27.9, -15.3]; VAEAC on the same images -25.1 pp [-31.3, -18.4].
- **Interval width, attacked / random:** 1.580 [1.273, 2.007].
- **RMSE, attacked / random:** 2.560 [1.992, 3.404].

## Transfer between architectures (ratios to the target's random-square ES)

| target | own attacker | other model's attacker | transfer / own |
|---|---|---|---|
| diffusion | 2.728 [2.065, 3.740] | VAEAC's square: 2.060 [1.384, 3.051] | 0.755 [0.636, 0.874] |
| VAEAC B1 | 3.171 [2.426, 4.155] | diffusion's square: 2.485 [1.809, 3.321] | 0.784 [0.683, 0.877] |

## Where the attacker hides the square

| | corner | other border | interior |
|---|---:|---:|---:|
| uniform (random squares) | 6% | 38% | 56% |
| diffusion attacker | 28% | 34% | 38% |
| VAEAC attacker (same images) | 38% | 41% | 21% |

- **Same square chosen by both attackers:** 48% of images. **Same region:** 62%.
- **Spearman correlation of the two mean search-ES maps (64 squares):** ρ = 0.80 (p = 2e-15). **Median per-image ρ:** 0.66.

## Post hoc: are edges harder without an attacker? (no selection involved)

| model, unselected | corner | other border | interior | corner ÷ interior ES |
|---|---:|---:|---:|---:|
| diffusion mean ES (search draws) | 1.609 | 1.211 | 1.306 | 1.23 |
| diffusion coverage, 8 draws (calibrated ≈ 70%) | 48% | 52% | 50% | |
| VAEAC B1 mean ES (200 fresh draws) | 1.964 | 1.397 | 1.236 | 1.59 |

## Diagnostics

- **Search stability:** two independent half-searches (4 draws each) pick the same square for 52% of images; mean relative regret 12.2%.
- **Selection gap:** search ES at the chosen square 4.670, versus fresh ES 4.797. This is why fresh draws are used.
- **Monte Carlo SE of the mean ES, fixed:** ≈ 0.0174, against a sampling SE of 0.1169.
- **Monte Carlo SE of the mean ES, random:** ≈ 0.0148, against a sampling SE of 0.3340.
- **Monte Carlo SE of the mean ES, worst:** ≈ 0.0414, against a sampling SE of 0.3594.
- **Monte Carlo SE of the mean ES, transfer_vaeac:** ≈ 0.0407, against a sampling SE of 0.3264.
