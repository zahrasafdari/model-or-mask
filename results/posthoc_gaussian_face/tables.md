# Exact-conditional Gaussian face model (post hoc, exploratory)

Full-covariance Gaussian on 64x64x3 CelebA, 50000 training images (seed 1 train split), ridge 3e-05 x mean variance (held-out log-likelihood). Forecaster = exact conditional, scaled by s. 2000 images per scenario; worst square chosen with 16 draws, scored with 200 fresh draws.

## At s = 1 (the exact conditional)

| truth | per-image worst / random ES [95% CI] | worst position / average | coverage random | coverage at per-image worst | worst picks corner / border / interior |
|---|---|---|---|---|---|
| coherent | 2.46 [2.41, 2.51] | 1.76 | 0.898 | 0.711 | 57 / 39 / 4% |
| independent | 2.46 [2.41, 2.51] | 1.77 | 0.898 | 0.708 | 58 / 38 / 4% |
| real faces | 3.69 [3.57, 3.82] | 1.77 | 0.879 | 0.535 | 33 / 46 / 20% |

**Independence artifact:** independent-null ratio / coherent ratio = 1.000 [0.977, 1.023]; mean correlation of adjacent squares' ES under coherent truth = 0.002.

## Which scale s each criterion prefers (coherent truth: s = 1 is the truth)

| s | random ES | average-position ES | worst-position ES | per-image worst ES |
|---|---|---|---|---|
| 0.8 | 0.9582 | 0.9524 | 1.6794 | 2.4340 |
| 0.9 | 0.9497 | 0.9442 | 1.6656 | 2.3757 |
| 1 | 0.9467 | 0.9414 | 1.6614 | 2.3283 |
| 1.05 | 0.9470 | 0.9418 | 1.6625 | 2.3069 |
| 1.1 | 0.9483 | 0.9433 | 1.6655 | 2.2881 |
| 1.2 | 0.9540 | 0.9492 | 1.6767 | 2.2571 |
| 1.3 | 0.9632 | 0.9586 | 1.6940 | 2.2326 |
| 1.5 | 0.9902 | 0.9860 | 1.7439 | 2.2081 |
| 1.75 | 1.0367 | 1.0330 | 1.8286 | 2.2120 |
| 2 | 1.0936 | 1.0902 | 1.9313 | 2.2501 |
- best s (coherent): {'random_es': 1.0, 'avg_position_es': 1.0, 'per_image_worst_es': 1.5, 'worst_position_es': 1.0}
- best s (independent): {'random_es': 1.0, 'avg_position_es': 1.0, 'per_image_worst_es': 1.5, 'worst_position_es': 1.0}
- best s (real faces): {'random_es': 1.0, 'avg_position_es': 1.0, 'per_image_worst_es': 2.0, 'worst_position_es': 1.0}

## Truth-blind adaptive selector (coherent truth, exact coverage)

- rule: argmax_m || E[X_m | X_-m] - mu_m ||  (never sees X_m directly); 20000 images
- coverage at selected square 0.9002 vs random square 0.9005: difference -0.0003 [-0.0019, +0.0013]
- standardized residual energy: selected 0.9981, random 0.9972 (1.0 = calibrated)
- MCAR check: fixed square coverage 0.9001, all positions 0.9000

Runtime 268 s.
