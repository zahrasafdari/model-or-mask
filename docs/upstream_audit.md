# Upstream U-VAE audit

## Sources

| Item | Value |
|---|---|
| Repository | https://github.com/Optim-Lab/U-VAE (MIT License, © 2025 Optim-Lab; `third_party/uvae/LICENSE` kept) |
| Pinned commit | `19cf305c996068c8c534f9d4ec5a35d23c356511` (matches the brief; `git rev-parse HEAD` in `third_party/uvae`) |
| Paper | Lim, An, Jeon, "Impute Missing Entries with Uncertainty", AAAI 2026, 9 pp. Downloaded from the AAAI OJS site to `data/papers/uvae_aaai2026.pdf` (not redistributed in git). |
| Supplement | `third_party/uvae/Appendix(U-VAE).pdf` (31 pp., shipped in the repo) |

**What was read.** I read these upstream files in full: `modules/model.py`, `modules/train.py`, `main.py`, `imputer.py`, `datasets/preprocess.py`, `modules/utility.py`, `modules/evaluation.py`, `modules/evaluation_multiple.py`, and the start of `modules/missing.py` and `datasets/raw_data.py`. I did not audit `metric_*.py` because none of it is used here.

For the paper and appendix, I read the method sections, appendix A.5–A.7 (spline quantile function, closed-form objective, prior/posterior), and D.1 (hyperparameters, Algorithm 1). I extracted them as text with `pypdf` and searched by keyword. Equations may not have extracted perfectly. I have not read every page closely.

**No reproduction claim.** I did not attempt to reproduce the paper's reported metrics. The evaluation protocol used here is different (see C below).

## Reuse and patching

`third_party/uvae` stays **unmodified**. `src/upstream.py` copies `modules/model.py` and `modules/train.py` into `build/uvae_patched_<hash>/` and applies the patch sets below with `patch -p1`. The SHA-256 of the applied patches is written to every checkpoint and to `manifest.json`.

| Patch set | File | Applied in pilot? | Changes objective or predictions? |
|---|---|---|---|
| runtime | `patches/runtime/0001-runtime-minimal.patch` | **yes** (all arms) | no |
| numerical | `patches/numerical/0001-quantile-inverse-robust.patch` | **no** | yes (only in the edge cases listed under G) |

The runtime patch makes exactly two changes:
1. `model.py`: `super(DImVAE, self).__init__()` → `super(UVAE, self).__init__()`.
2. `train.py`: `import wandb` becomes optional (`try/except ImportError`), and `wandb.log` is called only if a W&B run is active.

The upstream code reused by the adapter (`src/uvae_adapter.py`) is:
- `UVAE` itself: encoder/posterior, `prior`, `decoder`, `quantile_parameter`, `quantile_function`, `quantile_inverse`.
- From `train.py`: `input_masking`, `output_masking`, `continuous_CRPS`.

`UVAEImputer.base_loss` copies the per-batch body of `train_function` line for line. `tests/test_uvae_inference_and_attacks.py::test_adapter_base_loss_equals_upstream_training_step` checks that two epochs through the adapter give **bit-identical parameters** to two epochs of upstream `train_function` with the same seed. One subtlety: upstream's `DataLoader` draws one value from the global RNG each epoch, and the test emulates that draw.

I did **not** reuse `main.py`, `imputer.py`, `UVAE.impute` or `UVAE.sampling`:
- `impute` reseeds the global RNG and always imputes the dataset it is given.
- The adapter re-implements the prior sample `z = mean + exp(logvar/2)·noise` with explicit noise tensors (same formula), so that attack search can use common random numbers and final evaluation can use independent draws.

## Findings

Status labels:
- **confirmed (reproduced)**: an error was observed by running code.
- **confirmed (minimal check)**: a small numerical demonstration, saved in `results/audit/audit_checks.json` (`scripts/audit_upstream.py`).
- **code inspection**: established by reading the code only.

### A. Constructor references undefined `DImVAE`: confirmed (reproduced)
`UVAE(cfg, info, device)` raised `NameError: name 'DImVAE' is not defined`. This is fixed by the runtime patch.

### B. Hard W&B dependency: confirmed (reproduced + inspection)
- `modules/train.py` has `import wandb` at module level, so importing it without wandb raised `ModuleNotFoundError`.
- `main.py` and `imputer.py` pip-install wandb and log in from `wandb_api.txt` when the import fails, call `wandb.init` at import time, and `imputer.py` downloads checkpoints as W&B artifacts.

**Handling:** neither script is executed. The runtime patch makes wandb optional. Checkpoints are local `torch.save` files that store model and optimizer states, config, upstream commit, patch hash, seed, epoch, split hashes and scaler parameters. No tracking is enabled and no credentials are read.

### C. `imputer.py` evaluates on the training rows: code inspection
`imputer.py` builds `test_dataset` but calls `model.impute(train_dataset)`. `evaluate()` then compares those imputations against `train_dataset`, using `test_dataset` only for downstream regression, classification and congeniality metrics. `multiple_evaluate` also imputes `train_dataset`. The paper's single- and multiple-imputation results therefore come from in-sample imputation of artificially masked training cells.

**Our protocol is different.** We use a 60/20/20 split by row. The model is fit on training rows only. On held-out (validation or test) rows, the fixed target is hidden and imputed from the conditional prior. Nothing in this repository should be read as reproducing the paper's metrics.

### D. Posterior during training vs. conditional prior at inference: code inspection, enforced by tests
In training, the encoder sees every available cell, including the re-masked cells that are scored. In `impute`, only the prior network sees `input_masking(batch, observed)`.

In this repository, every deployment-time prediction, attack search and evaluation goes through `UVAEImputer.predict_target` / `sample`, which call only `model.get_prior` → `quantile_parameter` → `quantile_function`. Neither function takes unmasked values: `input_masking` *assigns* 0 to hidden cells. Tests show that predictions do not change when hidden cells are set to NaN or 1e3, or when target truth changes. The posterior encoder runs only inside `base_loss`, on training rows.

### E. Categorical semantics: not used here (numerical-only pilot)
- **Gumbel sign: confirmed (minimal check).** `gumbel_sampling` returns `log(-log U)`, which is the *negative* of a standard Gumbel draw. With logits (2, 0, −1) and 200k draws, upstream Gumbel-max gives frequencies (0.870, 0.108, 0.021). The softmax is (0.844, 0.114, 0.042), and standard Gumbel-max reproduces it (0.843, 0.115, 0.042). Upstream categorical imputation samples therefore do not follow the model's softmax.
- **CE row selection index: confirmed as indexing semantics (minimal check).** `train.py` loops `for j, dim in enumerate(num_categories)` and selects rows with `output_mask[:, j]`. `output_mask` columns are feature indices with continuous features first, so with continuous features present the CE loss for categorical feature *j* uses the mask of continuous column *j*. The correct column would be `cont_dim + j`. I demonstrated this on a toy mask but did not measure its effect on a trained mixed-type model.
- **Not patched.** Neither issue affects the numerical-only experiments. Both must be fixed and re-checked before any mixed-type extension.

### F. `continuous_CRPS` is a shifted, scaled surrogate: confirmed (minimal check)
- **Appendix A.6** gives the standard closed-form spline CRPS (Gasthaus et al. 2019): `(2α̃−1)y + (1−2α̃)γ + Σ β_l[...]`.
- **The code** computes `0.5·(2α̃·y + (1−2α̃)γ + Σ β_l[...])`, i.e. **`0.5·(CRPS + y)`**.

I compared against trapezoid integration of `∫₀¹ 2·pinball_α(y − Q(α)) dα` over 20,001 levels and 400 random decoder outputs:

| Region | max \|upstream − 0.5(CRPS+y)\| |
|---|---|
| Q(0) < y < Q(1) (251 rows) | 3.4e-8 |
| y ≤ Q(0) (73 rows) | 2.2e-8 |
| y ≥ Q(1), correct α̃ (73 rows) | 1.5e-8 |
| y ≥ Q(1), α̃ flipped (3 rows; see G) | 0.047 |

The `+y` term depends only on the target, so it contributes no parameter gradient. Excluding flipped rows, decoder gradients match 0.5·∇CRPS to a relative difference of 6e-5. The upstream `recon` value (and the "loss" in our logs) is therefore **not** CRPS: it can be negative and scales with y. I would not call the shift itself a bug, because it does not change the optimizer path. All reported CRPS here comes from `src/scores.py` (fair sample estimator; exact Gaussian for the oracle).

### G. Quantile spline checks
- **Monotonicity: holds by construction (confirmed).** The slope on segment k is `relu(h_{k+1}) ≥ 0`. No violations were found on random-init outputs, and a test checks trained-model knots.
- **Flat segments: present.** Slopes that are exactly zero (dead ReLUs) give point masses. About 29% of segments are flat at random initialization. Our CDF and quantile code treats flat segments as point masses.
- **Exact-zero knot dropped from the inverse: confirmed (minimal check), measure-zero.** `where(knot <= x, knot, 0).type(bool)` turns a knot whose *value* is exactly 0.0 into False. With γ = 0 and Q(α) = α, x = 0.5 inverts to α̃ = 1.0 instead of 0.5; shifting by 1e-3 gives 0.5. This needs an exact float zero, so it should be negligible in practice.
- **Sign flip above the support: confirmed (minimal check). New; not listed in the brief.**
  - For y ≥ Q(1), every knot is included and the denominator becomes `Σ_{l≤L} β_l + threshold`. That is the slope of a phantom segment beyond α = 1.
  - When that ReLU is dead, the sum of β differences is 0 only up to float error. Values like −1.5e-8 plus `threshold = 1e-8` give a negative denominator, so α̃ is clipped to the threshold (≈ 0) instead of 1.
  - Both the loss value and its gradient are then wrong, and the gradient pushes the quantiles *down* while the target lies above them.
  - At random initialization this hit 3 of the 76 rows above the support.
  - `scripts/diagnose_inverse.py` counts occurrences in trained checkpoints (results in `docs/results.md`).
- **Below the support:** α̃ is clipped to `threshold`, which is correct within 1e-8.

The optional numerical patch keeps exact-zero knots, clamps slope sums at 0, and sets α̃ = 1 for y ≥ Q(1). **It is not applied in the pilot**, so every arm shares the runtime-only baseline. Applying it would be a separately labeled ablation.

### Other differences between paper/appendix and code: code inspection
- **Prior variance.** Appendix A.7 describes a learned prior variance σ²(x_m; θ). The code uses a **fixed** prior variance `prior_var = 0.1` (the prior network outputs only the mean).
- **Decoder input.** Appendix A.5 writes the quantile function as Q_j(α, z, x_m). The code's decoder takes **only z**.
- **Network width.** The encoder and prior hidden width equal the number of features (`hidden_dim = cont_dim + disc_dim`), which is very small.
- **Unused knot coefficient.** The decoder's 11th β coefficient never affects Q on [0, 1]. It enters only through the inverse, as described above.

We use the code as written; these are the upstream choices.

## Changes to the training and evaluation protocol (ours, not upstream)

| Aspect | Upstream | This repo |
|---|---|---|
| Rows imputed for evaluation | training rows | held-out validation/test rows only |
| Missingness | MCAR/MAR/MNAR masks on training data | complete records; one fixed target hidden at prediction; attacker hides b extra context features |
| Split | 80/20 train/test | 60/20/20 train/val/test after removing duplicate wine records |
| Warm-up batch size | 1024 (1–2 updates/epoch on these data) | 64, 1000 epochs, no shuffling as upstream. Chosen on **validation** benign CRPS (`results/warmup_check*`); changes the number of updates, not the objective |
| Fine-tuning | none | 40 epochs, batch 64, shuffled, from the shared warm-up checkpoint and optimizer state |
| Imputation output | one draw per cell (`impute`) | 1000 iid draws, each with a latent draw z and a quantile level α; mean, variance and 90% interval computed exactly for the 1000-component z-mixture |
| Metrics | RMSE, WD, downstream, MI coverage | CRPS (fair estimator), RMSE/MAE, 90% PI coverage/width, interval score, risk-coverage, confident-error rate |
| Tracking | W&B | local files only |

## Still unverified
- The paper's reported numbers, and whether `datasets/raw_data.py` matches the paper's datasets.
- The behavior of categorical/mixed-type training after fixing E.
- Whether the in-sample evaluation in C is intended by the authors.
- How much the sign flip changes trained-model quality, i.e. a with/without numerical-patch ablation. This has not been run.
- `metric_*.py`, `missing.py`: not audited.
- Full equation-level reading of the paper. Text extraction of equations is lossy.

## Addendum: model-variant patch (diagnostic only)
`patches/model/0001-learned-prior-variance.patch` is an **architecture change**, not a fix. With it, the prior network outputs a mean and a log-variance (the learned σ²(x_m) of appendix A.7); without it, the variance is fixed at 0.1. The log-variance bias is initialized to log(0.1).

It is used only in `scripts/diagnose_uncertainty.py`, and the pilot arms never use it.

**One variant per process.** `src/upstream.py` now raises an error if a second patch variant is requested in a process that has already imported one, because Python caches the `modules.*` imports.
