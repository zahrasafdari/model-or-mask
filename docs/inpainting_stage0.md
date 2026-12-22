# Inpainting port: Stage 0 status (2026-10-09)

**Status:** Stage 0 is partly complete. Stopped before any long run, as the implementer prompt requires: the benchmark and projection are below, and a compute budget is needed. **Blocker:** CelebA could not be downloaded (see "Data"). Nothing in this document is an experimental result. The benchmark uses synthetic tensors and is a software check only.

## Environment (the three lines the prompt asks for)
- **White-wine follow-up command:**
  `python scripts/run_experiment.py configs/learnedvar_whitewine_experts.yaml --out results/learnedvar_whitewine`, then
  `python scripts/run_whitewine_followup.py --seed {1,2,3} --stage select`, then `--stage test`.
- **CelebA:** not present on this machine; it still has to be downloaded (blocked, see below).
- **GPU:** none with CUDA. Apple M4 (10 cores, 24 GB unified memory) with MPS; torch 2.14.1.
- **Version control:** the project directory is not a git repository, so "work on a branch" was not possible. All new work is in new files (listed below), and no existing file was modified. The white-wine freeze manifest still verifies, with 0 changed files.

## Backbone: VAEAC, pinned
| Item | Value |
|---|---|
| Upstream | https://github.com/tigvarts/vaeac |
| Authorship check | All 16 commits by Oleg Ivanov (GitHub user tigvarts), first author. The ICLR 2019 paper (arXiv:1806.02382), p. 6: "The code is available at https://github.com/tigvarts/vaeac". |
| Commit | `80110ba55ed6b6362ddeea988980c007bb4f23f9` (2020-07-02), vendored unmodified in `third_party/vaeac` (working tree clean) |
| License | MIT, Copyright (c) 2020 Oleg Ivanov |
| Runtime patch | `patches/vaeac_runtime/0001-bool-mask-indexing.patch` (SHA-256 `e85bf565…f4d6`): `observed[mask.byte()]` → `observed[mask.bool()]`. Without it, torch 2.14 raises "masked_fill_ only supports boolean masks". No semantic change. |
| Loader | `src/vaeac_upstream.py`: copies VAEAC.py, nn_utils.py, prob_utils.py, train_utils.py and train.py into `build/vaeac_patched_<hash>/`, applies the patches, and refuses to mix variants in one process. URL, commit, license and patch hash go into every checkpoint (`VAEACImputer.state`). |

### Documented deviations from upstream
1. **Resolution.** Upstream's CelebA network is built for 128×128 crops (seven poolings to 1×1). `src/vaeac_celeba64.py` is that network with its first 128×128 stage removed, so 64×64 inputs reach 1×1 after six poolings. All other layers, the Gaussian likelihood (min σ = 1e-2), Adam (lr 2e-4), batch size 16 and VLB scaling (divide by pixels per channel, now 64²) are unchanged.
2. **Inference in eval() mode.** Upstream never calls `model.eval()`; `inpaint.py` samples with BatchNorm in train mode. Then an image's prediction depends on the other images in its batch, and attack searches and mining silently update the BatchNorm running statistics. All sampling, mining and attack search here use eval mode. Tested: an image's draws are unchanged when its batch companions are removed.
3. **Full predictive distribution.** Upstream's CelebA sampler returns the Gaussian decoder mean "to avoid white noise". For proper scoring, predictive draws here include latent noise **and** pixel noise from the Gaussian decoder.

## Implemented (new files only)
- `src/vaeac_upstream.py`, `src/vaeac_celeba64.py`, `src/vaeac_adapter.py`:
  - base loss = upstream's per-batch objective;
  - eval-mode conditional-prior sampling of each row's hidden patch, with explicit latent and pixel noise;
  - differentiable prior-predictive energy-score term for the robust arms;
  - checkpoints carrying provenance.
- `src/patch_masks.py`:
  - an 8×8 grid of 8×8 patches, giving 64 placements of exactly 192 hidden dimensions (no ragged patches);
  - fixed placement = grid cell (3, 3), pixels 24–31, one of the four cells touching the image centre;
  - assignment-based sanitization and legality assertions;
  - random placements keyed by (stream, image id), so they are identical across arms.
- `src/energy_scores.py`:
  - fair energy score with the full S×S distance matrix;
  - exact mixture decomposition in w (A0, A1, B00, B11, B01 with norms);
  - independent-Bernoulli mixture sampler, plus a stratified sampler kept only to test its bias;
  - pixel RMSE, coverage, width and PSNR.
- `src/image_data.py`:
  - CelebA reading;
  - preprocessing: upstream CenterCrop(128), resize to 64 (antialiased), stored as uint8, tensors in [-1, 1];
  - check of the official partition for identity overlap;
  - 60/20/20 identity-disjoint split by seed, split hashing, and an identity-disjointness assertion.
- `scripts/benchmark_inpainting.py`.
- `requirements-inpainting.txt`: torchvision 0.29.1, gdown 6.4.2, lpips 0.1.4, installed with torch and numpy held fixed.
- **Mixture convention:** w is the weight on B3 (F1), as in `src/mask_mixture.py`. The prompt's "w·p_std + (1−w)·p_rob" corresponds to 1 − w here.

## Tests (30 passed, 1 skipped: the real-CelebA identity test, pending data)
- **Adapter equivalence**, written first (`tests/test_vaeac_adapter.py`). Upstream `train.py` runs unmodified via runpy, with only its inputs injected; the adapter replica runs in a separate process. After 2 epochs, every parameter, BatchNorm buffer and Adam state tensor is **bit-identical**.
  - **Negative control:** the replica without upstream's validation passes does *not* match.
  - **Pinned to CPU, 1 thread, deterministic algorithms**, because MPS and CUDA reductions are not guaranteed bit-reproducible.
- **Hidden patch never reaches inference:** setting it to NaN or ±1e6 leaves the draws bit-identical, while changing a visible pixel changes them.
- **Batch independence of predictions** (eval mode).
- **Energy score:** equals 1-D CRPS in D = 1; matches a brute-force computation; recovers the N(0,1) reference value; mixture endpoints equal the experts.
- **Mixture estimators:** the Bernoulli sampler recovers a known mixture's score within 4 standard errors, while the stratified round(wS) sampler misses it by more than 10 standard errors (S = 4, 20,000 replicates).
- **Masks and placements:** every one of the 64 masks hides exactly one grid-aligned 192-dimension patch; random placement streams are identical across batching and differ across streams.
- **Identity-disjoint split** on synthetic identities, including a check that an image-level split *is* caught.
- **Earlier suites still pass:** all 25 earlier tests are unchanged.
- **Still to write with the Stage 1 runner:** fixed-seed run reproduction, and separate generators for search and scoring at runner level (they are already separate at the module level).

## Data: UNBLOCKED (2026-11-06)
- **Download:** the official Google Drive quota cleared. `img_align_celeba.zip` (MD5 ok, 202,599 images), `identity_CelebA.txt` and `list_eval_partition.txt` (MD5 ok) were downloaded through torchvision's official file list.
- **Official partition:** identity-disjoint (0 shared identities among 10,177; sizes 162,770 / 19,867 / 19,962).
- **Our splits:** the 60/20/20 identity splits for seeds 1–3 verify as disjoint (train ≈ 121–123k images). The real-data identity test now passes.
- **Preprocessed cache:** `data/processed/celeba64/images.npy` (uint8, 202,599 × 64 × 64 × 3, SHA-256 `09d9c88a…ae87`), built in 41 s. Visual check: `results/inpainting_benchmark/sanity_grid.png`.

## Data: history (2026-10-09, BLOCKED at the time)
- **What failed:** `torchvision.datasets.CelebA(download=True)` and individual downloads of `identity_CelebA.txt` and `list_eval_partition.txt` all failed with Google Drive's "Too many users have viewed or downloaded this file recently", for every CelebA file (`data/raw/celeba/download.log`).
- **No unofficial mirror was used.**
- **Required files in `data/raw/celeba/celeba/`:** `img_align_celeba.zip` (MD5 `00d2c5bc6d35e252742224ab0c1e8fcb`), `identity_CelebA.txt`, `list_eval_partition.txt`.
- The smoke run on real images and the identity-overlap check of the official partition are pending.

## Benchmark (synthetic tensors; batch 16; 5.50 M parameters)

| operation | MPS | CPU (8 threads) |
|---|---|---|
| step, B0 (base loss) | 0.135 s | 0.90 s |
| step, B1 (base + ES term, 8 draws) | 0.392 s | 2.73 s |
| mining per step (8 of 64 candidates × 8 draws) | 0.443 s | 3.76 s |
| step, B2/B3 (with mining) | 0.834 s (**×2.13 over B1**) | 6.48 s (×2.38) |
| search, all 64 placements, one image, one expert, S = 16 / 32 | 0.42 / 0.79 s | 3.6 / 7.1 s |
| scoring, one image, both experts, S = 100 / 200 / 400 | 0.08 / 0.15 / 0.31 s | 0.72 / 1.40 / 3.01 s |
| peak memory | process 1.0 GB; MPS driver 13.5 GB (the 64×32 search batch) | process 8.2 GB |

**MPS is about 7× faster than CPU and is the planned device.** The 64-placement search should be chunked to keep MPS memory well below 24 GB.

## Projected wall time (MPS, measured rates; DRAFT plan to be cut to your budget)
**Draft pilot plan:**
- 20,000 identity-split training images; warm-up 20 epochs; each arm 5 epochs (1250 steps per epoch);
- Stage 1 evaluation on 1,000 validation images per arm (S_search 16, S_score 200);
- Stage 2 gate caches on 2,000 training images (64 placements × 32 draws per expert), plus 1,000 validation images.

| component | estimate |
|---|---|
| warm-up W (25,000 steps × 0.135 s) | 56 min |
| B0 / B1 / B2 / B3 (6,250 steps each) | 14 / 41 / 87 / 87 min |
| Stage 1 evaluation, 5 checkpoints × 1,000 images | 54 min |
| Stage 2 training-row caches (2,000 images × 2 experts × 64 placements × S 32) | 53 min |
| Stage 2 validation search and scoring (1,000 images) | 32 min |
| gate fitting (lookup LP and conv gate) | ~10 min (not yet measured) |
| **one seed, Stages 1–2** | **≈ 7.2 h** |
| **Stage 3, three seeds** (W, B1, B3 + gates + validation + one test evaluation; B0/B2 omitted) | **≈ 5.2 h per seed, ≈ 16 h total** (≈ 21 h with B0 and B2) |

These numbers exclude data preprocessing (one pass over 202,599 JPEGs). They also do not establish that 20 warm-up epochs on 20,000 images train VAEAC adequately; that is checked on validation in Stage 1.

If the budget is smaller, the prompt's cut order applies:
1. fewer candidate placements per mining step (8 → 4 roughly halves the mining cost);
2. smaller resolution;
3. fewer evaluation images;
4. fewer seeds, last.

## Not done (by design or blocked)
- **Blocked or waiting for the budget:** smoke on real CelebA images; the pilot and full configs; Stages 1–4; the scoring-draw Monte Carlo standard error on real data.
- **Planned with the Stage 1 runner:** LPIPS (installed, wired into secondary metrics there); the energy-score equivalent of `scripts/mining_stability.py`; the 64-weight lookup and the convolutional gate.
- **Planned before Stage 3:** `docs/inpainting_protocol.md`.
