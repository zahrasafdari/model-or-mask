# Is it the model or the mask?

Our CS485/585 course project on worst-case masking of generative inpainters.

We trained VAEAC to fill in one hidden 8×8 square of a 64×64 CelebA face and asked a simple question: what
happens if, for every image, you hide the square the model gets most wrong? Quite a lot. The energy score gets
about three times worse than for a random square, and the 90% intervals cover only about 65% of the hidden
pixels. Following our proposal, we trained a second model on mined hard squares and mixed it with the standard
one using a weight per square position. Under that per-image worst case, this cut the score by 9–15%.

Then we looked more closely. The worst square is picked by looking at the true pixels, which makes it an improper
way to score a forecast. Even the exact conditional of a Gaussian face model gets about 2.5 times worse under it,
and simply widening a perfect forecast makes it look better. On a proper worst-case measure (the worst square
position, averaged over images), the mined model is no better than the standard one. We checked this with a test
whose protocol we froze before running it. Most of the mined model's gain comes from completions that are better
on hard squares and worse on easy ones.

We also ran a small pilot with a diffusion inpainter (RePaint), described in
[`docs/diffusion_pilot_results.md`](docs/diffusion_pilot_results.md).

## What's here

- `src/` – data, masks, the VAEAC adapter, training, scoring, and the mixtures and gates
- `scripts/` – runners, analysis, verification and figure scripts for each stage
- `configs/` – configs, plus the `*.frozen.json` hash files written before each confirmatory run
- `docs/` – protocols and results for each stage, written as we went. The early ones still call the worst case
  an "attack"; we dropped that word once we saw it isn't one.
- `results/` – summary tables and JSON for every stage (no checkpoints or per-image arrays)
- `tests/` – unit tests

The project started on tabular data (U-VAE on the UCI wine data) before moving to images, so some of the code
and docs come from that phase.

## Setup

We used Python 3.11 with the packages in `requirements.txt` and `requirements-inpainting.txt`. The upstream
model code isn't included; clone it at the commits we used:

```bash
git clone https://github.com/tigvarts/vaeac third_party/vaeac
git -C third_party/vaeac checkout 80110ba55ed6b6362ddeea988980c007bb4f23f9
git clone https://github.com/Optim-Lab/U-VAE third_party/uvae
git -C third_party/uvae checkout 19cf305c996068c8c534f9d4ec5a35d23c356511
```

CelebA isn't included either, because its licence doesn't allow redistribution. Download the aligned images
(`img_align_celeba/`) and `identity_CelebA.txt` from the
[CelebA page](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) into `data/raw/celeba/celeba/`, then build the
64×64 cache once:

```bash
python -c "from src import image_data; image_data.preprocess()"
```

## Running

```bash
# Stage 3, per seed: train the experts, fit the gates, select on validation, then test once
python scripts/run_inpainting_stage3.py configs/inpainting_full.yaml --seed 1 --stage experts  # then gates, select, test

# Stage 4: worst-position score and widening baselines on held-out people
python scripts/run_stage4.py configs/stage4.yaml --seed 1 --device cuda
python scripts/analyze_stage4.py configs/stage4.yaml
```

The runners check the frozen hash files and refuse to start if anything they cover has changed. One seed took
about four hours on a single NVIDIA L40S; the analyses run fine on a laptop.

## Credits

VAEAC is by Ivanov, Figurnov and Vetrov (ICLR 2019) and U-VAE by Lim, An and Jeon (AAAI 2026); both are MIT
licensed. CelebA is by Liu, Luo, Wang and Tang (ICCV 2015).
