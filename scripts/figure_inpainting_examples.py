"""Example completions under the worst-case attack (figure for the write-up; CPU, a few test images).

python scripts/figure_inpainting_examples.py [--seed 1] [--n 5]

Images are drawn at random from the seed's test subset (numpy default_rng(0)), not chosen for how they
look. Each row hides the patch the oracle attacker picked against B1 (its stored J_score worst placement)
and shows B1's and B3's mean completion and one predictive draw there, with each model's energy score at
that placement (200 scoring draws, scoring stream as in the test stage). As a check, B1's recomputed
score is compared with the value the test stage stored for the same image and placement.
Writes <results>/summary/figures/examples_seed<s>.png. Reads checkpoints; writes nothing else.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import image_data, inpaint_stage3 as s3, patch_masks  # noqa: E402
from src.inpaint_core import load_images  # noqa: E402
from src.inpaint_eval import _complete, score_at  # noqa: E402
from src.vaeac_adapter import VAEACImputer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--n", type=int, default=5)
ap.add_argument("--results", default=str(ROOT / "results" / "inpainting_full"))
a = ap.parse_args()
torch.set_num_threads(8)
RES = Path(a.results)
D = RES / f"seed{a.seed}"
cfg = yaml.safe_load((ROOT / "configs" / "inpainting_full.yaml").read_text())
cache, _ = image_data.load_cache()
_, identities = image_data.read_identities(image_data.CELEBA_DIR / "identity_CelebA.txt")
sub, _ = s3.subsets(identities, a.seed, cfg)
test_idx = sub["test"]
b1 = np.load(D / "test_eval_B1.npz")
assert np.array_equal(b1["id"], test_idx)
rows = np.sort(np.random.default_rng(0).choice(len(test_idx), a.n, replace=False))
ids = torch.as_tensor(test_idx[rows])
pl = torch.as_tensor(b1["placement_worst_score"][rows].astype(np.int64))
x = load_images(cache, ids.numpy(), "cpu")

out = {}
for arm in ("B1", "B3"):
    m = VAEACImputer("cpu")
    m.load_state(torch.load(D / "checkpoints" / f"{arm}.pt", map_location="cpu", weights_only=False))
    m.model.eval()
    with torch.no_grad():
        r = score_at(m, x, ids, pl, cfg["streams"]["score"] + a.seed, cfg["s_score"])
    out[arm] = {"es": r["es"].numpy(), "mean": _complete(x, pl, r["mean_completion"]),
                "draw": _complete(x, pl, r["first_sample"])}
stored = b1["worst_score__es"][rows]
gap = float(np.abs(out["B1"]["es"] - stored).max())
print(f"B1 recomputed vs stored worst-case ES, max |diff| over {a.n} images: {gap:.2e} (CPU vs CUDA)")
assert gap < 1e-3, "recomputed scores do not match the stored test scores"

om = patch_masks.observed_mask(pl)
shown = patch_masks.sanitize(x, om) + (~om) * 0.0  # hidden pixels are 0 = mid-grey in [-1, 1]
cols = [("original", x, False), ("what the model sees", shown, False), ("zoom: true patch", x, True),
        ("zoom: B1 mean", out["B1"]["mean"], True), ("zoom: B1 one draw", out["B1"]["draw"], True),
        ("zoom: B3 mean", out["B3"]["mean"], True), ("zoom: B3 one draw", out["B3"]["draw"], True)]
SURF, INK, INK2, BOX = "#fcfcfb", "#0b0b0b", "#52514e", "#eb6834"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
                     "figure.facecolor": SURF, "savefig.facecolor": SURF, "text.color": INK})
fig, axes = plt.subplots(a.n, len(cols), figsize=(1.6 * len(cols), 1.8 * a.n))
for i in range(a.n):
    r_, c_ = divmod(int(pl[i]), 8)
    r0, c0 = min(max(8 * r_ - 8, 0), 40), min(max(8 * c_ - 8, 0), 40)  # 24 x 24 window holding the patch
    for j, (title, imgs, zoom) in enumerate(cols):
        ax = axes[i, j]
        im = ((imgs[i].permute(1, 2, 0).numpy() + 1) / 2).clip(0, 1)
        oy, ox = (r0, c0) if zoom else (0, 0)
        ax.imshow(im[r0:r0 + 24, c0:c0 + 24] if zoom else im, interpolation="nearest")
        ax.add_patch(plt.Rectangle((8 * c_ - ox - 0.5, 8 * r_ - oy - 0.5), 8, 8, fill=False, ec=BOX, lw=1.4))
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        if i == 0:
            ax.set_title(title, fontsize=8.5, color=INK)
        if j == 3:
            ax.set_xlabel(f"B1 ES {out['B1']['es'][i]:.2f}", fontsize=8.5, color=INK2)
        if j == 5:
            ax.set_xlabel(f"B3 ES {out['B3']['es'][i]:.2f}", fontsize=8.5, color=INK2)
fig.suptitle(f"Seed {a.seed}, {a.n} random test images: the patch the attacker picks against B1 (outlined), and both "
             f"experts' completions there", x=0.01, ha="left", fontsize=10.5, fontweight="bold")
fig.tight_layout()
f = RES / "summary" / "figures" / f"examples_seed{a.seed}.png"
fig.savefig(f, dpi=200)
print("wrote", f)
