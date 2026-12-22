"""POST HOC, EXPLORATORY: does the independent-draw flaw matter for the diffusion perfect-model check?

The Dec 8 perfect-model null used one held-out model draw per square as the pseudo-truth. Pseudo-truths are
therefore independent across the 64 squares, while real patches come from one coherent face. If real-truth
scores were much more correlated across neighbouring squares than null scores, the max over squares (and so
the null's worst/random ratio) would be distorted.
Check: within each image, the Spearman correlation of the energy score at adjacent squares (112 pairs), for
the real truth and for the null (each of the 8 draws held out in turn). Both use 7-draw ensembles.
Input: the diffusion pilot's per-image search draws (group repo, results/diffusion_pilot/per_image/*.npz).
Usage: python scripts/posthoc_diffusion_null_coherence.py [path to diffusion_pilot/per_image]
Writes results/posthoc_gaussian_face/diffusion_null_coherence.json.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else \
    ROOT / "results" / "diffusion_pilot" / "per_image"
G = 8
NB = [(a, b) for a in range(64) for b in range(64) if a < b and abs(a // G - b // G) + abs(a % G - b % G) == 1]
A, B = np.array([p[0] for p in NB]), np.array([p[1] for p in NB])


def es_fair(X, y):
    S = len(X)
    pd = np.linalg.norm(X[:, None] - X[None], axis=2)
    return np.linalg.norm(X - y, axis=1).mean() - 0.5 * pd.sum() / (S * (S - 1))


def main():
    files = sorted(glob.glob(str(SRC / "*.npz")))
    real_c, null_c = [], []
    for f in files:
        z = np.load(f)
        X, T = z["search_pooled"].astype(float), z["truth_pooled"].astype(float)
        er = np.array([es_fair(X[m, :7], T[m]) for m in range(64)])
        real_c.append(spearmanr(er[A], er[B])[0])
        for k in range(8):
            keep = np.arange(8) != k
            en = np.array([es_fair(X[m, keep], X[m, k]) for m in range(64)])
            null_c.append(spearmanr(en[A], en[B])[0])
    out = {"status": "POST HOC, EXPLORATORY", "n_images": len(files), "n_adjacent_pairs": len(NB),
           "real_truth_mean_corr": float(np.mean(real_c)), "real_truth_sd": float(np.std(real_c)),
           "independent_null_mean_corr": float(np.mean(null_c)), "independent_null_sd": float(np.std(null_c))}
    (ROOT / "results/posthoc_gaussian_face").mkdir(parents=True, exist_ok=True)
    json.dump(out, open(ROOT / "results/posthoc_gaussian_face/diffusion_null_coherence.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
