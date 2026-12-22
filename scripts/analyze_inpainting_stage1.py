"""Paired analysis of the Stage 1 pilot (validation only, one seed).

python scripts/analyze_inpainting_stage1.py [results/inpainting_pilot]
Writes <dir>/paired_analysis.json. Differences are paired per validation image (same images,
same scoring draws for every model); SE = sd(differences)/sqrt(n).
"""
import json
import sys
from pathlib import Path

import numpy as np

D = Path(sys.argv[1] if len(sys.argv) > 1 else "results/inpainting_pilot")
M = ["W", "B0", "B1", "B2", "B3"]
d = {m: np.load(D / f"eval_{m}.npz") for m in M}
for m in M:
    assert (d[m]["id"] == d["W"]["id"]).all()
PAIRS = [("B0", "W"), ("B1", "B0"), ("B2", "B1"), ("B3", "B1"), ("B3", "B2"), ("B3", "B0")]
out = {"pairs": {}, "worst_over_random": {}, "worst_placement_counts": {}, "corner_share": {}}
for r in ["fixed", "random", "worst_score", "worst_error"]:
    for a, b in PAIRS:
        x = d[a][f"{r}__es"] - d[b][f"{r}__es"]
        out["pairs"][f"{r}:{a}-{b}"] = {
            "mean_diff": float(x.mean()), "se": float(x.std(ddof=1) / len(x) ** 0.5),
            "ratio": float(d[a][f"{r}__es"].mean() / d[b][f"{r}__es"].mean()),
            "frac_a_better": float(np.mean(x < 0))}
corners = [0, 7, 56, 63]
for m in M:
    out["worst_over_random"][m] = float(d[m]["worst_score__es"].mean() / d[m]["random__es"].mean())
    c = np.bincount(d[m]["placement_worst_score"], minlength=64)
    out["worst_placement_counts"][m] = c.reshape(8, 8).tolist()
    out["corner_share"][m] = float(c[corners].sum() / c.sum())
(D / "paired_analysis.json").write_text(json.dumps(out, indent=2))
for k, v in out["pairs"].items():
    print(f"{k:24s} {v['mean_diff']:+.4f} ± {v['se']:.4f}  ratio {v['ratio']:.3f}  a-better {v['frac_a_better']:.2f}")
print("worst/random", {k: round(v, 2) for k, v in out["worst_over_random"].items()})
print("corner share", {k: round(v, 3) for k, v in out["corner_share"].items()})
