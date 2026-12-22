"""Do the three attack objectives choose the same masks? How much does predictive SD vary across masks?

python scripts/attack_overlap.py results/pilot  -> <run>/attack_overlap.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

run = Path(sys.argv[1])
rows = []
for f in sorted((run / "predictions").glob("*_conf.npz")):
    ds, seed, method = f.stem.split("_")[0], f.stem.split("_")[1], f.stem.split("_")[2]
    load = lambda a: np.load(run / "predictions" / f"{ds}_{seed}_{method}_{a}.npz")
    c, e, s, n, r = load("conf"), load("error"), load("score"), load("none"), load("random")
    rows.append(dict(dataset=ds, seed=int(seed[1:]), method=method,
                     same_mask_conf_error=float((c["mask"] == e["mask"]).all(1).mean()),
                     same_mask_conf_score=float((c["mask"] == s["mask"]).all(1).mean()),
                     sd_ratio_conf_vs_none=float(np.median(c["sd"] / n["sd"])),
                     sd_ratio_random_vs_none=float(np.median(r["sd"] / n["sd"])),
                     abs_err_ratio_conf_vs_none=float(np.median(np.abs(c["mean"] - c["y"]) / (np.abs(n["mean"] - n["y"]) + 1e-9)))))
d = pd.DataFrame(rows)
d.to_csv(run / "attack_overlap.csv", index=False)
print(d.groupby(["dataset", "method"]).mean(numeric_only=True).drop(columns="seed").round(3).to_markdown())
