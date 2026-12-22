"""POST HOC, EXPLORATORY checks added on 2026-12-22. Arrays only, CPU.

    python scripts/posthoc_review_checks.py
Writes results/posthoc_review_checks.json with:
  - width_bands: B3 vs B1 mean ES (%) on the 10% of squares, within each position, where B1's 90% interval is
    widest / middle / narrowest (a ranking that ignores the hidden pixels), on the decomposition images (one image
    per Stage 4 person) and on all Stage 4 images;
  - crossfit_wp_pct: B3 vs B1 on the cross-fitted worst-position score (Stage 4 secondary diagnostic);
  - wadapt_over_spread: W_adapt's PIW change over the spread effect of the 2x2 decomposition;
  - calibrated_coverage: coverage of the 5%-95% empirical-quantile interval of S exchangeable draws (as computed in
    scripts/run_stage4.py) for a perfectly calibrated forecast, S = 16, 32, 200 (Monte Carlo);
  - b1_difficulty_rank: rank (1 = hardest) of each square by B1's mean ES, averaged over the six seeds, and B3's
    change per seed at the six squares where B3 beats B1 on average.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
S4, DEC = ROOT / "results/stage4_worst_position", ROOT / "results/stage4_decomposition"
SEEDS = range(1, 7)
BANDS = {"widest 10%": (0.9, 1.0), "middle 10%": (0.45, 0.55), "narrowest 10%": (0.0, 0.1)}


def width_bands(path_fmt):
    out = {}
    for s in SEEDS:
        d = np.load(path_fmt.format(s))
        w, e1, e3 = (d[k].astype(float) for k in ("width__B1", "es_score__B1", "es_score__B3"))
        rank = (w.argsort(0).argsort(0) + 0.5) / w.shape[0]
        out[str(s)] = {b: float(100 * (e3[m].mean() / e1[m].mean() - 1))
                       for b, (lo, hi) in BANDS.items() for m in [(rank >= lo) & (rank < hi)]}
    return out


res = {"status": "POST HOC, EXPLORATORY",
       "width_bands": {"decomposition_images": width_bands(str(DEC / "seed{}" / "arrays.npz")),
                       "stage4_images": width_bands(str(S4 / "seed{}" / "eval_arrays.npz"))}}
q = json.loads((S4 / "summary/results.json").read_text())["per_seed"]
res["crossfit_wp_pct"] = {s: 100 * (q[s]["quantities"]["B3"]["WP_crossfit"] / q[s]["quantities"]["B1"]["WP_crossfit"] - 1)
                          for s in map(str, SEEDS)}
r = json.loads((DEC / "summary/results.json").read_text())["per_seed"]
res["wadapt_over_spread"] = {s: r[s]["decomposition"]["PIW"]["spread_size"]["est"] / r[s]["decomposition"]["PIW"]["spread"]["est"]
                             for s in map(str, SEEDS)}
rng = np.random.default_rng(20261222)
cal = {}
for S in (16, 32, 200):
    X, y = rng.standard_normal((200_000, S)), rng.standard_normal(200_000)
    lo, hi = np.quantile(X, [0.05, 0.95], axis=1)
    cal[str(S)] = float(((y >= lo) & (y <= hi)).mean())
res["calibrated_coverage"] = cal
rel, d31 = [], []
for s in SEEDS:
    d = np.load(S4 / f"seed{s}" / "eval_arrays.npz")
    m1, m3 = d["es_score__B1"].astype(float).mean(0), d["es_score__B3"].astype(float).mean(0)
    rel.append(m1 / m1.mean())
    d31.append(100 * (m3 / m1 - 1))
rel, d31 = np.mean(rel, 0), np.array(d31)
order = np.argsort(-rel)
better = np.where(d31.mean(0) < 0)[0]
res["b1_difficulty_rank"] = {f"{p // 8},{p % 8}": {"rank": int(np.where(order == p)[0][0]) + 1,
                                                   "b3_vs_b1_pct_by_seed": d31[:, p].round(2).tolist(),
                                                   "seeds_better": int((d31[:, p] < 0).sum())} for p in better}
(ROOT / "results/posthoc_review_checks.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
