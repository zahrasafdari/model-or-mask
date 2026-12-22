"""Analysis of the EXPLORATORY Stage 4 follow-up (docs/stage4_decomposition_plan.md): completion versus spread.

    python scripts/analyze_stage4_decomp.py [results dir, default results/stage4_decomposition]

Reads <dir>/seed*/arrays.npz for every complete seed and writes <dir>/summary/{results.json, tables.md}.
Per seed: a reproduction check against the stored Stage 4 scores, every predictor against B1 (PIW, WP, AVG,
regions; coverage and width), the 2x2 centre x spread decomposition of B3 - B1, and the difficulty bands.
Intervals: 95% percentile bootstrap over people, 2000 resamples, stream 34000 + seed; the same resamples
for every quantity of a seed.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STAGE4 = ROOT / "results/stage4_worst_position"
G, K = 8, 64
ROW, COL = np.divmod(np.arange(K), G)
EDGE = (ROW == 0) | (ROW == G - 1) | (COL == 0) | (COL == G - 1)
CORNER = ((ROW == 0) | (ROW == G - 1)) & ((COL == 0) | (COL == G - 1))
REGIONS = {"corner": CORNER, "border": EDGE & ~CORNER, "interior": ~EDGE}
VARIANTS = ["B1", "B3", "C3S1", "C1S3", "W_adapt", "C1S3n", "W_width", "W_hedge"]
METRICS = ["PIW", "WP", "AVG"]
BANDS = {"hardest 10%": (0.9, 1.0), "middle 10%": (0.45, 0.55), "easiest 10%": (0.0, 0.1)}
B_BOOT, LEVEL, STREAM_BOOT = 2000, 0.95, 34000
REPRO_KEYS = [f"es_{t}__{p}" for t in ("search", "score") for p in ("B1", "B3", "W_width", "W_hedge")] + \
             [f"{m}__{p}" for m in ("width", "cov") for p in ("B1", "B3", "W_width", "W_hedge")]


def ci(x):
    a = (1 - LEVEL) / 2
    lo, hi = np.quantile(x, [a, 1 - a])
    return [float(lo), float(hi)]


def est(v, vb):
    return {"est": float(v), "ci": ci(vb)}


def reproduction(d, seed):
    e = dict(np.load(STAGE4 / f"seed{seed}" / "eval_arrays.npz"))
    pos = np.searchsorted(e["ids"], d["ids"])
    assert (e["ids"][pos] == d["ids"]).all()
    rep = {}
    for k in REPRO_KEYS:
        a, b = d[k].astype(float), e[k][pos].astype(float)
        if k.startswith("cov"):
            rep[k] = {"max_abs": float(np.abs(a - b).max()), "mean_abs": float(np.abs(a - b).mean())}
        else:
            rep[k] = {"max_rel": float((np.abs(a - b) / np.abs(b)).max())}
    same_pick = {p: float((d[f"es_search__{p}"].argmax(1) == e[f"es_search__{p}"][pos].argmax(1)).mean())
                 for p in ("B1", "B3")}
    ok = all(v.get("max_rel", 0) <= 1e-3 and v.get("mean_abs", 0) <= 1e-3 for v in rep.values())
    return {"pass": bool(ok), "keys": rep, "same_oracle_square": same_pick}


def analyse_seed(d, seed):
    u, inv = np.unique(d["identities"], return_inverse=True)
    n_id, n = len(u), len(inv)
    rng = np.random.default_rng(STREAM_BOOT + seed)
    idx = rng.integers(0, n_id, size=(B_BOOT, n_id))
    N = np.zeros((B_BOOT, n_id))
    np.add.at(N, (np.repeat(np.arange(B_BOOT), n_id), idx.ravel()), 1.0)
    agg = lambda w: np.bincount(inv, weights=w, minlength=n_id)          # per-person sums
    cnt = agg(np.ones(n))
    W = N @ cnt
    ii = np.arange(n)
    q, qb = {}, {}
    for p in VARIANTS:
        es = d[f"es_score__{p}"].astype(float)
        sel = d[f"es_search__{p}"].argmax(1)
        S = np.stack([agg(es[:, m]) for m in range(K)], 1)
        Rm, Rb = S.sum(0) / n, (N @ S) / W[:, None]
        cov, wid = d[f"cov__{p}"].astype(float), d[f"width__{p}"].astype(float)
        q[p] = {"PIW": float(es[ii, sel].mean()), "WP": float(Rm.max()), "WP_position": int(Rm.argmax()),
                "AVG": float(Rm.mean()), **{r: float(Rm[m].mean()) for r, m in REGIONS.items()},
                "cov_random": float(cov.mean()), "cov_at_oracle": float(cov[ii, sel].mean()),
                "width_random": float(wid.mean()), "width_at_oracle": float(wid[ii, sel].mean())}
        qb[p] = {"PIW": (N @ agg(es[ii, sel])) / W, "WP": Rb.max(1), "AVG": Rb.mean(1),
                 **{r: Rb[:, m].mean(1) for r, m in REGIONS.items()}}

    def pct(p, k):
        return 100 * (q[p][k] / q["B1"][k] - 1), 100 * (qb[p][k] / qb["B1"][k] - 1)

    vs_b1 = {p: {k: est(*pct(p, k)) for k in METRICS + list(REGIONS)} for p in VARIANTS if p != "B1"}
    decomp = {k: decompose(lambda p: pct(p, k)) for k in METRICS}

    # difficulty bands: symmetric difficulty, ranked within position
    s1, s3 = d["es_search__B1"].astype(float), d["es_search__B3"].astype(float)
    diff = 0.5 * (s1 / s1.mean(0) + s3 / s3.mean(0))
    rank = (diff.argsort(0).argsort(0) + 0.5) / n                         # within-position percentile
    bands = {}
    for name, (lo, hi) in BANDS.items():
        msk = ((rank >= lo) & (rank < hi)).astype(float)
        c_i = agg(msk.sum(1))
        Nc = N @ c_i
        mean = lambda a: (float((a * msk).sum() / msk.sum()), (N @ agg((a * msk).sum(1))) / Nc)
        m = {p: mean(d[f"es_score__{p}"].astype(float)) for p in VARIANTS}
        bp = lambda p: (100 * (m[p][0] / m["B1"][0] - 1), 100 * (m[p][1] / m["B1"][1] - 1))
        e1, e3 = mean(d["err__B1"].astype(float)), mean(d["err__B3"].astype(float))
        rr = mean(d["r"].astype(float))
        bands[name] = {"n_cells": int(msk.sum()),
                       "vs_B1": {p: est(*bp(p)) for p in VARIANTS if p != "B1"},
                       "centre_error_ratio_B3_over_B1": est(e3[0] / e1[0], e3[1] / e1[1]),
                       "mean_width_ratio_r": est(*rr),
                       "decomposition": decompose(bp)}
    return {"n_images": int(n), "n_people": int(n_id), "quantities": q, "vs_B1": vs_b1,
            "decomposition": decomp, "bands": bands}


def decompose(v):
    """v(p) -> (pct vs B1, bootstrap pct). Points of % of B1; centre + spread = total exactly."""
    t, c31, c13, wa, c13n = (v(p) for p in ("B3", "C3S1", "C1S3", "W_adapt", "C1S3n"))
    parts = {"total": (t[0], t[1]),
             "centre": (0.5 * (c31[0] + t[0] - c13[0]), 0.5 * (c31[1] + t[1] - c13[1])),
             "spread": (0.5 * (c13[0] + t[0] - c31[0]), 0.5 * (c13[1] + t[1] - c31[1])),
             "interaction": (t[0] - c13[0] - c31[0], t[1] - c13[1] - c31[1]),
             "spread_size": wa, "spread_shape_at_B3_width": (c13[0] - wa[0], c13[1] - wa[1]),
             "spread_shape_at_B1_width": c13n}
    out = {k: est(*x) for k, x in parts.items()}
    if t[0] < 0:                                                         # B3 gains: shares of the gain
        for k in ("centre", "spread"):
            out[f"{k}_share"] = est(parts[k][0] / t[0], parts[k][1] / t[1])
        c, s = out["centre"], out["spread"]
        out["reading"] = ("mainly completions" if c["est"] / t[0] > 0.5 and c["ci"][1] < 0 else
                          "mainly spread" if s["est"] / t[0] > 0.5 and s["ci"][1] < 0 else "mixed")
    return out


def main():
    res_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results/stage4_decomposition"
    seeds = [s for s in range(1, 7) if (res_dir / f"seed{s}" / "manifest.json").exists()]
    res = {"status": "exploratory, post-hoc (docs/stage4_decomposition_plan.md)", "seeds": seeds, "per_seed": {}}
    for s in seeds:
        d = dict(np.load(res_dir / f"seed{s}" / "arrays.npz"))
        r = analyse_seed(d, s)
        r["reproduction"] = reproduction(d, s)
        r["manifest"] = json.loads((res_dir / f"seed{s}" / "manifest.json").read_text())
        res["per_seed"][str(s)] = r
    (res_dir / "summary").mkdir(parents=True, exist_ok=True)
    (res_dir / "summary" / "results.json").write_text(json.dumps(res, indent=1))

    f = lambda x: f"{x['est']:+.1f} [{x['ci'][0]:+.1f}, {x['ci'][1]:+.1f}]"
    P = lambda s: res["per_seed"][str(s)]
    L = ["# Stage 4 follow-up: completion versus spread (EXPLORATORY)", "",
         f"Seeds: {seeds}. One image per person. Changes in % of B1, 95% bootstrap intervals over people.", "",
         "## Reproduction of the stored Stage 4 scores", "",
         "| seed | images | ES max rel diff | width max rel diff | coverage mean abs diff | same oracle square B1 / B3 | pass |",
         "|---|---|---|---|---|---|---|"]
    for s in seeds:
        rp = P(s)["reproduction"]
        es = max(v["max_rel"] for k, v in rp["keys"].items() if k.startswith("es_"))
        wd = max(v["max_rel"] for k, v in rp["keys"].items() if k.startswith("width"))
        cv = max(v["mean_abs"] for k, v in rp["keys"].items() if k.startswith("cov"))
        L.append(f"| {s} | {P(s)['n_images']} | {es:.1e} | {wd:.1e} | {cv:.1e} | "
                 f"{rp['same_oracle_square']['B1']:.3f} / {rp['same_oracle_square']['B3']:.3f} | {rp['pass']} |")
    L += ["", "## Every predictor against B1 (%)", "",
          "| seed | predictor | per-image oracle | worst position | average |", "|---|---|---|---|---|"]
    for s in seeds:
        for p, v in P(s)["vs_B1"].items():
            L.append(f"| {s} | {p} | {f(v['PIW'])} | {f(v['WP'])} | {f(v['AVG'])} |")
    L += ["", "## Decomposition of B3 - B1 (points of % of B1)", "",
          "| seed | score | total | centre | spread | interaction | spread size | spread shape (B3 width) "
          "| shape (B1 width) | reading |", "|---|---|---|---|---|---|---|---|---|---|"]
    for s in seeds:
        for k in METRICS:
            v = P(s)["decomposition"][k]
            L.append(f"| {s} | {k} | {f(v['total'])} | {f(v['centre'])} | {f(v['spread'])} | {f(v['interaction'])} | "
                     f"{f(v['spread_size'])} | {f(v['spread_shape_at_B3_width'])} | {f(v['spread_shape_at_B1_width'])} | "
                     f"{v.get('reading', 'n/a (B3 does not gain)')} |")
    L += ["", "## By difficulty (symmetric, within position)", "",
          "| seed | band | B3 | C3S1 | C1S3 | W_adapt | W_hedge | centre error B3/B1 | width ratio r | reading |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for s in seeds:
        for b, v in P(s)["bands"].items():
            vb = v["vs_B1"]
            ce, rr = v["centre_error_ratio_B3_over_B1"], v["mean_width_ratio_r"]
            L.append(f"| {s} | {b} | {f(vb['B3'])} | {f(vb['C3S1'])} | {f(vb['C1S3'])} | {f(vb['W_adapt'])} | "
                     f"{f(vb['W_hedge'])} | {ce['est']:.3f} [{ce['ci'][0]:.3f}, {ce['ci'][1]:.3f}] | "
                     f"{rr['est']:.2f} | {v['decomposition'].get('reading', 'n/a')} |")
    L += ["", "## Coverage and width (nominal 0.90)", "",
          "| seed | predictor | coverage, all | coverage at oracle square | width, all | width at oracle square |",
          "|---|---|---|---|---|---|"]
    for s in seeds:
        for p, v in P(s)["quantities"].items():
            L.append(f"| {s} | {p} | {v['cov_random']:.3f} | {v['cov_at_oracle']:.3f} | {v['width_random']:.3f} | "
                     f"{v['width_at_oracle']:.3f} |")
    (res_dir / "summary" / "tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
