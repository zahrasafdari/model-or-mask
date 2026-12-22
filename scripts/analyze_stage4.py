"""Stage 4 analysis (docs/stage4_protocol.md): H1-H3 per seed, the summary rule, and the secondary quantities.

    python scripts/analyze_stage4.py configs/stage4.yaml

Reads <out>/seed*/eval_arrays.npz for every complete seed (manifest.json present), in seed order, and writes
<out>/summary/{results.json, tables.md}. Intervals: 95% percentile bootstrap over people, the same resamples
for every quantity of a seed (stream bootstrap + seed).
"""
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
G = 8
K = G * G
ROW, COL = np.divmod(np.arange(K), G)
EDGE = (ROW == 0) | (ROW == G - 1) | (COL == 0) | (COL == G - 1)
CORNER = ((ROW == 0) | (ROW == G - 1)) & ((COL == 0) | (COL == G - 1))
REGIONS = {"corner": CORNER, "border": EDGE & ~CORNER, "interior": ~EDGE}
PRED = ["B1", "B3", "LOOKUP", "W_width", "W_hedge", "W_recal"]


def ci(x, level):
    a = (1 - level) / 2
    lo, hi = np.quantile(x, [a, 1 - a])
    return [float(lo), float(hi)]


def analyse_seed(d, seed, cfg):
    B, level = cfg["bootstrap"]["n"], cfg["bootstrap"]["level"]
    u, inv = np.unique(d["identities"], return_inverse=True)
    n_id = len(u)
    cnt = np.bincount(inv, minlength=n_id).astype(float)
    rng = np.random.default_rng(cfg["streams"]["bootstrap"] + seed)
    idx = rng.integers(0, n_id, size=(B, n_id))
    N = np.zeros((B, n_id))
    np.add.at(N, (np.repeat(np.arange(B), n_id), idx.ravel()), 1.0)
    W = N @ cnt                                                     # images per resample
    preds = [p for p in PRED if f"es_score__{p}" in d]
    n = len(inv)
    ii = np.arange(n)
    half = np.random.default_rng(cfg["streams"]["bootstrap"] + 100 + seed).permutation(n_id) < n_id // 2
    q, qb = {}, {}
    for p in preds:
        es = d[f"es_score__{p}"].astype(float)                       # [n, 64]
        sel = d[f"es_search__{p}"].argmax(1)                         # the per-image oracle against P
        piw_i = es[ii, sel]
        S = np.stack([np.bincount(inv, weights=es[:, m], minlength=n_id) for m in range(K)], 1)
        R = S.sum(0) / n                                             # per-position mean ES
        Rb = (N @ S) / W[:, None]
        piwb = (N @ np.bincount(inv, weights=piw_i, minlength=n_id)) / W
        cov, wid = d[f"cov__{p}"].astype(float), d[f"width__{p}"].astype(float)
        a_in = half[inv]
        Ra, Rbh = es[a_in].mean(0), es[~a_in].mean(0)
        q[p] = {"PIW": float(piw_i.mean()), "WP": float(R.max()), "WP_position": int(R.argmax()),
                "WP_crossfit": float(0.5 * (Rbh[Ra.argmax()] + Ra[Rbh.argmax()])),
                "AVG": float(R.mean()), **{r: float(R[m].mean()) for r, m in REGIONS.items()},
                "cov_random": float(cov.mean()), "width_random": float(wid.mean()),
                "cov_at_oracle": float(cov[ii, sel].mean()), "width_at_oracle": float(wid[ii, sel].mean()),
                "oracle_pick_share": {r: float(m[sel].mean()) for r, m in REGIONS.items()},
                "per_position_es": R.tolist(), "per_position_cov": cov.mean(0).tolist()}
        qb[p] = {"PIW": piwb, "WP": Rb.max(1), "AVG": Rb.mean(1), **{r: Rb[:, m].mean(1) for r, m in REGIONS.items()}}

    def rel(p, k):
        return {"pct": 100 * (q[p][k] / q["B1"][k] - 1), "ci": ci(100 * (qb[p][k] / qb["B1"][k] - 1), level)}

    vs_b1 = {p: {k: rel(p, k) for k in ("PIW", "WP", "AVG", *REGIONS)} for p in preds if p != "B1"}
    hyp = cfg["hypotheses"]
    gap = vs_b1["B3"]["WP"]["pct"] - vs_b1["B3"]["PIW"]["pct"]
    gap_b = 100 * (qb["B3"]["WP"] / qb["B1"]["WP"]) - 100 * (qb["B3"]["PIW"] / qb["B1"]["PIW"])
    h1 = {"gap_points": gap, "ci": ci(gap_b, level), "threshold": hyp["h1_gap_points"]}
    h1["answer"] = "YES" if h1["ci"][0] > hyp["h1_gap_points"] else "NO"

    def share(p, thr):
        den = q["B1"]["PIW"] - q["B3"]["PIW"]
        if den <= 0:
            return {"share": None, "ci": None, "threshold": thr, "answer": "NO",
                    "note": "B3 does not improve the per-image oracle score in this seed"}
        s = (q["B1"]["PIW"] - q[p]["PIW"]) / den
        sb = (qb["B1"]["PIW"] - qb[p]["PIW"]) / (qb["B1"]["PIW"] - qb["B3"]["PIW"])
        c = ci(sb, level)
        return {"share": float(s), "ci": c, "threshold": thr, "answer": "YES" if c[0] > thr else "NO"}

    return {"n_images": int(n), "n_people": int(n_id), "quantities": q, "vs_B1": vs_b1,
            "H1": h1, "H2": share("W_width", hyp["h2_share"]), "H3": share("W_hedge", hyp["h3_share"]),
            "secondary_WP_B3_minus_B1": {"diff": q["B3"]["WP"] - q["B1"]["WP"],
                                         "ci": ci(qb["B3"]["WP"] - qb["B1"]["WP"], level)},
            "secondary_corner_B3_minus_B1": {"diff": q["B3"]["corner"] - q["B1"]["corner"],
                                             "ci": ci(qb["B3"]["corner"] - qb["B1"]["corner"], level)}}


def main():
    cfg_path = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "configs/stage4.yaml")
    cfg = yaml.safe_load(cfg_path.read_bytes())
    out = ROOT / cfg["out"]
    seeds = []
    for s in cfg["seeds"]:
        if not (out / f"seed{s}" / "manifest.json").exists():
            break                                                    # seeds are analysed in order, complete only
        seeds.append(s)
    res = {"config": str(cfg_path), "seeds_analysed": seeds, "per_seed": {}}
    for s in seeds:
        d = dict(np.load(out / f"seed{s}" / "eval_arrays.npz"))
        res["per_seed"][str(s)] = analyse_seed(d, s, cfg)
        res["per_seed"][str(s)]["fit"] = json.loads((out / f"seed{s}" / "fit.json").read_text())
    enough = all(s in seeds for s in (1, 2, 3)) or "smoke" in cfg["out"]
    res["summary"] = {h: ("SUPPORTED" if enough and seeds and all(res["per_seed"][str(s)][h]["answer"] == "YES"
                                                               for s in seeds) else
                          "NOT SUPPORTED" if enough and seeds else "NO CLAIM (seeds 1-3 incomplete)")
                      for h in ("H1", "H2", "H3")}
    (out / "summary").mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / "summary" / "results.json", "w"), indent=1)

    f = lambda r: f"{r['pct']:+.1f} [{r['ci'][0]:+.1f}, {r['ci'][1]:+.1f}]"
    L = ["# Stage 4 results", "", f"Seeds analysed: {seeds}. Summary: {res['summary']}", "",
         "## Hypotheses", "", "| seed | people / images | H1 gap (points) | H2 share W-width | H3 share W-hedge |",
         "|---|---|---|---|---|"]
    for s in seeds:
        r = res["per_seed"][str(s)]
        h = lambda x: (f"{x['share']:.2f} [{x['ci'][0]:.2f}, {x['ci'][1]:.2f}] {x['answer']}" if x["share"] is not None
                       else f"n/a {x['answer']}")
        L.append(f"| {s} | {r['n_people']} / {r['n_images']} | {r['H1']['gap_points']:+.1f} [{r['H1']['ci'][0]:+.1f}, "
                 f"{r['H1']['ci'][1]:+.1f}] {r['H1']['answer']} | {h(r['H2'])} | {h(r['H3'])} |")
    L += ["", "## Change against B1 (%), 95% intervals", "",
          "| seed | predictor | per-image oracle | worst position | average | corner | border | interior |",
          "|---|---|---|---|---|---|---|---|"]
    for s in seeds:
        for p, v in res["per_seed"][str(s)]["vs_B1"].items():
            L.append(f"| {s} | {p} | {f(v['PIW'])} | {f(v['WP'])} | {f(v['AVG'])} | {f(v['corner'])} | "
                     f"{f(v['border'])} | {f(v['interior'])} |")
    L += ["", "## Coverage and width (nominal 0.90)", "",
          "| seed | predictor | coverage, all positions | coverage at oracle square | width, all positions |",
          "|---|---|---|---|---|"]
    for s in seeds:
        for p, v in res["per_seed"][str(s)]["quantities"].items():
            L.append(f"| {s} | {p} | {v['cov_random']:.3f} | {v['cov_at_oracle']:.3f} | {v['width_random']:.3f} |")
    L += ["", "## Fitted widening factors", ""]
    for s in seeds:
        ft = res["per_seed"][str(s)]["fit"]
        L.append(f"- seed {s}: W-hedge {ft['W_hedge_per_region']}, W-recal {ft['W_recal_per_region']}, "
                 f"W-width {min(ft['W_width_per_position']):.2f}-{max(ft['W_width_per_position']):.2f}, "
                 f"boundary {ft['boundary_hits']}")
    (out / "summary" / "tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
