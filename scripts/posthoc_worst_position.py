"""POST HOC, EXPLORATORY: the worst-position expected energy score, from cached Stage 3 / 3b test arrays.

Why. The reported "worst" regime is a per-image oracle: for each image, the square that scores worst
against the TRUE hidden pixels. That criterion is improper (it can reward over-dispersed forecasts).
The worst-position score is
    WP(Q) = max over the 64 positions m of  E_images[ ES(Q_m, X_m) ],
the expected score at the hardest *position*, chosen without looking at any one image's hidden
pixels. Each per-position term is a proper score, and the true conditional minimises all of them at
once, so WP is proper (it measures group-DRO risk over positions).

What is used (nothing is re-sampled; no model is run):
- test_search_terms.npz: p [n, 64, 3], quadratic coefficients of the fair energy score of the B1/B3
  mixture at every (image, position), from the 16-draw attack-search draws (shared noise, fair terms):
  ES_im(w) = p0 + p1 w + p2 w^2 (src.mask_mixture.qval). w = 0 is B1, w = 1 is B3.
- weights_test.npz: the deployed weight of every predictor at every (image, position).
- test_eval_gates.npz: the reported 200-fresh-draw scores in the random and per-image-worst regimes.
- frozen_selection.json: which candidate each family selected (fallbacks are named "B1").
These test images were already used for the confirmatory analyses, so everything here is exploratory.

Uncertainty: 95% percentile bootstrap over identities (2000 resamples, the same resamples for every
predictor, so differences are paired). The plug-in max over 64 positions is biased upward slightly;
a cross-fitted value (position chosen on one random half of the identities, scored on the other) is
reported next to it.

Usage: python scripts/posthoc_worst_position.py   (CPU, about a minute)
Writes results/posthoc_worst_position/{results.json, tables.md, per_position_es.npz}.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import image_data, patch_masks  # noqa: E402
from src.mask_mixture import qval  # noqa: E402

RUNS = [("inpainting_full", s) for s in (1, 2, 3)] + [("inpainting_stage3b", s) for s in (4, 5, 6)]
OUT = ROOT / "results" / "posthoc_worst_position"
N_BOOT, LEVEL = 2000, 0.95
BOOT_SEED, SPLIT_SEED = 20261220, 20261221
G = patch_masks.GRID
ROW, COL = np.divmod(np.arange(G * G), G)
EDGE = (ROW == 0) | (ROW == G - 1) | (COL == 0) | (COL == G - 1)
CORNER = ((ROW == 0) | (ROW == G - 1)) & ((COL == 0) | (COL == G - 1))
GROUPS = {"corner": CORNER, "border": EDGE & ~CORNER, "interior": ~EDGE}
assert (CORNER.sum(), (EDGE & ~CORNER).sum(), (~EDGE).sum()) == (4, 24, 36)


def counts_matrix(n_units, rng):
    """[N_BOOT, n_units] multiplicities of a with-replacement resample of the units."""
    idx = rng.integers(0, n_units, size=(N_BOOT, n_units))
    N = np.zeros((N_BOOT, n_units))
    np.add.at(N, (np.repeat(np.arange(N_BOOT), n_units), idx.ravel()), 1.0)
    return N


def ci(x):
    a = (1 - LEVEL) / 2
    lo, hi = np.quantile(x, [a, 1 - a])
    return float(lo), float(hi)


def analyse(stage, seed, identities):
    d = ROOT / "results" / stage / f"seed{seed}"
    p = np.load(d / "test_search_terms.npz")["p"]
    W = np.load(d / "weights_test.npz")
    ev = np.load(d / "test_eval_gates.npz")
    ids = np.load(d / "test_eval_B1.npz")["id"]
    sel = json.load(open(d / "frozen_selection.json"))["selected"]
    assert p.shape == (len(ids), 64, 3)

    u, inv = np.unique(identities[ids], return_inverse=True)
    n_id = len(u)
    cnt = np.bincount(inv, minlength=n_id).astype(np.float64)
    N = counts_matrix(n_id, np.random.default_rng(BOOT_SEED + seed))
    half = np.random.default_rng(SPLIT_SEED + seed).permutation(n_id) < n_id // 2
    in_a = half[inv]

    names = {"B1": "B1", "B3": "B3"}
    for fam in ("constant", "lookup", "content"):
        names[f"selected {fam}"] = sel[fam]
    candidates = [k for k in W.files if not k.endswith("_projected")]

    def stats(name):
        q = qval(p, W[name])                                   # [n, 64] 16-draw fair ES
        S = np.stack([np.bincount(inv, weights=q[:, m], minlength=n_id) for m in range(64)], 1)
        R = S.sum(0) / cnt.sum()                               # per-position mean ES
        Rb = (N @ S) / (N @ cnt)[:, None]                      # [B, 64]
        # cross-fit: choose the position on one half of the identities, score it on the other
        Ra, Rb_half = q[in_a].mean(0), q[~in_a].mean(0)
        xfit = 0.5 * (Rb_half[Ra.argmax()] + Ra[Rb_half.argmax()])
        # reported 200-fresh-draw scores (deployed gate path)
        rnd, wst = ev[f"{name}|random|es"].astype(np.float64), ev[f"{name}|worst|es"].astype(np.float64)
        sr = np.bincount(inv, weights=rnd, minlength=n_id)
        sw = np.bincount(inv, weights=wst, minlength=n_id)
        return {
            "R": R,
            "wp": float(R.max()), "wp_pos": int(R.argmax()), "wp_xfit": float(xfit),
            "avg": float(R.mean()),
            "groups": {g: float(R[m].mean()) for g, m in GROUPS.items()},
            "img_worst_search": float(q.max(1).mean()),
            "rand200": float(rnd.mean()), "worst200": float(wst.mean()),
            "_b": {"wp": Rb.max(1), "avg": Rb.mean(1),
                   "rand200": (N @ sr) / (N @ cnt), "worst200": (N @ sw) / (N @ cnt),
                   **{g: Rb[:, m].mean(1) for g, m in GROUPS.items()}},
        }

    st = {k: stats(k) for k in candidates}
    b1 = st["B1"]
    # checks: the search-term per-position mean ES is an unbiased estimate of the same quantity the
    # 200-draw random regime estimates; the attack placement re-derived from p must match the stored one
    chk_place = {k: float((qval(p, W[k]).argmax(1) == ev[f"{k}|worst|placement"]).mean())
                 for k in ("B1", "B3", sel["lookup"])}

    def rel(name, key):
        """relative change vs B1 (%), with a paired identity-bootstrap interval."""
        x, y = st[name]["_b"][key], b1["_b"][key]
        val = (lambda s: s["groups"][key]) if key in GROUPS else (lambda s: s[key])
        pt = 100 * (val(st[name]) / val(b1) - 1)
        return {"pct": float(pt), "ci": [100 * v for v in ci(x / y - 1)]}

    rows = {}
    for label, name in names.items():
        s = st[name]
        rows[label] = {
            "name": name,
            "avg_position_es": s["avg"],
            "worst_position_es": s["wp"], "worst_position": s["wp_pos"],
            "worst_position_rowcol": [int(ROW[s["wp_pos"]]), int(COL[s["wp_pos"]])],
            "worst_position_es_crossfit": s["wp_xfit"],
            "worst_position_ci": list(ci(s["_b"]["wp"])),
            "group_es": s["groups"],
            "per_image_worst_es_200": s["worst200"], "random_es_200": s["rand200"],
            "per_image_worst_es_search16": s["img_worst_search"],
            "ratio_worst_position_to_avg": s["wp"] / s["avg"],
            "ratio_per_image_worst_to_random_200": s["worst200"] / s["rand200"],
            "vs_B1": {k: rel(name, k) for k in ("wp", "avg", "rand200", "worst200", "corner", "border",
                                                 "interior")},
        }
    allc = {k: {"worst_position_es": st[k]["wp"], "avg_position_es": st[k]["avg"],
                "per_image_worst_es_200": st[k]["worst200"],
                "wp_vs_B1_pct": 100 * (st[k]["wp"] / b1["wp"] - 1),
                "worst200_vs_B1_pct": 100 * (st[k]["worst200"] / b1["worst200"] - 1)} for k in candidates}
    # dispersion of the experts (reported 200-draw arrays): is B3 simply wider?
    e1, e3 = np.load(d / "test_eval_B1.npz"), np.load(d / "test_eval_B3.npz")
    disp = {reg: {"width_ratio_B3_B1": float(e3[f"{reg}__pix_width90"].mean() / e1[f"{reg}__pix_width90"].mean()),
                  "cov90_B1": float(e1[f"{reg}__pix_cov90"].mean()), "cov90_B3": float(e3[f"{reg}__pix_cov90"].mean())}
            for reg in ("fixed", "random", "worst_score")}
    rows["_dispersion"] = disp
    checks = {
        "n_images": int(len(ids)), "n_identities": int(n_id),
        "attack_placement_match_rate": chk_place,
        "B1_avg_position_es_search16": b1["avg"], "B1_random_es_200": b1["rand200"],
    }
    maps = {f"{k}": st[n]["R"] for k, n in names.items()}
    return rows, allc, checks, maps


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    _, identities = image_data.read_identities(image_data.CELEBA_DIR / "identity_CelebA.txt")
    res, maps = {"status": "POST HOC, EXPLORATORY (test images already used)", "runs": {}}, {}
    for stage, seed in RUNS:
        rows, allc, checks, m = analyse(stage, seed, identities)
        res["runs"][f"seed{seed}"] = {"stage": stage, "selected": rows, "all_candidates": allc, "checks": checks}
        for k, v in m.items():
            maps[f"seed{seed}|{k}"] = v
        print(f"seed {seed} done", flush=True)
    json.dump(res, open(OUT / "results.json", "w"), indent=1)
    np.savez(OUT / "per_position_es.npz", **maps)

    L = ["# Worst-position energy score (post hoc, exploratory)", "",
         "Relative change vs B1 in %, with 95% identity-bootstrap intervals. Lower is better.",
         "- **per-image worst**: the reported oracle regime (200 fresh draws), improper.",
         "- **worst position**: max over the 64 positions of the mean ES over test images (16-draw search "
         "terms), proper.", "- **average position**: mean over all 64 positions (the random regime's target).", "",
         "| seed | predictor | per-image worst | worst position | average position | corner | border | interior "
         "| WP pos (row, col) | WP / avg |", "|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda r: f"{r['pct']:+.1f} [{r['ci'][0]:+.1f}, {r['ci'][1]:+.1f}]"
    for sk, run in res["runs"].items():
        for label, r in run["selected"].items():
            if label.startswith("_"):
                continue
            v = r["vs_B1"]
            nm = label if r["name"] in ("B1", "B3") else f"{label} ({r['name']})"
            L.append(f"| {sk[4:]} | {nm} | {f(v['worst200'])} | {f(v['wp'])} | {f(v['avg'])} | {f(v['corner'])} | "
                     f"{f(v['border'])} | {f(v['interior'])} | {tuple(r['worst_position_rowcol'])} | "
                     f"{r['ratio_worst_position_to_avg']:.2f} |")
    L += ["", "Absolute values (ES): B1 per seed", "",
          "| seed | per-image worst (200) | worst position (plug-in / cross-fit) | average position | random (200) |",
          "|---|---|---|---|---|"]
    for sk, run in res["runs"].items():
        r = run["selected"]["B1"]
        L.append(f"| {sk[4:]} | {r['per_image_worst_es_200']:.3f} | {r['worst_position_es']:.3f} / "
                 f"{r['worst_position_es_crossfit']:.3f} | {r['avg_position_es']:.3f} | {r['random_es_200']:.3f} |")
    L += ["", "Dispersion of the experts (reported 200-draw arrays; nominal coverage 0.90)", "",
          "| seed | regime | width B3 / B1 | coverage B1 | coverage B3 |", "|---|---|---|---|---|"]
    for sk, run in res["runs"].items():
        for reg, v in run["selected"]["_dispersion"].items():
            L.append(f"| {sk[4:]} | {reg} | {v['width_ratio_B3_B1']:.2f} | {v['cov90_B1']:.3f} | {v['cov90_B3']:.3f} |")
    L += ["", "Checks", ""]
    for sk, run in res["runs"].items():
        L.append(f"- seed {sk[4:]}: {json.dumps(run['checks'])}")
    (OUT / "tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
