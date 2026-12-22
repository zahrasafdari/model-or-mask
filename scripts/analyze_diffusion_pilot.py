"""Analysis of the diffusion pilot (EXPLORATORY). See docs/diffusion_pilot_protocol.md.

Reads results/diffusion_pilot/per_image/*.npz (the images completed, in the pre-declared order),
vaeac_side.npz (Stage 3 seed-1 B1 on the same images) and data_manifest.json. Writes
per_image_results.npz, search_scores.npz, selected_placements.npy, test_results.json, bootstrap_results.json.
Usage: python scripts/analyze_diffusion_pilot.py [--out results/diffusion_pilot]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.inpaint_stage3 import cluster_bootstrap, cluster_bootstrap_ratio  # noqa: E402

REGIONS = ("corner", "other_border", "interior")
METRICS = ("es", "rmse", "pix_cov90", "pix_width90", "psnr", "es_native_per_sqrtD")


def region(p):
    r, c = divmod(int(p), 8)
    edge_r, edge_c = r in (0, 7), c in (0, 7)
    return "corner" if edge_r and edge_c else "other_border" if edge_r or edge_c else "interior"


UNIFORM = {"corner": 4 / 64, "other_border": 24 / 64, "interior": 36 / 64}


def fair_es_np(s, y):
    """numpy fair energy score; s [..., S, D], y [..., D]."""
    S = s.shape[-2]
    first = np.linalg.norm(s - y[..., None, :], axis=-1).mean(-1)
    diff = s[..., :, None, :] - s[..., None, :, :]
    pair = np.linalg.norm(diff, axis=-1).sum((-1, -2))
    return first - pair / (2 * S * (S - 1))


def load(out):
    m = json.loads((out / "data_manifest.json").read_text())
    cfg = yaml.safe_load((out / "config_used.yaml").read_text())
    n_max = cfg["n_eval"]
    order = m["eval_order"][:n_max]
    recs = []
    for i in order:  # the completed images form a prefix of the pre-declared order
        f = out / "per_image" / f"{i}.npz"
        if not f.exists():
            break
        recs.append(dict(np.load(f)))
    extra = sorted(set(int(p.stem) for p in (out / "per_image").glob("*.npz") if "partial" not in p.name)
                   - set(order[:len(recs)]))
    assert not extra, f"per-image files outside the completed prefix: {extra}"
    ident = dict(zip(m["eval_order"], m["eval_identities"]))
    return m, cfg, recs, ident


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "diffusion_pilot"))
    args = ap.parse_args()
    out = Path(args.out)
    m, cfg, recs, ident = load(out)
    n = len(recs)
    ids = np.array([int(r["id"]) for r in recs])
    clusters = np.array([ident[int(i)] for i in ids])
    regimes = [str(x) for x in recs[0]["regimes"]]
    B = cfg["bootstrap"]["n"]
    bseed = cfg["streams"]["bootstrap"]

    # ---- assemble
    per = {"id": ids, "identity": clusters,
           "search_es": np.stack([r["search_es"] for r in recs]),
           "search_es_native": np.stack([r["search_es_native"] for r in recs]),
           "worst_placement": np.array([int(r["worst"]) for r in recs])}
    for reg in regimes:
        per[f"placement_{reg}"] = np.array([int(r["placements"][list(r["regimes"]).index(reg)]) for r in recs])
        for k in METRICS:
            per[f"{reg}__{k}"] = np.array([float(r[f"{reg}__{k}"]) for r in recs])
    # Monte Carlo error from split halves of the scoring draws (no second scoring pass)
    S = recs[0]["worst__pooled"].shape[0]
    h = S // 2
    for reg in regimes if h >= 2 else []:
        a, b = [], []
        for r in recs:
            p = int(r["placements"][list(r["regimes"]).index(reg)])
            y, s = r["truth_pooled"][p].astype(np.float64), r[f"{reg}__pooled"].astype(np.float64)
            a.append(fair_es_np(s[:h], y))
            b.append(fair_es_np(s[h:2 * h], y))
        per[f"{reg}__es_half_a"], per[f"{reg}__es_half_b"] = np.array(a), np.array(b)
    np.savez_compressed(out / "per_image_results.npz", **per)
    np.savez_compressed(out / "search_scores.npz", id=ids, search_es=per["search_es"],
                        search_es_native=per["search_es_native"])
    np.save(out / "selected_placements.npy", per["worst_placement"])

    res = {"status": "EXPLORATORY pilot; not part of the confirmatory Stage 3 / 3b experiments",
           "n_images": n, "n_identities": int(len(np.unique(clusters))), "n_eval_planned": cfg["n_eval"],
           "sampler": {cfg["sampler"]: cfg["sampler_candidates"][cfg["sampler"]]},
           "s_search": cfg["s_search"], "s_score": S, "model": cfg["model"], "means": {}, "ratios": {}}
    for reg in regimes:
        res["means"][reg] = {k: float(per[f"{reg}__{k}"].mean()) for k in METRICS}
    boot = {}

    def ratio(a, b, name):
        r = cluster_bootstrap_ratio(a, b, clusters, B, bseed)
        boot[name] = r
        return r

    def diff(d, name):
        r = cluster_bootstrap(d, clusters, B, bseed)
        boot[name] = r
        return r

    E = lambda reg: per[f"{reg}__es"]  # noqa: E731
    res["ratios"]["diffusion_worst_over_random"] = ratio(E("worst"), E("random"), "diffusion_worst_over_random")
    res["ratios"]["diffusion_worst_over_fixed"] = ratio(E("worst"), E("fixed"), "diffusion_worst_over_fixed")
    res["ratios"]["diffusion_random_over_fixed"] = ratio(E("random"), E("fixed"), "diffusion_random_over_fixed")
    res["ratios"]["diffusion_native_worst_over_random"] = ratio(per["worst__es_native_per_sqrtD"],
                                                                per["random__es_native_per_sqrtD"],
                                                                "diffusion_native_worst_over_random")
    if "transfer_vaeac" in regimes:
        res["ratios"]["diffusion_transfer_from_vaeac_over_random"] = ratio(E("transfer_vaeac"), E("random"),
                                                                           "diffusion_transfer_from_vaeac_over_random")
        res["ratios"]["diffusion_transfer_from_vaeac_over_own_worst"] = ratio(
            E("transfer_vaeac"), E("worst"), "diffusion_transfer_from_vaeac_over_own_worst")
    res["coverage_change_pp"] = {"diffusion_worst_minus_random": {
        k: v * 100 if isinstance(v, float) and k in ("diff", "lo", "hi") else v
        for k, v in diff(per["worst__pix_cov90"] - per["random__pix_cov90"], "diffusion_cov_worst_minus_random").items()}}
    res["width_ratio"] = {"diffusion_worst_over_random": ratio(per["worst__pix_width90"], per["random__pix_width90"],
                                                               "diffusion_width_worst_over_random")}
    res["rmse_ratio"] = {"diffusion_worst_over_random": ratio(per["worst__rmse"], per["random__rmse"],
                                                              "diffusion_rmse_worst_over_random")}
    # Monte Carlo error (split halves of S draws -> per-image MC sd of an S/2-draw estimate; S-draw ~ /sqrt(2))
    res["monte_carlo"] = {}
    for reg in regimes if h >= 2 else []:
        d = per[f"{reg}__es_half_a"] - per[f"{reg}__es_half_b"]
        sd_half = float(np.std(d) / np.sqrt(2))
        res["monte_carlo"][reg] = {"per_image_sd_S_draws_approx": sd_half / np.sqrt(2),
                                   "se_of_mean_approx": sd_half / np.sqrt(2) / np.sqrt(n),
                                   "sampling_se_of_mean": float(np.std(E(reg)) / np.sqrt(n))}
    # search diagnostics: split halves of the search draws, selection gap
    sa, sb, agree, regret = [], [], [], []
    for r in recs:
        s, y = r["search_pooled"].astype(np.float64), r["truth_pooled"].astype(np.float64)
        k = s.shape[1] // 2
        if k < 2:
            continue
        ea, eb = fair_es_np(s[:, :k], y), fair_es_np(s[:, k:2 * k], y)
        agree.append(float(ea.argmax() == eb.argmax()))
        regret.append(0.5 * ((eb.max() - eb[ea.argmax()]) / eb.max() + (ea.max() - ea[eb.argmax()]) / ea.max()))
    res["search_diagnostics"] = {
        "half_search_argmax_agreement": float(np.mean(agree)) if agree else None,
        "half_search_mean_rel_regret": float(np.mean(regret)) if regret else None,
        "selection_gap_search_es_at_worst": float(per["search_es"][np.arange(n), per["worst_placement"]].mean()),
        "fresh_es_at_worst": float(E("worst").mean()),
        "note": "halves have s_search/2 draws each; the full search uses s_search, so these are pessimistic"}
    # spatial
    sel = per["worst_placement"]
    freq = np.bincount(sel, minlength=64).reshape(8, 8)
    res["spatial"] = {"diffusion_selected_counts_8x8": freq.tolist(),
                      "diffusion_region_share": {g: float(np.mean([region(p) == g for p in sel])) for g in REGIONS},
                      "uniform_region_share": UNIFORM,
                      "diffusion_mean_search_es_8x8": per["search_es"].mean(0).reshape(8, 8).tolist()}
    # ---- VAEAC on the same images
    vf = out / "vaeac_side.npz"
    if vf.exists():
        v = dict(np.load(vf))
        pos = {int(i): k for k, i in enumerate(v["id"])}
        assert all(int(i) in pos for i in ids), "vaeac_side does not cover every analysed image"
        rows = np.array([pos[int(i)] for i in ids])
        vr, vw, vfx = v["saved_random_es"][rows], v["saved_worst_es"][rows], v["saved_fixed_es"][rows]
        v_at_diff = v["scoring_es"][rows, sel]
        res["vaeac_same_images"] = {
            "source": "Stage 3 seed 1, B1 (standard expert), saved test results restricted to the pilot images "
                      "(200 fresh draws, Stage 3 streams); not rerun",
            "means": {"fixed": float(vfx.mean()), "random": float(vr.mean()), "worst": float(vw.mean()),
                      "at_diffusion_worst": float(v_at_diff.mean())},
            "coverage": {r: float(v[f"saved_{r}__pix_cov90"][rows].mean()) for r in ("fixed", "random", "worst_score")},
            "width": {r: float(v[f"saved_{r}__pix_width90"][rows].mean()) for r in ("fixed", "random", "worst_score")},
            "rmse": {r: float(v[f"saved_{r}__rmse"][rows].mean()) for r in ("fixed", "random", "worst_score")}}
        res["ratios"]["vaeac_worst_over_random"] = ratio(vw, vr, "vaeac_worst_over_random")
        res["ratios"]["vaeac_transfer_from_diffusion_over_random"] = ratio(v_at_diff, vr,
                                                                           "vaeac_transfer_from_diffusion_over_random")
        res["ratios"]["vaeac_transfer_from_diffusion_over_own_worst"] = ratio(v_at_diff, vw,
                                                                              "vaeac_transfer_from_diffusion_over_own_worst")
        res["coverage_change_pp"]["vaeac_worst_minus_random"] = {
            k: val * 100 if isinstance(val, float) and k in ("diff", "lo", "hi") else val
            for k, val in diff(v["saved_worst_score__pix_cov90"][rows] - v["saved_random__pix_cov90"][rows],
                               "vaeac_cov_worst_minus_random").items()}
        vsel = v["saved_placement_worst"][rows]
        from scipy.stats import spearmanr
        vmap = v["search_es"][rows].mean(0)
        dmap = per["search_es"].mean(0)
        rho = spearmanr(vmap, dmap)
        per_img_rho = [spearmanr(v["search_es"][rows][k], per["search_es"][k]).statistic for k in range(n)]
        res["spatial"].update({
            "vaeac_selected_counts_8x8": np.bincount(vsel, minlength=64).reshape(8, 8).tolist(),
            "vaeac_region_share": {g: float(np.mean([region(p) == g for p in vsel])) for g in REGIONS},
            "vaeac_mean_search_es_8x8": vmap.reshape(8, 8).tolist(),
            "exact_placement_agreement": float(np.mean(vsel == sel)),
            "region_agreement": float(np.mean([region(a) == region(b) for a, b in zip(vsel, sel)])),
            "spearman_mean_maps": {"rho": float(rho.statistic), "p": float(rho.pvalue)},
            "spearman_per_image_median": float(np.median(per_img_rho)),
            "note": "VAEAC search maps: B1 seed 1, Stage 3 search stream, 16 draws, recomputed on these images "
                    "(argmax reproduces the saved Stage 3 placement)"})
    # region shares with bootstrap intervals
    for who, s in (("diffusion", sel),) + ((("vaeac", vsel),) if vf.exists() else ()):
        for g in ("corner", "other_border"):
            boot[f"{who}_share_{g}"] = cluster_bootstrap(np.array([region(p) == g for p in s], float), clusters, B, bseed)
        boot[f"{who}_share_corner_or_border"] = cluster_bootstrap(
            np.array([region(p) != "interior" for p in s], float), clusters, B, bseed)
    # ---- POST HOC (added after the freeze, before the final analysis; no extra sampling): are corners and
    # borders harder even WITHOUT adversarial selection? Every image has draws at all 64 placements.
    reg_of = np.array([region(p) for p in range(64)])
    ph = {"note": "post hoc, exploratory: unselected per-placement quality by region (no attacker involved)"}
    cov8 = np.zeros((n, 64))
    for k, r in enumerate(recs):
        s, y = r["search_pooled"].astype(np.float64), r["truth_pooled"].astype(np.float64)
        lo, hi = np.quantile(s, 0.05, axis=1), np.quantile(s, 0.95, axis=1)
        cov8[k] = ((y >= lo) & (y <= hi)).mean(-1)
    Ss = recs[0]["search_pooled"].shape[1]
    ph["diffusion"] = {g: {"mean_search_es": float(per["search_es"][:, reg_of == g].mean()),
                           f"coverage90_with_{Ss}_draws": float(cov8[:, reg_of == g].mean())} for g in REGIONS}
    ph["diffusion"]["corner_over_interior_es"] = ph["diffusion"]["corner"]["mean_search_es"] / \
        ph["diffusion"]["interior"]["mean_search_es"]
    ph["diffusion"]["calibrated_coverage_with_S_draws"] = 0.9 * (Ss - 1) / (Ss + 1)
    if vf.exists():
        vs = v["scoring_es"][rows]
        ph["vaeac"] = {g: {"mean_es_200_fresh_draws": float(vs[:, reg_of == g].mean())} for g in REGIONS}
        ph["vaeac"]["corner_over_interior_es"] = ph["vaeac"]["corner"]["mean_es_200_fresh_draws"] / \
            ph["vaeac"]["interior"]["mean_es_200_fresh_draws"]
    res["post_hoc_region_means"] = ph
    res["bootstrap_note"] = ("95% percentile identity-cluster bootstrap (one image per identity here, so equal to an "
                             "image-level bootstrap), 2000 resamples; excludes variation across diffusion models, "
                             "sampler settings and VAEAC training seeds")
    (out / "test_results.json").write_text(json.dumps(res, indent=2) + "\n")
    (out / "bootstrap_results.json").write_text(json.dumps(boot, indent=2) + "\n")
    r = res["ratios"]["diffusion_worst_over_random"]
    print(f"n={n}  diffusion worst/random {r['ratio']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]")
    if "vaeac_worst_over_random" in res["ratios"]:
        r = res["ratios"]["vaeac_worst_over_random"]
        print(f"       VAEAC   worst/random {r['ratio']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}] (same images)")


if __name__ == "__main__":
    main()
