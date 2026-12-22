"""Independent verification of the diffusion pilot (EXPLORATORY).

Recomputes, with its own numpy code (not src/energy_scores.py), from the saved per-image draws:
* every regime's fair energy score, RMSE, 90% coverage and width (192-value pooled patch);
* the search ES at all 64 placements and the selected placement (argmax);
* that placements follow the declared rules (fixed 27, Stage 3 random placement, VAEAC transfer placement);
* the true pooled patch from the 256x256 image (when the image cache is available);
* every mean and ratio in test_results.json (from the per-image files, not from per_image_results.npz);
* the VAEAC side: the reproduction checks, and VAEAC means re-read from the saved Stage 3 file.
Writes results/diffusion_pilot/verification.json.
Usage: python scripts/verify_diffusion_pilot.py [--out DIR] [--images256 DIR] [--stage3-root DIR]
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def fair_es(s, y):
    S = s.shape[0]
    first = np.sqrt(((s - y) ** 2).sum(-1)).mean()
    d = np.sqrt(((s[:, None] - s[None]) ** 2).sum(-1))
    return first - d.sum() / (2 * S * (S - 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "diffusion_pilot"))
    ap.add_argument("--images256", default=str(ROOT / "build" / "diffusion_pilot" / "images256"))
    ap.add_argument("--stage3-root", default=None, help="folder with results/inpainting_full (Stage 3 saved results)")
    a = ap.parse_args()
    out = Path(a.out)
    checks = []

    def check(name, ok, detail=None):
        checks.append({"check": name, "ok": bool(ok), **({"detail": detail} if detail is not None else {})})

    m = json.loads((out / "data_manifest.json").read_text())
    res = json.loads((out / "test_results.json").read_text())
    n = res["n_images"]
    ids = m["eval_order"][:n]
    rand = dict(zip(m["eval_order"], m["random_placement"]))
    trans = dict(zip(m["eval_order"], m.get("vaeac_worst_score", [None] * len(m["eval_order"]))))
    recs = [np.load(out / "per_image" / f"{i}.npz") for i in ids]
    check("analysed images are the first n of the pre-declared order", [int(r["id"]) for r in recs] == ids)
    check("one image per identity", len(set(m["eval_identities"][:n])) == n)
    vals = {}
    max_dev = {"es": 0.0, "cov": 0.0, "width": 0.0, "rmse": 0.0, "search": 0.0, "truth": 0.0}
    argmax_ok = rules_ok = True
    for r in recs:
        i = int(r["id"])
        regs = [str(x) for x in r["regimes"]]
        pl = dict(zip(regs, [int(p) for p in r["placements"]]))
        truth = r["truth_pooled"].astype(np.float64)
        s = r["search_pooled"].astype(np.float64)
        ses = np.array([fair_es(s[p], truth[p]) for p in range(64)])
        max_dev["search"] = max(max_dev["search"], float(np.abs(ses - r["search_es"]).max()))
        argmax_ok &= int(r["worst"]) == int(np.argmax(r["search_es"])) == pl["worst"]
        rules_ok &= pl["fixed"] == 27 and pl["random"] == rand[i] and (trans[i] is None or pl["transfer_vaeac"] == trans[i])
        for reg in regs:
            smp = r[f"{reg}__pooled"].astype(np.float64)
            y = truth[pl[reg]]
            es = fair_es(smp, y)
            lo, hi = np.quantile(smp, 0.05, axis=0), np.quantile(smp, 0.95, axis=0)
            cov = float(((y >= lo) & (y <= hi)).mean())
            width = float((hi - lo).mean())
            rmse = float(np.sqrt(((smp.mean(0) - y) ** 2).mean()))
            max_dev["es"] = max(max_dev["es"], abs(es - float(r[f"{reg}__es"])))
            max_dev["cov"] = max(max_dev["cov"], abs(cov - float(r[f"{reg}__pix_cov90"])))
            max_dev["width"] = max(max_dev["width"], abs(width - float(r[f"{reg}__pix_width90"])))
            max_dev["rmse"] = max(max_dev["rmse"], abs(rmse - float(r[f"{reg}__rmse"])))
            for k, v in (("es", es), ("cov", cov), ("width", width), ("rmse", rmse)):
                vals.setdefault((reg, k), []).append(v)
        f = Path(a.images256) / f"{i}.npy"
        if f.exists():
            img = np.load(f).astype(np.float64) / 127.5 - 1  # [256, 256, 3]
            pooled = img.reshape(8, 32, 8, 32, 3).transpose(0, 2, 4, 1, 3).reshape(8, 8, 3, 8, 4, 8, 4).mean((4, 6))
            t = pooled.reshape(64, 3 * 64)
            max_dev["truth"] = max(max_dev["truth"], float(np.abs(t - truth).max()))
    check("selected placement = argmax of saved search ES = worst regime placement", argmax_ok)
    check("fixed = 27, random = Stage 3 placement, transfer = Stage 3 VAEAC attack placement", rules_ok)
    check("search ES recomputed from saved search draws (max |diff| < 1e-4)", max_dev["search"] < 1e-4, max_dev["search"])
    check("regime ES recomputed (max |diff| < 1e-4)", max_dev["es"] < 1e-4, max_dev["es"])
    check("coverage recomputed (max |diff| < 1e-6)", max_dev["cov"] < 1e-6, max_dev["cov"])
    check("interval width recomputed (max |diff| < 1e-5)", max_dev["width"] < 1e-5, max_dev["width"])
    check("RMSE recomputed (max |diff| < 1e-5)", max_dev["rmse"] < 1e-5, max_dev["rmse"])
    if max_dev["truth"] or (Path(a.images256) / f"{ids[0]}.npy").exists():
        check("true pooled patches equal 4x4 pooling of the 256x256 images (max |diff| < 1e-5)",
              max_dev["truth"] < 1e-5, max_dev["truth"])
    # means and ratios in test_results.json
    mean = lambda reg, k: float(np.mean(vals[(reg, k)]))  # noqa: E731
    for reg in res["means"]:
        check(f"mean ES {reg} matches test_results", abs(mean(reg, "es") - res["means"][reg]["es"]) < 1e-4)
        check(f"mean coverage {reg} matches test_results", abs(mean(reg, "cov") - res["means"][reg]["pix_cov90"]) < 1e-6)
    rr = mean("worst", "es") / mean("random", "es")
    check("diffusion worst/random ratio matches", abs(rr - res["ratios"]["diffusion_worst_over_random"]["ratio"]) < 1e-4,
          rr)
    r = res["ratios"]["diffusion_worst_over_random"]
    check("ratio inside its bootstrap interval", r["lo"] <= r["ratio"] <= r["hi"])
    if "transfer_vaeac" in res["means"]:
        rt = mean("transfer_vaeac", "es") / mean("random", "es")
        check("transfer (VAEAC square) / random ratio matches",
              abs(rt - res["ratios"]["diffusion_transfer_from_vaeac_over_random"]["ratio"]) < 1e-4, rt)
    sel = np.array([int(r["worst"]) for r in recs])
    cnt = np.bincount(sel, minlength=64).reshape(8, 8)
    check("attack-frequency map matches", cnt.tolist() == res["spatial"]["diffusion_selected_counts_8x8"])
    # VAEAC side
    vs = out / "vaeac_side.json"
    if vs.exists() and "vaeac_same_images" in res:
        info = json.loads(vs.read_text())
        c = info["checks"]
        check("VAEAC search argmax reproduces the saved Stage 3 attack placement on every image",
              c["search_argmax_equals_saved_worst"] == 1.0, c["search_argmax_equals_saved_worst"])
        check("VAEAC fixed/random/worst ES reproduce the saved Stage 3 values (< 1e-4)",
              max(c[k] for k in c if k.endswith("max_abs_diff_vs_saved")) < 1e-4)
        v = np.load(out / "vaeac_side.npz")
        pos = {int(i): k for k, i in enumerate(v["id"])}
        rows = np.array([pos[i] for i in ids])
        vr, vw = v["saved_random_es"][rows], v["saved_worst_es"][rows]
        check("VAEAC worst/random ratio matches", abs(vw.mean() / vr.mean() - res["ratios"]["vaeac_worst_over_random"]["ratio"])
              < 1e-6)
        vt = v["scoring_es"][rows, sel]
        check("VAEAC at the diffusion attacker's square / random matches",
              abs(vt.mean() / vr.mean() - res["ratios"]["vaeac_transfer_from_diffusion_over_random"]["ratio"]) < 1e-6)
        if a.stage3_root:
            s3 = np.load(Path(a.stage3_root) / "results" / "inpainting_full" / "seed1" / "test_eval_B1.npz")
            p3 = {int(i): k for k, i in enumerate(s3["id"])}
            r3 = np.array([p3[i] for i in ids])
            check("VAEAC per-image values equal the Stage 3 file itself",
                  np.array_equal(s3["random__es"][r3], vr) and np.array_equal(s3["worst_score__es"][r3], vw))
    n_fail = sum(not c["ok"] for c in checks)
    report = {"n_checks": len(checks), "n_failed": n_fail, "checks": checks}
    (out / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{len(checks)} checks, {n_fail} failed")
    for c in checks:
        if not c["ok"]:
            print("FAILED:", c)


if __name__ == "__main__":
    main()
