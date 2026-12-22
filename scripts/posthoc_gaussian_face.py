"""POST HOC, EXPLORATORY: an exact-conditional Gaussian face model for the worst-square analysis.

Purpose. Check the theory and the perfect-model null in a world where the true conditional of every
square is known exactly and full images are coherent (not independent per square).

Model. A full-covariance Gaussian N(mu, Sigma + lam I) over 64x64x3 CelebA pixels in [-1, 1] (D = 12288,
flattened channel-first, as src.patch_masks), fitted on N_FIT images of seed 1's TRAIN split. The ridge
lam is chosen by held-out Gaussian log-likelihood on seed 1's VAL split. Each of the 64 squares (8x8x3 =
192 values) then has the exact conditional
    X_m | X_-m ~ N(mu_m|-m, C_m),  C_m = (Omega_mm)^-1,  residual r_m = x_m - mu_m|-m = C_m (Omega (x - mu))_m,
with Omega the precision. C_m does not depend on x.

Scenarios (the forecaster is always the exact conditional, possibly scaled: Q_s = N(mu_m|-m, s^2 C_m)):
- coherent:     truth images drawn from the Gaussian itself, so the forecaster IS the truth (s = 1).
                This is the correct "perfect-model" world.
- independent:  per (image, square) an independent pseudo-truth from the forecaster, as in the Dec 8
                diffusion self-null. Each square's marginal is identical to "coherent"; only the dependence
                ACROSS squares differs, so any coherent-vs-independent gap is the independence artifact.
- real faces:   real CelebA test images as truth (the Gaussian is then a misspecified model).
Scoring mirrors the VAEAC protocol: fair energy score; the per-image worst square is chosen with
S_SEARCH draws and scored with S_SCORE fresh draws (common random numbers across squares and images);
90% per-pixel intervals are the exact Gaussian intervals mu +- 1.645 s sd.

Also: a TRUTH-BLIND image-adaptive selector (picks the square whose predicted mean deviates most from the
population mean; it never looks at the hidden pixels), to test the MAR point numerically.

Usage: python scripts/posthoc_gaussian_face.py     (CPU; about 10-20 min, about 6 GB RAM)
Writes results/posthoc_gaussian_face/{results.json, tables.md, model_summary.npz}.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import image_data, patch_masks  # noqa: E402

OUT = ROOT / "results" / "posthoc_gaussian_face"
SPLIT_SEED = 1
N_FIT, N_VAL = 50000, 5000
N_IMG = 2000            # images per scenario with draws
N_BLIND = 20000         # coherent images for the truth-blind coverage test (no draws needed)
S_SEARCH, S_SCORE = 16, 200
S_GRID = [0.8, 0.9, 1.0, 1.05, 1.1, 1.2, 1.3, 1.5, 1.75, 2.0]
LAM_GRID = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2]   # x mean variance
Z90 = 1.6448536269514722
N_BOOT = 2000
K = patch_masks.N_PLACEMENTS
rng = np.random.default_rng(20261220)
torch.set_num_threads(8)
G = patch_masks.GRID
ROW, COL = np.divmod(np.arange(K), G)
EDGE = (ROW == 0) | (ROW == G - 1) | (COL == 0) | (COL == G - 1)
CORNER = ((ROW == 0) | (ROW == G - 1)) & ((COL == 0) | (COL == G - 1))
GROUP = np.where(CORNER, "corner", np.where(EDGE, "border", "interior"))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_flat(cache, idx):
    idx = np.sort(np.asarray(idx))
    return image_data.to_tensor(cache[idx]).reshape(len(idx), -1).double().numpy()


def fit_gaussian(cache, fit_idx, val_idx):
    D = 3 * 64 * 64
    s1, s2, n, shift = np.zeros(D), np.zeros((D, D)), 0, None
    for c in range(0, len(fit_idx), 5000):
        x = load_flat(cache, fit_idx[c:c + 5000])
        if shift is None:
            shift = x.mean(0)                                 # centre first: avoids cancellation
        x = x - shift
        s1 += x.sum(0)
        xf = torch.from_numpy(x).float()
        s2 += (xf.T @ xf).double().numpy()
        n += len(x)
    m1 = s1 / n
    mu = shift + m1
    sigma = s2 / n - np.outer(m1, m1)
    sigma = (sigma + sigma.T) / 2
    log("covariance done; eigendecomposition")
    lam_eig, U = np.linalg.eigh(sigma)
    lam_eig = np.maximum(lam_eig, 0.0)
    del sigma, s2
    xv = load_flat(cache, val_idx) - mu
    P2 = ((xv @ U) ** 2).mean(0)                      # mean squared projection per eigenvector
    mv = float(lam_eig.mean())
    ll = {}
    for g in LAM_GRID:
        ev = lam_eig + g * mv
        ll[g] = float(-0.5 * (np.log(ev).sum() + (P2 / ev).sum() + D * np.log(2 * np.pi)) / D)
    g_best = max(ll, key=ll.get)
    log("held-out log-lik per dim", {f"{k:g}": round(v, 4) for k, v in ll.items()}, "best", g_best)
    return mu, lam_eig, U, g_best * mv, ll, g_best


def es_fair_matrix(r, Z, scale):
    """fair ES of N(mean, ...) draws scale*Z (Z: [S, d], zero-mean draws) against residuals r [n, d]."""
    S = Z.shape[0]
    t1 = torch.cdist(r, scale * Z).mean(1)
    pd = torch.cdist(Z, Z)
    t2 = pd.sum() / (S * (S - 1))
    return t1 - 0.5 * scale * t2


def boot_ratio(a, b, clusters=None, seed=0):
    """95% percentile interval for mean(a)/mean(b), resampling images (or clusters)."""
    r = np.random.default_rng(seed)
    if clusters is None:
        idx = r.integers(0, len(a), size=(N_BOOT, len(a)))
        x = a[idx].mean(1) / b[idx].mean(1)
    else:
        u, inv = np.unique(clusters, return_inverse=True)
        sa, sb = np.bincount(inv, weights=a), np.bincount(inv, weights=b)
        idx = r.integers(0, len(u), size=(N_BOOT, len(u)))
        x = sa[idx].sum(1) / sb[idx].sum(1)
    return [float(v) for v in np.quantile(x, [0.025, 0.975])]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    T0 = time.time()
    cache = np.load(ROOT / "data/processed/celeba64/images.npy", mmap_mode="r")
    _, ident = image_data.read_identities(image_data.CELEBA_DIR / "identity_CelebA.txt")
    split = image_data.identity_split(ident, SPLIT_SEED)
    fit_idx = np.sort(rng.choice(split["train"], N_FIT, replace=False))
    val_idx = np.sort(rng.choice(split["val"], N_VAL, replace=False))
    mu, ev0, U, lam, ll, g_best = fit_gaussian(cache, fit_idx, val_idx)
    ev = ev0 + lam
    log("fit done", round(time.time() - T0), "s; ridge", lam)

    # precision and per-square conditionals
    Omega = (U / ev) @ U.T
    flat = patch_masks.flat_index(torch.arange(K)).numpy()            # [64, 192]
    C, A, sd = [], [], []
    for m in range(K):
        Cm = np.linalg.inv(Omega[np.ix_(flat[m], flat[m])])
        Cm = (Cm + Cm.T) / 2
        C.append(Cm)
        A.append(np.linalg.cholesky(Cm))
        sd.append(np.sqrt(np.diag(Cm)))
    C, A, sd = np.stack(C), np.stack(A), np.stack(sd)
    log("conditionals done; mean conditional sd by group",
        {g: float(sd[GROUP == g].mean()) for g in ("corner", "border", "interior")},
        "; marginal sd", float(np.sqrt(ev0).mean()))

    def residuals_from_v(v):
        """v = Omega (x - mu) [n, D] -> residuals r [n, 64, 192]."""
        return np.einsum("mij,nmj->nmi", C, v[:, flat])

    # coherent truths drawn from the model: x - mu = U diag(sqrt(ev)) z  =>  v = U (z / sqrt(ev))
    zc = rng.standard_normal((N_IMG, len(ev)))
    v_coh = (zc / np.sqrt(ev)) @ U.T
    r_coh = residuals_from_v(v_coh)
    # independent pseudo-truths: per (image, square) r ~ N(0, C_m), independent across squares
    r_ind = np.einsum("mij,nmj->nmi", A, rng.standard_normal((N_IMG, K, 192)))
    # real faces: seed 1's first N_IMG VAEAC test images (already used for the confirmatory analysis)
    test_ids = np.load(ROOT / "results/inpainting_full/seed1/test_eval_B1.npz")["id"][:N_IMG]
    xr = image_data.to_tensor(cache[np.sort(test_ids)]).reshape(N_IMG, -1).double().numpy() - mu
    order = np.argsort(np.argsort(test_ids))
    xr = xr[order]
    r_real = residuals_from_v(xr @ Omega)
    clusters_real = ident[test_ids]
    rand_pl = rng.integers(0, K, size=N_IMG)
    log("residuals done", round(time.time() - T0), "s")

    # common random numbers: standard-normal draws, mapped per square by A_m
    eps_search = rng.standard_normal((S_SEARCH, 192))
    eps_score = rng.standard_normal((S_SCORE, 192))
    Zs = [torch.from_numpy(eps_search @ A[m].T) for m in range(K)]
    Zf = [torch.from_numpy(eps_score @ A[m].T) for m in range(K)]

    def score_all(r, s):
        rt = torch.from_numpy(r)
        es_s = torch.stack([es_fair_matrix(rt[:, m], Zs[m], s) for m in range(K)], 1).numpy()
        es_f = torch.stack([es_fair_matrix(rt[:, m], Zf[m], s) for m in range(K)], 1).numpy()
        cov = (np.abs(r) <= Z90 * s * sd[None]).mean(2)                # [n, 64] per-pixel coverage
        return es_s, es_f, cov

    scen = {"coherent": r_coh, "independent": r_ind, "real faces": r_real}
    res = {"status": "POST HOC, EXPLORATORY", "config": {
        "split_seed": SPLIT_SEED, "n_fit": N_FIT, "n_val": N_VAL, "n_img": N_IMG, "n_blind": N_BLIND,
        "s_search": S_SEARCH, "s_score": S_SCORE, "ridge_over_mean_var": g_best, "ridge": lam,
        "heldout_loglik_per_dim": {f"{k:g}": v for k, v in ll.items()}},
        "scenarios": {}}
    for name, r in scen.items():
        rows = {}
        for s in S_GRID:
            es_s, es_f, cov = score_all(r, s)
            n = len(r)
            worst = es_s.argmax(1)
            ii = np.arange(n)
            w_es, r_es = es_f[ii, worst], es_f[ii, rand_pl]
            pos_mean = es_f.mean(0)
            rows[f"{s:g}"] = {
                "random_es": float(r_es.mean()), "avg_position_es": float(pos_mean.mean()),
                "per_image_worst_es": float(w_es.mean()),
                "worst_over_random": float(w_es.mean() / r_es.mean()),
                "worst_over_random_ci": boot_ratio(w_es, r_es, clusters_real if name == "real faces" else None, 1),
                "worst_position_es": float(pos_mean.max()), "worst_position": int(pos_mean.argmax()),
                "worst_position_over_avg": float(pos_mean.max() / pos_mean.mean()),
                "cov90_random": float(cov[ii, rand_pl].mean()), "cov90_all_positions": float(cov.mean()),
                "cov90_per_image_worst": float(cov[ii, worst].mean()),
                "worst_pick_share": {g: float((GROUP[worst] == g).mean()) for g in ("corner", "border", "interior")},
                "group_es": {g: float(pos_mean[GROUP == g].mean()) for g in ("corner", "border", "interior")},
            }
            if s == 1.0:
                if name == "coherent":
                    keep_coh = (w_es, r_es, es_f, es_s)
                if name == "independent":
                    keep_ind = (w_es, r_es)
        best = {k: min(S_GRID, key=lambda s: rows[f"{s:g}"][k])
                for k in ("random_es", "avg_position_es", "per_image_worst_es", "worst_position_es")}
        res["scenarios"][name] = {"by_scale": rows, "best_scale_by_criterion": best}
        log(name, "done", round(time.time() - T0), "s")

    # independence artifact: coherent vs independent worst/random ratio, paired bootstrap over images
    (wc, rc, es_f_coh, _), (wi, ri) = keep_coh, keep_ind
    rb = np.random.default_rng(2)
    idx = rb.integers(0, N_IMG, size=(N_BOOT, N_IMG))
    q = (wi[idx].mean(1) / ri[idx].mean(1)) / (wc[idx].mean(1) / rc[idx].mean(1))
    nb = [(a, b) for a in range(K) for b in range(K) if a < b and abs(ROW[a] - ROW[b]) + abs(COL[a] - COL[b]) == 1]
    rn = np.linalg.norm(r_coh, axis=2)
    corr_adj = float(np.mean([np.corrcoef(rn[:, a], rn[:, b])[0, 1] for a, b in nb]))
    es_corr_adj = float(np.mean([np.corrcoef(es_f_coh[:, a], es_f_coh[:, b])[0, 1] for a, b in nb]))
    res["independence_artifact"] = {
        "ratio_independent_over_coherent": float((wi.mean() / ri.mean()) / (wc.mean() / rc.mean())),
        "ci": [float(v) for v in np.quantile(q, [0.025, 0.975])],
        "mean_corr_adjacent_residual_norms_coherent": corr_adj,
        "mean_corr_adjacent_es_coherent": es_corr_adj,
    }

    # truth-blind image-adaptive selector, coherent world, s = 1, exact per-pixel coverage (chunked)
    sel_cov, rnd_cov, sel_z, rnd_z, picks, fix_cov, all_cov = [], [], [], [], [], [], []
    for c in range(0, N_BLIND, 4000):
        zb = rng.standard_normal((4000, len(ev)))
        rbl = residuals_from_v((zb / np.sqrt(ev)) @ U.T)                 # [n, 64, 192]
        pred_dev = ((zb * np.sqrt(ev)) @ U.T)[:, flat] - rbl              # mu_m|-m - mu_m: a function of x_-m only
        del zb
        pick = np.linalg.norm(pred_dev, axis=2).argmax(1)
        del pred_dev
        covb = (np.abs(rbl) <= Z90 * sd[None]).mean(2)
        zres = (rbl / sd[None]) ** 2
        zres = zres.mean(2)                                               # standardized residual energy (1 = calibrated)
        ii = np.arange(len(pick))
        rp = rng.integers(0, K, size=len(pick))
        sel_cov.append(covb[ii, pick]); rnd_cov.append(covb[ii, rp])
        sel_z.append(zres[ii, pick]); rnd_z.append(zres[ii, rp]); picks.append(pick)
        fix_cov.append(covb[:, patch_masks.FIXED_PLACEMENT]); all_cov.append(covb.mean(1))
        del rbl, covb, zres
    sel_cov, rnd_cov, sel_z, rnd_z, pick = map(np.concatenate, (sel_cov, rnd_cov, sel_z, rnd_z, picks))
    db = sel_cov - rnd_cov
    bidx = np.random.default_rng(3).integers(0, N_BLIND, size=(N_BOOT, N_BLIND))
    res["truth_blind_selector"] = {
        "rule": "argmax_m || E[X_m | X_-m] - mu_m ||  (never sees X_m directly)",
        "n_images": N_BLIND,
        "cov90_selected": float(sel_cov.mean()), "cov90_random": float(rnd_cov.mean()),
        "cov90_diff_selected_minus_random": float(db.mean()),
        "cov90_diff_ci": [float(v) for v in np.quantile(db[bidx].mean(1), [0.025, 0.975])],
        "std_residual_energy_selected": float(sel_z.mean()),
        "std_residual_energy_random": float(rnd_z.mean()),
        "pick_share": {g: float((GROUP[pick] == g).mean()) for g in ("corner", "border", "interior")},
    }
    # a data-independent (MCAR) position policy for contrast: always the same fixed square
    res["mcar_check"] = {"cov90_fixed_square": float(np.concatenate(fix_cov).mean()),
                         "cov90_all_positions": float(np.concatenate(all_cov).mean())}
    res["model"] = {"mean_conditional_sd_by_group": {g: float(sd[GROUP == g].mean()) for g in ("corner", "border", "interior")},
                    "mean_marginal_sd": float(np.sqrt(ev0).mean())}
    res["seconds"] = round(time.time() - T0)
    json.dump(res, open(OUT / "results.json", "w"), indent=1)
    np.savez(OUT / "model_summary.npz", mu=mu, eigenvalues=ev0, ridge=lam, cond_sd=sd)

    L = ["# Exact-conditional Gaussian face model (post hoc, exploratory)", "",
         f"Full-covariance Gaussian on 64x64x3 CelebA, {N_FIT} training images (seed {SPLIT_SEED} train split), "
         f"ridge {g_best:g} x mean variance (held-out log-likelihood). Forecaster = exact conditional, scaled by s. "
         f"{N_IMG} images per scenario; worst square chosen with {S_SEARCH} draws, scored with {S_SCORE} fresh draws.", "",
         "## At s = 1 (the exact conditional)", "",
         "| truth | per-image worst / random ES [95% CI] | worst position / average | coverage random | coverage at per-image worst | worst picks corner / border / interior |",
         "|---|---|---|---|---|---|"]
    for name in scen:
        r1 = res["scenarios"][name]["by_scale"]["1"]
        ps = r1["worst_pick_share"]
        L.append(f"| {name} | {r1['worst_over_random']:.2f} [{r1['worst_over_random_ci'][0]:.2f}, "
                 f"{r1['worst_over_random_ci'][1]:.2f}] | {r1['worst_position_over_avg']:.2f} | "
                 f"{r1['cov90_random']:.3f} | {r1['cov90_per_image_worst']:.3f} | "
                 f"{100 * ps['corner']:.0f} / {100 * ps['border']:.0f} / {100 * ps['interior']:.0f}% |")
    ia = res["independence_artifact"]
    L += ["", f"**Independence artifact:** independent-null ratio / coherent ratio = "
              f"{ia['ratio_independent_over_coherent']:.3f} [{ia['ci'][0]:.3f}, {ia['ci'][1]:.3f}]; mean correlation of "
              f"adjacent squares' ES under coherent truth = {ia['mean_corr_adjacent_es_coherent']:.3f}.", "",
          "## Which scale s each criterion prefers (coherent truth: s = 1 is the truth)", "",
          "| s | random ES | average-position ES | worst-position ES | per-image worst ES |", "|---|---|---|---|---|"]
    for s in S_GRID:
        r_ = res["scenarios"]["coherent"]["by_scale"][f"{s:g}"]
        L.append(f"| {s:g} | {r_['random_es']:.4f} | {r_['avg_position_es']:.4f} | {r_['worst_position_es']:.4f} | "
                 f"{r_['per_image_worst_es']:.4f} |")
    for name in scen:
        L.append(f"- best s ({name}): {res['scenarios'][name]['best_scale_by_criterion']}")
    tb = res["truth_blind_selector"]
    L += ["", "## Truth-blind adaptive selector (coherent truth, exact coverage)", "",
          f"- rule: {tb['rule']}; {tb['n_images']} images",
          f"- coverage at selected square {tb['cov90_selected']:.4f} vs random square {tb['cov90_random']:.4f}: "
          f"difference {tb['cov90_diff_selected_minus_random']:+.4f} [{tb['cov90_diff_ci'][0]:+.4f}, {tb['cov90_diff_ci'][1]:+.4f}]",
          f"- standardized residual energy: selected {tb['std_residual_energy_selected']:.4f}, random "
          f"{tb['std_residual_energy_random']:.4f} (1.0 = calibrated)",
          f"- MCAR check: fixed square coverage {res['mcar_check']['cov90_fixed_square']:.4f}, all positions "
          f"{res['mcar_check']['cov90_all_positions']:.4f}", "",
          f"Runtime {res['seconds']} s."]
    (OUT / "tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
