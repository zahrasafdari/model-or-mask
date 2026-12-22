"""Final evaluation with fresh predictive draws (independent of attack search draws)."""
import math

import numpy as np
import torch

from .scores import crps_fair, crps_gaussian, interval_score, knot_cdf, knot_moments, knot_quantile

Z95 = 1.6448536269514722
RC_FRACTIONS = np.round(np.arange(0.1, 1.01, 0.1), 2)


@torch.no_grad()
def model_summary(imp, x, masks, j, n_draws, generator, rows=256):
    """Per-record predictive summary (standardized units) for fixed masks [n, d]."""
    n, _ = x.shape
    zn = torch.randn(n, n_draws, imp.cfg["latent_dim"], generator=generator)
    al = torch.rand(n, n_draws, generator=generator)
    out = {k: [] for k in ("mean", "sd", "lower90", "upper90", "crps", "pit")}
    for s in range(0, n, rows):
        xb, mb = x[s:s + rows].to(imp.device), masks[s:s + rows].to(imp.device)
        values = torch.where(mb, xb, torch.zeros_like(xb))
        knots, samples = imp.predict_target(values, mb, j, zn[s:s + rows].to(imp.device),
                                            al[s:s + rows].to(imp.device))
        m, v = knot_moments(knots, imp.delta)
        out["mean"].append(m); out["sd"].append(v.sqrt())
        out["lower90"].append(knot_quantile(0.05, knots, imp.delta))
        out["upper90"].append(knot_quantile(0.95, knots, imp.delta))
        out["crps"].append(crps_fair(samples, xb[:, j]))
        out["pit"].append(knot_cdf(xb[:, j], knots, imp.delta))
    return {k: torch.cat(v).cpu() for k, v in out.items()}


def oracle_summary(mu, sd, y):
    return {"mean": mu, "sd": sd, "lower90": mu - Z95 * sd, "upper90": mu + Z95 * sd,
            "crps": crps_gaussian(mu, sd, y), "pit": 0.5 * (1 + torch.erf((y - mu) / sd / math.sqrt(2)))}


def metrics(summ, y, target_scale, err_thr=0.5, sd_thr=0.5):
    """Thresholds are predeclared in standardized units (diagnostic only)."""
    err = summ["mean"] - y
    width = summ["upper90"] - summ["lower90"]
    covered = (y >= summ["lower90"]) & (y <= summ["upper90"])
    isc = interval_score(summ["lower90"], summ["upper90"], y, 0.1)
    rmse = float(err.pow(2).mean().sqrt())
    mae = float(err.abs().mean())
    res = {
        "rmse": rmse, "mae": mae, "rmse_orig": rmse * target_scale, "mae_orig": mae * target_scale,
        "crps": float(summ["crps"].mean()), "crps_orig": float(summ["crps"].mean()) * target_scale,
        "coverage90": float(covered.float().mean()),
        "width90_mean": float(width.mean()), "width90_median": float(width.median()),
        "interval_score90": float(isc.mean()),
        "mean_sd": float(summ["sd"].mean()),
        "confident_error_rate": float(((err.abs() > err_thr) & (summ["sd"] < sd_thr)).float().mean()),
    }
    if "pit" in summ:  # Kolmogorov-Smirnov distance of PIT values from U(0,1)
        pit = summ["pit"].sort().values
        n = len(pit)
        ecdf = torch.arange(1, n + 1, dtype=pit.dtype) / n
        res["pit_ks"] = float(torch.maximum(ecdf - pit, pit - (ecdf - 1 / n)).abs().max())
    curve = risk_coverage(summ["sd"], err)
    res["rc_rmse_50"] = curve[4]
    res["rc_rmse_80"] = curve[7]
    res["aurc_mse"] = float(np.mean(np.square(curve)))
    return res


def risk_coverage(sd, err):
    """RMSE of the retained records when keeping the lowest-uncertainty fraction."""
    order = torch.argsort(sd)
    e2 = err[order].pow(2)
    n = len(e2)
    return [float(e2[:max(1, int(math.ceil(f * n)))].mean().sqrt()) for f in RC_FRACTIONS]
