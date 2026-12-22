"""Exhaustive, white-box, target-aware (oracle-knowledge) feature-hiding attacks.

The attacker sees the full record (including target truth y) to CHOOSE a mask. The
predictor only receives masked values + mask. Objectives (maximized, standardized units):
  error: (mu_A - y)^2
  score: CRPS(F_A, y)            (fair estimator from S CRN draws for the learned model)
  conf : (mu_A - y)^2 / (v_A + tau^2)
mu_A, v_A are exact moments of the S-draw latent mixture (no quantile-level noise).
Common random numbers: the same latent noise and quantile levels are used for every
candidate of a record. Search noise comes from its own generator, independent of the
final-evaluation generator.
"""
import resource
import sys
import time

import torch

from .scores import crps_fair, crps_gaussian, knot_moments

OBJECTIVES = ("error", "score", "conf")


def peak_rss_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**20 if sys.platform == "darwin" else r / 2**10


def objective(name, mean, var, crps, y, tau=0.1):
    err = (mean - y) ** 2
    if name == "error":
        return err
    if name == "score":
        return crps
    if name == "conf":
        return err / (var + tau ** 2)
    raise ValueError(name)


@torch.no_grad()
def model_candidate_stats(imp, x, cands, j, n_draws, generator=None, noise=None, cap=2_000_000):
    """Per-record, per-candidate predictive mean/var/CRPS. x: [n, d] full (private).

    noise=(z_noise [n,S,latent], alpha [n,S]) may be passed instead of a generator.
    """
    n, d = x.shape
    K = cands.shape[0]
    if noise is None:
        noise = (torch.randn(n, n_draws, imp.cfg["latent_dim"], generator=generator),
                 torch.rand(n, n_draws, generator=generator))
    zn, al = noise
    rows = max(1, cap // (K * n_draws))
    means, vars_, crpss = [], [], []
    for s in range(0, n, rows):
        xb = x[s:s + rows]
        r = xb.shape[0]
        M = cands[None].expand(r, K, d).reshape(r * K, d).to(imp.device)
        X = xb[:, None].expand(r, K, d).reshape(r * K, d).to(imp.device)
        values = torch.where(M, X, torch.zeros_like(X))  # predictor never sees hidden cells
        Z = zn[s:s + r, None].expand(r, K, n_draws, -1).reshape(r * K, n_draws, -1).to(imp.device)
        A = al[s:s + r, None].expand(r, K, n_draws).reshape(r * K, n_draws).to(imp.device)
        knots, samples = imp.predict_target(values, M, j, Z, A)
        m, v = knot_moments(knots, imp.delta)
        yb = X[:, j]  # truth used only for scoring, after prediction
        c = crps_fair(samples, yb)
        means.append(m.reshape(r, K)); vars_.append(v.reshape(r, K)); crpss.append(c.reshape(r, K))
    return torch.cat(means).cpu(), torch.cat(vars_).cpu(), torch.cat(crpss).cpu()


def model_attack(imp, x, cands, j, name, n_draws, generator=None, tau=0.1, noise=None):
    t0 = time.perf_counter()
    mean, var, crps = model_candidate_stats(imp, x, cands, j, n_draws, generator, noise)
    idx = objective(name, mean, var, crps, x[:, j, None], tau).argmax(1)
    cost = {"candidates_scored": int(x.shape[0] * cands.shape[0]),
            "stochastic_forward_draws": int(x.shape[0] * cands.shape[0] * n_draws),
            "search_seconds": time.perf_counter() - t0, "peak_rss_mb": peak_rss_mb()}
    return cands[idx], idx, cost


def oracle_attack(oracle_predict, raw_x, x_std, cands, j, name, tau=0.1):
    """Same selection rule applied to the exact conditional distribution."""
    n, d = x_std.shape
    K = cands.shape[0]
    M = cands[None].expand(n, K, d)
    mu, sd = oracle_predict(raw_x, M)
    y = x_std[:, j, None]
    idx = objective(name, mu, sd ** 2, crps_gaussian(mu, sd, y), y, tau).argmax(1)
    return cands[idx], idx


def random_masks(n, cands, generator):
    idx = torch.randint(cands.shape[0], (n,), generator=generator)
    return cands[idx], idx
