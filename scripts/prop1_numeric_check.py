"""Numeric check that the per-image oracle is improper (exploratory, no data): K = 64 i.i.d. N(0, I_D) squares,
forecast Q_s = N(0, s^2 I_D). The per-image oracle PIW(s) = E max_k S(Q_s, X_k) is compared with the proper
single-square score E S(Q_s, X_1).

  D = 1   : CRPS, exact closed form for a Gaussian forecast.
  D = 192 : energy score, ES(Q_s, x) = s psi(|x|/s) - (s/2) c with psi(t) = E|Z - t e| (Monte Carlo with common
            random numbers) and c = E|Z - Z'| = 2 Gamma((D+1)/2) / Gamma(D/2). For every s the oracle picks the
            square of largest norm, so PIW(s) = E[s psi(R_max / s)] - (s/2) c, R_max = max of 64 chi_D norms.

    python scripts/prop1_numeric_check.py      (CPU, under a minute)
Writes results/prop1_numeric_check.json.
"""
import json
from pathlib import Path

import numpy as np
from scipy.special import gammaln
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
K, M = 64, 200_000
rng = np.random.default_rng(20261222)


def crps_gauss(s, x):
    z = x / s
    return s * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))


def d1():
    grid = np.round(np.arange(0.8, 5.001, 0.05), 3)
    xmax = np.abs(rng.standard_normal((M, K))).max(1)          # CRPS increases in |x|: oracle = max |x|
    x1 = rng.standard_normal(M)
    piw = np.array([crps_gauss(s, xmax).mean() for s in grid])
    single = np.array([crps_gauss(s, x1).mean() for s in grid])
    return grid, piw, single


def d192(D=192):
    grid = np.round(np.arange(0.90, 1.601, 0.01), 3)
    z1, v = rng.standard_normal(2_000_000), rng.chisquare(D - 1, 2_000_000)
    tg = np.linspace(0, 30, 3001)
    psi_t = np.array([np.sqrt((z1 - t) ** 2 + v).mean() for t in tg])
    psi = lambda t: np.interp(t, tg, psi_t)
    c = 2 * np.exp(gammaln((D + 1) / 2) - gammaln(D / 2))
    rmax = np.sqrt(rng.chisquare(D, (M, K))).max(1)
    r1 = np.sqrt(rng.chisquare(D, M))
    piw = np.array([(s * psi(rmax / s)).mean() - s * c / 2 for s in grid])
    single = np.array([(s * psi(r1 / s)).mean() - s * c / 2 for s in grid])
    return grid, piw, single


out = {"status": "exploratory numeric check that the per-image oracle is improper", "K": K, "M_images": M}
for name, f in (("D1_crps", d1), ("D192_es", d192)):
    g, piw, single = f()
    i1 = int(np.argmin(np.abs(g - 1)))
    out[name] = {"best_s_piw": float(g[np.argmin(piw)]), "best_s_single": float(g[np.argmin(single)]),
                 "piw_gain_at_best_pct": float(100 * (piw.min() / piw[i1] - 1)),
                 "grid": g.tolist(), "piw": piw.tolist(), "single": single.tolist()}
    print(name, {k: v for k, v in out[name].items() if not isinstance(v, list)})
(ROOT / "results" / "prop1_numeric_check.json").write_text(json.dumps(out, indent=1))
