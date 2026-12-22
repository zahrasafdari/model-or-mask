import math

import numpy as np
import torch

from src import data, oracle
from src.masks import candidate_masks
from src.scores import (crps_fair, crps_gauss_mixture, crps_gaussian, knot_cdf, knot_moments,
                        knot_quantile)

REF = (math.sqrt(2) - 1) / math.sqrt(math.pi)


def test_crps_standard_normal_reference():
    z = torch.zeros(1)
    assert abs(float(crps_gaussian(z, torch.ones(1), z)) - REF) < 1e-6
    assert abs(float(crps_gauss_mixture(torch.zeros(1, 1), torch.ones(1, 1), z)) - REF) < 1e-6
    g = torch.Generator().manual_seed(0)
    s = torch.randn(200, 400, generator=g, dtype=torch.float64)
    est = crps_fair(s, torch.zeros(200, dtype=torch.float64)).mean()
    assert abs(float(est) - REF) < 0.01


def test_fair_estimator_matches_bruteforce_and_integration():
    g = torch.Generator().manual_seed(1)
    s = torch.randn(7, generator=g, dtype=torch.float64)
    y = torch.tensor(0.3, dtype=torch.float64)
    S = len(s)
    brute = (s - y).abs().mean() - (s[:, None] - s[None]).abs().sum() / (2 * S * (S - 1))
    assert torch.allclose(crps_fair(s[None], y[None])[0], brute)
    # Numerical integration of int (F(t) - 1{t>=y})^2 dt for a Gaussian.
    t = torch.linspace(-12, 12, 200001, dtype=torch.float64)
    F = 0.5 * (1 + torch.erf((t - 0.4) / 1.3 / math.sqrt(2)))
    integ = torch.trapezoid((F - (t >= y).double()) ** 2, t)
    assert abs(float(integ) - float(crps_gaussian(torch.tensor(0.4), torch.tensor(1.3), y))) < 1e-5


def test_knot_mixture_moments_cdf_quantiles_match_sampling():
    g = torch.Generator().manual_seed(2)
    delta = torch.linspace(0, 1, 11)
    slopes = torch.rand(3, 10, generator=g) * 3
    slopes[0, 2:4] = 0  # flat segment -> point mass
    knots = torch.cat([torch.randn(3, 1, generator=g), torch.cumsum(slopes * 0.1, 1)], 1)
    knots[:, 1:] += knots[:, :1]
    knots = knots[None]  # [1, S=3, 11]
    alpha = torch.rand(1, 3, 200000, generator=g)
    samples = torch.stack([torch.from_numpy(np.interp(alpha[0, s].numpy(), delta.numpy(), knots[0, s].numpy()))
                           for s in range(3)]).float().reshape(1, -1)
    mean, var = knot_moments(knots, delta)
    assert abs(float(mean) - float(samples.mean())) < 0.01
    assert abs(float(var) - float(samples.var())) < 0.02
    q = knot_quantile(0.9, knots, delta)
    assert abs(float((samples <= q).float().mean()) - 0.9) < 0.005
    assert abs(float(knot_cdf(q, knots, delta)) - 0.9) < 1e-4


def test_splits_disjoint_and_train_only_scaling():
    for name in ("synthetic", "redwine"):
        sp = data.load(name, seed=1)
        ids = [set(sp.train_idx), set(sp.val_idx), set(sp.test_idx)]
        assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
        assert sum(map(len, ids)) == len(sp.raw)
        # duplicates removed before splitting -> no identical feature vector in two splits
        rows = {p: {tuple(r) for r in sp.raw[getattr(sp, f"{p}_idx")]} for p in ("train", "val", "test")}
        assert not (rows["train"] & rows["test"]) and not (rows["train"] & rows["val"])
        assert np.allclose(sp.center, sp.raw[sp.train_idx].mean(0))
        assert not np.allclose(sp.center, sp.raw.mean(0))


def test_gaussian_oracle_matches_empirical_residual_variance():
    sp = data.load("synthetic", seed=1)
    raw = sp.raw
    j = sp.target
    y = torch.tensor((raw[:, j] - sp.center[j]) / sp.scale[j], dtype=torch.float32)
    cands = candidate_masks(raw.shape[1], j, 1)
    for k in range(len(cands)):
        mu, sd = oracle.predict(raw, cands[k].expand(len(raw), -1), sp.center, sp.scale, j)
        resid = y - mu
        assert abs(float(resid.mean())) < 0.08
        assert abs(float(resid.var()) / float(sd[0] ** 2) - 1) < 0.1
