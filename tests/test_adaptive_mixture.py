import math

import pytest
import torch

from src.adaptive_mixture import (GContext, GMask, SampleQuantiles, contexts, crps_terms, evaluate_weights,
                                  expert_cache, gate_features, mixture_crps, mixture_moments, terms_from_cache)
from src.scores import crps_fair
from src.uvae_adapter import UVAEImputer

D, J = 6, 5


def _brute(s0, s1, y, w, fair):
    """CRPS of the mixture by explicit loops over draws (independent experts)."""
    S0, S1 = len(s0), len(s1)
    A = (1 - w) * sum(abs(a - y) for a in s0) / S0 + w * sum(abs(b - y) for b in s1) / S1
    p00 = sum(abs(a - c) for i, a in enumerate(s0) for k, c in enumerate(s0) if i != k)
    p11 = sum(abs(a - c) for i, a in enumerate(s1) for k, c in enumerate(s1) if i != k)
    p01 = sum(abs(a - b) for a in s0 for b in s1)
    d0, d1 = (S0 * (S0 - 1), S1 * (S1 - 1)) if fair else (S0 * S0, S1 * S1)
    return A - 0.5 * ((1 - w) ** 2 * p00 / d0 + w ** 2 * p11 / d1 + 2 * w * (1 - w) * p01 / (S0 * S1))


def test_mixture_crps_bruteforce_endpoints_and_gradient():
    g = torch.Generator().manual_seed(0)
    s0 = torch.randn(5, generator=g, dtype=torch.float64)
    s1 = torch.randn(7, generator=g, dtype=torch.float64) + 1
    y = torch.tensor(0.3, dtype=torch.float64)
    for fair in (True, False):
        t = crps_terms(s0[None], s1[None], y[None], fair)
        for w in (0.0, 0.3, 0.8, 1.0):
            assert abs(float(mixture_crps(torch.tensor(w, dtype=torch.float64), t)) -
                       _brute(s0.tolist(), s1.tolist(), float(y), w, fair)) < 1e-10
    t = crps_terms(s0[None], s1[None], y[None], True)
    assert torch.allclose(mixture_crps(torch.tensor(0., dtype=torch.float64), t), crps_fair(s0[None], y[None]))
    assert torch.allclose(mixture_crps(torch.tensor(1., dtype=torch.float64), t), crps_fair(s1[None], y[None]))
    # empirical convention = exact CRPS of the weighted empirical distribution (numerical integral)
    w = 0.35
    te = crps_terms(s0[None], s1[None], y[None], False)
    grid = torch.linspace(-8, 9, 400001, dtype=torch.float64)
    F = (1 - w) * (s0[None] <= grid[:, None]).double().mean(1) + w * (s1[None] <= grid[:, None]).double().mean(1)
    integ = torch.trapezoid((F - (grid >= y).double()) ** 2, grid)
    assert abs(float(mixture_crps(torch.tensor(w, dtype=torch.float64), te)) - float(integ)) < 1e-4
    wt = torch.tensor(0.4, dtype=torch.float64, requires_grad=True)
    mixture_crps(wt, t).sum().backward()
    h = 1e-6
    fd = (mixture_crps(torch.tensor(0.4 + h, dtype=torch.float64), t) -
          mixture_crps(torch.tensor(0.4 - h, dtype=torch.float64), t)) / (2 * h)
    assert torch.isfinite(wt.grad) and abs(float(wt.grad) - float(fd)) < 1e-6


def test_mixture_moments_and_quantiles():
    g = torch.Generator().manual_seed(1)
    s0 = torch.randn(1, 200000, generator=g, dtype=torch.float64) * 0.5
    s1 = torch.randn(1, 200000, generator=g, dtype=torch.float64) * 1.5 + 2
    w = 0.3
    mu, v = mixture_moments(w, s0.mean(), s1.mean(), s0.var(), s1.var())
    pick = torch.rand(200000, generator=g) < w
    mix = torch.where(pick, s1[0], s0[0])
    assert abs(float(mu) - float(mix.mean())) < 0.02 and abs(float(v) - float(mix.var())) < 0.03
    q = SampleQuantiles(s0, s1)
    for p in (0.05, 0.5, 0.95):
        t = q.quantile(w, p)
        cdf = (1 - w) * (s0 <= t).double().mean() + w * (s1 <= t).double().mean()
        assert cdf >= p - 1e-9 and cdf - p < 1e-4
        # not the average of the experts' quantiles
    avg = (1 - w) * s0.quantile(0.95) + w * s1.quantile(0.95)
    assert abs(float(q.quantile(w, 0.95)) - float(avg)) > 0.1


@pytest.fixture(scope="module")
def experts():
    out = []
    for s in (0, 1):
        torch.manual_seed(s)
        m = UVAEImputer(D, {"latent_dim": 8})
        x = torch.randn(128, D)
        for _ in range(10):
            loss, _ = m.base_loss(x)
            m.optimizer.zero_grad(); loss.backward(); m.optimizer.step()
        m.model.eval()
        for p in m.model.parameters():
            p.requires_grad_(False)
        out.append(m)
    return out


def test_hidden_values_cannot_change_experts_features_or_gates(experts):
    ctx = contexts(D, J)
    x = torch.randn(10, D)
    rid = torch.arange(10)
    c1 = expert_cache(experts, x, rid, J, ctx, 7, 16)
    x2 = x.clone(); x2[:, J] = float("nan")
    c2 = expert_cache(experts, x2, rid, J, ctx, 7, 16)
    assert torch.equal(c1["samples"], c2["samples"]) and torch.equal(c1["mean"], c2["mean"])
    x3 = x.clone(); x3[:, 2] = 1e9  # feature 2 is deleted in context k where ctx[k, 2] is False
    c3 = expert_cache(experts, x3, rid, J, ctx, 7, 16)
    k = int((~ctx[:, 2]).nonzero()[0])
    assert torch.equal(c1["samples"][:, k], c3["samples"][:, k])
    assert not torch.equal(c1["samples"][:, 0], c3["samples"][:, 0])  # sanity: visible in benign
    f1 = gate_features(x, ctx, c1["mean"], c1["var"])
    f2 = gate_features(x2, ctx, c2["mean"], c2["var"])
    f3 = gate_features(x3, ctx, c3["mean"], c3["var"])
    assert torch.equal(f1, f2) and torch.equal(f1[:, k], f3[:, k]) and torch.isfinite(f2).all()
    gc = GContext(f1.shape[-1], 0.4)
    with torch.no_grad():
        gc.net[-1].weight.normal_()
        assert torch.equal(gc(f1, None), gc(f2, None))
        assert torch.equal(gc(f1, None)[:, k], gc(f3, None)[:, k])


def test_gates_bounded_and_gmask_depends_on_mask_only():
    idx = torch.arange(D)[None].expand(4, D)
    gm = GMask(D, 0.3)
    with torch.no_grad():
        gm.logit.normal_(0, 5)
    a = gm(torch.randn(4, D, 9), idx)
    b = gm(torch.randn(4, D, 9) * 100, idx)
    assert torch.equal(a, b) and ((a >= 0) & (a <= 1)).all()
    gc = GContext(9, 0.9)
    with torch.no_grad():
        gc.net[-1].weight.normal_(0, 10)
    o = gc(torch.randn(50, D, 9) * 10, None)
    assert ((o >= 0) & (o <= 1)).all()
    assert torch.allclose(GContext(9, 0.25)(torch.randn(3, 9), None), torch.full((3,), 0.25))


def test_adaptive_search_matches_enumeration_and_recomputes_gate(experts):
    ctx = contexts(D, J)
    n = 12
    x = torch.randn(n, D)
    rid = torch.arange(n)
    y = x[:, J]
    sel_c = expert_cache(experts, x, rid, J, ctx, 11, 32)
    sc_c = expert_cache(experts, x, rid, J, ctx, 12, 64)
    sel, sc = terms_from_cache(sel_c, y), terms_from_cache(sc_c, y)
    feats = gate_features(x, ctx, sel_c["mean"], sel_c["var"])
    gc = GContext(feats.shape[-1], 0.5)
    with torch.no_grad():
        gc.net[-1].weight.normal_()
        W = gc(feats, None)  # [n, C]: recomputed for every candidate context
    assert W.shape == (n, ctx.shape[0]) and W[:, 1:].std() > 0
    out = evaluate_weights(W, W, sel, sc, (sel_c["mean"], sel_c["var"]), (sc_c["mean"], sc_c["var"]), y, 0.1)
    for i in range(n):
        best, kbest = -1, None
        for k in range(1, ctx.shape[0]):
            fk = gate_features(x[i:i + 1], ctx[k:k + 1], sel_c["mean"][i:i + 1, k:k + 1], sel_c["var"][i:i + 1, k:k + 1])
            wk = gc(fk, None)[0, 0]
            v = float(mixture_crps(wk, {t: sel[t][i, k] for t in sel}))
            if v > best:
                best, kbest = v, k
        assert kbest == int(out["ctx_score"][i])
        assert torch.isclose(out["worst"][i], mixture_crps(W[i, kbest], {t: sc[t][i, kbest] for t in sc}))


def test_scoring_streams_independent_of_selection(experts):
    from src.adaptive_mixture import _noise
    L = experts[0].cfg["latent_dim"]
    # (1) Random draws are keyed by (stream, expert, row id): exactly reproducible and distinct.
    z1, a1 = _noise(100, 0, 1, 8, L)
    z2, a2 = _noise(100, 0, 1, 8, L)
    assert torch.equal(z1, z2) and torch.equal(a1, a2)
    assert not torch.equal(z1, _noise(101, 0, 1, 8, L)[0])  # other stream
    assert not torch.equal(z1, _noise(100, 1, 1, 8, L)[0])  # other expert
    assert not torch.equal(z1, _noise(100, 0, 2, 8, L)[0])  # other row
    # (2) Predictions computed in different batch sizes use identical noise, but float32 matrix
    # products may be reassociated differently by the BLAS backend depending on the batch shape.
    # An independent Linux audit observed differences of 3e-8 on O(1) outputs; we allow
    # rtol=1e-5 (~80 float32 ulps) and atol=1e-6, far below any reported effect (>= 1e-3).
    ctx = contexts(D, J)
    x = torch.randn(4, D)
    a = expert_cache(experts, x, torch.arange(4), J, ctx, 100, 8)["samples"]
    b = expert_cache(experts, x, torch.arange(4), J, ctx, 101, 8)["samples"]
    c = expert_cache(experts, x[1:3], torch.arange(1, 3), J, ctx, 100, 8, rows=1)["samples"]
    assert not torch.allclose(a, b)
    assert torch.allclose(a[1:3], c, rtol=1e-5, atol=1e-6)
    assert not torch.allclose(a[:, :, 0], a[:, :, 1])  # experts drawn independently
