"""Stage 2 gates: solver optimality, hidden-patch isolation, deployed attack, mixture estimator, selection."""
import numpy as np
import torch

from src import patch_gates as pg
from src import patch_masks
from src.energy_scores import energy_score_fair, mixture_es


def _binding_problem(n=400, seed=1):
    """Robust weight helps each image's worst placement but costs the others: constraints bind."""
    rng = np.random.default_rng(seed)
    a = rng.gamma(2, 1, (n, 64))
    d = np.zeros((n, 64))
    hk = rng.integers(0, 8, n)
    a[np.arange(n), hk] += 6
    d[:, :8] = 0.6
    d[np.arange(n), hk] = -1.0
    d += rng.normal(0, 0.02, (n, 64))
    c = np.abs(rng.normal(0, 0.05, (n, 64)))
    return np.stack([a, d - c, c], -1)


def test_lookup_solver_certified_feasible_and_not_beaten():
    p = _binding_problem()
    F0, R0 = p[:, pg.FIX, 0].mean(), p[..., 0].mean()
    rng = np.random.default_rng(0)
    for al in (1.02, 1.01):
        w, info = pg.solve_placement_weights(p, None, al, tol=1e-6)
        assert info["converged"] and info["rel_gap"] <= 1e-6 and info["lower_bound"] <= info["upper_bound"] + 1e-12
        rf, rr, rw = pg.risks(p, w)
        assert rf <= al * F0 and rr <= al * R0
        assert rr / R0 > al - 1e-4  # the random constraint is active in this problem
        for _ in range(500):  # no feasible local perturbation does better
            v = np.clip(w + rng.normal(0, 0.03, 64) * (rng.random(64) < 0.3), 0, 1)
            f, r, worst = pg.risks(p, v)
            assert not (f <= al * F0 and r <= al * R0 and worst < rw - 1e-9)
    for lam in (0.25, 0.5, 0.75):
        w, info = pg.solve_placement_weights(p, lam, tol=1e-6)
        assert info["rel_gap"] <= 1e-6
        assert pg.objective(p, w, lam) <= min(pg.objective(p, np.full(64, c), lam) for c in np.linspace(0, 1, 101)) + 1e-9


def test_constrained_lookup_dual_fallback_certifies_when_original_path_fails():
    """Amendment 1: when the augmented-Lagrangian path fails its certificate (forced here by allowing it a
    single outer iteration), the dual-ascent fallback certifies the same optimum; the original path is
    reported, unchanged, whenever it certifies."""
    p = _binding_problem(seed=3)
    F0, R0 = p[:, pg.FIX].mean(0)[0], p.mean(0)[:, 0].mean()  # the solver's own definitions (summation order)
    for al in (1.02, 1.01):
        w_ref, i_ref = pg.solve_placement_weights(p, None, al, tol=1e-6)
        assert i_ref["solver_path"] == "augmented_lagrangian" and i_ref["fallback"] is None
        w, info = pg.solve_placement_weights(p, None, al, tol=1e-6, maxiter=1)
        assert info["solver_path"] == "dual_fallback" and info["fallback"]["augmented_lagrangian_gap"] > 1e-6
        assert info["converged"] and info["rel_gap"] <= 1e-6 and info["train_violation"] == 0.0
        rf, rr, rw = pg.risks(p, w)
        assert rf <= al * F0 and rr <= al * R0
        assert abs(rw - pg.risks(p, w_ref)[2]) <= 2e-6 * rw  # same optimum, within both certificates
        assert info["lower_bound"] <= rw + 1e-12 and info["lower_bound"] <= pg.risks(p, w_ref)[2] + 1e-12


def test_lookup_at_least_as_good_as_constant_on_training():
    p = _binding_problem(seed=3)
    wc, _ = pg.fine_constant_search(p, 1.02)
    wl, _ = pg.solve_placement_weights(p, None, 1.02)
    assert pg.risks(p, wl)[2] <= pg.risks(p, np.full(64, wc))[2] + 1e-9


def test_gate_never_sees_hidden_patch():
    torch.manual_seed(0)
    gate = pg.ConvGate(8, 16)
    x = torch.rand(6, 3, 64, 64) * 2 - 1
    pl = torch.arange(6) * 9
    om = patch_masks.observed_mask(pl)
    x2 = torch.where(om, x, torch.rand_like(x) * 2 - 1)  # change ONLY the hidden patch
    assert torch.equal(gate(x, om), gate(x2, om))
    # and the deployed weights for all placements are invariant to each image's hidden patch at that placement
    w = pg.gate_all_placements(gate, x)
    for k in (0, 27, 63):
        omk = patch_masks.observed_mask(torch.full((6,), k))
        wk = gate(torch.where(omk, x, torch.zeros_like(x) + 0.7), omk)
        assert torch.allclose(w[:, k], wk)


def test_attack_targets_deployed_mixture_not_experts():
    # two placements; the experts' own worst placement is 0, but the deployed gate puts all weight on
    # the expert that is good at 0, so the deployed system's worst placement is 1.
    p = np.zeros((1, 64, 3))
    p[0, :, 0] = 1.0
    p[0, 0] = [10.0, -9.5, 0.0]   # expert 0: 10, expert 1: 0.5
    p[0, 1] = [6.0, 0.0, 0.0]
    w = np.zeros((1, 64))
    w[0, 0] = 1.0
    assert pg.attack(p, np.zeros((1, 64)))[0] == 0
    assert pg.attack(p, w)[0] == 1


def test_paired_terms_quadratic_matches_bernoulli_with_shared_noise():
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(1)
    n, S, Dm, w = 4000, 6, 5, 0.3
    eps = torch.randn(n, S, Dm, generator=g)
    s0 = eps                                   # expert 0
    s1 = 0.5 * eps + 1.0 + 0.3 * torch.randn(n, S, Dm, generator=g)   # expert 1 shares the noise index
    y = torch.randn(n, Dm, generator=g) * 0.5
    quad = mixture_es(w, pg.paired_terms(s0, s1, y))
    coin = torch.rand(n, S, generator=g) < w
    bern = energy_score_fair(torch.where(coin[..., None], s1, s0), y)
    se = (bern - quad).std() / n ** 0.5
    assert abs(float((bern - quad).mean())) < 4 * float(se)
    # the all-pairs mixed term (including s = t) is biased under shared noise
    from src.energy_scores import mixture_terms
    biased = mixture_es(w, mixture_terms(s0, s1, y, fair=True))
    assert abs(float((bern - biased).mean())) > 4 * float(se)


def test_selection_margin_and_fallback():
    T = {"B1": {"fixed": 1.0, "random": 1.0, "worst": 4.0},
         "edge": {"fixed": 1.019, "random": 1.0, "worst": 3.5},     # feasible only without the margin
         "safe": {"fixed": 1.005, "random": 1.004, "worst": 3.8},
         "bad": {"fixed": 1.05, "random": 1.0, "worst": 3.0}}
    assert pg.select(T, ["edge", "safe", "bad"], 1.02)["selected"] == "edge"
    assert pg.select(T, ["edge", "safe", "bad"], 1.01)["selected"] == "safe"
    r = pg.select(T, ["edge", "bad"], 1.01)
    assert r["selected"] == "B1" and r["fallback"]


def test_weight_variation():
    lookup = np.tile(np.linspace(0, 1, 64), (50, 1))
    v = pg.weight_variation(lookup)
    assert v["within_placement_var"] < 1e-20 and v["within_share"] < 1e-15
    content = np.random.default_rng(0).random((50, 64))
    assert pg.weight_variation(content)["within_share"] > 0.9


def test_fair_fitting_terms_unbiased_vstat_biased_toward_mixing():
    """Mixture ES from small-S fitting terms vs the truth from many draws: fair is unbiased in w,
    the V-statistic (v1) objective is biased toward interior weights."""
    from src.energy_scores import mixture_terms
    from src.mask_mixture import qval, quad_coeffs
    g = torch.Generator().manual_seed(3)
    n, S, Dm = 3000, 8, 6
    y = torch.zeros(n, Dm, dtype=torch.float64)
    def draws(m):
        return torch.cat([torch.randn(n, m, Dm, generator=g, dtype=torch.float64) + 0.3,
                          ], 1), 0.6 * torch.randn(n, m, Dm, generator=g, dtype=torch.float64) - 0.4
    a0, a1 = draws(S)
    t0, t1 = draws(400)
    truth = quad_coeffs(mixture_terms(t0, t1, y, fair=True)).mean(0)
    fair = quad_coeffs(mixture_terms(a0, a1, y, fair=True)).mean(0)
    vstat = quad_coeffs(mixture_terms(a0, a1, y, fair=False)).mean(0)
    ws = np.linspace(0, 1, 11)
    assert np.abs(qval(fair, ws) - qval(truth, ws)).max() < 0.01
    bias_end = qval(vstat, np.array([0.0, 1.0])) - qval(truth, np.array([0.0, 1.0]))
    bias_mid = qval(vstat, 0.5) - qval(truth, 0.5)
    assert bias_end.min() > 0.02 and bias_mid < bias_end.min()  # plug-in penalizes pure experts more


def test_logit_imitation_cannot_saturate_gate():
    """v2 failure: prob-space imitation of lookup weights at exactly 1 drove three gates into float32
    sigmoid saturation (w == 1.0, zero gradient). Logit-space imitation has a finite target."""
    torch.manual_seed(0)
    x = torch.rand(16, 3, 64, 64) * 2 - 1
    init_w = np.ones(64)
    init_w[:16] = 0.6
    gate = pg.ConvGate(8, 16)
    opt = torch.optim.Adam(gate.parameters(), lr=1e-2)
    for _ in range(200):
        loss = pg.imitation_loss(gate, x, init_w, "logit", 0.01)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        z = pg.gate_all_placements(gate, x, logits=True)
        w = pg.gate_all_placements(gate, x)
    assert z.abs().max() < 8 and pg.saturated_fraction(w.numpy()) == 0.0
    assert torch.allclose(torch.sigmoid(z), w)
    # the prob-space loss is unchanged from v1/v2 (MSE in weight space)
    with torch.no_grad():
        assert torch.allclose(pg.imitation_loss(gate, x, init_w, "prob"),
                              ((w - torch.as_tensor(init_w, dtype=torch.float32)) ** 2).mean())
