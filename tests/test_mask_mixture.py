import numpy as np
import torch

from src.adaptive_mixture import crps_terms, mixture_crps
from src.mask_mixture import evaluate_pattern, fine_constant_search, qval, quad_coeffs, solve_mask_weights


def _problem(n=40, C=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    s0 = torch.randn(n, C, 30, generator=g, dtype=torch.float64)
    s1 = 0.7 * torch.randn(n, C, 30, generator=g, dtype=torch.float64) + 0.4
    y = torch.randn(n, C, generator=g, dtype=torch.float64)
    return crps_terms(s0, s1, y, fair=False)


def test_quadratic_coefficients_match_mixture_crps():
    t = _problem()
    p = quad_coeffs(t)
    for w in (0.0, 0.3, 0.77, 1.0):
        assert np.allclose(qval(p, w), mixture_crps(torch.tensor(w, dtype=torch.float64), t).numpy(), atol=1e-12)
    assert p[..., 2].min() > -1e-12  # empirical-distribution CRPS is convex in w


def _objective(p, w, lam):
    loss = qval(p, w)
    rb, ru, rw = loss[:, 0].mean(), loss[:, 1:].mean(), loss[:, 1:].max(1).mean()
    return rb, ru, rw, (None if lam is None else (1 - lam) * 0.5 * (rb + ru) + lam * rw)


def test_cutting_plane_solver_beats_random_feasible_points():
    p = quad_coeffs(_problem())
    C = p.shape[1]
    rng = np.random.default_rng(1)
    W = np.vstack([rng.random((3000, C)), np.eye(C), np.zeros((1, C)), np.ones((1, C))])
    for lam in (0.25, 0.5, 0.75):
        w, info = solve_mask_weights(p, lam)
        assert info["converged"] and info["gap"] <= 2e-7 and ((w >= 0) & (w <= 1)).all()
        best_random = min(_objective(p, v, lam)[3] for v in W)
        assert _objective(p, w, lam)[3] <= best_random + 1e-6
    w, info = solve_mask_weights(p, None, allowance=1.02)
    rb, ru, rw, _ = _objective(p, w, None)
    b1b, b1u, _, _ = _objective(p, np.zeros(C), None)
    assert rb <= 1.02 * b1b + 2e-7 and ru <= 1.02 * b1u + 2e-7
    feas = [v for v in W if (lambda r: r[0] <= 1.02 * b1b and r[1] <= 1.02 * b1u)(_objective(p, v, None))]
    assert rw <= min(_objective(p, v, None)[2] for v in feas) + 1e-6


def test_fine_constant_search_respects_exact_boundaries():
    ps, pc = quad_coeffs(_problem(seed=2)), quad_coeffs(_problem(seed=3))
    w, info = fine_constant_search(ps, pc, allowance=1.02, step=1e-3)
    pb, pu = pc[:, 0].mean(0), pc[:, 1:].mean((0, 1))
    assert qval(pb, w) <= 1.02 * pb[0] + 1e-12 and qval(pu, w) <= 1.02 * pu[0] + 1e-12
    for r in info["boundary_roots"]:
        on = [abs(qval(q, r) - 1.02 * q[0]) for q in (pb, pu)]
        assert min(on) < 1e-9
    grid = [v for v in np.linspace(0, 1, 1001) if qval(pb, v) <= 1.02 * pb[0] and qval(pu, v) <= 1.02 * pu[0]]
    best = min(evaluate_pattern(ps, pc, v)["worst"].mean() for v in grid)
    assert evaluate_pattern(ps, pc, w)["worst"].mean() <= best + 1e-12
