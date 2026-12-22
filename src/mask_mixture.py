"""Mask-pattern mixtures fitted directly, and a fine scalar-weight search.

Integrated from the independent mixture audit (external_audit/mixture_independent/
mixture_independent_audit/audit_baselines.py, 2026-10-08), whose results this
implementation reproduces (scripts/reproduce_mask_baseline_redwine.py).

For fixed expert draws, mixture CRPS of each (row, context) is an exact quadratic
    CRPS(w) = a + b w + c w^2,   c = B01 - (B00 + B11)/2 >= 0 (empirical terms),
so the training objectives below are convex in the eleven per-pattern weights
(index 0 benign, 1..10 one deletion each). The mean of per-row maxima over deletions is
handled with epigraph variables and a cutting-plane linear program with explicit
objective lower/upper bounds; convergence (gap and constraint violation <= tol) is asserted.
"""
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, vstack


def quad_coeffs(t):
    """[..., 3] float64 coefficients (a, b, c) from CRPS terms A0, A1, B00, B11, B01."""
    g = {k: (v.double().numpy() if hasattr(v, "double") else np.asarray(v, dtype=float)) for k, v in t.items()}
    a = g["A0"] - 0.5 * g["B00"]
    b = g["A1"] - g["A0"] + g["B00"] - g["B01"]
    c = g["B01"] - 0.5 * (g["B00"] + g["B11"])
    return np.stack([a, b, c], -1)


def qval(p, w):
    return p[..., 0] + p[..., 1] * w + p[..., 2] * w * w


def solve_mask_weights(p, lam=None, allowance=1.02, tol=2e-7, maxiter=80):
    """Minimize (1-lam)*0.5*(R_benign+R_uniform) + lam*R_worst over w in [0,1]^C,
    or (lam=None) R_worst subject to R_benign, R_uniform <= allowance x B1 (w = 0).

    p: [n, C, 3] training coefficients. Returns (w, info); raises if not converged.
    """
    n, C, _ = p.shape
    assert p[..., 2].min() > -1e-10, "nonconvex empirical CRPS coefficients"
    D = C + n + 2
    ib, iu = C + n, C + n + 1
    pb = p[:, 0].mean(0)
    pu = p[:, 1:].mean(0)
    A, rhs = [], []
    obj = np.zeros(D)
    obj[C:C + n] = (1 if lam is None else lam) / n
    if lam is not None:
        obj[[ib, iu]] = (1 - lam) / 2
    bounds = [(0, 1)] * C + [(None, None)] * (n + 2)
    if lam is None:
        bounds[ib] = (None, allowance * pb[0])
        bounds[iu] = (None, allowance * pu[:, 0].mean())

    def cut(w):
        q = qval(p[:, 1:], w[1:])
        g = p[:, 1:, 1] + 2 * p[:, 1:, 2] * w[1:]
        nr = n * (C - 1)
        ri = np.arange(nr)
        ci = np.tile(np.arange(1, C), n)
        ts = C + np.repeat(np.arange(n), C - 1)
        rr = np.concatenate([ri, ri, [nr, nr], np.full(C, nr + 1)])
        cc = np.concatenate([ci, ts, [0, ib], np.r_[np.arange(1, C), iu]])
        gb = pb[1] + 2 * pb[2] * w[0]
        gu = (pu[:, 1] + 2 * pu[:, 2] * w[1:]) / (C - 1)
        dd = np.concatenate([g.ravel(), -np.ones(nr), [gb, -1], np.r_[gu, -1]])
        bb = np.r_[(g * w[1:] - q).ravel(), gb * w[0] - qval(pb, w[0]), gu @ w[1:] - qval(pu, w[1:]).mean()]
        A.append(coo_matrix((dd, (rr, cc)), shape=(nr + 2, D)).tocsr())
        rhs.append(bb)

    for w0 in (np.zeros(C), np.full(C, 0.5), np.ones(C)):
        cut(w0)
    history = []
    for it in range(maxiter):
        sol = linprog(obj, A_ub=vstack(A), b_ub=np.concatenate(rhs), bounds=bounds, method="highs",
                      options={"dual_feasibility_tolerance": 1e-8, "primal_feasibility_tolerance": 1e-8})
        if not sol.success:
            raise RuntimeError(sol.message)
        w = np.clip(sol.x[:C], 0, 1)
        loss = qval(p, w)
        rb, ru, rw = loss[:, 0].mean(), loss[:, 1:].mean(), loss[:, 1:].max(1).mean()
        upper = rw if lam is None else (1 - lam) * 0.5 * (rb + ru) + lam * rw
        viol = 0.0 if lam is not None else max(0.0, rb - allowance * pb[0], ru - allowance * pu[:, 0].mean())
        gap = upper - sol.fun
        history.append({"iter": it, "lower": float(sol.fun), "upper": float(upper), "gap": float(gap),
                        "violation": float(viol)})
        if gap <= tol and viol <= tol:
            break
        cut(w)
    if not (gap <= tol and viol <= tol):
        raise RuntimeError(f"cutting-plane solver did not converge: {history[-1]}")
    return w, {"lambda": lam, "iterations": it + 1, "lower_bound": float(sol.fun), "upper_bound": float(upper),
               "gap": float(gap), "train_constraint_violation": float(viol), "train_benign": float(rb),
               "train_uniform": float(ru), "train_worst": float(rw), "converged": True, "history": history}


def evaluate_pattern(p_search, p_score, w):
    """Adaptive evaluation of per-pattern weights w [C] (a scalar broadcasts).

    The attacker picks the deletion maximizing CRPS on the SEARCH coefficients; it is scored
    on the independent SCORE coefficients.
    """
    w = np.broadcast_to(np.asarray(w, dtype=float), (p_score.shape[1],))
    k = qval(p_search, w)[:, 1:].argmax(1) + 1
    sc = qval(p_score, w)
    return {"benign": sc[:, 0], "uniform": sc[:, 1:].mean(1), "worst": sc[np.arange(len(k)), k], "ctx_score": k,
            "crps_all": sc}


def fine_constant_search(p_search, p_score, allowance=1.02, step=1e-4):
    """Scalar w minimizing validation worst-deletion CRPS subject to both allowances.

    Candidates: the grid 0, step, ..., 1 plus the exact roots where mean benign or mean
    uniform CRPS (quadratic in w) equals allowance x B1. Resolution: `step` in w on the grid,
    exact at the constraint boundaries; not a certified optimum of the Monte Carlo criterion.
    """
    pb = p_score[:, 0].mean(0)
    pu = p_score[:, 1:].mean((0, 1))
    ws = list(np.linspace(0, 1, int(round(1 / step)) + 1))
    roots = []
    for q in (pb, pu):
        for z in np.roots([q[2], q[1], -(allowance - 1) * q[0]]):
            if np.isreal(z) and 0 <= float(np.real(z)) <= 1:
                roots.append(float(np.real(z)))
    ws += roots
    best = None
    for w in ws:
        if qval(pb, w) > allowance * pb[0] + 1e-12 or qval(pu, w) > allowance * pu[0] + 1e-12:
            continue
        risk = evaluate_pattern(p_search, p_score, w)["worst"].mean()
        if best is None or risk < best[0]:
            best = (risk, w)
    return best[1], {"grid_step": step, "boundary_roots": roots, "n_candidates": len(ws),
                     "selected_validation_worst": float(best[0])}
