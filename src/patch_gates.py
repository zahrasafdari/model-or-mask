"""Stage 2 gates: mixtures of the B1 and B3 predictive distributions over the 64 patch placements.

Convention (as in src/mask_mixture.py): w is the weight on B3; w = 0 is B1, w = 1 is B3.
For fixed expert draws at (image i, placement k) the mixture energy score is an exact quadratic
    q_ik(w) = a_ik + b_ik w + c_ik w^2   (src.mask_mixture.quad_coeffs / qval),
so every gate family is fitted and attacked through these coefficients.

Three families, all fitted on TRAINING rows only, all with the same objectives:
  constant  one w for everything; fine search (1e-4 grid plus exact constraint boundaries).
  lookup    64 weights, one per placement, solved directly (smoothed L-BFGS-B with continuation),
            with a certified duality gap and convergence assertions (generalizes solve_mask_weights
            from 11 masks to 64 placements).
  content   a small convolutional gate g(masked image, mask) -> sigmoid weight, initialized by
            imitating the matching lookup, then trained on the same objective.
Objectives (R_* are means of q over training rows): penalized
    (1 - lam) * 0.5 * (R_fixed + R_random) + lam * R_worst,  lam in a pre-declared list,
or training-constrained: minimize R_worst s.t. R_fixed, R_random <= allowance * (their value at B1).
R_fixed uses the canonical placement; R_random is the expectation over all 64 placements; R_worst
is the mean over images of the max over placements (the attacker against the deployed gate).
Fitting coefficients use the empirical-distribution (V-statistic) terms, which are convex in w
(c = empirical energy distance / 2 >= 0); this is the tabular code's convention.

Evaluation draws: B1 and B3 share the keyed latent and pixel noise (extra = 0), so B1's numbers
reproduce the Stage 1 evaluation exactly. The mixed pairwise term then excludes the diagonal
(paired_terms) and is unbiased; Bernoulli mixture draws are iid from the mixture either way.
Nothing derived from the hidden patch, any candidate's score, or any validation statistic enters
a gate input: the content gate sees only the sanitized image and the mask.
"""
import numpy as np
import torch
from torch import nn

from . import patch_masks
from .energy_scores import energy_score_fair, mixture_es, mixture_terms, pixel_metrics, psnr
from .inpaint_core import D, keyed_gen, keyed_noise, load_images, patches_of
from .mask_mixture import qval, quad_coeffs

K = patch_masks.N_PLACEMENTS
FIX = patch_masks.FIXED_PLACEMENT


# ---------------------------------------------------------------- expert draws and terms

@torch.no_grad()
def sample_pairs(imp, x, rows, pls, z, e, cap_rows=1024):
    """Draws for (image row, placement) pairs. x [n,3,64,64]; rows, pls [P]; z [n,S,...], e [n,S,D].
    Returns samples [P,S,D] and truth [P,D] (device)."""
    S = z.shape[1]
    per = max(1, cap_rows // S)
    out, ys = [], []
    for s in range(0, len(rows), per):
        r, pl = rows[s:s + per], pls[s:s + per]
        xx = x[r.to(x.device)]
        om = patch_masks.observed_mask(pl).to(x.device)
        smp, _, _ = imp.sample_patch(patch_masks.sanitize(xx, om), om, pl, z[r].to(x.device), e[r].to(x.device))
        out.append(smp)
        ys.append(patches_of(xx, pl))
    return torch.cat(out), torch.cat(ys)


def paired_terms(s0, s1, y):
    """Fair terms when s0[s] and s1[s] share noise: the mixed pairwise term excludes s = t."""
    t = mixture_terms(s0, s1, y, fair=True)
    S = s0.shape[-2]
    cross = torch.cdist(s0, s1)
    t["B01"] = (cross.sum((-1, -2)) - cross.diagonal(dim1=-2, dim2=-1).sum(-1)) / (S * (S - 1))
    return t


@torch.no_grad()
def coefficient_table(experts, cache, idx, stream, S, device, batch=16, cap_rows=1024, fit=True,
                      fit_estimator="vstat", info=None):
    """p [n, 64, 3] float64 at all placements. fit=True: independent expert noise (extra 0 / 1);
    fit_estimator "vstat" (v1: plug-in terms, convex by construction but biased toward mixing at
    small S) or "fair" (v2: unbiased terms; the rare negative curvature estimates are clipped to 0
    and counted in info). fit=False: shared noise and fair paired terms (attack search)."""
    rows_all = []
    for s in range(0, len(idx), batch):
        ids = torch.as_tensor(np.asarray(idx[s:s + batch]))
        x = load_images(cache, ids.numpy(), device)
        n = len(ids)
        rows = torch.arange(n).repeat_interleave(K)
        pls = torch.arange(K).repeat(n)
        smp = []
        for j, imp in enumerate(experts):
            z, e = keyed_noise(stream, ids, S, extra=j if fit else 0)
            sj, y = sample_pairs(imp, x, rows, pls, z, e, cap_rows)
            smp.append(sj.cpu().double())
        y = y.cpu().double()
        if fit:
            t = mixture_terms(smp[0], smp[1], y, fair={"vstat": False, "fair": True}[fit_estimator])
        else:
            t = paired_terms(smp[0], smp[1], y)
        rows_all.append(quad_coeffs(t).reshape(n, K, 3))
    p = np.concatenate(rows_all)
    if fit:
        if fit_estimator == "vstat":
            assert p[..., 2].min() > -1e-9, "V-statistic mixture terms must be convex"
        if info is not None:
            info.update({"fit_estimator": fit_estimator, "n_negative_curvature": int((p[..., 2] < 0).sum()),
                         "n_entries": int(p[..., 2].size), "min_curvature": float(p[..., 2].min())})
        p[..., 2] = np.maximum(p[..., 2], 0.0)
    return p


# ---------------------------------------------------------------- objectives

def risks(p, w):
    """R_fixed, R_random, R_worst for weights w broadcastable to [n, 64] (numpy)."""
    q = qval(p, np.broadcast_to(w, p.shape[:2]))
    return float(q[:, FIX].mean()), float(q.mean()), float(q.max(1).mean())


def objective(p, w, lam):
    rf, rr, rw = risks(p, w)
    return rw if lam is None else (1 - lam) * 0.5 * (rf + rr) + lam * rw


def fine_constant_search(p, allowance, step=1e-4):
    """Scalar w minimizing training R_worst subject to both allowances (fine search, not certified).

    Candidates: the grid 0, step, ..., 1 plus the exact roots where R_fixed or R_random (quadratic
    in w) equals allowance x its B1 value."""
    pf, pr = p[:, FIX].mean(0), p.mean((0, 1))
    roots = []
    for q in (pf, pr):
        for z in np.roots([q[2], q[1], -(allowance - 1) * q[0]]):
            if np.isreal(z) and 0 <= float(np.real(z)) <= 1:
                roots.append(float(np.real(z)))
    ws = np.unique(np.r_[np.linspace(0, 1, int(round(1 / step)) + 1), roots])
    ok = (qval(pf, ws) <= allowance * pf[0] + 1e-12) & (qval(pr, ws) <= allowance * pr[0] + 1e-12)
    ws = ws[ok]
    worst = np.empty(len(ws))
    for s in range(0, len(ws), 64):
        wc = ws[s:s + 64]
        q = p[None, ..., 0] + p[None, ..., 1] * wc[:, None, None] + p[None, ..., 2] * wc[:, None, None] ** 2
        worst[s:s + 64] = q.max(2).mean(1)
    j = int(worst.argmin())
    return float(ws[j]), {"grid_step": step, "boundary_roots": roots, "n_feasible_candidates": int(len(ws)),
                          "train_worst": float(worst[j]), "label": "fine search, not a certified optimum"}


def _min_box_quadratic(agg):
    """Minimize a + b w + c w^2 over w in [0, 1] for each row of agg [m, 3] (c >= 0)."""
    a, b, c = agg[:, 0], agg[:, 1], agg[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(c > 0, np.clip(-b / (2 * c), 0, 1), (b < 0).astype(float))
    return w, a + b * w + c * w * w


def _lookup_parts(p, lam, nu):
    """Per-placement coefficients of everything except the worst-case term, and its constant."""
    pf, pk = p[:, FIX].mean(0), p.mean(0)
    extra = np.zeros((K, 3))
    if lam is None:
        extra[FIX] += nu[0] * pf
        extra += nu[1] * pk / K
        scale = 1.0
    else:
        extra[FIX] += (1 - lam) * 0.5 * pf
        extra += (1 - lam) * 0.5 * pk / K
        scale = lam
    return extra, scale


def _dual_bound(p, pi, lam, nu, const):
    """Weak-duality lower bound: for per-image placement weights pi [n, 64] on the simplex,
    min_w of the Lagrangian is separable into 64 one-dimensional box quadratics."""
    extra, scale = _lookup_parts(p, lam, nu)
    agg = scale * np.einsum("nk,nkj->kj", pi, p) / p.shape[0] + extra
    return float(_min_box_quadratic(agg)[1].sum() + const)


def _feasible_shrink(p, w, allowance, F0, R0):
    """Largest s in [0, 1] (bisection, 60 steps) with s * w meeting both training constraints; 1 if w does."""
    def feas(s):
        rf, rr, _ = risks(p, s * w)
        return rf <= allowance * F0 and rr <= allowance * R0
    if feas(1.0):
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if feas(mid) else (lo, mid)
    return lo


def _constrained_dual_fallback(p, allowance, w_start, nu_start, taus):
    """Fallback for a training-constrained lookup whose augmented-Lagrangian solve fails its certificate
    (Amendment 1, 2026-11-12). That happened on Stage 3 seed 3, the first case with binding training
    constraints: the penalty term's curvature jumps at the constraint boundary, where the solution sits,
    and the inner solves became inaccurate.

    Dual ascent on g(nu) = min_w L(w, nu), L = R_worst + nu0 (R_fixed - a F0) + nu1 (R_random - a R0),
    which is concave in nu >= 0 with supergradient (R_fixed - a F0, R_random - a R0) at the inner minimizer.
    Inner: the smooth Lagrangian (no penalty term) by the same smoothed L-BFGS-B continuation as the lambda
    candidates. Outer: L-BFGS-B on nu >= 0 with that supergradient, then a short Nelder-Mead polish.
    Returns every inner minimizer (upper-bound candidates after the feasibility shrink), the best dual
    bound found and its nu. Every nu >= 0 gives a valid lower bound (weak duality), so bounds may be pooled."""
    from scipy.optimize import minimize
    from scipy.special import logsumexp, softmax
    pf, pk = p[:, FIX].mean(0), p.mean(0)
    cF, cR = allowance * pf[0], allowance * pk[:, 0].mean()
    e_fix = np.zeros(K)
    e_fix[FIX] = 1.0

    def lagr(w, tau, nu):
        q = qval(p, w[None])
        sm = softmax(q / tau, 1)
        val = float((tau * logsumexp(q / tau, 1)).mean())
        grad = (sm * (p[..., 1] + 2 * p[..., 2] * w[None])).mean(0)
        rf, gf = qval(pf, w[FIX]), pf[1] + 2 * pf[2] * w[FIX]
        rr, gr = qval(pk, w).mean(), (pk[:, 1] + 2 * pk[:, 2] * w) / K
        return val + nu[0] * rf + nu[1] * rr, grad + nu[1] * gr + nu[0] * gf * e_fix

    def inner(nu, w0, ts):
        w = w0
        for tau in ts:
            w = minimize(lagr, w, args=(tau, nu), jac=True, method="L-BFGS-B", bounds=[(0, 1)] * K,
                         options={"maxiter": 2000, "ftol": 1e-15, "gtol": 1e-12}).x
        pi = softmax(qval(p, w[None]) / taus[-1], 1)
        rf, rr, _ = risks(p, w)
        return w, _dual_bound(p, pi, None, nu, -(nu[0] * cF + nu[1] * cR)), np.array([rf - cF, rr - cR])

    nu0 = np.maximum(np.asarray(nu_start, float), 0)
    state = {"w": inner(nu0, np.asarray(w_start, float), taus)[0]}  # one full continuation first
    best = {"lb": -np.inf, "nu": nu0.copy()}
    cands = []

    def f(x):
        nu = np.maximum(x, 0)
        w, lb, r = inner(nu, state["w"], taus[-3:])
        state["w"] = w
        cands.append(w)
        if lb > best["lb"]:
            best.update(lb=lb, nu=nu.copy())
        return -lb, -r

    r1 = minimize(f, nu0, jac=True, method="L-BFGS-B", bounds=[(0, None), (0, None)],
                  options={"maxiter": 100, "ftol": 1e-15, "gtol": 1e-12})
    nb = best["nu"].copy()
    minimize(lambda x: f(x)[0], nb, method="Nelder-Mead",
             options={"initial_simplex": np.array([nb, nb + [1e-4, 0], nb + [0, 1e-4]]),
                      "xatol": 1e-12, "fatol": 1e-14, "maxfev": 80})
    return cands, best["lb"], best["nu"], {"evaluations": len(cands), "outer_message": str(r1.message)}


def solve_placement_weights(p, lam=None, allowance=1.02, tol=1e-6, maxiter=60):
    """64 per-placement weights minimizing the penalized (lam) or training-constrained (lam=None)
    objective on training coefficients p [n, 64, 3] (c >= 0).

    Primal: the max over placements is smoothed, tau * logsumexp(q / tau), and minimized by L-BFGS-B
    over the box [0, 1]^64 with tau decreasing to ~1e-7 of the objective scale (continuation);
    constrained: method of multipliers on both constraints, then a shrink w -> s w (s <= 1, the
    largest meeting both training constraints exactly; s = 0 is B1). Certificate: with pi = softmax
    weights and the multipliers, the Lagrangian is separable over placements, so its exact minimum
    is a valid lower bound on the optimum. Convergence (relative gap <= tol, violation 0) is asserted."""
    from scipy.optimize import minimize
    from scipy.special import logsumexp, softmax
    n = p.shape[0]
    assert p[..., 2].min() >= 0, "nonconvex coefficients"
    pf, pk = p[:, FIX].mean(0), p.mean(0)
    F0, R0 = pf[0], pk[:, 0].mean()
    scale0 = float(np.abs(p[..., 0]).mean())

    def smooth(w, tau, lam, nu, rho):
        q = qval(p, w[None])
        g = p[..., 1] + 2 * p[..., 2] * w[None]
        sm = softmax(q / tau, 1)
        rw = float((tau * logsumexp(q / tau, 1)).mean())
        grad_w = (sm * g).mean(0)
        rf, gf = qval(pf, w[FIX]), pf[1] + 2 * pf[2] * w[FIX]
        rr, gr = qval(pk, w).mean(), (pk[:, 1] + 2 * pk[:, 2] * w) / K
        if lam is not None:
            val = (1 - lam) * 0.5 * (rf + rr) + lam * rw
            grad = lam * grad_w + (1 - lam) * 0.5 * gr
            grad[FIX] += (1 - lam) * 0.5 * gf
            return val, grad
        hf, hr = rf / (allowance * F0) - 1, rr / (allowance * R0) - 1
        val = rw + nu[0] * hf + nu[1] * hr + 0.5 * rho * (max(hf, 0) ** 2 + max(hr, 0) ** 2)
        grad = grad_w + (nu[1] + rho * max(hr, 0)) * gr / (allowance * R0)
        grad[FIX] += (nu[0] + rho * max(hf, 0)) * gf / (allowance * F0)
        return val, grad

    w = np.zeros(K)
    nu, rho, prev_viol = np.zeros(2), 100.0, np.inf
    history = []
    taus = scale0 * np.logspace(-1, -7, 13)
    outer = maxiter if lam is None else 1
    for o in range(outer):
        for tau in (taus if o == 0 else taus[-3:]):  # warm start after the first outer pass
            r = minimize(smooth, w, args=(tau, lam, nu, rho), jac=True, method="L-BFGS-B", bounds=[(0, 1)] * K,
                         options={"maxiter": 2000, "ftol": 1e-15, "gtol": 1e-12})
            w = r.x
        if lam is None:
            rf, rr, _ = risks(p, w)
            h = np.array([rf / (allowance * F0) - 1, rr / (allowance * R0) - 1])
            nu_new = np.maximum(0, nu + rho * h)
            change = float(np.abs(nu_new - nu).max())
            nu, viol_o = nu_new, float(max(h.max(), 0))
            history.append({"outer": o, "violation": viol_o, "nu": nu.tolist(), "rho": rho})
            if viol_o < 1e-10 and change < 1e-10 and o > 0:
                break
            if viol_o > 0.25 * prev_viol:
                rho = min(rho * 10, 1e10)
            prev_viol = viol_o
    shrink = 1.0
    if lam is None:
        def feas(s):
            rf, rr, _ = risks(p, s * w)
            return rf <= allowance * F0 and rr <= allowance * R0
        if not feas(1.0):
            lo, hi = 0.0, 1.0
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if feas(mid) else (lo, mid)
            shrink = lo
        w = shrink * w
    rf, rr, rw = risks(p, w)
    upper = rw if lam is None else (1 - lam) * 0.5 * (rf + rr) + lam * rw
    q = qval(p, w[None])
    pi = softmax(q / taus[-1], 1)
    if lam is None:
        # tighten the certificate: maximize the (concave) dual bound over the two multipliers
        def neg(v):
            v = np.maximum(v, 0)
            return -_dual_bound(p, pi, None, v, -(v[0] * allowance * F0 + v[1] * allowance * R0))
        r = minimize(neg, nu, method="Nelder-Mead", options={"xatol": 1e-12, "fatol": 1e-14, "maxiter": 4000})
        nu = np.maximum(r.x, 0) if -r.fun > -neg(nu) else nu
        lower = -neg(nu)
    else:
        lower = _dual_bound(p, pi, lam, nu, 0.0)
    gap = (upper - lower) / max(1.0, abs(upper))
    viol = 0.0 if lam is not None else max(0.0, rf / (allowance * F0) - 1, rr / (allowance * R0) - 1)
    solver_path, al_gap, fallback = "augmented_lagrangian", None, None
    if lam is None and not (gap <= tol and viol == 0.0):
        # Amendment 1: dual-ascent fallback; bounds from both methods are valid, so the best of each is kept
        solver_path, al_gap = "dual_fallback", float(gap)
        cands, lb2, nu2, fallback = _constrained_dual_fallback(p, allowance, w, nu, taus)
        for wc in cands:
            s = _feasible_shrink(p, wc, allowance, F0, R0)
            up = risks(p, s * wc)[2]
            if up < upper:
                w, upper, shrink = s * wc, up, s
        if lb2 > lower:
            lower, nu = lb2, np.asarray(nu2, float)
        rf, rr, rw = risks(p, w)
        gap = (upper - lower) / max(1.0, abs(upper))
        viol = max(0.0, rf / (allowance * F0) - 1, rr / (allowance * R0) - 1)
        fallback["augmented_lagrangian_gap"] = al_gap
    if not (gap <= tol and viol == 0.0):
        raise RuntimeError(f"lookup solver did not converge: gap {gap:.3g}, violation {viol:.3g}"
                           + (f" (augmented-Lagrangian gap {al_gap:.3g}, then dual fallback)" if al_gap is not None else ""))
    return w, {"lambda": lam, "allowance": allowance if lam is None else None, "lower_bound": lower,
               "upper_bound": float(upper), "rel_gap": float(gap), "train_violation": float(viol),
               "shrink": shrink, "multipliers": nu.tolist() if lam is None else None,
               "train_fixed": rf, "train_random": rr, "train_worst": rw,
               "train_fixed_ratio": rf / F0, "train_random_ratio": rr / R0, "converged": True,
               "solver": "smoothed L-BFGS-B with continuation; certified by separable Lagrangian dual bound",
               "solver_path": solver_path, "fallback": fallback, "history": history}


# ---------------------------------------------------------------- content-dependent gate

class ConvGate(nn.Module):
    """Small CNN: (sanitized image, mask) -> weight on B3 in (0, 1). Sanitizes its own input."""

    def __init__(self, width=32, hidden=64):
        super().__init__()
        w = width
        self.net = nn.Sequential(
            nn.Conv2d(4, w, 3, 2, 1), nn.ReLU(),           # 32
            nn.Conv2d(w, 2 * w, 3, 2, 1), nn.ReLU(),       # 16
            nn.Conv2d(2 * w, 2 * w, 3, 2, 1), nn.ReLU(),   # 8
            nn.Conv2d(2 * w, 2 * w, 3, 2, 1), nn.ReLU(),   # 4
            nn.Flatten(), nn.Linear(2 * w * 16, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x, observed, logits=False):
        inp = torch.cat([torch.where(observed, x, torch.zeros_like(x)), observed[:, :1].to(x.dtype)], 1)
        z = self.net(inp).squeeze(-1)
        return z if logits else torch.sigmoid(z)


def gate_all_placements(gate, x, chunk=4096, logits=False):
    """w [n, 64] (or the pre-sigmoid logits) for every placement of every image in x [n,3,64,64]."""
    n = x.shape[0]
    pls = torch.arange(K).repeat(n)
    rows = torch.arange(n).repeat_interleave(K)
    out = []
    for s in range(0, n * K, chunk):
        pl, r = pls[s:s + chunk], rows[s:s + chunk]
        out.append(gate(x[r.to(x.device)], patch_masks.observed_mask(pl).to(x.device), logits=logits))
    return torch.cat(out).reshape(n, K)


def imitation_loss(gate, x, init_w, space="prob", clip=0.0):
    """Initialization loss toward the lookup weights init_w [64].

    'prob' (v1, v2): MSE in weight space. With lookup weights exactly at 1 the minimizer is an infinite
    logit; Adam then drives the gate into float32 sigmoid saturation (w == 1.0 exactly, zero gradient),
    which killed three v2 content gates. 'logit' (v2b): MSE between the gate's logits and
    logit(clip(init_w, clip, 1 - clip)), a finite target, so imitation cannot saturate the gate."""
    t = torch.as_tensor(init_w, dtype=torch.float32, device=x.device)
    if space == "prob":
        return ((gate_all_placements(gate, x) - t[None]) ** 2).mean()
    if space == "logit":
        assert 0 < clip < 0.5
        tz = torch.logit(t.clamp(clip, 1 - clip))
        return ((gate_all_placements(gate, x, logits=True) - tz[None]) ** 2).mean()
    raise ValueError(space)


def saturated_fraction(w):
    """Share of gate outputs at exactly 0 or 1 (float32 sigmoid saturation: zero gradient)."""
    w = np.asarray(w, dtype=np.float32)
    return float(((w == 0.0) | (w == 1.0)).mean())


@torch.no_grad()
def gate_weights(gate, cache, idx, device, batch=64):
    gate.eval()
    out = [gate_all_placements(gate, load_images(cache, idx[s:s + batch], device)).cpu()
           for s in range(0, len(idx), batch)]
    return torch.cat(out).double().numpy()


def _torch_risks(pt, w):
    q = pt[..., 0] + pt[..., 1] * w + pt[..., 2] * w * w
    return q[:, FIX].mean(), q.mean(), q.max(1).values.mean()


def fit_content_gate(cache, fit_idx, p, lam, allowance, init_w, cfg, seed, device, log=None):
    """Train a ConvGate on training rows: imitate the matching lookup init_w [64], then minimize the
    same objective the lookup solved. Constrained (lam None): augmented Lagrangian with dual updates
    on full-data constraint values each epoch, then a training-feasibility shrink w -> s w (largest
    s in [0, 1] meeting both training constraints on all fitting rows; s = 0 is B1).

    holdout_frac > 0 (v2): train on the remaining fitting rows and keep the epoch (the end of the
    imitation phase included) with the best objective on the held-out fitting rows; constrained:
    lowest held-out worst among epochs meeting the held-out constraints, else the least violating.
    Validation data is never used. holdout_frac = 0 reproduces v1 (last epoch). Returns (gate, info)."""
    import copy
    gc = cfg["content_gate"]
    hfrac = gc.get("holdout_frac", 0.0)
    im_space, im_clip = gc.get("imitate_space", "prob"), gc.get("imitate_clip", 0.0)
    torch.manual_seed(cfg["streams"]["gate_init"] + seed)
    gate = ConvGate(gc["width"], gc["hidden"]).to(device)
    opt = torch.optim.Adam(gate.parameters(), lr=gc["lr"])
    x_all = load_images(cache, fit_idx, "cpu")
    n_all = len(fit_idx)
    if hfrac > 0:
        perm = torch.randperm(n_all, generator=torch.Generator().manual_seed(cfg["streams"]["gate_holdout"] + seed))
        n_ho = int(round(hfrac * n_all))
        ho, tr = perm[:n_ho].sort().values, perm[n_ho:].sort().values
    else:
        ho, tr = torch.arange(0), torch.arange(n_all)
    p_tr, p_ho = p[tr.numpy()], p[ho.numpy()]
    pt_tr = torch.as_tensor(p_tr, dtype=torch.float32)
    x_tr = x_all[tr]
    F0, R0 = float(p_tr[:, FIX, 0].mean()), float(p_tr[..., 0].mean())
    order_g = torch.Generator().manual_seed(cfg["streams"]["gate_order"] + seed)
    nu, rho = [0.0, 0.0], gc["rho"]
    n = len(tr)
    hist = []
    best = None  # (key, state, epoch label)

    def full_eval():
        gate.eval()
        with torch.no_grad():
            w = torch.cat([gate_all_placements(gate, x_all[s:s + 64].to(device)).cpu()
                           for s in range(0, n_all, 64)])
        gate.train()
        return w.double().numpy()

    def holdout_key(w_ho):
        if lam is not None:
            return (0.0, objective(p_ho, w_ho, lam))
        rf, rr, rw = risks(p_ho, w_ho)
        viol = max(0.0, rf / (allowance * p_ho[:, FIX, 0].mean()) - 1, rr / (allowance * p_ho[..., 0].mean()) - 1)
        return (viol, rw) if viol > 0 else (0.0, rw)

    for phase, epochs in (("imitate", gc["imitate_epochs"]), ("objective", gc["epochs"])):
        for ep in range(epochs):
            for blk in torch.randperm(n, generator=order_g).split(gc["batch_images"]):
                x = x_tr[blk].to(device)
                if phase == "imitate":
                    loss = imitation_loss(gate, x, init_w, im_space, im_clip)
                else:
                    w = gate_all_placements(gate, x)
                    rf, rr, rw = _torch_risks(pt_tr[blk].to(device), w)
                    if lam is None:
                        hf, hr = rf / (allowance * F0) - 1, rr / (allowance * R0) - 1
                        loss = (rw + nu[0] * hf + nu[1] * hr
                                + 0.5 * rho * (torch.relu(hf) ** 2 + torch.relu(hr) ** 2))
                    else:
                        loss = (1 - lam) * 0.5 * (rf + rr) + lam * rw
                opt.zero_grad()
                loss.backward()
                opt.step()
            w_all = full_eval()
            w_tr = w_all[tr.numpy()]
            rf, rr, rw = risks(p_tr, w_tr)
            row = {"phase": phase, "epoch": ep + 1, "train_fixed_ratio": rf / F0, "train_random_ratio": rr / R0,
                   "train_worst": rw, "train_objective": objective(p_tr, w_tr, lam),
                   "saturated_frac": saturated_fraction(w_all)}
            if phase == "objective" and lam is None:
                nu = [max(0.0, nu[0] + rho * (rf / (allowance * F0) - 1)),
                      max(0.0, nu[1] + rho * (rr / (allowance * R0) - 1))]
                row["nu"] = list(nu)
            if hfrac > 0 and (phase == "objective" or ep == epochs - 1):
                key = holdout_key(w_all[ho.numpy()])
                row["holdout_key"] = list(key)
                if best is None or key < best[0]:
                    best = (key, copy.deepcopy(gate.state_dict()), f"{phase}:{ep + 1}")
            hist.append(row)
            if log is not None:
                log(row)
    chosen = "last"
    if best is not None:
        gate.load_state_dict(best[1])
        chosen = best[2]
    wf = full_eval()
    F0a, R0a = float(p[:, FIX, 0].mean()), float(p[..., 0].mean())
    shrink = 1.0
    if lam is None:
        def feas(s):
            rf, rr, _ = risks(p, s * wf)
            return rf <= allowance * F0a + 1e-12 and rr <= allowance * R0a + 1e-12
        if not feas(1.0):
            lo, hi = 0.0, 1.0
            for _ in range(50):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if feas(mid) else (lo, mid)
            shrink = lo
    gate.shrink = shrink
    rf, rr, rw = risks(p, shrink * wf)
    return gate, {"lambda": lam, "allowance": allowance if lam is None else None, "shrink": shrink,
                  "holdout_frac": hfrac, "chosen_epoch": chosen, "imitate_space": im_space,
                  "imitate_clip": im_clip, "saturated_frac": saturated_fraction(wf),
                  "train_fixed_ratio": rf / F0a, "train_random_ratio": rr / R0a, "train_worst": rw,
                  "train_objective": objective(p, shrink * wf, lam), "history": hist}


# ---------------------------------------------------------------- deployed attack and diagnostics

def attack(p_search, w):
    """Worst placement per image against the DEPLOYED predictor: argmax_k of the mixture score
    with the gate's weight recomputed at every candidate placement k."""
    return qval(p_search, np.broadcast_to(w, p_search.shape[:2])).argmax(1)


def weight_variation(w):
    """Within- vs between-placement variation of a gate's weights w [n, 64]."""
    between = float(w.mean(0).var())
    within = float(w.var(0).mean())
    total = float(w.var())
    return {"between_placement_var": between, "within_placement_var": within, "total_var": total,
            "within_share": within / max(within + between, 1e-300),
            "mean_within_sd": float(w.std(0).mean()), "sd_of_placement_means": float(w.mean(0).std())}


# ---------------------------------------------------------------- scoring pass

@torch.no_grad()
def score_predictors(experts, cache, idx, predictors, placements, cfg, seed, device, rep=False):
    """Fresh-draw scores of every predictor at its own placements.

    predictors: name -> w [n, 64]; placements: (name, regime) -> [n] placement per image.
    Expert draws: score stream (shared noise, extra 0) at each needed (image, placement) pair, computed
    once and reused across predictors (common random numbers); mixture draws by independent
    Bernoulli coins keyed by (coin stream, image id, placement), also shared across predictors.
    Returns per-(name, regime) arrays: es (Bernoulli, fair), es_quadratic (exact in w from the same
    expert draws), rmse, pix_cov90, pix_width90, psnr, placement, weight; plus es_rep if rep."""
    st, S = cfg["streams"], cfg["s_score"]
    streams = [("", st["score"] + seed)] + ([("_rep", st["score_rep"] + seed)] if rep else [])
    out = {key: {} for key in placements}
    for s in range(0, len(idx), cfg["eval_batch"]):
        sl = slice(s, s + cfg["eval_batch"])
        ids = torch.as_tensor(np.asarray(idx[sl]))
        n = len(ids)
        x = load_images(cache, ids.numpy(), device)
        keys = np.unique(np.concatenate([np.arange(n) * K + placements[key][sl] for key in placements]))
        rows, pls = torch.as_tensor(keys // K), torch.as_tensor(keys % K)
        coins = torch.stack([torch.rand(S, generator=keyed_gen(st["mix_coin"] + seed, int(ids[r]), int(pl)))
                             for r, pl in zip(rows.tolist(), pls.tolist())]).to(device)
        for tag, stream in streams:
            z, e = keyed_noise(stream, ids, S)
            s0, y = sample_pairs(experts[0], x, rows, pls, z, e, cfg["cap_rows"])
            s1, _ = sample_pairs(experts[1], x, rows, pls, z, e, cfg["cap_rows"])
            terms = paired_terms(s0, s1, y) if tag == "" else None
            for (name, regime), pl_all in placements.items():
                pl = pl_all[sl]
                j = np.searchsorted(keys, np.arange(n) * K + pl)
                wv = torch.as_tensor(predictors[name][np.arange(s, s + n), pl], dtype=s0.dtype, device=device)
                draws = torch.where((coins[j] < wv[:, None])[..., None], s1[j], s0[j])
                es = energy_score_fair(draws, y[j]).cpu().double().numpy()
                d = out[(name, regime)]
                if tag == "":
                    pm = pixel_metrics(draws, y[j])
                    tj = {k: v[j] for k, v in terms.items()}
                    for k, v in (("es", es), ("es_quadratic", mixture_es(wv, tj).cpu().double().numpy()),
                                 ("rmse", pm["rmse"].cpu().numpy()), ("pix_cov90", pm["coverage"].cpu().numpy()),
                                 ("pix_width90", pm["width"].cpu().numpy()),
                                 ("psnr", psnr(pm["mean_completion"], y[j]).cpu().numpy()),
                                 ("placement", pl), ("weight", wv.cpu().double().numpy())):
                        d.setdefault(k, []).append(v)
                else:
                    d.setdefault("es_rep", []).append(es)
    return {key: {k: np.concatenate(v) for k, v in d.items()} for key, d in out.items()}


# ---------------------------------------------------------------- selection

def select(table, candidates, limit, ref="B1"):
    """Pre-declared rule: among candidates (in tie-break order) whose fixed AND random mean ES are
    <= limit x B1's on these rows, pick the lowest worst-case mean ES; if none, fall back to B1.
    table: name -> {"fixed": mean, "random": mean, "worst": mean}."""
    best, rows = None, []
    for name in candidates:
        rf = table[name]["fixed"] / table[ref]["fixed"]
        rr = table[name]["random"] / table[ref]["random"]
        ok = rf <= limit and rr <= limit
        rows.append({"candidate": name, "fixed_ratio": rf, "random_ratio": rr, "worst": table[name]["worst"],
                     "feasible": bool(ok)})
        if ok and (best is None or table[name]["worst"] < table[best]["worst"]):
            best = name
    return {"selected": best if best is not None else ref, "fallback": best is None, "limit": limit,
            "candidates": rows}
