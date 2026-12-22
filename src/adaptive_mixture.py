"""Probabilistic mixture of two frozen U-VAE experts, F_w = (1-w) F0 + w F1, and observable gates.

Scoring identity. With A_i = E|X_i - y| and B_ij = E|X_i - X_j'| (independent draws),
    CRPS(F_w, y) = (1-w) A0 + w A1 - 0.5 [(1-w)^2 B00 + w^2 B11 + 2 w (1-w) B01].
Given per-(row, context) terms, CRPS is an exact quadratic in w, so gates are trained and
attacked without further expert forward passes. Two finite-sample conventions:
  * "fair" (reported): B_ii from distinct pairs, sum_{s != t} / (S (S-1)); at w = 0 or 1 this
    equals src.scores.crps_fair of that expert's samples.
  * "empirical" (gate training): exact CRPS of the empirical distributions, B_ii = sum / S^2.
  B01 is always sum / (S0 S1) over independent draws of the two experts.

Inputs to experts and gates are sanitized by assignment (hidden cells -> 0) together with the
observed mask; the target and deleted values are never gate inputs. Random streams are keyed
per (stream, expert, dataset row id), so chunking cannot change draws and the two experts are
always drawn independently.
"""
import math

import torch
from torch import nn

from .masks import base_mask, candidate_masks
from .scores import knot_moments


def contexts(d, j):
    """[C, d] visible masks: index 0 benign, 1..d-1 one deletion each (candidate_masks order)."""
    return torch.cat([base_mask(d, j)[None], candidate_masks(d, j, 1)])


def sanitize(x, mask):
    return torch.where(mask, x, torch.zeros_like(x))


def _noise(stream_seed, expert, row_id, S, latent):
    g = torch.Generator().manual_seed(int(stream_seed) * 1_000_003 + expert * 100_003 + int(row_id))
    return torch.randn(S, latent, generator=g), torch.rand(S, generator=g)


def sorted_self_pair_sum(xs):
    """sum_{s,t} |x_s - x_t| for sorted xs along the last axis."""
    S = xs.shape[-1]
    i = torch.arange(1, S + 1, dtype=xs.dtype, device=xs.device)
    return 2 * ((2 * i - S - 1) * xs).sum(-1)


def cross_pair_sum(a_sorted, b_sorted):
    """sum_{s,t} |a_s - b_t| via searchsorted and prefix sums (no S0 x S1 array)."""
    pref = torch.cat([torch.zeros_like(b_sorted[..., :1]), b_sorted.cumsum(-1)], -1)
    S1 = b_sorted.shape[-1]
    k = torch.searchsorted(b_sorted.contiguous(), a_sorted.contiguous(), right=True)
    below = pref.gather(-1, k)
    total = pref[..., -1:]
    kf = k.to(a_sorted.dtype)
    return (a_sorted * kf - below + (total - below) - a_sorted * (S1 - kf)).sum(-1)


def crps_terms(s0, s1, y, fair=True):
    """A0, A1, B00, B11, B01 for samples s0 [..., S0], s1 [..., S1] (independent)."""
    a0, _ = s0.sort(-1)
    a1, _ = s1.sort(-1)
    S0, S1 = a0.shape[-1], a1.shape[-1]
    d0 = S0 * (S0 - 1) if fair else S0 * S0
    d1 = S1 * (S1 - 1) if fair else S1 * S1
    return {"A0": (a0 - y[..., None]).abs().mean(-1), "A1": (a1 - y[..., None]).abs().mean(-1),
            "B00": sorted_self_pair_sum(a0) / d0, "B11": sorted_self_pair_sum(a1) / d1,
            "B01": cross_pair_sum(a0, a1) / (S0 * S1)}


def mixture_crps(w, t):
    return ((1 - w) * t["A0"] + w * t["A1"]
            - 0.5 * ((1 - w) ** 2 * t["B00"] + w ** 2 * t["B11"] + 2 * w * (1 - w) * t["B01"]))


def mixture_moments(w, m0, m1, v0, v1):
    mu = (1 - w) * m0 + w * m1
    return mu, (1 - w) * v0 + w * v1 + w * (1 - w) * (m0 - m1) ** 2


class SampleQuantiles:
    """Mixture quantiles from the weighted empirical CDF of both experts' draws.

    Documented sampling approximation: each X0 draw has mass (1-w)/S0, each X1 draw w/S1.
    The quantile is the smallest pooled sample whose weighted CDF reaches q.
    """

    def __init__(self, s0, s1):
        pooled = torch.cat([s0, s1], -1)
        self.vals, order = pooled.sort(-1)
        self.is1 = order >= s0.shape[-1]
        self.S0, self.S1 = s0.shape[-1], s1.shape[-1]

    def cdf_weights(self, w):
        w = torch.as_tensor(w, dtype=self.vals.dtype)
        while w.dim() < self.vals.dim():
            w = w[..., None]
        return torch.where(self.is1, w / self.S1, (1 - w) / self.S0)

    def quantile(self, w, q):
        cw = self.cdf_weights(w).cumsum(-1)
        k = (cw < q - 1e-12).sum(-1, keepdim=True).clamp_max(self.vals.shape[-1] - 1)
        return self.vals.gather(-1, k)[..., 0]


@torch.no_grad()
def expert_cache(experts, x, row_ids, j, ctx, stream_seed, S, rows=8, keep_samples=False, cap=400_000):
    """Draw S predictive samples per (row, context, expert) from the conditional prior.

    x: [n, d] standardized full records (private; only sanitized values reach the experts).
    Returns samples [n, C, 2, S] (if keep_samples or always for terms) and exact z-mixture
    moments mean/var [n, C, 2].
    """
    n, d = x.shape
    C = ctx.shape[0]
    L = experts[0].cfg["latent_dim"]
    samples = torch.empty(n, C, 2, S)
    mean = torch.empty(n, C, 2)
    var = torch.empty(n, C, 2)
    rows = max(1, min(rows, cap // (C * S)))
    for s in range(0, n, rows):
        xb = x[s:s + rows]
        r = xb.shape[0]
        M = ctx[None].expand(r, C, d).reshape(r * C, d)
        vals = sanitize(xb[:, None].expand(r, C, d).reshape(r * C, d), M)
        for e, imp in enumerate(experts):
            zs, als = zip(*[_noise(stream_seed, e, rid, S, L) for rid in row_ids[s:s + r]])
            Z = torch.stack(zs)[:, None].expand(r, C, S, L).reshape(r * C, S, L)
            A = torch.stack(als)[:, None].expand(r, C, S).reshape(r * C, S)
            knots, smp = imp.predict_target(vals, M, j, Z, A)
            m, v = knot_moments(knots, imp.delta)
            samples[s:s + r, :, e] = smp.reshape(r, C, S)
            mean[s:s + r, :, e] = m.reshape(r, C)
            var[s:s + r, :, e] = v.reshape(r, C)
    return {"samples": samples, "mean": mean, "var": var}


def terms_from_cache(cache, y, fair=True):
    s = cache["samples"]
    return crps_terms(s[:, :, 0], s[:, :, 1], y[:, None].expand(-1, s.shape[1]), fair)


# ------------------------------------------------------------------ gates

class GMask(nn.Module):
    """One weight per deletion pattern (index 0 benign) -- depends on the mask only."""

    def __init__(self, n_ctx, w_init):
        super().__init__()
        self.logit = nn.Parameter(torch.full((n_ctx,), math.log(w_init / (1 - w_init))))

    def forward(self, feats, ctx_index):
        return torch.sigmoid(self.logit[ctx_index])


class GContext(nn.Module):
    """One 32-unit hidden layer, sigmoid output; starts exactly at the constant w_init."""

    def __init__(self, n_in, w_init, hidden=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        with torch.no_grad():
            self.net[-1].weight.zero_()
            self.net[-1].bias.fill_(math.log(w_init / (1 - w_init)))

    def forward(self, feats, ctx_index):
        return torch.sigmoid(self.net(feats)[..., 0])


def gate_features(x, ctx, feat_mean, feat_var):
    """[n, C, 2d + 4]: sanitized values, mask, both experts' means and log SDs.

    feat_mean/var come from the dedicated gate-feature stream and are frozen per input.
    """
    n, d = x.shape
    C = ctx.shape[0]
    M = ctx[None].expand(n, C, d)
    vals = sanitize(x[:, None].expand(n, C, d), M)
    return torch.cat([vals, M.float(), feat_mean, 0.5 * feat_var.clamp_min(1e-12).log()], -1)


# ------------------------------------------------------------------ evaluation

def evaluate_weights(w_sel, w_score, sel, score, sel_mom, score_mom, y, tau):
    """Benign / uniform / adaptive attacks for weights over contexts.

    w_sel, w_score: [n, C] weights used with the selection and the scoring stream (identical
    for deployable predictors; they differ only for the target-informed diagnostic).
    sel/score: CRPS terms [n, C]; *_mom: (mean [n,C,2], var [n,C,2]).
    Attacks enumerate contexts 1..C-1 on the SELECTION stream; the selected deletion is scored
    on the independent SCORING stream.
    """
    n = y.shape[0]
    rid = torch.arange(n)
    crps_sel = mixture_crps(w_sel, sel)
    crps_sc = mixture_crps(w_score, score)
    mu_s, v_s = mixture_moments(w_sel, sel_mom[0][..., 0], sel_mom[0][..., 1], sel_mom[1][..., 0], sel_mom[1][..., 1])
    err = (mu_s - y[:, None]) ** 2
    obj = {"score": crps_sel, "error": err, "conf": err / (v_s + tau ** 2)}
    out = {"benign": crps_sc[:, 0], "uniform": crps_sc[:, 1:].mean(1), "crps_all": crps_sc}
    for name, o in obj.items():
        k = o[:, 1:].argmax(1) + 1
        out[f"attack_{name}"] = crps_sc[rid, k]
        out[f"ctx_{name}"] = k
    out["worst"] = out["attack_score"]
    out["attack_mean"] = (out["attack_score"] + out["attack_error"] + out["attack_conf"]) / 3
    return out


def interval_stats(w, quant, y, ctx_index=None, alpha=0.1):
    """Coverage, width and interval score of the mixture's central 90% interval."""
    lo = quant.quantile(w, alpha / 2)
    hi = quant.quantile(w, 1 - alpha / 2)
    yy = y[:, None].expand_as(lo)
    if ctx_index is not None:
        rid = torch.arange(len(y))
        lo, hi, yy = lo[rid, ctx_index], hi[rid, ctx_index], yy[rid, ctx_index]
    cov = ((yy >= lo) & (yy <= hi)).float()
    isc = (hi - lo) + (2 / alpha) * (lo - yy).clamp_min(0) + (2 / alpha) * (yy - hi).clamp_min(0)
    return cov, hi - lo, isc
