"""Energy score (multivariate CRPS) for patch inpainting, mixtures, and secondary metrics.

ES(F, y) = E||X - y|| - 0.5 E||X - X'||, norms over the D hidden dimensions (D = 192 for one
8x8x3 patch). Fair (unbiased) estimator from S >= 2 iid draws:
    (1/S) sum_s ||x_s - y|| - 1/(2 S (S-1)) sum_{s != t} ||x_s - x_t||.
Unlike 1-D CRPS there is no sorting shortcut: the pairwise term needs the S x S distance matrix,
O(S^2 D) per image and placement. In D = 1 ES equals CRPS.

Mixtures F_w = (1 - w) F0 + w F1 (repository convention: w is the weight on expert F1 = B3).
* Exact in w given independent expert draws: with A_i = E||X_i - y|| and B_ij = E||X_i - X_j'||,
    ES(F_w) = (1-w) A0 + w A1 - 0.5 [(1-w)^2 B00 + w^2 B11 + 2 w (1-w) B01],
  a convex quadratic in w (mixture_terms / mixture_es), used for gate fitting and attacks.
* Sampling: each mixture draw picks its expert by an independent Bernoulli(w) coin
  (bernoulli_mixture_draws). A fixed round(w S) / remainder split is NOT iid from the mixture and
  biases the fair estimator's pairwise term (stratified_mixture_draws exists only for that test).
"""
import torch


def _pair_sum(a, b=None):
    """Sum over all pairs of ||a_s - b_t||; with b None, sum over s != t within a. a: [..., S, D]."""
    if b is None:
        d = torch.cdist(a, a)  # diagonal is exactly 0
        return d.sum((-1, -2))
    return torch.cdist(a, b).sum((-1, -2))


def energy_score_fair(samples, y):
    S = samples.shape[-2]
    if S < 2:
        raise ValueError("fair energy score needs at least two draws")
    first = (samples - y[..., None, :]).norm(dim=-1).mean(-1)
    return first - _pair_sum(samples) / (2 * S * (S - 1))


def mixture_terms(s0, s1, y, fair=True):
    """A0, A1, B00, B11, B01 for independent expert draws s0 [..., S0, D], s1 [..., S1, D]."""
    S0, S1 = s0.shape[-2], s1.shape[-2]
    d0 = S0 * (S0 - 1) if fair else S0 * S0
    d1 = S1 * (S1 - 1) if fair else S1 * S1
    return {"A0": (s0 - y[..., None, :]).norm(dim=-1).mean(-1), "A1": (s1 - y[..., None, :]).norm(dim=-1).mean(-1),
            "B00": _pair_sum(s0) / d0, "B11": _pair_sum(s1) / d1, "B01": _pair_sum(s0, s1) / (S0 * S1)}


def mixture_es(w, t):
    return ((1 - w) * t["A0"] + w * t["A1"]
            - 0.5 * ((1 - w) ** 2 * t["B00"] + w ** 2 * t["B11"] + 2 * w * (1 - w) * t["B01"]))


def bernoulli_mixture_draws(s0, s1, w, generator):
    """iid mixture draws: draw s uses s1[s] with prob w, else s0[s]; s0, s1 independent [..., S, D]."""
    w = torch.as_tensor(w, dtype=s0.dtype).expand(s0.shape[:-2])
    coin = torch.rand(s0.shape[:-1], generator=generator) < w[..., None]
    return torch.where(coin[..., None], s1, s0)


def stratified_mixture_draws(s0, s1, w):
    """NOT iid: exactly round(w S) draws from s1, the rest from s0 (kept only to test its bias)."""
    S = s0.shape[-2]
    k = int(round(float(w) * S))
    return torch.cat([s1[..., :k, :], s0[..., k:, :]], -2)


# ---------------------------------------------------------------- secondary metrics

def pixel_metrics(samples, y, level=0.9):
    """Per-pixel RMSE of the mean completion, marginal coverage and width of central intervals.

    samples [n, S, D], y [n, D]. Quantiles are empirical per pixel (S draws).
    """
    mean = samples.mean(-2)
    lo = torch.quantile(samples, (1 - level) / 2, dim=-2)
    hi = torch.quantile(samples, (1 + level) / 2, dim=-2)
    return {"rmse": ((mean - y) ** 2).mean(-1).sqrt(), "coverage": ((y >= lo) & (y <= hi)).float().mean(-1),
            "width": (hi - lo).mean(-1), "mean_completion": mean}


def psnr(mean_completion, y, data_range=2.0):
    """PSNR of the mean completion on the hidden patch; [-1, 1] pixel scale -> range 2."""
    mse = ((mean_completion - y) ** 2).mean(-1).clamp_min(1e-12)
    return 10 * torch.log10(data_range ** 2 / mse)
