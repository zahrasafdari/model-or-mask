"""Proper scores and predictive summaries.

Conventions (all tensors are torch, last axis = predictive draws):
* crps_fair: the fair (unbiased) sample estimator
      (1/S) sum_s |x_s - y| - 1/(2 S (S-1)) sum_{s != t} |x_s - x_t|,   S >= 2.
  It is unbiased for CRPS(F, y) = E|X-y| - 0.5 E|X-X'|; its sampling variance is
  O(1/S), so per-record values are noisy for small S while means over records are not
  biased. This is the ONLY CRPS used for learned-model metrics in every arm.
* crps_gaussian / crps_gauss_mixture: closed forms, used for the exact oracle and
  for tests.
* Knot utilities: a U-VAE decoder draw z defines a linear-spline quantile function
  with knot values K_k = Q(delta_k). Given S latent draws we get an S-component
  mixture of such distributions; its mean/variance/CDF are computed exactly (no
  additional quantile-level sampling noise).
"""
import math

import torch


def crps_fair(samples, y):
    s = samples.shape[-1]
    if s < 2:
        raise ValueError("fair CRPS needs at least two samples")
    first = (samples - y[..., None]).abs().mean(-1)
    xs, _ = samples.sort(-1)
    i = torch.arange(1, s + 1, dtype=samples.dtype, device=samples.device)
    # sum_{s != t} |x_s - x_t| = 2 * sum_i (2i - S - 1) x_(i)
    pair_sum = 2 * ((2 * i - s - 1) * xs).sum(-1)
    return first - pair_sum / (2 * s * (s - 1))


def _abs_normal_mean(a, s):
    """E|N(a, s^2)|."""
    z = a / s
    return s * math.sqrt(2 / math.pi) * torch.exp(-0.5 * z * z) + a * torch.erf(z / math.sqrt(2))


def crps_gaussian(mu, sd, y):
    z = (y - mu) / sd
    pdf = torch.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
    cdf = 0.5 * (1 + torch.erf(z / math.sqrt(2)))
    return sd * (z * (2 * cdf - 1) + 2 * pdf - 1 / math.sqrt(math.pi))


def crps_gauss_mixture(mu, sd, y):
    """Exact CRPS of an equally weighted Gaussian mixture along the last axis."""
    first = _abs_normal_mean(mu - y[..., None], sd).mean(-1)
    a = mu[..., :, None] - mu[..., None, :]
    s = (sd[..., :, None] ** 2 + sd[..., None, :] ** 2).sqrt()
    return first - 0.5 * _abs_normal_mean(a, s).mean((-1, -2))


def interval_score(lower, upper, y, alpha=0.1):
    return ((upper - lower) + (2 / alpha) * (lower - y).clamp_min(0)
            + (2 / alpha) * (y - upper).clamp_min(0))


# ---------- linear-spline quantile mixtures ----------

def knot_moments(knots, delta):
    """Exact mean and variance of the equal-weight mixture over axis -2.

    knots: [..., S, L+1] values Q(delta_k); delta: [L+1] increasing in [0, 1].
    Within a segment Q is linear in alpha, so E[X] and E[X^2] integrate exactly.
    """
    w = (delta[1:] - delta[:-1]).clamp_min(0)
    a, b = knots[..., :-1], knots[..., 1:]
    m1 = (w * (a + b) / 2).sum(-1)
    m2 = (w * (a * a + a * b + b * b) / 3).sum(-1)
    mean = m1.mean(-1)
    var = (m2.mean(-1) - mean ** 2).clamp_min(0)
    return mean, var


def knot_cdf(y, knots, delta):
    """Mixture CDF at y[...] given knots [..., S, L+1]; flat segments are point masses."""
    w = (delta[1:] - delta[:-1]).clamp_min(0)
    a, b = knots[..., :-1], knots[..., 1:]
    yy = y[..., None, None]
    width = b - a
    frac = torch.where(width > 0, ((yy - a) / width.clamp_min(1e-30)).clamp(0, 1),
                       (yy >= a).to(knots.dtype))
    return (w * frac).sum(-1).mean(-1)


def knot_quantile(q, knots, delta, iters=50):
    """Mixture quantile inf{y: F(y) >= q} by bisection."""
    lo = knots[..., 0].min(-1).values - 1e-6
    hi = knots[..., -1].max(-1).values + 1e-6
    for _ in range(iters):
        mid = (lo + hi) / 2
        below = knot_cdf(mid, knots, delta) < q
        lo = torch.where(below, mid, lo)
        hi = torch.where(below, hi, mid)
    return hi
