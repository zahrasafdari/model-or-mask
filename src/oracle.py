"""Exact conditional predictive for the synthetic Gaussian diagnostic.

y = sum_k a_k c_k + eps, c ~ N(0, I), eps ~ N(0, s^2). Given visible context set C,
y | x_C ~ N(sum_{k in C} a_k c_k, s^2 + sum_{k not in C} a_k^2). Returned in the
train-standardized target units used for all learned-model metrics.
"""
import torch

from .data import SYNTH_COEF, SYNTH_NOISE_SD


def predict(raw_x, masks, center, scale, target):
    """raw_x [n, d] original units; masks [n, d] or [n, K, d]. Returns (mu, sd) standardized."""
    coef = torch.zeros(raw_x.shape[-1], dtype=torch.float64)
    ctx = [j for j in range(raw_x.shape[-1]) if j != target]
    coef[ctx] = torch.tensor(SYNTH_COEF, dtype=torch.float64)
    x = torch.as_tensor(raw_x, dtype=torch.float64)
    m = masks.to(torch.float64)
    if m.dim() == 3:
        x = x[:, None, :]
    mean = (x * m * coef).sum(-1)
    var = SYNTH_NOISE_SD ** 2 + ((1 - m) * coef ** 2).sum(-1)
    return ((mean - center[target]) / scale[target]).float(), (var.sqrt() / scale[target]).float()
