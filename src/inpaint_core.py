"""Shared pieces of the inpainting experiment: data access, keyed noise, placement scoring.

Keyed randomness: every draw is generated from torch.Generator seeded by
(stream, image id[, extra]), so it is identical across arms, batchings and chunkings.
Placement scoring (mining and attack search) runs in eval mode under no_grad, with
common random numbers: the same latent and pixel noise for every candidate placement of an image.
"""
import numpy as np
import torch

from . import image_data, patch_masks
from .energy_scores import energy_score_fair

D = patch_masks.HIDDEN_DIMS
SQRT_D = D ** 0.5
LATENT = 256


def keyed_gen(stream, key, extra=0):
    return torch.Generator().manual_seed(int(stream) * 1_000_003 + int(key) * 101 + int(extra))


def keyed_noise(stream, ids, S, extra=0):
    """Latent noise [n, S, 256, 1, 1] and pixel noise [n, S, 192], keyed per image id."""
    zs, es = [], []
    for i in torch.as_tensor(ids).tolist():
        g = keyed_gen(stream, i, extra)
        zs.append(torch.randn(S, LATENT, 1, 1, generator=g))
        es.append(torch.randn(S, D, generator=g))
    return torch.stack(zs), torch.stack(es)


def load_images(cache, idx, device):
    """uint8 cache rows -> float [n, 3, 64, 64] in [-1, 1] on device."""
    idx = np.asarray(idx)
    order = np.argsort(idx)
    x = image_data.to_tensor(cache[idx[order]])
    inv = torch.empty(len(idx), dtype=torch.long)
    inv[torch.as_tensor(order)] = torch.arange(len(idx))
    return x[inv].contiguous().to(device)  # upstream GaussianLoss uses .view(), which needs contiguity


def patches_of(x, placements):
    """[n, 3, 64, 64], placements [n] -> true hidden contents [n, 192] (private; scoring only)."""
    idx = patch_masks.flat_index(placements).to(x.device)
    return x.reshape(x.shape[0], -1).gather(1, idx)


@torch.no_grad()
def placement_stats(imp, x, placements, z, e, tau=0.1, cap_rows=1024):
    """Score K candidate placements per image with CRN draws (eval mode).

    x [n,3,64,64] (full images; hidden contents are sanitized away before the model and used
    only as scored targets); placements [n, K]; z [n,S,256,1,1]; e [n,S,192].
    Returns es [n,K] (fair energy score), err [n,K] (||mean completion - truth||^2),
    tvar [n,K] (trace of the predictive covariance), conf [n,K] = err / (tvar + D tau^2) (diagnostic).
    """
    n, K = placements.shape
    S = z.shape[1]
    out = {k: torch.empty(n, K) for k in ("es", "err", "tvar")}
    rows_per = max(1, cap_rows // (K * S)) if K * S <= cap_rows else 1
    for s in range(0, n, rows_per):
        xb, pb = x[s:s + rows_per], placements[s:s + rows_per]
        r = xb.shape[0]
        # chunk over candidates too, so r * k * S stays below cap_rows
        kstep = max(1, min(K, cap_rows // max(1, r * S)))
        for k0 in range(0, K, kstep):
            pk = pb[:, k0:k0 + kstep]
            kk = pk.shape[1]
            xx = xb.repeat_interleave(kk, 0)
            pl = pk.reshape(-1)
            om = patch_masks.observed_mask(pl).to(x.device)
            zz = z[s:s + r].to(x.device).repeat_interleave(kk, 0)
            ee = e[s:s + r].to(x.device).repeat_interleave(kk, 0)
            samples, mu, _ = imp.sample_patch(patch_masks.sanitize(xx, om), om, pl, zz, ee)
            y = patches_of(xx, pl)
            mean = samples.mean(1)
            out["es"][s:s + r, k0:k0 + kk] = energy_score_fair(samples, y).reshape(r, kk).cpu()
            out["err"][s:s + r, k0:k0 + kk] = ((mean - y) ** 2).sum(-1).reshape(r, kk).cpu()
            out["tvar"][s:s + r, k0:k0 + kk] = samples.var(1).sum(-1).reshape(r, kk).cpu()
    out["conf"] = out["err"] / (out["tvar"] + D * tau ** 2)
    return out
