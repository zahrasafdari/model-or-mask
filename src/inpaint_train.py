"""Warm-up and paired fine-tuning arms for single-patch inpainting with VAEAC.

Arms (all start from the same warm-up checkpoint AND optimizer state, see the same batches, the
same number of updates and the same random streams, whether they use them or not):
  W  : warm-up, upstream objective only, uniform random training patch.
  B0 : upstream objective only (fine-tuning-length control).
  B1 : base + lambda * ES(prior-predictive) on a uniformly random placement.
  B2 : base + robust term on the placement maximizing J_error among n_cand mined candidates.
  B3 : base + robust term on the placement maximizing J_score (energy score) among n_cand candidates.
Robust term scale (fixed a priori): lambda * ES / sqrt(D), D = 192, so that it is of the same
order as upstream's per-image loss (-VLB / 64^2). Mining runs in eval mode under no_grad with
common random numbers; the selected placement is detached and the robust term then uses fresh noise.
"""
import json
import time

import torch

from . import patch_masks
from .inpaint_core import SQRT_D, keyed_noise, load_images, patches_of, placement_stats

ARMS = ("B0", "B1", "B2", "B3")
MINED = {"B2": "err", "B3": "es"}


def _streams(seed, offset):
    return {k: torch.Generator().manual_seed(seed * 1000 + offset + i)
            for i, k in enumerate(("order", "base_mask", "robust_random", "cand"))}


def train(imp, cache, train_idx, cfg, seed, arm, log, epochs, stream_offset):
    """One training phase. arm 'W' (warm-up) or one of ARMS. Returns timing/cost info."""
    dev = imp.device
    n = len(train_idx)
    bs = cfg["batch_size"]
    g = _streams(seed, stream_offset)
    torch.manual_seed(seed * 1000 + stream_offset + 999)  # upstream base loss uses the global RNG
    step, t0, mine_s = 0, time.perf_counter(), 0.0
    removal = torch.zeros(patch_masks.N_PLACEMENTS, dtype=torch.long)
    for epoch in range(1, epochs + 1):
        sums, nb = {"loss": 0.0, "vlb": 0.0, "robust": 0.0}, 0
        for block in torch.randperm(n, generator=g["order"]).split(bs):
            if len(block) < bs:  # fixed batch size: drop the ragged tail (same for every arm)
                continue
            ids = torch.as_tensor(train_idx)[block]
            x = load_images(cache, ids.numpy(), dev)
            # every arm draws every stream
            base_p = torch.randint(patch_masks.N_PLACEMENTS, (bs,), generator=g["base_mask"])
            rand_p = torch.randint(patch_masks.N_PLACEMENTS, (bs,), generator=g["robust_random"])
            cand = torch.stack([torch.randperm(patch_masks.N_PLACEMENTS, generator=g["cand"])[:cfg["n_cand"]]
                                for _ in range(bs)])
            zm, em = keyed_noise(cfg["streams"]["mine"] + seed, ids, cfg["s_mine"], extra=stream_offset * 100_000 + step)
            zt, et = keyed_noise(cfg["streams"]["train_noise"] + seed, ids, cfg["s_train"], extra=stream_offset * 100_000 + step)
            loss, vlb = imp.base_loss(x, (~patch_masks.observed_mask(base_p)).float().to(dev))
            robust = torch.zeros((), device=dev)
            if arm in ("B1", "B2", "B3"):
                if arm == "B1":
                    place = rand_p
                else:
                    tm = time.perf_counter()
                    st = placement_stats(imp, x, cand, zm, em, cap_rows=cfg["cap_rows"])
                    place = cand[torch.arange(bs), st[MINED[arm]].argmax(1)]
                    mine_s += time.perf_counter() - tm
                place = place.detach()
                om = patch_masks.observed_mask(place).to(dev)
                removal += torch.bincount(place, minlength=patch_masks.N_PLACEMENTS)
                es = imp.predictive_es_loss(patch_masks.sanitize(x, om), om, place, patches_of(x, place),
                                            zt.to(dev), et.to(dev))
                robust = cfg["lambda"] * es / SQRT_D
            total = loss + robust
            if not torch.isfinite(total):
                raise FloatingPointError(f"non-finite loss: arm {arm} epoch {epoch} step {step}")
            imp.optimizer.zero_grad()
            total.backward()
            imp.optimizer.step()
            step += 1
            nb += 1
            sums["loss"] += float(total.detach()); sums["vlb"] += vlb; sums["robust"] += float(robust.detach())
        log.write(json.dumps({"arm": arm, "epoch": epoch, "steps": step, **{k: v / max(nb, 1) for k, v in sums.items()},
                              "seconds": time.perf_counter() - t0}) + "\n")
        log.flush()
    return {"arm": arm, "steps": step, "train_seconds": time.perf_counter() - t0, "mine_seconds": mine_s,
            "placement_counts": removal.tolist()}
