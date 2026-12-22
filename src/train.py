"""Warm-up (upstream objective) and paired fine-tuning arms.

Arms (all fine-tuned from the same warm-up checkpoint+optimizer state, same batches,
same update count, same global RNG stream for the upstream base loss):
  B0   : upstream objective only.
  B0S  : base + lambda * prior-predictive score, never any extra deletion (ablation).
  B1   : base + score, extra deletion chosen uniformly at random.
  B2   : base + score, extra deletion mined by J_error.
  B3   : base + score, extra deletion mined by J_score (CRPS).
  P    : base + score, extra deletion mined by J_conf (candidate method).
In every score arm, each row independently gets the benign context O (prob 0.5) or
O minus A (prob 0.5); one mixed batch, one forward, one optimizer step.
"""
import json
import time

import numpy as np
import torch

from .attacks import model_attack, model_candidate_stats, objective, peak_rss_mb
from .evaluate import model_summary
from .masks import assert_legal, base_mask, candidate_masks

ARMS = ("B0", "B0S", "B1", "B2", "B3", "P")
MINED = {"B2": "error", "B3": "score", "P": "conf"}


@torch.no_grad()
def validate(imp, val_x, j, cands, seed, n_draws=64, search_draws=16):
    """Diagnostic only: benign and attacked validation CRPS (never used for selection)."""
    n, d = val_x.shape
    out = {}
    base = base_mask(d, j).expand(n, d)
    g = torch.Generator().manual_seed(700 + seed)
    out["val_crps_none"] = float(model_summary(imp, val_x, base, j, n_draws, g)["crps"].mean())
    for name in ("score", "conf"):
        masks, _, _ = model_attack(imp, val_x, cands, j, name, search_draws,
                                   torch.Generator().manual_seed(800 + seed))
        g = torch.Generator().manual_seed(700 + seed)
        out[f"val_crps_{name}"] = float(model_summary(imp, val_x, masks, j, n_draws, g)["crps"].mean())
    return out


def warmup(imp, train_x, val_x, j, cfg, seed, log):
    """Upstream training procedure: no shuffling, upstream batch size and epochs."""
    torch.manual_seed(seed)
    cands = candidate_masks(train_x.shape[1], j, cfg["budget"])
    bs = imp.cfg["batch_size"]
    t0 = time.perf_counter()
    for epoch in range(1, cfg["warmup_epochs"] + 1):
        losses = []
        for xb in train_x.split(bs):
            loss, logs = imp.base_loss(xb.to(imp.device))
            imp.optimizer.zero_grad()
            loss.backward()
            imp.optimizer.step()
            losses.append(float(loss.detach()))
        if epoch % cfg["val_every_warmup"] == 0 or epoch == cfg["warmup_epochs"]:
            rec = {"phase": "warmup", "epoch": epoch, "loss": float(np.mean(losses)), **logs,
                   **validate(imp, val_x, j, cands, seed), "seconds": time.perf_counter() - t0}
            log.write(json.dumps(rec) + "\n"); log.flush()
    return time.perf_counter() - t0


def finetune(imp, arm, train_x, val_x, j, cfg, seed, log):
    assert arm in ARMS
    n, d = train_x.shape
    L = imp.cfg["latent_dim"]
    cands = candidate_masks(d, j, cfg["budget"])
    K = cands.shape[0]
    base = base_mask(d, j)
    torch.manual_seed(seed + 1000)  # identical upstream base-loss stream in every arm
    g = {k: torch.Generator().manual_seed(seed * 100 + i) for i, k in
         enumerate(("order", "split", "random", "mine", "noise"))}
    bs, s_mine, s_train = cfg["ft_batch_size"], cfg["mine_draws"], cfg["train_draws"]
    t0 = time.perf_counter()
    mine_seconds = 0.0
    updates = 0
    removal_counts = torch.zeros(d, dtype=torch.long)
    for epoch in range(1, cfg["ft_epochs"] + 1):
        sums = {"loss": 0.0, "base": 0.0, "robust": 0.0}
        nb = 0
        for block in torch.randperm(n, generator=g["order"]).split(bs):
            xb = train_x[block].to(imp.device)
            r = xb.shape[0]
            # Every arm consumes the same random streams, used or not.
            delete = torch.rand(r, generator=g["split"]) < 0.5
            rnd_idx = torch.randint(K, (r,), generator=g["random"])
            mine_noise = (torch.randn(r, s_mine, L, generator=g["mine"]),
                          torch.rand(r, s_mine, generator=g["mine"]))
            zn = torch.randn(r, s_train, L, generator=g["noise"]).to(imp.device)
            al = torch.rand(r, s_train, generator=g["noise"]).to(imp.device)

            base_loss, _ = imp.base_loss(xb)
            robust = torch.zeros((), device=imp.device)
            if arm != "B0":
                if arm == "B0S":
                    chosen = base.expand(r, d)
                elif arm == "B1":
                    chosen = cands[rnd_idx]
                else:
                    tm = time.perf_counter()
                    m, v, c = model_candidate_stats(imp, xb.cpu(), cands, j, s_mine, noise=mine_noise)
                    chosen = cands[objective(MINED[arm], m, v, c, xb.cpu()[:, j, None], cfg["tau"]).argmax(1)]
                    mine_seconds += time.perf_counter() - tm
                if arm != "B0S":
                    assert_legal(chosen, d, j, cfg["budget"])
                ctx = torch.where(delete[:, None], chosen, base.expand(r, d)).detach().to(imp.device)
                removal_counts += (~ctx).sum(0).cpu()
                robust = cfg["lambda"] * imp.prior_score_loss(xb, ctx, j, zn, al)
            loss = base_loss + robust
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss in {arm} epoch {epoch}")
            imp.optimizer.zero_grad()
            loss.backward()
            imp.optimizer.step()
            updates += 1
            nb += 1
            sums["loss"] += float(loss.detach()); sums["base"] += float(base_loss.detach()); sums["robust"] += float(robust.detach())
        if epoch % cfg["val_every_ft"] == 0 or epoch == cfg["ft_epochs"]:
            rec = {"phase": "finetune", "arm": arm, "epoch": epoch, "updates": updates,
                   **{k: v / nb for k, v in sums.items()}, **validate(imp, val_x, j, cands, seed),
                   "seconds": time.perf_counter() - t0}
            log.write(json.dumps(rec) + "\n"); log.flush()
    removal_counts[j] = 0
    return {"train_seconds": time.perf_counter() - t0, "mine_seconds": mine_seconds,
            "updates": updates, "train_removal_counts": removal_counts.tolist(),
            "peak_rss_mb": peak_rss_mb()}
