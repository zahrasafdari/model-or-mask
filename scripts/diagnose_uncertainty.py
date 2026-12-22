"""Does predictive uncertainty respond to which context features are visible?

Validation data only. Fixed, predetermined contexts (benign, and each single feature
hidden in turn); no target-aware selection, so the exact oracle is the correct
reference for the synthetic data. One patch variant per process (module cache).

Train a variant from scratch (upstream objective, warm-up schedule of a config):
  python scripts/diagnose_uncertainty.py --patch-sets runtime numerical model --out results/diag/learned
Or evaluate an existing checkpoint:
  python scripts/diagnose_uncertainty.py --checkpoint results/pilot/checkpoints/synthetic_s1_P.pt --out ...
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import data, oracle, upstream  # noqa: E402
from src.evaluate import Z95  # noqa: E402
from src.masks import base_mask  # noqa: E402
from src.scores import crps_fair, crps_gaussian, knot_cdf, knot_moments, knot_quantile  # noqa: E402
from src.train import warmup  # noqa: E402
from src.uvae_adapter import UVAEImputer  # noqa: E402

LEVELS = (0.5, 0.8, 0.9, 0.95)

p = argparse.ArgumentParser()
p.add_argument("--dataset", default="synthetic")
p.add_argument("--seed", type=int, default=1)
p.add_argument("--patch-sets", nargs="+", default=["runtime"])
p.add_argument("--checkpoint")
p.add_argument("--config", default=str(ROOT / "configs" / "pilot.yaml"))
p.add_argument("--draws", type=int, default=4096)
p.add_argument("--n-val", type=int, default=0, help="0 = all validation records")
p.add_argument("--save-init", help="write this variant's initial state dict here")
p.add_argument("--init-from", help="copy shared initial parameters from this state dict")
p.add_argument("--out", required=True)
a = p.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(4)
cfg = yaml.safe_load(open(a.config))
t0 = time.perf_counter()

if a.checkpoint:
    imp, st = UVAEImputer.load_checkpoint(a.checkpoint)
    seed, name = st["seed"], Path(a.checkpoint).name.split("_s")[0]
    source = {"checkpoint": a.checkpoint, "patch_sets": st["patch_sets"]}
else:
    seed, name = a.seed, a.dataset
    sp0 = data.load(name, seed)
    torch.manual_seed(seed)
    imp = UVAEImputer(len(sp0.columns), cfg["model"], "cpu", tuple(a.patch_sets))
    init_info = None
    if a.save_init:
        torch.save(imp.model.state_dict(), a.save_init)
    if a.init_from:
        init_info = imp.init_from(torch.load(a.init_from))
    with torch.no_grad():
        xv = sp0.tensor("val")
        _, lv0 = imp.model.get_prior(imp._context(xv, base_mask(xv.shape[1], sp0.target).expand_as(xv)))
        init_var = [float(lv0.exp().min()), float(lv0.exp().max())]
    with open(out / "history.jsonl", "w") as log:
        wsec = warmup(imp, sp0.tensor("train"), sp0.tensor("val"), sp0.target, cfg, seed, log)
    imp.save_checkpoint(out / f"{name}_s{seed}.pt", seed=seed, epoch=cfg["warmup_epochs"])
    source = {"trained_from_scratch": True, "patch_sets": a.patch_sets, "warmup_epochs": cfg["warmup_epochs"],
              "batch_size": cfg["model"]["batch_size"], "train_seconds": wsec,
              "init_from": a.init_from, "init_copy": init_info, "initial_prior_var_range_val": init_var}

sp = data.load(name, seed)
x = sp.tensor("val")
raw = sp.raw[sp.val_idx]
if a.n_val:
    x, raw = x[:a.n_val], raw[:a.n_val]
n, d = x.shape
j = sp.target
y = x[:, j]
contexts = {"none": base_mask(d, j)}
for k in range(d):
    if k != j:
        m = base_mask(d, j).clone()
        m[k] = False
        contexts[f"hide_{sp.columns[k]}"] = m


@torch.no_grad()
def model_eval(mask, rows=32):
    g = torch.Generator().manual_seed(4000 + seed)  # same draws for every context
    zn = torch.randn(n, a.draws, imp.cfg["latent_dim"], generator=g)
    al = torch.rand(n, a.draws, generator=g)
    res = {k: [] for k in ["mean", "sd", "crps", "pit"] + [f"lo{q}" for q in LEVELS] + [f"hi{q}" for q in LEVELS]}
    M = mask.expand(n, d)
    for s in range(0, n, rows):
        xb, mb = x[s:s + rows], M[s:s + rows]
        vals = torch.where(mb, xb, torch.zeros_like(xb))
        knots, samples = imp.predict_target(vals, mb, j, zn[s:s + rows], al[s:s + rows])
        mu, var = knot_moments(knots, imp.delta)
        res["mean"].append(mu); res["sd"].append(var.sqrt())
        res["crps"].append(crps_fair(samples, xb[:, j]))
        res["pit"].append(knot_cdf(xb[:, j], knots, imp.delta))
        for q in LEVELS:
            res[f"lo{q}"].append(knot_quantile((1 - q) / 2, knots, imp.delta))
            res[f"hi{q}"].append(knot_quantile((1 + q) / 2, knots, imp.delta))
    return {k: torch.cat(v) for k, v in res.items()}


def oracle_eval(mask):
    mu, sd = oracle.predict(raw, mask.expand(n, d), sp.center, sp.scale, j)
    z = (y - mu) / sd
    res = {"mean": mu, "sd": sd, "crps": crps_gaussian(mu, sd, y), "pit": 0.5 * (1 + torch.erf(z / 2 ** 0.5))}
    for q in LEVELS:
        zq = float(torch.distributions.Normal(0, 1).icdf(torch.tensor((1 + q) / 2)))
        res[f"lo{q}"], res[f"hi{q}"] = mu - zq * sd, mu + zq * sd
    return res


def summarize(r, who, ctx, base_sd):
    pit = r["pit"].sort().values
    ecdf = torch.arange(1, n + 1) / n
    row = {"predictor": who, "context": ctx, "crps": float(r["crps"].mean()),
           "rmse": float((r["mean"] - y).pow(2).mean().sqrt()), "mean_sd": float(r["sd"].mean()),
           "median_sd_ratio_vs_benign": float((r["sd"] / base_sd).median()),
           "pit_ks": float(torch.maximum((ecdf - pit).abs(), (pit - (ecdf - 1 / n))).max())}
    for q in LEVELS:
        row[f"cov{int(q * 100)}"] = float(((y >= r[f"lo{q}"]) & (y <= r[f"hi{q}"])).float().mean())
    row["width90"] = float((r["hi0.9"] - r["lo0.9"]).mean())
    return row


rows, sd_by_ctx = [], {}
predictors = [("model", model_eval)] + ([("oracle", oracle_eval)] if name == "synthetic" else [])
for who, fn in predictors:
    res = {c: fn(m) for c, m in contexts.items()}
    base_sd = res["none"]["sd"]
    for c, r in res.items():
        rows.append(summarize(r, who, c, base_sd))
    sds = torch.stack([r["sd"] for r in res.values()], 1)  # [n, contexts incl. benign]
    ratio = sds.max(1).values / sds.min(1).values
    sd_by_ctx[who] = {"median_max_over_min_sd_across_contexts": float(ratio.median()),
                      "q25": float(ratio.quantile(0.25)), "q75": float(ratio.quantile(0.75))}

# inverse-quantile flip count on training reconstruction cells (as scripts/diagnose_inverse.py)
xt = sp.tensor("train")
up, model = imp._up, imp.model
torch.manual_seed(0)
tot = above = flipped = 0
with torch.no_grad():
    for _ in range(5):
        mask = torch.rand_like(xt) > torch.rand(xt.size(0), 1)
        _, _, _, gamma, beta, _ = model(up.input_masking(xt, torch.ones_like(mask), model))
        at = model.quantile_inverse(up.output_masking(xt, ~mask, model), gamma, beta)
        for k in range(d):
            q1 = model.quantile_function(torch.ones(len(xt), 1), gamma, beta, k)[:, 0]
            sel = ~mask[:, k]
            hi = sel & (xt[:, k] >= q1)
            tot += int(sel.sum()); above += int(hi.sum()); flipped += int((hi & (at[k][:, 0] < 0.5)).sum())

df = pd.DataFrame(rows)
df.to_csv(out / "contexts.csv", index=False)
summary = {"dataset": name, "seed": seed, "n_val": n, "draws": a.draws, **source,
           "upstream_commit": upstream.upstream_commit(), "patch_sha256": upstream.patch_hash(tuple(imp.patch_sets)),
           "sd_spread": sd_by_ctx, "inverse_flip": {"recon_cells": tot, "above_Q1": above, "flipped": flipped},
           "seconds": time.perf_counter() - t0}
(out / "summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
print(df.round(3).to_markdown(index=False))
