"""End-to-end runner: split -> shared warm-up -> paired arms -> attacks recomputed per checkpoint."""
import copy
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from . import data, oracle, upstream
from .attacks import OBJECTIVES, model_attack, oracle_attack, peak_rss_mb, random_masks
from .evaluate import RC_FRACTIONS, metrics, model_summary, oracle_summary, risk_coverage
from .masks import assert_legal, base_mask, candidate_masks
from .train import finetune, warmup
from .uvae_adapter import UVAEImputer

ATTACKS = ("none", "random") + OBJECTIVES


def _masks_for(imp_or_none, sp, x, raw, cands, cfg, seed, method):
    """Attack masks for one predictor. Model attacks use search noise only."""
    n, d = x.shape
    j = sp.target
    out = {"none": (base_mask(d, j).expand(n, d).clone(), {}),
           "random": (random_masks(n, cands, torch.Generator().manual_seed(5000 + seed))[0], {})}
    for name in OBJECTIVES:
        if imp_or_none is None:
            m, _ = oracle_attack(lambda r, M: oracle.predict(r, M, sp.center, sp.scale, j), raw, x, cands, j,
                                 name, cfg["tau"])
            out[name] = (m, {})
            continue
        m, idx, cost = model_attack(imp_or_none, x, cands, j, name, cfg["search_draws"],
                                    torch.Generator().manual_seed(3000 + seed), cfg["tau"])
        m64, idx64, cost64 = model_attack(imp_or_none, x, cands, j, name, cfg["search_draws_check"],
                                          torch.Generator().manual_seed(3100 + seed), cfg["tau"])
        cost = {**cost, "agree_with_check": float((idx == idx64).float().mean()),
                "check_search_seconds": cost64["search_seconds"], "_m64": m64}
        out[name] = (m, cost)
    for name, (m, _) in out.items():
        if name != "none":
            assert_legal(m, d, j, cfg["budget"])
    return out


def evaluate(imp, sp, part, cfg, seed, method, outdir, extra=None):
    x = sp.tensor(part)
    idx = {"train": sp.train_idx, "val": sp.val_idx, "test": sp.test_idx}[part]
    raw = sp.raw[idx]
    n, d = x.shape
    j = sp.target
    y = x[:, j]
    tscale = float(sp.scale[j])
    cands = candidate_masks(d, j, cfg["budget"])
    rows = []
    for attack, (mask, cost) in _masks_for(imp, sp, x, raw, cands, cfg, seed, method).items():
        if imp is None:
            mu, sd = oracle.predict(raw, mask, sp.center, sp.scale, j)
            summ = oracle_summary(mu, sd, y)
        else:
            summ = model_summary(imp, x, mask, j, cfg["eval_draws"], torch.Generator().manual_seed(4000 + seed))
        row = {"dataset": sp.name, "seed": seed, "method": method, "attack": attack, "part": part,
               "n": n, "budget": 0 if attack == "none" else cfg["budget"], **metrics(summ, y, tscale)}
        hidden = (~mask).sum(0).float() / n
        row.update({f"rm_{sp.columns[k]}": float(hidden[k]) for k in range(d) if k != j})
        if sp.name == "synthetic" and imp is not None:  # exact oracle on the SAME masks
            omu, osd = oracle.predict(raw, mask, sp.center, sp.scale, j)
            om = metrics(oracle_summary(omu, osd, y), y, tscale)
            row.update({"oracle_same_masks_crps": om["crps"], "oracle_same_masks_rmse": om["rmse"],
                        "oracle_same_masks_coverage90": om["coverage90"],
                        "oracle_same_masks_width90": om["width90_mean"]})
        if cost:
            m64 = cost.pop("_m64")
            s64 = model_summary(imp, x, m64, j, cfg["eval_draws"], torch.Generator().manual_seed(4000 + seed))
            # *_check_*: masks re-selected with cfg["search_draws_check"] draws (independent search seed)
            row.update({k: v for k, v in cost.items()}, crps_with_check_masks=float(s64["crps"].mean()),
                       coverage90_with_check_masks=metrics(s64, y, tscale)["coverage90"])
        row.update(extra or {})
        rows.append(row)
        np.savez_compressed(outdir / "predictions" / f"{sp.name}_s{seed}_{method}_{attack}.npz",
                            row_id=idx, target_id=j, mask=mask.numpy(), y=y.numpy(),
                            **{k: v.numpy() for k, v in summ.items()},
                            rc_curve=np.array(risk_coverage(summ["sd"], summ["mean"] - y)),
                            rc_fractions=RC_FRACTIONS)
    return rows


def run(cfg, outdir):
    outdir = Path(outdir)
    for sub in ("checkpoints", "predictions", "splits"):
        (outdir / sub).mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(cfg.get("threads", 4))
    manifest = {"config": cfg, "python": platform.python_version(), "torch": torch.__version__,
                "numpy": np.__version__, "platform": platform.platform(), "machine": platform.machine(),
                "device": cfg["device"], "upstream_commit": upstream.upstream_commit(),
                "upstream_pinned": upstream.PINNED_COMMIT, "patch_sets": cfg["patch_sets"],
                "patch_sha256": upstream.patch_hash(tuple(cfg["patch_sets"])), "datasets": {}, "timing": []}
    (outdir / "config.json").write_text(json.dumps(cfg, indent=2))
    all_rows = []
    hist = open(outdir / "history.jsonl", "a")
    t_all = time.perf_counter()
    for name in cfg["datasets"]:
        for seed in cfg["seeds"]:
            sp = data.load(name, seed)
            entry = manifest["datasets"].setdefault(
                name, {**sp.source, "columns": sp.columns, "target": sp.columns[sp.target]})
            entry.setdefault("split_hashes", {})[str(seed)] = sp.hashes()  # one entry per seed
            data.save_split(sp, outdir / "splits" / f"{name}_s{seed}.npz")
            tr, va = sp.tensor("train"), sp.tensor("val")
            d = tr.shape[1]
            torch.manual_seed(seed)  # identical initialization for every arm of this seed
            imp = UVAEImputer(d, cfg["model"], cfg["device"], tuple(cfg["patch_sets"]))
            hist.write(json.dumps({"dataset": name, "seed": seed, "event": "start"}) + "\n")
            wsec = warmup(imp, tr, va, sp.target, cfg, seed, _Tagged(hist, name, seed, "warmup"))
            start = copy.deepcopy(imp.state())
            imp.save_checkpoint(outdir / "checkpoints" / f"{name}_s{seed}_warmup.pt", seed=seed,
                                epoch=cfg["warmup_epochs"], split_hashes=sp.hashes(), center=sp.center,
                                scale=sp.scale, columns=sp.columns, target=sp.target)
            t0 = time.perf_counter()
            all_rows += evaluate(imp, sp, cfg["eval_part"], cfg, seed, "W", outdir,
                                 {"train_seconds": wsec})
            manifest["timing"].append({"dataset": name, "seed": seed, "method": "W", "train_seconds": wsec,
                                       "eval_seconds": time.perf_counter() - t0})
            if name == "synthetic":
                all_rows += evaluate(None, sp, cfg["eval_part"], cfg, seed, "ORACLE", outdir)
            for arm in cfg["arms"]:
                m = UVAEImputer(d, cfg["model"], cfg["device"], tuple(cfg["patch_sets"]))
                m.load_state(copy.deepcopy(start))  # shared start, own optimizer state from here on
                info = finetune(m, arm, tr, va, sp.target, cfg, seed, _Tagged(hist, name, seed, arm))
                m.save_checkpoint(outdir / "checkpoints" / f"{name}_s{seed}_{arm}.pt", seed=seed, arm=arm,
                                  epoch=cfg["warmup_epochs"] + cfg["ft_epochs"], split_hashes=sp.hashes(),
                                  center=sp.center, scale=sp.scale, columns=sp.columns, target=sp.target,
                                  train_info=info)
                t0 = time.perf_counter()
                all_rows += evaluate(m, sp, cfg["eval_part"], cfg, seed, arm, outdir,
                                     {"train_seconds": info["train_seconds"], "mine_seconds": info["mine_seconds"],
                                      "updates": info["updates"]})
                manifest["timing"].append({"dataset": name, "seed": seed, "method": arm, **info,
                                           "eval_seconds": time.perf_counter() - t0})
                print(f"{name} seed={seed} {arm}: train {info['train_seconds']:.1f}s", flush=True)
                _write(outdir, all_rows, manifest)
    manifest["total_seconds"] = time.perf_counter() - t_all
    manifest["peak_rss_mb"] = peak_rss_mb()
    _write(outdir, all_rows, manifest)
    hist.close()
    return all_rows


class _Tagged:
    def __init__(self, f, *tags):
        self.f, self.tags = f, dict(zip(("dataset", "seed", "arm"), tags))

    def write(self, s):
        if s.strip():
            self.f.write(json.dumps({**self.tags, **json.loads(s)}) + "\n")

    def flush(self):
        self.f.flush()


def _write(outdir, rows, manifest):
    import pandas as pd
    pd.DataFrame(rows).to_csv(outdir / "metrics.csv", index=False)
    (outdir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
