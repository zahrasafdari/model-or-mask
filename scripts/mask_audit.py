"""Post-run evaluation of frozen checkpoints over ALL eligible single-feature deletions.

Generalizes the independent audit (external_audit/learnedvar_independent/reproduce_audit.py):
* own-mask attack mean: each model on its own saved error/score/conf masks
* identical-mask comparisons: both models scored on masks selected against a source model
* worst deletion: per record, argmax of CRPS over all candidates estimated with
  --search-draws (seed 8200+seed), then scored with independent --score-draws (seed 4000+seed,
  the run's final-evaluation noise, so saved predictions are replayed exactly)
* uniform deletion: mean CRPS over all eligible candidates
* benign CRPS and interval score from the saved benign predictions
Paired record bootstrap (2000 resamples, seed 876+seed) within each training seed; this
conditions on the trained models and selected masks and is not training-seed uncertainty.

python scripts/mask_audit.py results/learnedvar_redwine
Writes <run>/mask_audit/{comparisons.csv, method_metrics.csv, all_candidates_*.npz, replay.csv}
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import data  # noqa: E402
from src.attacks import model_candidate_stats  # noqa: E402
from src.masks import candidate_masks  # noqa: E402
from src.scores import interval_score  # noqa: E402
from src.uvae_adapter import UVAEImputer  # noqa: E402

ATTACKS = ("error", "score", "conf")
PAIRS = [("P", "B3"), ("P", "B2"), ("P", "B1"), ("B3", "B2"), ("B3", "B1"), ("B2", "B1")]

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--search-draws", type=int, default=1024)
ap.add_argument("--score-draws", type=int, default=4096)
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--cap", type=int, default=250_000)
ap.add_argument("--threads", type=int, default=4)
a = ap.parse_args()
torch.set_num_threads(a.threads)
run = Path(a.run)
cfg = json.loads((run / "config.json").read_text())
if a.score_draws != cfg["eval_draws"]:
    print("warning: score draws differ from the run's eval_draws; saved predictions will not replay exactly")
out = run / "mask_audit"
out.mkdir(exist_ok=True)
methods = [m for m in ("B0", "B0S", "B1", "B2", "B3", "P") if m in cfg["arms"]]
pairs = [p for p in PAIRS if p[0] in methods and p[1] in methods]
rows, absolute, replay = [], [], []
t0 = time.perf_counter()
for name in cfg["datasets"]:
    for seed in cfg["seeds"]:
        sp = data.load(name, seed)
        x = sp.tensor(cfg["eval_part"])
        j = sp.target
        cands = candidate_masks(x.shape[1], j, cfg["budget"])
        n = len(x)
        rid = np.arange(n)
        score, worst_idx, saved, benign_crps, benign_is = {}, {}, {}, {}, {}
        for mth in methods:
            imp, _ = UVAEImputer.load_checkpoint(run / "checkpoints" / f"{name}_s{seed}_{mth}.pt")
            _, _, srch = model_candidate_stats(imp, x, cands, j, a.search_draws,
                                               torch.Generator().manual_seed(8200 + seed), cap=a.cap)
            worst_idx[mth] = srch.argmax(1).numpy()
            mean, var, crps = model_candidate_stats(imp, x, cands, j, a.score_draws,
                                                    torch.Generator().manual_seed(4000 + seed), cap=a.cap)
            score[mth] = crps.numpy()
            saved[mth] = {}
            for att in ATTACKS:
                f = np.load(run / "predictions" / f"{name}_s{seed}_{mth}_{att}.npz")
                assert np.array_equal(f["row_id"], sp.test_idx if cfg["eval_part"] == "test" else f["row_id"])
                k = (f["mask"][:, None, :] == cands.numpy()[None]).all(2)
                assert (k.sum(1) == 1).all(), "saved mask is not a legal candidate"
                saved[mth][att] = k.argmax(1)
                replay.append(dict(dataset=name, seed=seed, method=mth, attack=att,
                                   max_abs_crps_diff=float(np.abs(score[mth][rid, saved[mth][att]] - f["crps"]).max())))
            b = np.load(run / "predictions" / f"{name}_s{seed}_{mth}_none.npz")
            benign_crps[mth] = b["crps"]
            benign_is[mth] = interval_score(torch.from_numpy(b["lower90"]), torch.from_numpy(b["upper90"]),
                                            torch.from_numpy(b["y"]), 0.1).numpy()
            np.savez_compressed(out / f"all_candidates_{name}_s{seed}_{mth}.npz", row_id=sp.test_idx,
                                candidates=cands.numpy(), mean=mean.numpy(), variance=var.numpy(),
                                crps=crps.numpy(), worst_deletion_choice=worst_idx[mth])
            own = np.mean([score[mth][rid, saved[mth][t]] for t in ATTACKS], 0)
            absolute.append(dict(dataset=name, seed=seed, method=mth, own_attack_mean=float(own.mean()),
                                 worst_deletion=float(score[mth][rid, worst_idx[mth]].mean()),
                                 uniform_deletion=float(score[mth].mean()),
                                 benign_crps=float(benign_crps[mth].mean()),
                                 benign_interval_score90=float(benign_is[mth].mean())))
            print(name, seed, mth, f"{time.perf_counter() - t0:.0f}s", flush=True)
        boot = np.random.default_rng(876 + seed).integers(0, n, (a.boot, n))

        def report(comp, metric, diff):
            bs = diff[boot].mean(1)
            rows.append(dict(dataset=name, seed=seed, comparison=comp, metric=metric, diff=float(diff.mean()),
                             low=float(np.quantile(bs, 0.025)), high=float(np.quantile(bs, 0.975))))

        for p, q in pairs:
            comp = f"{p}-{q}"
            own = np.mean([score[p][rid, saved[p][t]] - score[q][rid, saved[q][t]] for t in ATTACKS], 0)
            report(comp, "own_masks_attack_mean", own)
            for src in methods:
                same = np.mean([score[p][rid, saved[src][t]] - score[q][rid, saved[src][t]] for t in ATTACKS], 0)
                report(comp, f"same_masks_from_{src}_attack_mean", same)
            report(comp, "worst_deletion_independent", score[p][rid, worst_idx[p]] - score[q][rid, worst_idx[q]])
            report(comp, "uniform_deletion", (score[p] - score[q]).mean(1))
            report(comp, "benign_crps", benign_crps[p] - benign_crps[q])
            report(comp, "benign_interval_score90", benign_is[p] - benign_is[q])
pd.DataFrame(rows).to_csv(out / "comparisons.csv", index=False)
pd.DataFrame(absolute).to_csv(out / "method_metrics.csv", index=False)
pd.DataFrame(replay).to_csv(out / "replay.csv", index=False)
(out / "settings.json").write_text(json.dumps({**vars(a), "methods": methods, "pairs": pairs,
                                               "search_seed": "8200+seed", "score_seed": "4000+seed",
                                               "bootstrap_seed": "876+seed", "seconds": time.perf_counter() - t0},
                                              indent=2))
print("max replay |crps diff|:", pd.DataFrame(replay).max_abs_crps_diff.max())
