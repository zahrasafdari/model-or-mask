"""How reliable is mask selection with S draws? (training-time mining and evaluation search)

For each objective, a reference evaluation with --ref draws scores every candidate mask.
Masks chosen with S in --draws (independent noise, --reps replicates) are compared with
the reference choice (agreement) and by regret: the reference objective at the reference
argmax minus the reference objective at the chosen mask, relative to the former.
python scripts/mining_stability.py --checkpoint CK --part train --out results/.../mining.csv
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import data  # noqa: E402
from src.attacks import OBJECTIVES, model_candidate_stats, objective  # noqa: E402
from src.masks import candidate_masks  # noqa: E402
from src.uvae_adapter import UVAEImputer  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--checkpoint", required=True)
p.add_argument("--part", default="train")
p.add_argument("--n", type=int, default=600)
p.add_argument("--draws", type=int, nargs="+", default=[8, 16, 32, 64])
p.add_argument("--ref", type=int, default=512)
p.add_argument("--reps", type=int, default=2)
p.add_argument("--tau", type=float, default=0.1)
p.add_argument("--out", required=True)
a = p.parse_args()
torch.set_num_threads(4)
imp, st = UVAEImputer.load_checkpoint(a.checkpoint)
sp = data.load(Path(a.checkpoint).name.split("_s")[0], st["seed"])
x = sp.tensor(a.part)[:a.n]
j = sp.target
cands = candidate_masks(x.shape[1], j, 1)
y = x[:, j, None]
ref = model_candidate_stats(imp, x, cands, j, a.ref, torch.Generator().manual_seed(999))
rows = []
for name in OBJECTIVES:
    ref_val = objective(name, *ref, y, a.tau)
    ref_idx = ref_val.argmax(1)
    best = ref_val.max(1).values
    for S in a.draws:
        picks = []
        for r in range(a.reps):
            st_ = model_candidate_stats(imp, x, cands, j, S, torch.Generator().manual_seed(10_000 * S + r))
            idx = objective(name, *st_, y, a.tau).argmax(1)
            picks.append(idx)
            got = ref_val[torch.arange(len(x)), idx]
            rows.append({"checkpoint": Path(a.checkpoint).name, "part": a.part, "objective": name, "S": S, "rep": r,
                         "agree_with_ref": float((idx == ref_idx).float().mean()),
                         "mean_relative_regret": float(((best - got) / best.clamp_min(1e-12)).mean()),
                         "frac_regret_over_10pct": float(((best - got) > 0.1 * best).float().mean())})
        rows[-1]["agree_between_reps"] = float((picks[0] == picks[1]).float().mean()) if a.reps > 1 else None
df = pd.DataFrame(rows)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
df.to_csv(a.out, index=False)
print(df.groupby(["objective", "S"])[["agree_with_ref", "mean_relative_regret", "frac_regret_over_10pct",
                                     "agree_between_reps"]].mean().round(3).to_markdown())
