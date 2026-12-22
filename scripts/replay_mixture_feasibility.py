"""Replay a reported mixture-feasibility number from saved artifacts (no expert retraining).

Reloads the frozen B1/B3 checkpoints and a saved gate, recomputes the validation expert draws
for one stream set from their seeds, re-runs the adaptive enumeration and compares with
stageB_report.json and stageB_per_record.npz.
python scripts/replay_mixture_feasibility.py --seed 1 --gate Gcontext --set set2
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import data  # noqa: E402
from src.adaptive_mixture import (GContext, GMask, contexts, evaluate_weights, expert_cache,  # noqa: E402
                                  gate_features, terms_from_cache)
from src.uvae_adapter import UVAEImputer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--gate", default="Gcontext", choices=["Gmask", "Gcontext"])
ap.add_argument("--set", default="set2", choices=["set1", "set2"])
ap.add_argument("--checkpoints", default=None, help="folder with redwine_s<k>_{B1,B3}.pt (default: source_run)")
a = ap.parse_args()
torch.set_num_threads(4)
cfg = yaml.safe_load((ROOT / "configs" / "mixture_feasibility.yaml").read_text())
OUT = ROOT / "results" / "mixture_feasibility" / f"seed{a.seed}"
rep = json.loads((OUT / "stageB_report.json").read_text())
sel = rep["selected"][a.gate]
ckdir = Path(a.checkpoints) if a.checkpoints else ROOT / cfg["source_run"] / "checkpoints"
experts = [UVAEImputer.load_checkpoint(ckdir / f"redwine_s{a.seed}_{e}.pt")[0] for e in ("B1", "B3")]
for e in experts:
    e.model.eval()
split = np.load(ROOT / cfg["source_run"] / "splits" / f"redwine_s{a.seed}.npz", allow_pickle=True)
sp = data.load("redwine", a.seed)
J = sp.target
x = torch.tensor((sp.raw[split["val"]] - split["center"]) / split["scale"], dtype=torch.float32)
ids = torch.as_tensor(split["val"])
y = x[:, J]
ctx = contexts(x.shape[1], J)
st = cfg["streams"][a.set]
S = cfg["draws"]
fc = expert_cache(experts, x, ids, J, ctx, cfg["streams"]["gate_features"], S["gate_features"])
feats = gate_features(x, ctx, fc["mean"], fc["var"])
w0 = 0.5
gate = GMask(ctx.shape[0], w0) if a.gate == "Gmask" else GContext(feats.shape[-1], w0, cfg["stage_B"]["hidden"])
gate.load_state_dict(torch.load(OUT / f"gate_{a.gate}_l{sel['lambda']}_e{sel['epoch']}.pt"))
with torch.no_grad():
    W = gate(feats, torch.arange(ctx.shape[0])[None].expand(len(y), -1))
srch = expert_cache(experts, x, ids, J, ctx, st["search"], S["search"])
score = expert_cache(experts, x, ids, J, ctx, st["score"], S["score"])
ev = evaluate_weights(W, W, terms_from_cache(srch, y), terms_from_cache(score, y), (srch["mean"], srch["var"]),
                      (score["mean"], score["var"]), y, cfg["tau"])
saved = np.load(OUT / "stageB_per_record.npz")
out = {"seed": a.seed, "gate": a.gate, "set": a.set, "lambda": sel["lambda"], "epoch": sel["epoch"]}
for m in ("benign", "uniform", "worst", "attack_mean"):
    out[f"{m}_replayed"] = float(ev[m].mean())
    out[f"{m}_reported"] = sel[a.set][m]
    out[f"{m}_max_abs_record_diff"] = float(np.abs(ev[m].numpy() - saved[f"{a.set}_{a.gate}__{m}"]).max())
out["weights_max_abs_diff"] = float(np.abs(W.numpy() - saved[f"{a.set}_{a.gate}__w"]).max())
out["selected_masks_identical"] = bool(np.array_equal(ev["ctx_score"].numpy(), saved[f"{a.set}_{a.gate}__ctx_score"]))
print(json.dumps(out, indent=1))
