"""How often does the upstream inverse-quantile sign flip (audit item G) occur in trained models?

For each checkpoint, replay the upstream training masking on the training rows (posterior
path, as in the training loss) and count reconstruction cells with y >= Q(1) whose
alpha_tilde is clipped to the threshold instead of 1.
python scripts/diagnose_inverse.py results/pilot
"""
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import data  # noqa: E402
from src.uvae_adapter import UVAEImputer  # noqa: E402

run = Path(sys.argv[1])
rows = []
for ck in sorted((run / "checkpoints").glob("*.pt")):
    imp, st = UVAEImputer.load_checkpoint(ck)
    name = ck.name.split("_s")[0]
    sp = data.load(name, st["seed"])
    x = sp.tensor("train")
    up, model = imp._up, imp.model
    torch.manual_seed(0)
    tot = above = flipped = 0
    with torch.no_grad():
        for _ in range(5):
            mask = torch.rand_like(x) > torch.rand(x.size(0), 1)
            out_mask = ~mask
            inp = up.input_masking(x, torch.ones_like(mask), model)
            _, _, _, gamma, beta, _ = model(inp)
            ob = up.output_masking(x, out_mask, model)
            at = model.quantile_inverse(ob, gamma, beta)
            for j in range(x.shape[1]):
                q1 = model.quantile_function(torch.ones(len(x), 1), gamma, beta, j)[:, 0]
                sel = out_mask[:, j]
                hi = sel & (x[:, j] >= q1)
                tot += int(sel.sum()); above += int(hi.sum())
                flipped += int((hi & (at[j][:, 0] < 0.5)).sum())
    rows.append({"checkpoint": ck.name, "recon_cells": tot, "y_at_or_above_Q1": above,
                 "flipped_alpha": flipped, "flipped_fraction": flipped / tot})
    print(rows[-1], flush=True)
(run / "inverse_flip_diagnostic.json").write_text(json.dumps(rows, indent=2))
