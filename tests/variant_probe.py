"""Subprocess helper for tests: one patch variant per process (module cache)."""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.masks import candidate_masks  # noqa: E402
from src.uvae_adapter import UVAEImputer  # noqa: E402

sets, init_out, init_in, pred_out = sys.argv[1].split(","), sys.argv[2], sys.argv[3], sys.argv[4]
torch.manual_seed(7)
imp = UVAEImputer(6, {"latent_dim": 8}, patch_sets=tuple(sets))
if init_out != "-":
    torch.save(imp.model.state_dict(), init_out)
if init_in != "-":
    imp.init_from(torch.load(init_in))
g = torch.Generator().manual_seed(0)
x = torch.randn(20, 6, generator=g)
mask = candidate_masks(6, 5, 1)[torch.arange(20) % 5]
zn, al = torch.randn(20, 16, 8, generator=g), torch.rand(20, 16, generator=g)
with torch.no_grad():
    k1, s1 = imp.predict_target(x, mask, 5, zn, al)
    x2 = x.clone(); x2[~mask] = float("nan")
    k2, s2 = imp.predict_target(x2, mask, 5, zn, al)
    _, lv = imp.model.get_prior(imp._context(x, mask))
torch.save({"knots": k1, "samples": s1}, pred_out)
print(json.dumps({"leak_free": bool(torch.equal(k1, k2) and torch.equal(s1, s2)),
                  "var_min": float(lv.exp().min()), "var_max": float(lv.exp().max())}))
