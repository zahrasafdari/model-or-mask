"""POST-HOC validation analysis: integrated mask-only baseline on the frozen red-wine experts.

Uses src/mask_mixture.py (not the audit script) and recomputes all coefficients from the
experts' seeded streams: training 11 (512 draws, empirical terms, float64), validation search
14/24 (1024, fair), validation scoring 15/25 (4096, fair). Compares with the independent audit.
Writes results/mask_baseline_redwine/. Never touches test rows.
python scripts/reproduce_mask_baseline_redwine.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import data  # noqa: E402
from src.adaptive_mixture import contexts, crps_terms, expert_cache  # noqa: E402
from src.mask_mixture import evaluate_pattern, fine_constant_search, quad_coeffs, solve_mask_weights  # noqa: E402
from src.uvae_adapter import UVAEImputer  # noqa: E402

torch.set_num_threads(4)
OUT = ROOT / "results" / "mask_baseline_redwine"
OUT.mkdir(parents=True, exist_ok=True)
AUDIT = json.loads((ROOT / "external_audit/mixture_independent/mixture_independent_audit/results/all_results.json").read_text())
SRC = ROOT / "results" / "learnedvar_redwine"
MF = ROOT / "results" / "mixture_feasibility"


def coeffs(experts, x, ids, j, ctx, stream, S, fair):
    c = expert_cache(experts, x, ids, j, ctx, stream, S)
    s = c["samples"].double()
    y = x[:, j].double()[:, None].expand(-1, ctx.shape[0])
    return quad_coeffs(crps_terms(s[:, :, 0], s[:, :, 1], y, fair))


def boot(d, seed):
    r = np.random.default_rng(876 + seed)
    v = d[r.integers(0, len(d), (2000, len(d)))].mean(1)
    return {"diff": float(d.mean()), "low": float(np.quantile(v, 0.025)), "high": float(np.quantile(v, 0.975))}


summary = []
for seed in (1, 2, 3):
    t0 = time.perf_counter()
    experts = [UVAEImputer.load_checkpoint(SRC / "checkpoints" / f"redwine_s{seed}_{e}.pt")[0] for e in ("B1", "B3")]
    for e in experts:
        e.model.eval()
        for q in e.model.parameters():
            q.requires_grad_(False)
    split = np.load(SRC / "splits" / f"redwine_s{seed}.npz", allow_pickle=True)
    sp = data.load("redwine", seed)
    j = sp.target
    tens = lambda idx: torch.tensor((sp.raw[idx] - split["center"]) / split["scale"], dtype=torch.float32)
    xt, xv = tens(split["train"]), tens(split["val"])
    ctx = contexts(xt.shape[1], j)
    ptr = coeffs(experts, xt, torch.as_tensor(split["train"]), j, ctx, 11, 512, False)
    cands, solver = {}, {}
    for lam in (0.25, 0.5, 0.75, None):
        w, info = solve_mask_weights(ptr, lam)
        name = f"mask_direct_{lam}"
        cands[name], solver[name] = w, {k: v for k, v in info.items() if k != "history"}
    ps = {s: coeffs(experts, xv, torch.as_tensor(split["val"]), j, ctx, st, 1024, True) for s, st in (("set1", 14), ("set2", 24))}
    pc = {s: coeffs(experts, xv, torch.as_tensor(split["val"]), j, ctx, st, 4096, True) for s, st in (("set1", 15), ("set2", 25))}
    wc, cinfo = fine_constant_search(ps["set1"], pc["set1"])
    cands["constant_fine_val"] = np.full(ctx.shape[0], wc)
    bf = np.load(MF / f"seed{seed}" / "stageB_per_record.npz")
    res = {"seed": seed, "solver": solver, "constant": {"w": wc, **cinfo}, "candidates": {}}
    for name, w in cands.items():
        res["candidates"][name] = {"weights": w.tolist()}
        for s in ("set1", "set2"):
            ev = evaluate_pattern(ps[s], pc[s], w)
            b1 = evaluate_pattern(ps[s], pc[s], 0.0)
            m = {k: float(ev[k].mean()) for k in ("benign", "uniform", "worst")}
            m["benign_ratio"], m["uniform_ratio"] = m["benign"] / b1["benign"].mean(), m["uniform"] / b1["uniform"].mean()
            m["feasible"] = bool(m["benign_ratio"] <= 1.02 and m["uniform_ratio"] <= 1.02)
            m["minus_Gcontext_worst"] = boot(ev["worst"] - bf[f"{s}_Gcontext__worst"], seed)
            m["minus_Gmask_worst"] = boot(ev["worst"] - bf[f"{s}_Gmask__worst"], seed)
            res["candidates"][name][s] = m
    sel = min((n for n in solver if res["candidates"][n]["set1"]["feasible"]),
              key=lambda n: res["candidates"][n]["set1"]["worst"], default=None)
    res["selected_mask_direct_on_set1"] = sel
    a = next(r for r in AUDIT if r["seed"] == seed)
    res["audit_comparison"] = {
        "selected_same": sel == a["selected_direct_mask_on_set1"],
        "max_abs_metric_diff": max(abs(res["candidates"][n][s][k] - a["candidates"][n][s][k])
                                   for n in a["candidates"] if n in res["candidates"] for s in ("set1", "set2")
                                   for k in ("benign", "uniform", "worst")),
        "max_abs_weight_diff": max(float(np.abs(np.array(res["candidates"][n]["weights"]) - np.array(a["candidates"][n]["weights"])).max())
                                   for n in a["candidates"] if n in res["candidates"]),
        "constant_w": [wc, a["constant_weight_selected_on_set1"]]}
    res["seconds"] = time.perf_counter() - t0
    (OUT / f"seed{seed}.json").write_text(json.dumps(res, indent=2))
    summary.append({"seed": seed, "selected": sel, "set2_worst": res["candidates"][sel]["set2"]["worst"],
                    "audit_set2_worst": a["candidates"][sel]["set2"]["worst"], **res["audit_comparison"]})
    print(json.dumps(summary[-1]), flush=True)
(OUT / "summary.json").write_text(json.dumps(summary, indent=2))
