"""Frozen white-wine follow-up (configs/whitewine_followup.yaml).

python scripts/run_whitewine_followup.py --seed 1 --stage select   # validation only; writes frozen selection
python scripts/run_whitewine_followup.py --seed 1 --stage test     # single test evaluation of frozen predictors
The test stage refuses to run unless the frozen selection exists and its hashes match.
Outputs: results/whitewine_followup/seed<k>/.
"""
import argparse
import hashlib
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import data  # noqa: E402
from src.adaptive_mixture import (GContext, SampleQuantiles, contexts, crps_terms, evaluate_weights,  # noqa: E402
                                  expert_cache, gate_features, interval_stats, mixture_crps, terms_from_cache)
from src.mask_mixture import fine_constant_search, quad_coeffs, solve_mask_weights  # noqa: E402
from src.uvae_adapter import UVAEImputer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--stage", choices=["select", "test"], required=True)
ap.add_argument("--threads", type=int, default=4)
# The defaults are the frozen follow-up. Overrides exist only for pre-freeze smoke checks in scratch folders.
ap.add_argument("--config", default=str(ROOT / "configs" / "whitewine_followup.yaml"))
ap.add_argument("--frozen", default=str(ROOT / "configs" / "whitewine_followup.frozen.json"))
ap.add_argument("--out-root", default=str(ROOT / "results" / "whitewine_followup"))
ap.add_argument("--eval-part", default="test", choices=["test", "val"], help="'val' only for smoke checks")
args = ap.parse_args()
torch.set_num_threads(args.threads)
T0 = time.perf_counter()
CFG_PATH = Path(args.config)
FROZEN = json.loads(Path(args.frozen).read_text())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


for rel, h in FROZEN["files"].items():  # protocol, configs and code must be exactly as frozen
    assert sha(ROOT / rel) == h, f"{rel} changed after freezing"
cfg = yaml.safe_load(CFG_PATH.read_text())
seed = args.seed
OUT = Path(args.out_root) / f"seed{seed}"
OUT.mkdir(parents=True, exist_ok=True)
ERUN = ROOT / cfg["experts"]["run_dir"]
ALLOW, TAU, S, ST = cfg["allowance"], cfg["tau"], cfg["draws"], cfg["streams"]
GRID = torch.linspace(0, 1, 11)


def peak_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**20 if sys.platform == "darwin" else r / 2**10


# ---------------------------------------------------------------- experts and data
DS = cfg["dataset"]
ck = {a: ERUN / "checkpoints" / f"{DS}_s{seed}_{a}.pt" for a in ("B1", "B3")}
experts = []
for a in ("B1", "B3"):
    imp, st = UVAEImputer.load_checkpoint(ck[a])
    assert st["patch_sets"] == cfg["patch_sets"] and st["seed"] == seed and st["arm"] == a
    imp.model.eval()
    for q in imp.model.parameters():
        q.requires_grad_(False)
    experts.append(imp)
split = np.load(ERUN / "splits" / f"{DS}_s{seed}.npz", allow_pickle=True)
sp = data.load(cfg["dataset"], seed)
assert sp.source["sha256"] == cfg["data_sha256"]
assert all(np.array_equal(split[k], getattr(sp, f"{k}_idx")) for k in ("train", "val", "test"))
assert np.array_equal(split["center"], sp.center) and np.array_equal(split["scale"], sp.scale)
J = sp.target
assert sp.columns[J] == cfg["target"]
CTX = contexts(sp.raw.shape[1], J)
assert CTX.shape[0] == 11
tensor = lambda idx: torch.tensor((sp.raw[idx] - split["center"]) / split["scale"], dtype=torch.float32)
meta = {"seed": seed, "frozen_protocol_sha256": FROZEN["files"],
        "expert_checkpoint_sha256": {a: sha(ck[a]) for a in ck}, "split_hashes": sp.hashes(),
        "n": {"train": len(sp.train_idx), "val": len(sp.val_idx), "test": len(sp.test_idx)}}


def part_sets(x, ids, search_stream, score_stream):
    y = x[:, J]
    out = {}
    for role, stream in (("search", search_stream), ("score", score_stream)):
        c = expert_cache(experts, x, ids, J, CTX, stream, S[role])
        out[role] = {"terms": terms_from_cache(c, y), "mom": (c["mean"], c["var"]),
                     "p": quad_coeffs(crps_terms(c["samples"][:, :, 0].double(), c["samples"][:, :, 1].double(),
                                                 y.double()[:, None].expand(-1, CTX.shape[0]), True))}
        if role == "score":
            out["quant"] = SampleQuantiles(c["samples"][:, :, 0], c["samples"][:, :, 1])
        del c
    return out, y


def metrics(W, sets, y, base=None):
    ev = evaluate_weights(W, W, sets["search"]["terms"], sets["score"]["terms"], sets["search"]["mom"],
                          sets["score"]["mom"], y, TAU)
    n = len(y)
    cb, wb, ib = interval_stats(W, sets["quant"], y, torch.zeros(n, dtype=torch.long))
    cu, wu, iu = interval_stats(W, sets["quant"], y)
    cw, ww, iw = interval_stats(W, sets["quant"], y, ev["ctx_score"])
    m = {"benign": ev["benign"].mean(), "uniform": ev["uniform"].mean(), "worst": ev["worst"].mean(),
         "attack_error": ev["attack_error"].mean(), "attack_conf": ev["attack_conf"].mean(),
         "attack_mean": ev["attack_mean"].mean(),
         "benign_cov90": cb.mean(), "benign_width90": wb.mean(), "benign_is90": ib.mean(),
         "uniform_cov90": cu[:, 1:].mean(), "uniform_width90": wu[:, 1:].mean(), "uniform_is90": iu[:, 1:].mean(),
         "worst_cov90": cw.mean(), "worst_width90": ww.mean(), "worst_is90": iw.mean()}
    m = {k: float(v) for k, v in m.items()}
    if base is not None:
        m["benign_ratio"] = m["benign"] / base["benign"]
        m["uniform_ratio"] = m["uniform"] / base["uniform"]
        m["feasible"] = bool(m["benign_ratio"] <= ALLOW and m["uniform_ratio"] <= ALLOW)
    return m, ev


def pattern_W(w, n):
    return torch.as_tensor(np.broadcast_to(np.asarray(w, dtype=np.float32), (CTX.shape[0],)).copy())[None].expand(n, -1)


def gcontext_W(gate, x, ids):
    fc = expert_cache(experts, x, ids, J, CTX, ST["gate_features"], S["gate_features"])
    with torch.no_grad():
        return gate(gate_features(x, CTX, fc["mean"], fc["var"]), None)


# ---------------------------------------------------------------- select (validation only)
if args.stage == "select":
    assert not (OUT / "frozen_selection.json").exists(), "selection already frozen for this seed"
    xt, idt = tensor(sp.train_idx), torch.as_tensor(sp.train_idx)
    trc = expert_cache(experts, xt, idt, J, CTX, ST["train_loss"], S["train_loss"])
    yt = xt[:, J]
    tr_terms = terms_from_cache(trc, yt, fair=False)                      # float32, as in the original Stage B
    p_train = quad_coeffs(crps_terms(trc["samples"][:, :, 0].double(), trc["samples"][:, :, 1].double(),
                                     yt.double()[:, None].expand(-1, CTX.shape[0]), False))  # float64 for the LP
    del trc
    # mask-only candidates (training rows only)
    cands, solver = {}, {}
    for lam in (0.25, 0.5, 0.75, None):
        w, info = solve_mask_weights(p_train, lam, ALLOW)
        cands[f"mask_{lam}"], solver[f"mask_{lam}"] = w, {k: v for k, v in info.items() if k != "history"}
        solver[f"mask_{lam}"]["history"] = info["history"]
    # Gcontext, fixed lambda = 0.5, epoch = 100 (training rows only)
    lam = 0.5

    def loss_fn(W, t):
        c = mixture_crps(W, t)
        return (1 - lam) * (0.5 * c[:, 0].mean() + 0.5 * c[:, 1:].mean()) + lam * c[:, 1:].max(1).values.mean()

    fct = expert_cache(experts, xt, idt, J, CTX, ST["gate_features"], S["gate_features"])
    F_tr = gate_features(xt, CTX, fct["mean"], fct["var"])
    del fct
    with torch.no_grad():
        lw = torch.stack([loss_fn(torch.full((len(yt), CTX.shape[0]), float(w)), tr_terms) for w in GRID])
    w0 = float(GRID[lw.argmin()].clamp(0.02, 0.98))
    torch.manual_seed(1000 * seed + 57)
    gate = GContext(F_tr.shape[-1], w0, 32)
    opt = torch.optim.Adam(gate.parameters(), lr=1e-3, weight_decay=1e-4)
    g = torch.Generator().manual_seed(5000 + seed)
    hist = []
    for epoch in range(1, 101):
        for b in torch.randperm(len(yt), generator=g).split(64):
            loss = loss_fn(gate(F_tr[b], None), {k: v[b] for k, v in tr_terms.items()})
            opt.zero_grad(); loss.backward(); opt.step()
        if epoch % 10 == 0:
            with torch.no_grad():
                hist.append({"epoch": epoch, "train_loss": float(loss_fn(gate(F_tr, None), tr_terms))})
    torch.save(gate.state_dict(), OUT / "gate_Gcontext_l0.5_e100.pt")
    # validation evaluation and selection
    xv, idv = tensor(sp.val_idx), torch.as_tensor(sp.val_idx)
    vs, yv = part_sets(xv, idv, ST["validation"]["search"], ST["validation"]["score"])
    n = len(yv)
    b1, ev_b1 = metrics(pattern_W(0.0, n), vs, yv)
    val = {"B1": b1 | {"benign_ratio": 1.0, "uniform_ratio": 1.0, "feasible": True}}
    per = {"B1": ev_b1}
    wc, cinfo = fine_constant_search(vs["search"]["p"], vs["score"]["p"], ALLOW, 1e-4)
    for name, W in [("B3", pattern_W(1.0, n)), ("constant", pattern_W(wc, n))] + \
                   [(k, pattern_W(v, n)) for k, v in cands.items()] + [("Gcontext", gcontext_W(gate, xv, idv))]:
        val[name], per[name] = metrics(W, vs, yv, b1)
    feas = [k for k in cands if val[k]["feasible"]]
    chosen = None
    for k in cands:  # order: 0.25, 0.5, 0.75, constrained; strict < keeps the earlier one on ties
        if k in feas and (chosen is None or val[k]["worst"] < val[chosen]["worst"]):
            chosen = k
    mask_w = cands[chosen] if chosen else np.zeros(CTX.shape[0])
    selection = {"seed": seed, "constant_w": float(wc), "constant_search": cinfo,
                 "mask_only": {"selected": chosen, "fallback_to_B1": chosen is None, "weights": mask_w.tolist(),
                               "feasible_candidates": feas,
                               "candidates": {k: {"weights": v.tolist(), "solver": solver[k], "validation": val[k]}
                                              for k, v in cands.items()}},
                 "Gcontext": {"lambda": 0.5, "epoch": 100, "w_init": w0, "train_history": hist,
                              "validation_feasible": val["Gcontext"]["feasible"],
                              "gate_sha256": sha(OUT / "gate_Gcontext_l0.5_e100.pt")},
                 "validation": val}
    (OUT / "validation_selection.json").write_text(json.dumps(selection, indent=2, default=float))
    np.savez_compressed(OUT / "validation_per_record.npz", row_id=sp.val_idx, y=yv.numpy(),
                        **{f"{k}__{m}": v.numpy() for k, ev in per.items() for m, v in ev.items() if torch.is_tensor(v)})
    frozen = {"seed": seed, "constant_w": float(wc), "mask_weights": mask_w.tolist(), "mask_selected": chosen,
              "mask_fallback_to_B1": chosen is None,
              "gcontext_gate": "gate_Gcontext_l0.5_e100.pt", "gcontext_gate_sha256": sha(OUT / "gate_Gcontext_l0.5_e100.pt"),
              "validation_selection_sha256": sha(OUT / "validation_selection.json"), **meta,
              "frozen_at_unix": time.time()}
    (OUT / "frozen_selection.json").write_text(json.dumps(frozen, indent=2))
    (OUT / "select_run.json").write_text(json.dumps({**meta, "wall_seconds": time.perf_counter() - T0,
                                                     "peak_rss_mb": peak_mb()}, indent=2))
    print(json.dumps({"seed": seed, "constant_w": wc, "mask_selected": chosen, "mask_weights": np.round(mask_w, 3).tolist(),
                      "Gcontext_val_feasible": val["Gcontext"]["feasible"]}))
    sys.exit(0)

# ---------------------------------------------------------------- test (single evaluation of frozen predictors)
fz = json.loads((OUT / "frozen_selection.json").read_text())
assert fz["validation_selection_sha256"] == sha(OUT / "validation_selection.json")
assert fz["gcontext_gate_sha256"] == sha(OUT / fz["gcontext_gate"])
assert not (OUT / "test_results.json").exists(), "test already evaluated for this seed"
EVAL_IDX = sp.test_idx if args.eval_part == "test" else sp.val_idx
xs, ids = tensor(EVAL_IDX), torch.as_tensor(EVAL_IDX)
ts, ys = part_sets(xs, ids, ST["test"]["search"], ST["test"]["score"])
n = len(ys)
gate = GContext(2 * sp.raw.shape[1] + 4, 0.5, 32)
gate.load_state_dict(torch.load(OUT / fz["gcontext_gate"], weights_only=True))
gate.eval()
b1, ev_b1 = metrics(pattern_W(0.0, n), ts, ys)
res = {"B1": b1 | {"benign_ratio": 1.0, "uniform_ratio": 1.0, "feasible": True}}
per = {"B1": ev_b1}
W_all = {"B1": pattern_W(0.0, n), "B3": pattern_W(1.0, n), "constant": pattern_W(fz["constant_w"], n),
         "mask_only": pattern_W(fz["mask_weights"], n), "Gcontext": gcontext_W(gate, xs, ids)}
for name in ("B3", "constant", "mask_only", "Gcontext"):
    res[name], per[name] = metrics(W_all[name], ts, ys, b1)
rng = np.random.default_rng(876 + seed)
boot_idx = rng.integers(0, n, (2000, n))


def boot(d):
    d = d.numpy()
    bs = d[boot_idx].mean(1)
    return {"diff": float(d.mean()), "low": float(np.quantile(bs, 0.025)), "high": float(np.quantile(bs, 0.975))}


rid = torch.arange(n)
comp = {}
for a, b in [("mask_only", "constant"), ("Gcontext", "mask_only"), ("mask_only", "B1"), ("mask_only", "B3"),
             ("Gcontext", "B1"), ("Gcontext", "constant"), ("constant", "B1"), ("B3", "B1")]:
    comp[f"{a}-{b}"] = {m: boot(per[a][m] - per[b][m]) for m in ("worst", "benign", "uniform", "attack_mean")}
    for src in (a, b):  # identical-mask diagnostics
        k = per[src]["ctx_score"]
        comp[f"{a}-{b}"][f"worst_on_{src}_masks"] = boot(per[a]["crps_all"][rid, k] - per[b]["crps_all"][rid, k])
mo, cst = comp["mask_only-constant"]["worst"], res["mask_only"]
primary = {"mask_only_minus_constant_worst": mo, "mask_only_benign_ratio": cst["benign_ratio"],
           "mask_only_uniform_ratio": cst["uniform_ratio"], "mask_only_is_B1_fallback": fz["mask_fallback_to_B1"],
           "answer_yes": bool(mo["high"] < 0 and cst["benign_ratio"] <= ALLOW and cst["uniform_ratio"] <= ALLOW)}
secondary = {"Gcontext_minus_mask_only_worst": comp["Gcontext-mask_only"]["worst"],
             "Gcontext_benign_ratio": res["Gcontext"]["benign_ratio"], "Gcontext_uniform_ratio": res["Gcontext"]["uniform_ratio"],
             "Gcontext_feasible_on_test": res["Gcontext"]["feasible"]}
out = {"seed": seed, "eval_part": args.eval_part, "frozen_selection": fz, "test": res, "comparisons": comp, "primary": primary, "secondary": secondary,
       **meta, "wall_seconds": time.perf_counter() - T0, "peak_rss_mb": peak_mb()}
(OUT / "test_results.json").write_text(json.dumps(out, indent=2, default=float))
np.savez_compressed(OUT / "test_per_record.npz", row_id=EVAL_IDX, y=ys.numpy(),
                    **{f"{k}__{m}": v.numpy() for k, ev in per.items() for m, v in ev.items() if torch.is_tensor(v)},
                    **{f"{k}__w": W.numpy() for k, W in W_all.items()})
print(json.dumps({"seed": seed, "primary": primary, "secondary": secondary}, indent=1, default=float))
