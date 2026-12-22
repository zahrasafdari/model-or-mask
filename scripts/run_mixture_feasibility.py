"""Validation-only feasibility pilot: mixture of frozen B1/B3 experts and observable gates.

python scripts/run_mixture_feasibility.py --seed 1 --stage verify   # loading, splits, replay, hashes
python scripts/run_mixture_feasibility.py --seed 1 --stage A        # stability check + headroom screen
python scripts/run_mixture_feasibility.py --seed 1 --stage B        # gates (only if Stage A passed)
Outputs: results/mixture_feasibility/seed<k>/. Never evaluates the test split (verify only replays
previously saved test predictions to check expert loading).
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
from src.adaptive_mixture import (GContext, GMask, SampleQuantiles, contexts, evaluate_weights,  # noqa: E402
                                  expert_cache, gate_features, interval_stats, mixture_crps, terms_from_cache)
from src.evaluate import model_summary  # noqa: E402
from src.uvae_adapter import UVAEImputer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--stage", choices=["verify", "A", "B"], required=True)
ap.add_argument("--config", default=str(ROOT / "configs" / "mixture_feasibility.yaml"))
ap.add_argument("--threads", type=int, default=4)
args = ap.parse_args()
torch.set_num_threads(args.threads)
T0 = time.perf_counter()
cfg_bytes = Path(args.config).read_bytes()
CFG_SHA = hashlib.sha256(cfg_bytes).hexdigest()
frozen = Path(args.config + ".sha256").read_text().split()[0]
assert CFG_SHA == frozen, "configuration changed after freezing"
cfg = yaml.safe_load(cfg_bytes)
seed = args.seed
OUT = ROOT / "results" / "mixture_feasibility" / f"seed{seed}"
OUT.mkdir(parents=True, exist_ok=True)
SRC = ROOT / cfg["source_run"]
PS = cfg["per_seed"][seed]
GRID = torch.tensor(cfg["weight_grid"])
ALLOW = cfg["ordinary_risk_allowance"]
TAU = cfg["tau"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def peak_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**20 if sys.platform == "darwin" else r / 2**10


def write(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, default=float))


# ---------------------------------------------------------------- experts and data
ck = {a: SRC / "checkpoints" / f"redwine_s{seed}_{a}.pt" for a in ("B1", "B3")}
for a in ck:
    assert sha(ck[a]) == PS[a], f"checkpoint {a} hash mismatch"
experts = []
for a in ("B1", "B3"):
    imp, st = UVAEImputer.load_checkpoint(ck[a])
    assert st["patch_sets"] == cfg["patch_sets"] and st["seed"] == seed
    imp.model.eval()
    for p in imp.model.parameters():
        p.requires_grad_(False)
    experts.append(imp)
PARAM_SHA = [hashlib.sha256(b"".join(t.numpy().tobytes() for t in e.model.state_dict().values())).hexdigest()
             for e in experts]

split = np.load(SRC / "splits" / f"redwine_s{seed}.npz", allow_pickle=True)
sp = data.load("redwine", seed)
assert all(np.array_equal(split[k], getattr(sp, f"{k}_idx")) for k in ("train", "val", "test"))
assert np.array_equal(split["center"], sp.center) and np.array_equal(split["scale"], sp.scale)
assert sp.hashes() == {"train": PS["split_train"], "val": PS["split_val"], "test": PS["split_test"]}
assert sp.columns[sp.target] == cfg["target"] and int(split["target"]) == sp.target
J = sp.target
center, scale = split["center"], split["scale"]  # saved training-fitted scalers (not refitted)


def tensor(idx):
    return torch.tensor((sp.raw[idx] - center) / scale, dtype=torch.float32)


CTX = contexts(sp.raw.shape[1], J)
assert CTX.shape[0] == 11 and (~CTX[1:]).sum(1).eq(2).all()  # benign + 10 eligible deletions
x_tr, x_va = tensor(sp.train_idx), tensor(sp.val_idx)
id_tr, id_va = torch.as_tensor(sp.train_idx), torch.as_tensor(sp.val_idx)
assert not set(sp.train_idx) & set(sp.val_idx) and not set(sp.train_idx) & set(sp.test_idx)
y_tr, y_va = x_tr[:, J], x_va[:, J]
meta = {"seed": seed, "config_sha256": CFG_SHA, "expert_checkpoint_sha256": PS, "expert_param_sha256": PARAM_SHA,
        "target": cfg["target"], "eligible_features": [c for k, c in enumerate(sp.columns) if k != J],
        "n_train": len(id_tr), "n_val": len(id_va), "split_hashes": sp.hashes()}


def finish(stage, extra):
    now = [hashlib.sha256(b"".join(t.numpy().tobytes() for t in e.model.state_dict().values())).hexdigest()
           for e in experts]
    assert now == PARAM_SHA and all(sha(ck[a]) == PS[a] for a in ck), "expert parameters or files changed"
    write(f"stage{stage}_run.json", {**meta, **extra, "experts_unchanged": True,
                                    "wall_seconds": time.perf_counter() - T0, "peak_rss_mb": peak_mb()})


# ---------------------------------------------------------------- verify
if args.stage == "verify":
    rep = {}
    xt = tensor(sp.test_idx)
    for e, a in enumerate(("B1", "B3")):
        for att in ("none", "score"):
            f = np.load(SRC / "predictions" / f"redwine_s{seed}_{a}_{att}.npz")
            s = model_summary(experts[e], xt, torch.from_numpy(f["mask"]), J, 4096,
                              torch.Generator().manual_seed(4000 + seed))
            rep[f"{a}_{att}"] = {"max_abs_crps": float(np.abs(s["crps"].numpy() - f["crps"]).max()),
                                 "max_abs_mean": float(np.abs(s["mean"].numpy() - f["mean"]).max())}
    print(json.dumps(rep, indent=1))
    finish("verify", {"replay_of_saved_test_predictions": rep,
                      "note": "replay of previously saved predictions only; no new test-set evaluation"})
    sys.exit(0)

S = cfg["draws"]
ST = cfg["streams"]


def val_set(name):
    """Selection/search/score caches for one independent stream set on validation rows."""
    st = ST[name]
    out = {}
    for role in ("diag_select", "search", "score"):
        c = expert_cache(experts, x_va, id_va, J, CTX, st[role], S[role])
        out[role] = {"terms": terms_from_cache(c, y_va), "mom": (c["mean"], c["var"])}
        if role == "score":
            out["quant"] = SampleQuantiles(c["samples"][:, :, 0], c["samples"][:, :, 1])
        del c
    return out


def summarize(w_sel, w_score, sets, label):
    """Primary/secondary metrics of one predictor on one stream set (all weights [n, C])."""
    ev = evaluate_weights(w_sel, w_score, sets["search"]["terms"], sets["score"]["terms"],
                          sets["search"]["mom"], sets["score"]["mom"], y_va, TAU)
    cov_b, wid_b, is_b = interval_stats(w_score, sets["quant"], y_va, torch.zeros(len(y_va), dtype=torch.long))
    cov_u, wid_u, is_u = interval_stats(w_score, sets["quant"], y_va)
    cov_w, wid_w, is_w = interval_stats(w_score, sets["quant"], y_va, ev["ctx_score"])
    m = {"predictor": label, "benign": ev["benign"].mean(), "uniform": ev["uniform"].mean(), "worst": ev["worst"].mean(),
         "attack_error": ev["attack_error"].mean(), "attack_conf": ev["attack_conf"].mean(),
         "attack_mean": ev["attack_mean"].mean(),
         "benign_cov90": cov_b.mean(), "benign_width90": wid_b.mean(), "benign_is90": is_b.mean(),
         "uniform_cov90": cov_u[:, 1:].mean(), "uniform_width90": wid_u[:, 1:].mean(), "uniform_is90": is_u[:, 1:].mean(),
         "worst_cov90": cov_w.mean(), "worst_width90": wid_w.mean(), "worst_is90": is_w.mean(),
         "mean_weight_benign": w_score[:, 0].mean(), "mean_weight_deletions": w_score[:, 1:].mean()}
    return {k: (float(v) if torch.is_tensor(v) else v) for k, v in m.items()}, ev


def feasible(m, b1):
    return m["benign"] <= ALLOW * b1["benign"] + 1e-12 and m["uniform"] <= ALLOW * b1["uniform"] + 1e-12


def boot(diff, B=2000):
    g = np.random.default_rng(876 + seed)
    d = diff.numpy() if torch.is_tensor(diff) else diff
    idx = g.integers(0, len(d), (B, len(d)))
    bs = d[idx].mean(1)
    return {"diff": float(d.mean()), "low": float(np.quantile(bs, 0.025)), "high": float(np.quantile(bs, 0.975))}


n, C = len(y_va), CTX.shape[0]


def const(w):
    return torch.full((n, C), float(w))


# ---------------------------------------------------------------- Stage A
if args.stage == "A":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # (1) approximation stability on a fixed small TRAINING subset (rule fixed in the config:
    #     if triggered at the configured train_loss draws, double them once and record why)
    sub = slice(0, cfg["stability_check"]["rows"])
    xs, ids, ys = x_tr[sub], id_tr[sub], y_tr[sub]

    def stability_at(draws):
        terms = {k: terms_from_cache(expert_cache(experts, xs, ids, J, CTX, ST["stability"][k], s_), ys, fair)
                 for k, (s_, fair) in {"a": (draws, False), "b": (draws, False), "ref": (4096, True)}.items()}
        stab = {k: np.array([[float(c[:, 0].mean()), float(c[:, 1:].mean()), float(c[:, 1:].max(1).values.mean())]
                             for c in (mixture_crps(w, t) for w in GRID)]) for k, t in terms.items()}
        gap = float(np.abs(stab["a"][:, 2] - stab["b"][:, 2]).max())
        return {"rows": cfg["stability_check"]["rows"], "draws": draws,
                "max_abs_Rworst_diff_stream_a_vs_b": gap,
                "max_abs_Rbenign_diff_a_vs_b": float(np.abs(stab["a"][:, 0] - stab["b"][:, 0]).max()),
                "max_abs_Runiform_diff_a_vs_b": float(np.abs(stab["a"][:, 1] - stab["b"][:, 1]).max()),
                "max_abs_Rworst_diff_a_vs_4096_fair": float(np.abs(stab["a"][:, 2] - stab["ref"][:, 2]).max()),
                "worst_deletion_argmax_agreement_vs_4096_at_w0.5": float(
                    (mixture_crps(0.5, terms["a"])[:, 1:].argmax(1) ==
                     mixture_crps(0.5, terms["ref"])[:, 1:].argmax(1)).float().mean()),
                "rule_triggered": gap > 0.005}

    checks = [stability_at(S["train_loss"])]
    if checks[0]["rule_triggered"]:
        checks.append(stability_at(2 * S["train_loss"]))
    stability = {"checks": checks, "train_loss_draws_used": checks[-1]["draws"],
                 "reason": None if len(checks) == 1 else
                 f"rule triggered at {checks[0]['draws']} draws (|dR_worst| = "
                 f"{checks[0]['max_abs_Rworst_diff_stream_a_vs_b']:.4f} > 0.005); doubled once per config"}
    print(json.dumps(stability, indent=1), flush=True)
    write("stageA_stability.json", stability)

    # (2) validation headroom screen, two independent stream sets
    result = {"stability": stability, "sets": {}}
    per_record = {}
    for set_name in ("set1", "set2"):
        sets = val_set(set_name)
        rows = []
        for w in GRID:
            m, ev = summarize(const(w), const(w), sets, f"const_{float(w):.1f}")
            m["w"] = float(w)
            rows.append(m)
            per_record[f"{set_name}_const_{float(w):.1f}"] = ev
        b1, b3 = rows[0], rows[-1]
        feas = [r for r in rows if feasible(r, b1)]
        best = min(feas, key=lambda r: r["worst"])
        # target-informed diagnostic: best grid w per (row, context) on the diag_select stream
        cand = torch.stack([mixture_crps(w, sets["diag_select"]["terms"]) for w in GRID], -1)
        w_diag = GRID[cand.argmin(-1)]
        md, evd = summarize(w_diag, w_diag, sets, "diagnostic_target_informed")
        per_record[f"{set_name}_diagnostic"] = {**evd, "w": w_diag}
        md["feasible"] = feasible(md, b1)
        need = max(0.005, 0.01 * best["worst"])
        gain = best["worst"] - md["worst"]
        result["sets"][set_name] = {"constants": rows, "B1": b1, "B3": b3, "best_feasible_constant": best,
                                    "diagnostic": md, "diag_gain_over_best_constant": gain, "required_gain": need,
                                    "passes": bool(md["feasible"] and gain >= need)}
        ev_best = per_record[f"{set_name}_const_{best['w']:.1f}"]
        result["sets"][set_name]["bootstrap"] = {
            "diag_minus_bestconst_worst": boot(evd["worst"] - ev_best["worst"]),
            "bestconst_minus_B1_worst": boot(ev_best["worst"] - per_record[f"{set_name}_const_0.0"]["worst"]),
            "bestconst_minus_B3_worst": boot(ev_best["worst"] - per_record[f"{set_name}_const_1.0"]["worst"]),
            "B3_minus_B1": {k: boot(per_record[f"{set_name}_const_1.0"][k] - per_record[f"{set_name}_const_0.0"][k])
                            for k in ("benign", "uniform", "worst")}}
        print(set_name, "best feasible constant w=", best["w"], "worst", round(best["worst"], 4), "diag worst",
              round(md["worst"], 4), "feasible", md["feasible"], "gain", round(gain, 4), "need", round(need, 4), flush=True)
        del sets
    result["stage_A_pass"] = all(v["passes"] for v in result["sets"].values())
    result["mc_repeat_gain_difference"] = abs(result["sets"]["set1"]["diag_gain_over_best_constant"] -
                                              result["sets"]["set2"]["diag_gain_over_best_constant"])
    write("stageA_screen.json", result)
    np.savez_compressed(OUT / "stageA_per_record.npz", row_id=sp.val_idx, y=y_va.numpy(),
                        **{f"{k}__{m}": v.numpy() for k, ev in per_record.items() for m, v in ev.items()
                           if torch.is_tensor(v)})
    # trade-off plots
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, key in zip(axes, ("benign", "uniform")):
        for set_name, mk in (("set1", "o-"), ("set2", "s--")):
            r = result["sets"][set_name]
            xs_ = [c[key] for c in r["constants"]]
            ys_ = [c["worst"] for c in r["constants"]]
            ax.plot(xs_, ys_, mk, ms=4, alpha=0.8, label=f"constant w=0..1 ({set_name})")
            ax.plot(r["diagnostic"][key], r["diagnostic"]["worst"], "*", ms=12, label=f"target-informed diagnostic ({set_name})")
        r = result["sets"]["set1"]
        for c in r["constants"][::5]:
            ax.annotate(f"w={c['w']:.1f}", (c[key], c["worst"]), fontsize=7)
        ax.axvline(ALLOW * r["B1"][key], color="gray", ls=":", label="1.02 x B1 allowance")
        ax.set(xlabel=f"{key} CRPS (validation)", ylabel="worst-deletion CRPS (validation)",
               title=f"seed {seed}: worst vs {key}")
    axes[1].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(OUT / "stageA_tradeoff.png", dpi=130)
    finish("A", {"stage_A_pass": result["stage_A_pass"]})
    print("STAGE A PASS:", result["stage_A_pass"])
    sys.exit(0)

# ---------------------------------------------------------------- Stage B
screen = json.loads((OUT / "stageA_screen.json").read_text())
assert screen["stage_A_pass"], "Stage B is only authorized after Stage A passes"
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TRAIN_DRAWS = json.loads((OUT / "stageA_stability.json").read_text())["train_loss_draws_used"]
trc = expert_cache(experts, x_tr, id_tr, J, CTX, ST["train_loss"], TRAIN_DRAWS)
tr_terms = terms_from_cache(trc, y_tr, fair=False)  # empirical-distribution objective
del trc
fc_tr = expert_cache(experts, x_tr, id_tr, J, CTX, ST["gate_features"], S["gate_features"])
fc_va = expert_cache(experts, x_va, id_va, J, CTX, ST["gate_features"], S["gate_features"])
F_tr = gate_features(x_tr, CTX, fc_tr["mean"], fc_tr["var"])
F_va = gate_features(x_va, CTX, fc_va["mean"], fc_va["var"])
CI_tr = torch.arange(C)[None].expand(len(y_tr), C)
CI_va = torch.arange(C)[None].expand(n, C)
sets = {k: val_set(k) for k in ("set1", "set2")}
SB = cfg["stage_B"]


def loss_fn(W, t, lam):
    c = mixture_crps(W, t)
    return (1 - lam) * (0.5 * c[:, 0].mean() + 0.5 * c[:, 1:].mean()) + lam * c[:, 1:].max(1).values.mean()


ref = {k: summarize(const(0.0), const(0.0), sets[k], "B1")[0] for k in sets}
consts = {k: [summarize(const(w), const(w), sets[k], f"const_{float(w):.1f}")[0] | {"w": float(w)} for w in GRID]
          for k in sets}
best_const = {k: min([r for r in consts[k] if feasible(r, ref[k])], key=lambda r: r["worst"]) for k in sets}
runs = []
weights_out = {}
for gname in SB["gates"]:
    for lam in SB["lambdas"]:
        with torch.no_grad():
            lw = torch.stack([loss_fn(torch.full((len(y_tr), C), float(w)), tr_terms, lam) for w in GRID])
        w0 = float(GRID[lw.argmin()].clamp(0.02, 0.98))
        torch.manual_seed(1000 * seed + int(100 * lam) + (0 if gname == "Gmask" else 7))
        gate = GMask(C, w0) if gname == "Gmask" else GContext(F_tr.shape[-1], w0, SB["hidden"])
        opt = torch.optim.Adam(gate.parameters(), lr=SB["optimizer"]["lr"], weight_decay=SB["optimizer"]["weight_decay"])
        g = torch.Generator().manual_seed(5000 + seed)
        hist = []
        for epoch in range(1, SB["optimizer"]["epochs"] + 1):
            for b in torch.randperm(len(y_tr), generator=g).split(SB["optimizer"]["batch_size"]):
                assert set(id_tr[b].tolist()) <= set(sp.train_idx.tolist())  # training rows only
                W = gate(F_tr[b], CI_tr[b])
                loss = loss_fn(W, {k: v[b] for k, v in tr_terms.items()}, lam)
                opt.zero_grad(); loss.backward(); opt.step()
            if epoch in SB["checkpoints"]:
                with torch.no_grad():
                    Wtr = gate(F_tr, CI_tr)
                    Wva = gate(F_va, CI_va)  # recomputed for every candidate deletion
                    rec = {"gate": gname, "lambda": lam, "epoch": epoch, "w_init": w0,
                           "train_loss": float(loss_fn(Wtr, tr_terms, lam))}
                    for k in sets:
                        m, _ = summarize(Wva, Wva, sets[k], f"{gname}_l{lam}_e{epoch}")
                        rec[k] = m | {"feasible": feasible(m, ref[k])}
                    hist.append(rec)
                    weights_out[f"{gname}_l{lam}_e{epoch}"] = Wva.clone()
                    torch.save(gate.state_dict(), OUT / f"gate_{gname}_l{lam}_e{epoch}.pt")
        runs += hist
        print(gname, lam, "w_init", w0, "final set1 worst", round(hist[-1]["set1"]["worst"], 4),
              "feasible", hist[-1]["set1"]["feasible"], flush=True)

selected = {}
for gname in SB["gates"]:
    cands = [r for r in runs if r["gate"] == gname and r["set1"]["feasible"]]
    selected[gname] = min(cands, key=lambda r: r["set1"]["worst"]) if cands else None

report = {"B1": ref, "best_feasible_constant": best_const, "constants": consts, "selected": selected, "runs": runs}
cont = []
per_record = {}
for k in sets:
    W1 = const(best_const[k]["w"])
    _, ev_c = summarize(W1, W1, sets[k], "best_const")
    _, ev_b1 = summarize(const(0.0), const(0.0), sets[k], "B1")
    _, ev_b3 = summarize(const(1.0), const(1.0), sets[k], "B3")
    per_record[f"{k}_best_const"], per_record[f"{k}_B1"], per_record[f"{k}_B3"] = ev_c, ev_b1, ev_b3
    for gname, sel in selected.items():
        if sel is None:
            continue
        W = weights_out[f"{gname}_l{sel['lambda']}_e{sel['epoch']}"]
        _, ev = summarize(W, W, sets[k], gname)
        per_record[f"{k}_{gname}"] = {**ev, "w": W}
        report.setdefault("bootstrap", {}).setdefault(k, {})[gname] = {
            f"minus_best_const_{m}": boot(ev[m] - ev_c[m]) for m in ("worst", "benign", "uniform", "attack_mean")}
        report["bootstrap"][k][gname] |= {f"minus_B1_{m}": boot(ev[m] - ev_b1[m]) for m in ("worst", "benign", "uniform")}
        report["bootstrap"][k][gname] |= {f"minus_B3_{m}": boot(ev[m] - ev_b3[m]) for m in ("worst", "benign", "uniform")}
        # identical masks: score the gate on masks chosen against the best constant, and vice versa
        rid = torch.arange(n)
        report["bootstrap"][k][gname]["common_masks_from_best_const_worst"] = boot(
            ev["crps_all"][rid, ev_c["ctx_score"]] - ev_c["crps_all"][rid, ev_c["ctx_score"]])
        report["bootstrap"][k][gname]["common_masks_from_gate_worst"] = boot(
            ev["crps_all"][rid, ev["ctx_score"]] - ev_c["crps_all"][rid, ev["ctx_score"]])
    if selected.get("Gcontext") and selected.get("Gmask"):
        report["bootstrap"][k]["Gcontext_minus_Gmask"] = {
            m: boot(per_record[f"{k}_Gcontext"][m] - per_record[f"{k}_Gmask"][m]) for m in ("worst", "benign", "uniform")}
for gname, sel in selected.items():
    if sel is None:
        cont.append({"gate": gname, "passes": False, "reason": "no feasible checkpoint on set 1"})
        continue
    W = weights_out[f"{gname}_l{sel['lambda']}_e{sel['epoch']}"]
    imp = {}
    feas2 = True
    for k in sets:
        m, _ = summarize(W, W, sets[k], gname)
        imp[k] = best_const[k]["worst"] - m["worst"]
        feas2 &= feasible(m, ref[k])
    ok = feas2 and imp["set1"] > 0 and imp["set2"] > 0 and min(imp.values()) > abs(imp["set1"] - imp["set2"])
    cont.append({"gate": gname, "lambda": sel["lambda"], "epoch": sel["epoch"], "feasible_both_sets": feas2,
                 "improvement_over_best_const": imp, "passes": bool(ok)})
report["continuation"] = cont
report["continue_to_seeds_2_3"] = any(c["passes"] for c in cont)
write("stageB_report.json", report)
np.savez_compressed(OUT / "stageB_per_record.npz", row_id=sp.val_idx, y=y_va.numpy(),
                    **{f"{k}__{m}": v.numpy() for k, ev in per_record.items() for m, v in ev.items() if torch.is_tensor(v)})
# plots: frontier with gates, and weights by deletion pattern
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
for ax, key in zip(axes[:2], ("benign", "uniform")):
    r = consts["set2"]
    ax.plot([c[key] for c in r], [c["worst"] for c in r], "o-", ms=4, label="constant w (set 2)")
    for rr in runs:
        ax.plot(rr["set2"][key], rr["set2"]["worst"], "x" if rr["gate"] == "Gmask" else "+", color="C1" if rr["gate"] == "Gmask" else "C2",
                alpha=0.4)
    for gname, sel in selected.items():
        if sel:
            ax.plot(sel["set2"][key], sel["set2"]["worst"], "*", ms=13, label=f"selected {gname}")
    ax.axvline(ALLOW * ref["set2"][key], color="gray", ls=":", label="1.02 x B1")
    ax.set(xlabel=f"{key} CRPS (validation, set 2)", ylabel="worst-deletion CRPS", title=f"seed {seed}: worst vs {key}")
axes[1].legend(fontsize=7)
names = ["benign"] + [f"-{sp.columns[k]}" for k in range(len(sp.columns)) if k != J]
for i, (gname, sel) in enumerate(selected.items()):
    if sel:
        W = weights_out[f"{gname}_l{sel['lambda']}_e{sel['epoch']}"].numpy()
        axes[2].boxplot([W[:, c] for c in range(C)], positions=np.arange(C) + 0.2 * i, widths=0.18,
                        patch_artist=True, boxprops=dict(facecolor=f"C{i + 1}", alpha=0.5))
axes[2].axhline(best_const["set2"]["w"], color="gray", ls=":", label="best constant (set 2)")
axes[2].set_xticks(range(C), names, rotation=70, fontsize=7)
axes[2].set(ylabel="gate weight on B3", title="gate weight by deletion pattern (validation)")
fig.tight_layout()
fig.savefig(OUT / "stageB_tradeoff_and_weights.png", dpi=130)
finish("B", {"continue_to_seeds_2_3": report["continue_to_seeds_2_3"]})
print(json.dumps(cont, indent=1))
