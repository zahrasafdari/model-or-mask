"""Inpainting Stage 2 runner (gate feasibility): constant, 64-weight lookup and content gates
mixing the Stage 1 experts B1 and B3. One seed, validation only; never touches the test split.

python scripts/run_inpainting_gates.py configs/inpainting_gates_smoke.yaml --device mps
python scripts/run_inpainting_gates.py configs/inpainting_gates_pilot.yaml --device cuda
Outputs results/<config name>/: manifest.json, fit_terms.npz, val_search_terms.npz, gates/,
weights_val.npz, eval_val.npz, summary.json, gate_log.jsonl. Resumable (cached terms and gates).
Oracle-knowledge white-box attacker: an upper-bound stress test, not a realistic adversary.
"""
import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import image_data, patch_gates as pg, patch_masks, vaeac_upstream  # noqa: E402
from src.inpaint_core import SQRT_D  # noqa: E402
from src.vaeac_adapter import VAEACImputer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("config")
ap.add_argument("--device", default=None)
ap.add_argument("--out", default=None)
a = ap.parse_args()
cfg_path = Path(a.config)
cfg_bytes = cfg_path.read_bytes()
sha_file = Path(str(cfg_path) + ".sha256")
if sha_file.exists():
    assert hashlib.sha256(cfg_bytes).hexdigest() == sha_file.read_text().split()[0], "config changed after freezing"
cfg = yaml.safe_load(cfg_bytes)
dev = a.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
torch.set_num_threads(cfg.get("threads", 8))
OUT = Path(a.out) if a.out else ROOT / "results" / f"inpainting_{cfg_path.stem.replace('inpainting_', '')}"
(OUT / "gates").mkdir(parents=True, exist_ok=True)
T0 = time.perf_counter()
SRC = ROOT / cfg["source"]
src_manifest = json.loads((SRC / "manifest.json").read_text())
seed = cfg["seed"]
assert src_manifest["config"]["seed"] == seed, "Stage 2 seed must match the Stage 1 run it mixes"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def log(row):
    with open(OUT / "gate_log.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")


# ---------------------------------------------------------------- rows (same subsets as Stage 1)
cache, names = image_data.load_cache()
_, identities = image_data.read_identities(image_data.CELEBA_DIR / "identity_CelebA.txt")
sub = np.load(SRC / "subset_ids.npz")
train_idx, val_idx = sub["train"], sub["val"]
assert not set(identities[train_idx]) & set(identities[val_idx])
fit_idx = np.sort(np.random.default_rng(cfg["streams"]["fit_rows"] + seed).permutation(train_idx)[:cfg["n_fit"]])
val_idx = val_idx[:cfg.get("n_val", len(val_idx))]
n_val = len(val_idx)
code = {str(p.relative_to(ROOT)): sha(p) for p in sorted((ROOT / "src").glob("*.py")) + [Path(__file__)]}
manifest = {"config": cfg, "config_sha256": hashlib.sha256(cfg_bytes).hexdigest(), "device": dev,
            "torch": torch.__version__, "python": platform.python_version(), "platform": platform.platform(),
            "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else None, **vaeac_upstream.provenance(),
            "source": cfg["source"], "source_config_sha256": src_manifest["config_sha256"],
            "source_device": src_manifest["device"],
            "expert_checkpoints": {e: sha(SRC / "checkpoints" / f"{e}.pt") for e in ("B1", "B3")},
            "data_cache_sha256": (image_data.CACHE / "images.npy.sha256").read_text().split()[0],
            "rows": {"fit": hashlib.sha256(fit_idx.tobytes()).hexdigest()[:16],
                     "val": hashlib.sha256(val_idx.tobytes()).hexdigest()[:16], "n_fit": len(fit_idx), "n_val": n_val},
            "code_sha256": code, "timing": {}}


def write_manifest():
    manifest["wall_seconds"] = time.perf_counter() - T0
    if dev == "cuda":
        manifest["cuda_max_allocated_mb"] = torch.cuda.max_memory_allocated() / 2**20
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))


experts = []
for e in ("B1", "B3"):
    m = VAEACImputer(dev)
    m.load_state(torch.load(SRC / "checkpoints" / f"{e}.pt", map_location=dev, weights_only=False))
    m.model.eval()
    experts.append(m)


def cached(name, fn):
    f = OUT / name
    if f.exists():
        return np.load(f)["p"]
    t = time.perf_counter()
    p = fn()
    np.savez_compressed(f, p=p)
    manifest["timing"][name] = time.perf_counter() - t
    write_manifest()
    return p


st = cfg["streams"]
fit_terms_info = {}
if cfg.get("reuse_fit_terms_from") and not (OUT / "fit_terms.npz").exists():
    # the fitting terms depend only on the experts, rows, stream, s_fit and estimator, none of which changed
    src_dir = ROOT / cfg["reuse_fit_terms_from"]
    src_cfg = json.loads((src_dir / "manifest.json").read_text())["config"]
    assert all(src_cfg.get(k) == cfg.get(k) for k in ("source", "seed", "n_fit", "s_fit", "fit_estimator",
                                                       "eval_batch", "cap_rows")) and \
        all(src_cfg["streams"][s] == st[s] for s in ("gate_fit", "fit_rows"))
    for fn in ("fit_terms.npz", "fit_terms_info.json"):
        (OUT / fn).write_bytes((src_dir / fn).read_bytes())
    manifest["fit_terms_reused_from"] = {"path": cfg["reuse_fit_terms_from"], "sha256": sha(src_dir / "fit_terms.npz")}
p_fit = cached("fit_terms.npz", lambda: pg.coefficient_table(
    experts, cache, fit_idx, st["gate_fit"] + seed, cfg["s_fit"], dev, cfg["eval_batch"], cfg["cap_rows"], fit=True,
    fit_estimator=cfg.get("fit_estimator", "vstat"), info=fit_terms_info))
if fit_terms_info:
    (OUT / "fit_terms_info.json").write_text(json.dumps(fit_terms_info, indent=2))
manifest["fit_terms_info"] = json.loads((OUT / "fit_terms_info.json").read_text()) if (OUT / "fit_terms_info.json").exists() else None
if cfg.get("reuse_search_terms_from") and not (OUT / "val_search_terms.npz").exists():
    # the validation search terms depend only on the experts, rows, stream and s_search, none of which changed
    src_terms = ROOT / cfg["reuse_search_terms_from"] / "val_search_terms.npz"
    src_cfg = json.loads((ROOT / cfg["reuse_search_terms_from"] / "manifest.json").read_text())["config"]
    assert all(src_cfg[k] == cfg[k] for k in ("source", "seed", "s_search", "eval_batch")) and \
        src_cfg["streams"]["search"] == st["search"] and src_cfg.get("n_val") == cfg.get("n_val")
    (OUT / "val_search_terms.npz").write_bytes(src_terms.read_bytes())
    manifest["val_search_terms_reused_from"] = {"path": cfg["reuse_search_terms_from"], "sha256": sha(src_terms)}
p_search = cached("val_search_terms.npz", lambda: pg.coefficient_table(
    experts, cache, val_idx, st["search"] + seed, cfg["s_search"], dev, cfg["eval_batch"], cfg["cap_rows"], fit=False))
print("terms ready", round(time.perf_counter() - T0), "s", flush=True)

# ---------------------------------------------------------------- fit gates on training rows
allowance, delta = cfg["allowance"], cfg["delta"]
fit_info, weights_fit = {}, {}
cands = {"constant": [], "lookup": [], "content": []}
specs = [(f"lam{l}", l, None) for l in cfg["lambdas"]] + [(f"con{al}", None, al) for al in cfg["train_allowances"]]

f = OUT / "gates" / "constant_lookup.json"
if f.exists():
    saved = json.loads(f.read_text())
    fit_info, weights_fit = saved["info"], {k: np.array(v) for k, v in saved["w"].items()}
else:
    t = time.perf_counter()
    for al in cfg["train_allowances"]:
        w, info = pg.fine_constant_search(p_fit, al, cfg["constant_step"])
        fit_info[f"constant_con{al}"], weights_fit[f"constant_con{al}"] = info, np.full(pg.K, w)
    for tag, lam, al in specs:
        w, info = pg.solve_placement_weights(p_fit, lam, al if al else allowance, cfg["lookup"]["tol"],
                                             cfg["lookup"]["maxiter"])
        info.pop("history")
        fit_info[f"lookup_{tag}"], weights_fit[f"lookup_{tag}"] = info, w
    manifest["timing"]["fit_constant_lookup"] = time.perf_counter() - t
    f.write_text(json.dumps({"info": fit_info, "w": {k: v.tolist() for k, v in weights_fit.items()}}, indent=2))
cands["constant"] = [f"constant_con{al}" for al in cfg["train_allowances"]]
cands["lookup"] = [f"lookup_{tag}" for tag, _, _ in specs]
F0, R0 = p_fit[:, pg.FIX, 0].mean(), p_fit[..., 0].mean()
for k in cands["constant"]:
    rf, rr, rw = pg.risks(p_fit, weights_fit[k])
    fit_info[k].update({"w": float(weights_fit[k][0]), "train_fixed_ratio": rf / F0, "train_random_ratio": rr / R0})

gates = {}
for tag, lam, al in specs:
    name = f"content_{tag}"
    gf = OUT / "gates" / f"{name}.pt"
    gate = pg.ConvGate(cfg["content_gate"]["width"], cfg["content_gate"]["hidden"]).to(dev)
    if gf.exists():
        ck = torch.load(gf, map_location=dev, weights_only=False)
        gate.load_state_dict(ck["state"])
        gate.shrink, info = ck["shrink"], ck["info"]
    else:
        t = time.perf_counter()
        gate, info = pg.fit_content_gate(cache, fit_idx, p_fit, lam, al if al else allowance,
                                         weights_fit[f"lookup_{tag}"], cfg, seed, dev,
                                         log=lambda r, n=name: log({"gate": n, **r}))
        info["fit_seconds"] = time.perf_counter() - t
        torch.save({"state": gate.state_dict(), "shrink": gate.shrink, "info": info}, gf)
        manifest["timing"][f"fit_{name}"] = info["fit_seconds"]
        write_manifest()
    gates[name] = gate
    fit_info[name] = {k: v for k, v in info.items() if k != "history"}
    # same-objective comparison with the lookup it was initialized from (training rows)
    fit_info[name]["lookup_train_objective"] = pg.objective(p_fit, weights_fit[f"lookup_{tag}"], lam)
    cands["content"].append(name)
print("gates fitted", round(time.perf_counter() - T0), "s", flush=True)
for name in cands["content"]:
    fi = fit_info[name]
    print(f"{name:24s} chosen {fi.get('chosen_epoch')}  saturated share {fi.get('saturated_frac', float('nan')):.3f}"
          f"  shrink {fi['shrink']:.4f}", flush=True)

# ---------------------------------------------------------------- weights on validation (deployed)
wf = OUT / "weights_val.npz"
if wf.exists():
    W = dict(np.load(wf))
else:
    W = {"B1": np.zeros((n_val, pg.K)), "B3": np.ones((n_val, pg.K))}
    for k in cands["constant"] + cands["lookup"]:
        W[k] = np.broadcast_to(weights_fit[k], (n_val, pg.K)).copy()
    for k, g in gates.items():
        W[k] = g.shrink * pg.gate_weights(g, cache, val_idx, dev)
        # diagnostic only (not selectable): the gate's placement means on TRAINING rows, as a lookup
        W[k + "_projected"] = np.broadcast_to(g.shrink * pg.gate_weights(g, cache, fit_idx, dev).mean(0),
                                              (n_val, pg.K)).copy()
    np.savez_compressed(wf, **W)
variation = {k: pg.weight_variation(W[k]) for k in cands["content"]}

# ---------------------------------------------------------------- deployed attack + fresh scoring
placements = {}
fixed = np.full(n_val, pg.FIX)
rand = patch_masks.random_placements(torch.as_tensor(val_idx), st["eval_random"] + seed).numpy()
for k in W:
    placements[(k, "fixed")] = fixed
    placements[(k, "random")] = rand
    placements[(k, "worst")] = pg.attack(p_search, W[k])
ef = OUT / "eval_val.npz"
if ef.exists():
    flat = dict(np.load(ef))
    ev = {}
    for key, v in flat.items():
        name, regime, metric = key.split("|")
        ev.setdefault((name, regime), {})[metric] = v
else:
    t = time.perf_counter()
    ev = pg.score_predictors(experts, cache, val_idx, W, placements, cfg, seed, dev, rep=cfg["mc_rep"])
    manifest["timing"]["score_validation"] = time.perf_counter() - t
    np.savez_compressed(ef, **{f"{n}|{r}|{m}": v for (n, r), d in ev.items() for m, v in d.items()})
for key in placements:
    assert (ev[key]["placement"] == placements[key]).all()

# ---------------------------------------------------------------- tables, selection, comparisons
REG = ("fixed", "random", "worst")


def table(rows):
    return {n: {r: float(ev[(n, r)]["es"][rows].mean()) for r in REG} for n in W}


def paired(a, b, regime, rows=slice(None)):
    x = ev[(a, regime)]["es"][rows] - ev[(b, regime)]["es"][rows]
    return {"diff": float(x.mean()), "se": float(x.std(ddof=1) / np.sqrt(len(x))),
            "ratio": float(ev[(a, regime)]["es"][rows].mean() / ev[(b, regime)]["es"][rows].mean())}


allrows = np.arange(n_val)
T = table(allrows)
limit, zero = allowance - delta, allowance
sel = {fam: {"margin": pg.select(T, c, limit), "zero_margin_diagnostic": pg.select(T, c, zero)}
       for fam, c in cands.items()}
sel["any"] = {"margin": pg.select(T, sum(cands.values(), []), limit),
              "zero_margin_diagnostic": pg.select(T, sum(cands.values(), []), zero)}

# cross-fit: identity-disjoint halves of validation; select on one half, report on the other
perm = np.random.default_rng(st["crossfit"] + seed).permutation(np.unique(identities[val_idx]))
half_a = np.isin(identities[val_idx], perm[: len(perm) // 2])
crossfit = {}
for h, (s_rows, r_rows) in {"select_A_report_B": (half_a, ~half_a), "select_B_report_A": (~half_a, half_a)}.items():
    Ts, Tr = table(np.where(s_rows)[0]), table(np.where(r_rows)[0])
    crossfit[h] = {}
    for fam, c in list(cands.items()) + [("any", sum(cands.values(), []))]:
        for rule, lim in (("margin", limit), ("zero_margin_diagnostic", zero)):
            s = pg.select(Ts, c, lim)["selected"]
            crossfit[h][f"{fam}|{rule}"] = {"selected": s, "report_fixed_ratio": Tr[s]["fixed"] / Tr["B1"]["fixed"],
                                            "report_random_ratio": Tr[s]["random"] / Tr["B1"]["random"],
                                            "report_worst": Tr[s]["worst"]}

S_ = {f: sel[f]["margin"]["selected"] for f in cands}
comparisons = {}
for a_, b_ in [(S_["lookup"], S_["constant"]), (S_["content"], S_["lookup"]), (S_["content"], S_["constant"]),
               (S_["constant"], "B1"), (S_["lookup"], "B1"), (S_["content"], "B1"), ("B3", "B1")]:
    comparisons[f"{a_} - {b_}"] = {r: paired(a_, b_, r) for r in REG}
for k in cands["content"]:
    comparisons[f"{k} - {k}_projected"] = {r: paired(k, k + "_projected", r) for r in REG}
    tag = k.replace("content_", "")
    comparisons[f"{k} - lookup_{tag}"] = {r: paired(k, f"lookup_{tag}", r) for r in REG}

metrics = {}
for (n, r), d in ev.items():
    m = {k: float(np.mean(v)) for k, v in d.items() if k not in ("placement", "weight", "es_rep")}
    m["es_per_sqrtD"] = m["es"] / SQRT_D
    m["record_se"] = float(d["es"].std(ddof=1) / np.sqrt(len(d["es"])))
    if "es_rep" in d:
        m["mc_se_of_mean"] = float(np.std(d["es"] - d["es_rep"]) / np.sqrt(2 * len(d["es"])))
    m["mean_weight"] = float(d["weight"].mean())
    metrics[f"{n}|{r}"] = m

# Stage 1 consistency: B1/B3 fixed and random scoring reuses Stage 1's draws exactly
consistency = {}
for e in ("B1", "B3"):
    s1 = np.load(SRC / f"eval_{e}.npz")
    assert (s1["id"][: n_val] == val_idx).all()
    for r in ("fixed", "random"):
        d = ev[(e, r)]["es"] - s1[f"{r}__es"][: n_val]
        consistency[f"{e}|{r}"] = {"max_abs_diff": float(np.abs(d).max()), "mean_diff": float(d.mean())}

summary = {"n_fit": len(fit_idx), "n_val": n_val, "allowance": allowance, "delta": delta, "limit": limit,
           "threat_model": "oracle-knowledge white-box attacker; upper-bound stress test",
           "table_es": T, "metrics": metrics, "fit": fit_info, "selection": sel, "crossfit": crossfit,
           "comparisons": comparisons, "weight_variation": variation, "stage1_consistency": consistency,
           "attack_agreement_with_B1": {k: float((placements[(k, "worst")] == placements[("B1", "worst")]).mean())
                                        for k in W}}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2))
write_manifest()

print(f"{'predictor':28s} {'fixed':>7s} {'random':>7s} {'worst':>7s}  ratios vs B1")
for n in W:
    print(f"{n:28s} {T[n]['fixed']:7.4f} {T[n]['random']:7.4f} {T[n]['worst']:7.4f}  "
          f"{T[n]['fixed'] / T['B1']['fixed']:.3f} {T[n]['random'] / T['B1']['random']:.3f} {T[n]['worst'] / T['B1']['worst']:.3f}")
for f_, s in sel.items():
    print(f"select {f_:9s} margin -> {s['margin']['selected']:24s} zero-margin -> {s['zero_margin_diagnostic']['selected']}")
for k, v in variation.items():
    print(f"{k:24s} within-placement share of weight variance {v['within_share']:.3f}")
for k, v in comparisons.items():
    print(f"{k:44s} worst {v['worst']['diff']:+.4f} ± {v['worst']['se']:.4f}")
print("stage1 consistency", {k: round(v["max_abs_diff"], 6) for k, v in consistency.items()})
print("DONE", round(time.perf_counter() - T0), "s")
