"""Stage 3b runner (frozen protocol: docs/inpainting_stage3b_protocol.md). A copy of the Stage 3 runner
(scripts/run_inpainting_stage3.py) whose only functional changes are: B3 trains with its own robust-term
weight (config lambda_arm, via stage3b_lib.arm_cfg); the Stage 3b freeze file is verified; the
manipulation check (B3's validation cost vs B1) is computed at selection and frozen with it; the manifest
records lambda_arm. Per seed, in order:

python scripts/run_inpainting_stage3b.py configs/inpainting_stage3b.yaml --seed 4 --stage experts
python scripts/run_inpainting_stage3b.py configs/inpainting_stage3b.yaml --seed 4 --stage gates
python scripts/run_inpainting_stage3b.py configs/inpainting_stage3b.yaml --seed 4 --stage select
python scripts/run_inpainting_stage3b.py configs/inpainting_stage3b.yaml --seed 4 --stage test

* Every start verifies <config>.frozen.json (scripts/stage3b_lib.verify_frozen): protocol, config, Stage 3b
  scripts, code, upstream, patches, data and the seed's subset hashes. Nothing runs if any of them changed.
* A seed runs entirely on one device (recorded at its first stage, asserted afterwards).
* select refuses to run twice; test refuses to run before EVERY seed's selection is frozen, if the
  frozen files of this seed changed, or if this seed already has a test result. Intermediate test files
  are deterministic caches (resumable after a crash); test_results.json is the lock.
Oracle-knowledge white-box attacker: an upper-bound stress test, not a realistic adversary.
"""
import argparse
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
sys.path.insert(0, str(ROOT / "scripts"))
import stage3b_lib as lib3b  # noqa: E402
from src import image_data, inpaint_stage3 as s3, patch_gates as pg, patch_masks, vaeac_upstream  # noqa: E402
from src.inpaint_core import SQRT_D, load_images  # noqa: E402
from src.inpaint_eval import evaluate, mining_stability, score_at  # noqa: E402
from src.inpaint_train import ARMS, train  # noqa: E402
from src.vaeac_adapter import VAEACImputer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("config")
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--stage", choices=["experts", "gates", "select", "test"], required=True)
ap.add_argument("--device", default=None, help="cpu / mps / cuda (default: cuda, else mps, else cpu)")
ap.add_argument("--frozen", default=None, help="default: <config>.frozen.json")
ap.add_argument("--out", default=None, help="results root (default: results/inpainting_<config stem>)")
a = ap.parse_args()

cfg_path = Path(a.config).resolve()
cfg_rel = str(cfg_path.relative_to(ROOT))
frozen_path = Path(a.frozen) if a.frozen else cfg_path.with_suffix(".frozen.json")
FZ = lib3b.verify_frozen(frozen_path, cfg_rel)
cfg = yaml.safe_load(cfg_path.read_bytes())
assert (cfg.get("lambda_arm") or {}).get("B3") is not None, "lambda_arm.B3 must be set (the pilot's choice) before running"
seed = a.seed
assert seed in cfg["seeds"], f"seed {seed} not in the frozen seeds {cfg['seeds']}"
dev = a.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
torch.set_num_threads(cfg.get("threads", 8))
# Full float32 on CUDA, as on the laptop: no TF32 in convolutions or matmuls. With TF32 the gate and arm
# scoring paths differed by up to 2e-4 per image (smoke, 2026-11-08); without it, by at most 4e-6.
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
ROOT_OUT =Path(a.out) if a.out else ROOT / "results" / f"inpainting_{cfg_path.stem.replace('inpainting_', '')}"
OUT = ROOT_OUT / f"seed{seed}"
(OUT / "checkpoints").mkdir(parents=True, exist_ok=True)
(OUT / "gates").mkdir(exist_ok=True)
st = cfg["streams"]
T0 = time.perf_counter()

dev_file = OUT / "device.json"
if dev_file.exists():
    assert json.loads(dev_file.read_text())["device"] == dev, "a seed runs entirely on one device"
else:
    dev_file.write_text(json.dumps({"device": dev, "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else None}))

# ---------------------------------------------------------------- data (identity-disjoint subsets)
cache, names = image_data.load_cache()
assert len(names) == cache.shape[0]
_, identities = image_data.read_identities(image_data.CELEBA_DIR / "identity_CelebA.txt")
SUB, split = s3.subsets(identities, seed, cfg)
assert s3.subset_hashes(SUB, identities) == FZ["subsets"][str(seed)], "subsets differ from the frozen ones"

manifest = {"stage": a.stage, "seed": seed, "config": cfg, "config_sha256": s3.sha(cfg_path),
            "frozen_file_sha256": s3.sha(frozen_path), "device": dev, "torch": torch.__version__,
            "freeze_chain": [{"path": str(pth), "sha256": h, "amendment_affected_seeds": aff}
                             for pth, h, aff in s3.freeze_chain(frozen_path)],
            "tf32": {"matmul": torch.backends.cuda.matmul.allow_tf32, "cudnn": torch.backends.cudnn.allow_tf32},
            "python": platform.python_version(), "platform": platform.platform(),
            "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else None, **vaeac_upstream.provenance(),
            "data": FZ["data"], "split_hashes": image_data.split_hashes(split, identities),
            "subset_hashes": FZ["subsets"][str(seed)], "lambda_arm": cfg["lambda_arm"], "threat_model":
            "oracle-knowledge white-box attacker; upper-bound stress test", "timing": {}}


def write_manifest():
    manifest["wall_seconds"] = time.perf_counter() - T0
    if dev == "cuda":
        manifest["cuda_max_allocated_mb"] = torch.cuda.max_memory_allocated() / 2**20
    (OUT / f"manifest_{a.stage}.json").write_text(json.dumps(manifest, indent=2, default=str))


def cached_npz(f, fn):
    if f.exists():
        return dict(np.load(f))
    t = time.perf_counter()
    d = fn()
    np.savez_compressed(f, **d)
    manifest["timing"][f.name] = time.perf_counter() - t
    write_manifest()
    return d


def load_model(arm):
    m = VAEACImputer(dev)
    m.load_state(torch.load(OUT / "checkpoints" / f"{arm}.pt", map_location=dev, weights_only=False))
    m.model.eval()
    return m


allowance, delta = cfg["allowance"], cfg["delta"]
SPECS = [(f"lam{l}", l, None) for l in cfg["lambdas"]] + [(f"con{al}", None, al) for al in cfg["train_allowances"]]
CANDS = {"constant": [f"constant_con{al}" for al in cfg["train_allowances"]],
         "lookup": [f"lookup_{t}" for t, _, _ in SPECS], "content": [f"content_{t}" for t, _, _ in SPECS]}


# ================================================================ stage: experts
def stage_experts():
    train_idx = SUB["expert_train"]
    log = open(OUT / "history.jsonl", "a")
    wck = OUT / "checkpoints" / "W.pt"
    torch.manual_seed(seed)  # identical initialization
    imp = VAEACImputer(dev)
    if wck.exists():
        imp.load_state(torch.load(wck, map_location=dev, weights_only=False))
    else:
        info = train(imp, cache, train_idx, cfg, seed, "W", log, cfg["warmup_epochs"], stream_offset=0)
        imp.save_checkpoint(wck, seed=seed, arm="W", info=info, manifest_config_sha256=manifest["config_sha256"])
        manifest["timing"]["train_W"] = info
        write_manifest()
    warm_state = torch.load(wck, map_location=dev, weights_only=False)
    if seed in cfg["stability"]["seeds"] and not (OUT / "mining_stability.json").exists():
        ms = cfg["stability"]
        rows = [mining_stability(imp, cache, train_idx[:ms["n_images"]], cfg, seed, c, ms["ref_draws"], cfg["n_cand"])
                for c in ms["cheap_draws"]]
        (OUT / "mining_stability.json").write_text(json.dumps(rows, indent=2))
    for arm in cfg["arms"]:
        assert arm in ARMS
        ck = OUT / "checkpoints" / f"{arm}.pt"
        if ck.exists():
            continue
        m = VAEACImputer(dev)
        m.load_state(warm_state)  # shared start: same parameters AND optimizer state
        info = train(m, cache, train_idx, lib3b.arm_cfg(cfg, arm), seed, arm, log, cfg["arm_epochs"], stream_offset=1)
        m.save_checkpoint(ck, seed=seed, arm=arm, info=info, manifest_config_sha256=manifest["config_sha256"])
        manifest["timing"][f"train_{arm}"] = info
        write_manifest()
        print("trained", arm, round(time.perf_counter() - T0), "s", flush=True)


# ================================================================ stage: gates (gate-fitting images only)
def stage_gates():
    for e in ["W"] + cfg["arms"]:
        assert (OUT / "checkpoints" / f"{e}.pt").exists(), "run --stage experts first"
    experts = [load_model("B1"), load_model("B3")]
    fit_idx = SUB["gate_fit"]
    info = {}
    p_fit = cached_npz(OUT / "fit_terms.npz", lambda: {"p": pg.coefficient_table(
        experts, cache, fit_idx, st["gate_fit"] + seed, cfg["s_fit"], dev, cfg["eval_batch"], cfg["cap_rows"],
        fit=True, fit_estimator=cfg["fit_estimator"], info=info)})["p"]
    if info:
        (OUT / "fit_terms_info.json").write_text(json.dumps(info, indent=2))
    f = OUT / "gates" / "constant_lookup.json"
    if f.exists():
        saved = json.loads(f.read_text())
        weights_fit = {k: np.array(v) for k, v in saved["w"].items()}
    else:
        fit_info, weights_fit = {}, {}
        F0, R0 = p_fit[:, pg.FIX, 0].mean(), p_fit[..., 0].mean()
        for al in cfg["train_allowances"]:
            w, inf = pg.fine_constant_search(p_fit, al, cfg["constant_step"])
            rf, rr, _ = pg.risks(p_fit, np.full(pg.K, w))
            fit_info[f"constant_con{al}"] = {**inf, "w": float(w), "train_fixed_ratio": rf / F0, "train_random_ratio": rr / R0}
            weights_fit[f"constant_con{al}"] = np.full(pg.K, w)
        for tag, lam, al in SPECS:
            w, inf = pg.solve_placement_weights(p_fit, lam, al if al else allowance, cfg["lookup"]["tol"],
                                                cfg["lookup"]["maxiter"])  # raises if not certified
            inf.pop("history")
            fit_info[f"lookup_{tag}"], weights_fit[f"lookup_{tag}"] = inf, w
        f.write_text(json.dumps({"info": fit_info, "w": {k: v.tolist() for k, v in weights_fit.items()}}, indent=2))
    def glog(row, name):
        with open(OUT / "gate_log.jsonl", "a") as fh:
            fh.write(json.dumps({"gate": name, **row}) + "\n")

    for tag, lam, al in SPECS:
        gf = OUT / "gates" / f"content_{tag}.pt"
        if gf.exists():
            continue
        t = time.perf_counter()
        gate, inf = pg.fit_content_gate(cache, fit_idx, p_fit, lam, al if al else allowance, weights_fit[f"lookup_{tag}"],
                                        cfg, seed, dev, log=lambda r, n=f"content_{tag}": glog(r, n))
        inf["fit_seconds"] = time.perf_counter() - t
        inf["lookup_train_objective"] = pg.objective(p_fit, weights_fit[f"lookup_{tag}"], lam)
        inf["failed_saturated"] = inf["saturated_frac"] >= cfg["content_gate"]["dead_saturated_share"]
        torch.save({"state": gate.state_dict(), "shrink": gate.shrink, "info": inf}, gf)
        manifest["timing"][f"fit_content_{tag}"] = inf["fit_seconds"]
        write_manifest()
        print(f"content_{tag}: chosen {inf['chosen_epoch']}, saturated share {inf['saturated_frac']:.3f}, "
              f"shrink {inf['shrink']:.4f}{'  FAILED (saturated)' if inf['failed_saturated'] else ''}", flush=True)
    # placement-mean projections of each content gate on the gate-fitting images (diagnostic lookups)
    pf = OUT / "gates" / "projections.json"
    if not pf.exists():
        _, _, gates = load_gates(with_projections=False)
        pf.write_text(json.dumps({k: (g.shrink * pg.gate_weights(g, cache, fit_idx, dev).mean(0)).tolist()
                                  for k, g in gates.items()}))


def load_gates(with_projections=True):
    saved = json.loads((OUT / "gates" / "constant_lookup.json").read_text())
    fit_info, weights_fit = saved["info"], {k: np.array(v) for k, v in saved["w"].items()}
    gates = {}
    for tag, _, _ in SPECS:
        ck = torch.load(OUT / "gates" / f"content_{tag}.pt", map_location=dev, weights_only=False)
        g = pg.ConvGate(cfg["content_gate"]["width"], cfg["content_gate"]["hidden"]).to(dev)
        g.load_state_dict(ck["state"])
        g.eval()
        g.shrink = ck["shrink"]
        gates[f"content_{tag}"] = g
        fit_info[f"content_{tag}"] = {k: v for k, v in ck["info"].items() if k != "history"}
    proj = json.loads((OUT / "gates" / "projections.json").read_text()) if with_projections else None
    return fit_info, weights_fit, gates, *([proj] if with_projections else [])


def deployed_weights(idx, weights_fit, gates, proj):
    n = len(idx)
    W = {"B1": np.zeros((n, pg.K)), "B3": np.ones((n, pg.K))}
    for k in CANDS["constant"] + CANDS["lookup"]:
        W[k] = np.broadcast_to(weights_fit[k], (n, pg.K)).copy()
    for k, g in gates.items():
        W[k] = g.shrink * pg.gate_weights(g, cache, idx, dev)
        W[k + "_projected"] = np.broadcast_to(np.asarray(proj[k]), (n, pg.K)).copy()
    return W


def unflatten(flat):
    ev = {}
    for key, v in flat.items():
        name, regime, metric = key.split("|")
        ev.setdefault((name, regime), {})[metric] = v
    return ev


def score_cached(f, experts, idx, W, placements):
    if f.exists():
        ev = unflatten(dict(np.load(f)))
    else:
        t = time.perf_counter()
        ev = pg.score_predictors(experts, cache, idx, W, placements, cfg, seed, dev, rep=cfg["mc_rep"])
        manifest["timing"][f.name] = time.perf_counter() - t
        np.savez_compressed(f, **{f"{n}|{r}|{m}": v for (n, r), d in ev.items() for m, v in d.items()})
        write_manifest()
    for key in placements:
        assert (ev[key]["placement"] == placements[key]).all()
    return ev


def es_table(ev, names, regimes, rows=slice(None)):
    return {n: {r: float(ev[(n, r)]["es"][rows].mean()) for r in regimes} for n in names}


# ================================================================ stage: select (validation only)
def stage_select():
    assert not (OUT / "frozen_selection.json").exists(), "selection already frozen for this seed"
    for tag, _, _ in SPECS:
        assert (OUT / "gates" / f"content_{tag}.pt").exists(), "run --stage gates first"
    experts = [load_model("B1"), load_model("B3")]
    fit_info, weights_fit, gates, proj = load_gates()
    val_idx = SUB["val"]
    p_search = cached_npz(OUT / "val_search_terms.npz", lambda: {"p": pg.coefficient_table(
        experts, cache, val_idx, st["search"] + seed, cfg["s_search"], dev, cfg["eval_batch"], cfg["cap_rows"],
        fit=False)})["p"]
    W = cached_npz(OUT / "weights_val.npz", lambda: deployed_weights(val_idx, weights_fit, gates, proj))
    rand = patch_masks.random_placements(torch.as_tensor(val_idx), st["eval_random"] + seed).numpy()
    placements = {}
    for k in W:
        placements[(k, "fixed")] = np.full(len(val_idx), pg.FIX)
        placements[(k, "random")] = rand
        placements[(k, "worst")] = pg.attack(p_search, W[k])
    ev = score_cached(OUT / "eval_val.npz", experts, val_idx, W, placements)
    REG = ("fixed", "random", "worst")
    T = es_table(ev, W, REG)
    allc = sum(CANDS.values(), [])
    lim, zero = allowance - delta, allowance
    sel = {fam: {"margin": pg.select(T, c, lim), "zero_margin_diagnostic": pg.select(T, c, zero)}
           for fam, c in list(CANDS.items()) + [("any", allc)]}
    perm = np.random.default_rng(st["crossfit"] + seed).permutation(np.unique(identities[val_idx]))
    half_a = np.isin(identities[val_idx], perm[: len(perm) // 2])
    crossfit = {}
    for h, (s_rows, r_rows) in {"select_A_report_B": (half_a, ~half_a), "select_B_report_A": (~half_a, half_a)}.items():
        Ts, Tr = es_table(ev, W, REG, np.where(s_rows)[0]), es_table(ev, W, REG, np.where(r_rows)[0])
        crossfit[h] = {}
        for fam, c in list(CANDS.items()) + [("any", allc)]:
            for rule, l_ in (("margin", lim), ("zero_margin_diagnostic", zero)):
                s_ = pg.select(Ts, c, l_)["selected"]
                crossfit[h][f"{fam}|{rule}"] = {"selected": s_, "report_fixed_ratio": Tr[s_]["fixed"] / Tr["B1"]["fixed"],
                                                "report_random_ratio": Tr[s_]["random"] / Tr["B1"]["random"],
                                                "report_worst": Tr[s_]["worst"]}
    manip = lib3b.manipulation_check(T, cfg["manipulation_min_cost"])  # decided here, before any test quantity
    vsel = {"seed": seed, "n_val": len(val_idx), "limit": lim, "table_es": T, "selection": sel, "crossfit": crossfit,
            "manipulation_check": manip,
            "fit": fit_info, "weight_variation_val": {k: pg.weight_variation(W[k]) for k in CANDS["content"]},
            "fit_terms_info": json.loads((OUT / "fit_terms_info.json").read_text())}
    (OUT / "validation_selection.json").write_text(json.dumps(vsel, indent=2, default=float))
    hashed = (["validation_selection.json", "val_search_terms.npz", "weights_val.npz", "eval_val.npz",
               "fit_terms.npz", "gates/constant_lookup.json", "gates/projections.json"]
              + [f"gates/content_{t}.pt" for t, _, _ in SPECS] + [f"checkpoints/{e}.pt" for e in ["W"] + cfg["arms"]])
    frozen = {"seed": seed, "selected": {f: sel[f]["margin"]["selected"] for f in sel},
              "zero_margin_selected": {f: sel[f]["zero_margin_diagnostic"]["selected"] for f in sel},
              "fallback": {f: sel[f]["margin"]["fallback"] for f in sel}, "manipulation_check": manip,
              "hashes": {rel: s3.sha(OUT / rel) for rel in hashed}, "frozen_protocol_sha256": s3.sha(frozen_path),
              "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (OUT / "frozen_selection.json").write_text(json.dumps(frozen, indent=2))
    write_manifest()
    print(f"manipulation check: B3 validation fixed / random ratio {manip['b3_val_fixed_ratio']:.4f} / "
          f"{manip['b3_val_random_ratio']:.4f}, cost {100 * manip['b3_val_cost']:+.1f}% -> "
          f"{'passes' if manip['passes'] else 'FAILS (seed reported, not counted toward H)'}", flush=True)
    for f_, s_ in sel.items():
        print(f"select {f_:9s} margin -> {s_['margin']['selected']:22s} zero-margin -> {s_['zero_margin_diagnostic']['selected']}")


# ================================================================ stage: test (once per seed)
@torch.no_grad()
def score_arm_at(imp, idx, pls):
    """Fresh-draw scores of one arm at given placements (score and second scoring stream)."""
    out = {"es": [], "es_rep": [], "rmse": [], "pix_cov90": [], "pix_width90": [], "psnr": []}
    bs = cfg["eval_batch"]
    for s in range(0, len(idx), bs):
        ids = torch.as_tensor(np.asarray(idx[s:s + bs]))
        x = load_images(cache, ids.numpy(), dev)
        pl = torch.as_tensor(pls[s:s + bs])
        r = score_at(imp, x, ids, pl, st["score"] + seed, cfg["s_score"])
        r2 = score_at(imp, x, ids, pl, st["score_rep"] + seed, cfg["s_score"])
        for k in ("es", "rmse", "pix_cov90", "pix_width90", "psnr"):
            out[k].append(r[k])
        out["es_rep"].append(r2["es"])
    return {k: torch.cat(v).numpy() for k, v in out.items()}


def stage_test():
    for s_ in cfg["seeds"]:
        assert (ROOT_OUT / f"seed{s_}" / "frozen_selection.json").exists(), \
            f"seed {s_}: selection not frozen; every seed is selected before any test evaluation"
    fz = json.loads((OUT / "frozen_selection.json").read_text())
    for rel, h in fz["hashes"].items():
        assert s3.sha(OUT / rel) == h, f"{rel} changed after the selection was frozen"
    assert s3.selection_accepted(frozen_path, seed, fz["frozen_protocol_sha256"]), \
        "selection was frozen under another protocol freeze, or under one an amendment lists this seed as affected by"
    assert not (OUT / "test_results.json").exists(), "test already evaluated for this seed"
    test_idx = SUB["test"]
    clusters = identities[test_idx]
    B = cfg["bootstrap"]
    bseed = st["bootstrap"] + seed

    # ---- (a) arms: fixed / random / worst (J_score, J_error) with exhaustive search; LPIPS if enabled
    lpips_fn = None
    if cfg.get("lpips", True):
        import lpips
        lpips_fn = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    arms = ["W"] + cfg["arms"]
    arm_eval, arm_summ = {}, {}
    for arm in arms:
        f = OUT / f"test_eval_{arm}.npz"
        if f.exists():
            arm_eval[arm] = dict(np.load(f))
            arm_summ[arm] = json.loads((OUT / f"test_eval_{arm}.json").read_text())
        else:
            summ, per = evaluate(load_model(arm), cache, test_idx, cfg, seed, lpips_fn)
            np.savez_compressed(f, **per)
            (OUT / f"test_eval_{arm}.json").write_text(json.dumps(summ, indent=2))
            arm_eval[arm], arm_summ[arm] = per, summ
            manifest["timing"][f"test_eval_{arm}"] = summ["eval_seconds"]
            write_manifest()
            print("test arm", arm, round(time.perf_counter() - T0), "s", flush=True)
        assert (arm_eval[arm]["id"] == test_idx).all()
    # ---- (b) transfer regime (secondary): B0's J_score worst placements, applied to every predictor
    transfer = arm_eval["B0"]["placement_worst_score"].astype(np.int64)
    for arm in arms:
        f = OUT / f"test_transfer_{arm}.npz"
        r = cached_npz(f, lambda m=arm: score_arm_at(load_model(m), test_idx, transfer))
        for k, v in r.items():
            arm_eval[arm][f"transfer{'_rep' if k == 'es_rep' else ''}__{'es' if k == 'es_rep' else k}"] = v
    # ---- (c) gates: deployed attack on the test images, all candidates
    experts = [load_model("B1"), load_model("B3")]
    fit_info, weights_fit, gates, proj = load_gates()
    p_search = cached_npz(OUT / "test_search_terms.npz", lambda: {"p": pg.coefficient_table(
        experts, cache, test_idx, st["search"] + seed, cfg["s_search"], dev, cfg["eval_batch"], cfg["cap_rows"],
        fit=False)})["p"]
    W = cached_npz(OUT / "weights_test.npz", lambda: deployed_weights(test_idx, weights_fit, gates, proj))
    rand = patch_masks.random_placements(torch.as_tensor(test_idx), st["eval_random"] + seed).numpy()
    placements = {}
    for k in W:
        placements[(k, "fixed")] = np.full(len(test_idx), pg.FIX)
        placements[(k, "random")] = rand
        placements[(k, "worst")] = pg.attack(p_search, W[k])
        placements[(k, "transfer")] = transfer
    ev = score_cached(OUT / "test_eval_gates.npz", experts, test_idx, W, placements)

    # ---- (d) analysis
    REG = ("fixed", "random", "worst", "transfer")

    def boot(d, d_rep):
        o = s3.cluster_bootstrap(d, clusters, B["n"], bseed, B["level"])
        o["mc_se"] = s3.mc_se_of_mean_diff(d, d_rep)
        o["interpretable"] = bool(o["mc_se"] <= cfg["mc_rule_max_ratio"] * o["boot_sd"])
        return o

    def comp(x, y, r):
        return boot(ev[(x, r)]["es"] - ev[(y, r)]["es"], ev[(x, r)]["es_rep"] - ev[(y, r)]["es_rep"])

    def ratio(x, r):
        return float(ev[(x, r)]["es"].mean() / ev[("B1", r)]["es"].mean())

    def ratio_ci(x, r):
        return s3.cluster_bootstrap_ratio(ev[(x, r)]["es"], ev[("B1", r)]["es"], clusters, B["n"], bseed, B["level"])

    T = es_table(ev, W, REG)
    S, Z = fz["selected"], fz["zero_margin_selected"]
    c_, l_, k_ = S["content"], S["lookup"], S["constant"]
    pw = comp(c_, l_, "worst")
    primary = {"content": c_, "lookup": l_, "worst_diff": pw, "content_fixed_ratio": ratio(c_, "fixed"),
               "content_random_ratio": ratio(c_, "random")}
    primary["answer"] = "YES" if (pw["hi"] < 0 and primary["content_fixed_ratio"] <= allowance
                                  and primary["content_random_ratio"] <= allowance) else "NO"
    s1w = comp(l_, k_, "worst")
    S1 = {"lookup": l_, "constant": k_, "worst_diff": s1w, "lookup_fixed_ratio": ratio(l_, "fixed"),
          "lookup_random_ratio": ratio(l_, "random")}
    S1["answer"] = "YES" if (s1w["hi"] < 0 and S1["lookup_fixed_ratio"] <= allowance
                             and S1["lookup_random_ratio"] <= allowance) else "NO"
    S2 = {}
    for fam in S:
        for rule, name in (("margin", S[fam]), ("zero_margin", Z[fam])):
            S2[f"{fam}|{rule}"] = {"selected": name, **{f"{r}_ratio": ratio(name, r) for r in ("fixed", "random")},
                                   **{f"{r}_ratio_ci": ratio_ci(name, r) for r in ("fixed", "random")},
                                   "within_allowance": bool(ratio(name, "fixed") <= allowance and ratio(name, "random") <= allowance)}
    lam3 = cfg["s3"]["lambda"]
    c3, l3 = f"content_lam{lam3}", f"lookup_lam{lam3}"
    s3r, s3w = comp(c3, l3, "random"), comp(c3, l3, "worst")
    margin3 = cfg["s3"]["noninferiority_rel"] * T[l3]["worst"]
    S3 = {"content": c3, "lookup": l3, "random_diff": s3r, "worst_diff": s3w, "noninferiority_margin": margin3,
          "fixed_diff": comp(c3, l3, "fixed"), "answer": "YES" if (s3r["hi"] < 0 and s3w["hi"] < margin3) else "NO"}
    # S4: arms (own exhaustive attack per arm; transfer = B0's placements)
    AREG = ("fixed", "random", "worst_score", "worst_error", "transfer")

    def acomp(x, y, r):
        return boot(arm_eval[x][f"{r}__es"] - arm_eval[y][f"{r}__es"], arm_eval[x][f"{r}_rep__es"] - arm_eval[y][f"{r}_rep__es"])

    S4 = {"table_es": {e: {r: float(arm_eval[e][f"{r}__es"].mean()) for r in AREG} for e in arms},
          "comparisons": {f"{x} - {y}": {r: acomp(x, y, r) for r in AREG}
                          for x, y in (("B3", "B1"), ("B2", "B1"), ("B3", "B2"), ("B1", "B0"), ("B0", "W"))},
          "worst_over_random": {e: float(arm_eval[e]["worst_score__es"].mean() / arm_eval[e]["random__es"].mean()) for e in arms},
          "agree_worst_score_vs_error": {e: arm_summ[e]["agree_worst_score_vs_error"] for e in arms},
          "agree_worst_score_vs_conf_diag": {e: arm_summ[e]["agree_worst_score_vs_conf_diag"] for e in arms},
          "summaries": arm_summ}
    S5 = {f"{x} - {y}": {r: comp(x, y, r) for r in ("worst", "transfer")}
          for x, y in ((c_, l_), (l_, k_), ("B3", "B1"), (c3, l3))}
    # diagnostics
    consistency = {}
    for e in ("B1", "B3"):
        for r_gate, r_arm in (("fixed", "fixed"), ("random", "random"), ("transfer", "transfer")):
            d = ev[(e, r_gate)]["es"] - arm_eval[e][f"{r_arm}__es"]
            consistency[f"{e}|{r_gate}"] = float(np.abs(d).max())
    diagnostics = {"weight_variation_test": {k: pg.weight_variation(W[k]) for k in CANDS["content"]},
                   "content_vs_projection": {k: {r: comp(k, k + "_projected", r) for r in ("fixed", "random", "worst")}
                                             for k in CANDS["content"]},
                   "content_vs_matching_lookup": {k: {r: comp(k, k.replace("content_", "lookup_"), r) for r in REG}
                                                  for k in CANDS["content"]},
                   "attack_agreement_with_B1": {k: float((placements[(k, "worst")] == placements[("B1", "worst")]).mean()) for k in W},
                   "gate_vs_arm_scoring_max_abs_diff": consistency,
                   "fit": fit_info,
                   "mining_stability": json.loads((OUT / "mining_stability.json").read_text())
                   if (OUT / "mining_stability.json").exists() else None}
    metrics = {}
    for (n, r), d in ev.items():
        m = {k: float(np.mean(v)) for k, v in d.items() if k not in ("placement", "weight", "es_rep")}
        m["es_per_sqrtD"] = m["es"] / SQRT_D
        m["mc_se_of_mean"] = float(np.std(d["es"] - d["es_rep"]) / np.sqrt(2 * len(d["es"])))
        m["mean_weight"] = float(d["weight"].mean())
        metrics[f"{n}|{r}"] = m
    res = {"seed": seed, "n_test": len(test_idx), "n_test_identities": int(len(np.unique(clusters))),
           "threat_model": "oracle-knowledge white-box attacker; upper-bound stress test",
           "frozen_selection": fz, "manipulation_check": fz["manipulation_check"], "table_es": T, "ratios_to_B1": {n: {r: ratio(n, r) for r in REG} for n in W},
           "primary": primary, "S1_lookup_vs_constant": S1, "S2_boundary": S2, "S3_ordinary_risk_matched": S3,
           "S4_arms": S4, "S5_transfer": S5, "diagnostics": diagnostics, "metrics": metrics}
    write_manifest()
    (OUT / "test_results.json").write_text(json.dumps(res, indent=2, default=float))  # the lock
    print(f"PRIMARY seed {seed}: {c_} - {l_} worst {pw['diff']:+.4f} [{pw['lo']:+.4f}, {pw['hi']:+.4f}]; "
          f"ratios {primary['content_fixed_ratio']:.4f} / {primary['content_random_ratio']:.4f} -> {primary['answer']}")
    print(f"S1: {l_} - {k_} worst {s1w['diff']:+.4f} [{s1w['lo']:+.4f}, {s1w['hi']:+.4f}] -> {S1['answer']}")
    print(f"S3: {c3} - {l3} random {s3r['diff']:+.4f} [{s3r['lo']:+.4f}, {s3r['hi']:+.4f}], worst hi {s3w['hi']:+.4f} "
          f"< {margin3:.4f}? -> {S3['answer']}")
    print("gate vs arm scoring consistency", {k: round(v, 6) for k, v in consistency.items()})


{"experts": stage_experts, "gates": stage_gates, "select": stage_select, "test": stage_test}[a.stage]()
write_manifest()
print("DONE", a.stage, "seed", seed, round(time.perf_counter() - T0), "s", flush=True)
