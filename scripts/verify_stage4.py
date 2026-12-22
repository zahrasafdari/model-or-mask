"""Independent check of the Stage 4 results (docs/stage4_protocol.md). It imports neither scripts/run_stage4.py
nor scripts/analyze_stage4.py; it reuses only the data-split code (checked against the Stage 3/3b frozen hashes)
and the model class, and re-derives everything else with its own short implementations.

    python scripts/verify_stage4.py                                  # record, data, arrays, analysis (CPU, minutes)
    python scripts/verify_stage4.py --replay-batches 2 --device mps  # + draws regenerated and rescored
    python scripts/verify_stage4.py --replay-fit --device cuda       # + the widening fits redone (GPU)
    python scripts/verify_stage4.py --config configs/stage4_smoke.yaml --smoke [--replay-batches 1]

  record     the config holds the protocol's stated values; the freeze covers the protocol, config, both Stage 4
             scripts and every src/*.py, and every file is unchanged; the data cache's SHA-256 is the frozen one;
             no seed output predates the freeze; each manifest names that freeze, CUDA with TF32 off, the frozen
             config, the evaluation-image hash and the lookup; one card for all seeds, seeds in order (launch log)
  data       Stage 3/3b subsets recomputed = frozen hashes; evaluation images re-chosen from the protocol's
             definition = the stored ids and the protocol's counts; every eligible person keeps min(5, own images);
             none of their people is in the seed's Stage 3/3b test arrays, expert-training, gate-fitting or
             validation subsets; the fitting images re-chosen = the recorded hash, and share no person
  arrays     merged arrays = the chunks; expected keys (no LOOKUP when the lookup fell back to B1); shapes;
             finite; coverage on the k/192 grid; each widened width = the fitted factor x B1's, at every position
  fit        factors on the declared grid; boundary hits as recorded
  analysis   every recorded quantity, change against B1, H1-H3 value, interval and answer, the secondaries and the
             summary rule recomputed; intervals reproduced from the same resamples with own resampling code; an
             independent bootstrap (another stream) with any answer that would change reported (WARN); the
             tables.md rows regenerated and found
  replay     random sampling batches per seed: draws regenerated from the checkpoints with own noise keys and own
             masking (hidden pixels zeroed by assignment), scored in float64 with own code (explicit widening,
             explicit mixture terms, own quantiles, own Bernoulli coins), compared with every stored array. Leakage:
             the runner's sampling path with each hidden square replaced by noise gives identical draws.
  fit replay the three widening fits recomputed from fresh draws with own code, compared with fit.json.
Prints one line per check and writes <results>/summary/verification[_replay][_fit].json. Exit 1 if any check fails.
"""
import argparse
import hashlib
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import image_data, inpaint_stage3 as s3  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("results", nargs="?", default=None)
ap.add_argument("--config", default="configs/stage4.yaml")
ap.add_argument("--smoke", action="store_true", help="a smoke run: skip the freeze and protocol-value checks")
ap.add_argument("--replay-batches", type=int, default=0)
ap.add_argument("--replay-fit", action="store_true")
ap.add_argument("--device", default="cpu")
A = ap.parse_args()

G, K, D, LATENT, PATCH = 8, 64, 192, 256, 8
ROW, COL = np.arange(K) // G, np.arange(K) % G
_er, _ec = np.isin(ROW, [0, G - 1]), np.isin(COL, [0, G - 1])
REG = {"corner": _er & _ec, "border": (_er | _ec) & ~(_er & _ec), "interior": ~(_er | _ec)}
assert [int(v.sum()) for v in REG.values()] == [4, 24, 36]
REG_ID = np.select([REG["corner"], REG["border"]], [0, 1], 2)
PRED_ORDER = ["B1", "B3", "LOOKUP", "W_width", "W_hedge", "W_recal"]

PROTOCOL = {"seeds": [1, 2, 3, 4, 5, 6], "max_images_per_person": 5, "n_fit_images": 500, "s_search": 16,
            "s_score": 200, "s_fit": 64, "scale_grid": {"start": 0.8, "stop": 2.5, "step": 0.05}, "level": 0.9,
            "streams": {"search": 21000, "score": 22000, "mix_coin": 23000, "fit": 24000, "bootstrap": 26000,
                        "choose_eval": 31000, "choose_fit": 32000},
            "bootstrap": {"n": 2000, "level": 0.95},
            "hypotheses": {"h1_gap_points": 5.0, "h2_share": 0.5, "h3_share": 0.5}}
PROTOCOL_COUNTS = {1: (1804, 414), 2: (1779, 415), 3: (1724, 407), 4: (1679, 401), 5: (1694, 397), 6: (1646, 385)}
INDEP_BOOT_STREAM, REPLAY_STREAM, LEAK_STREAM = 27000, 28000, 29000

CHECKS = []


def check(seed, name, ok, detail=""):
    st = {True: "PASS", False: "FAIL"}.get(ok, ok)
    CHECKS.append({"seed": seed, "check": name, "status": st, "detail": detail})
    print(f"[{st}] {'seed ' + str(seed) if seed is not None else 'all   '}: {name}"
          + (f"  ({detail})" if detail not in ("", None) else ""), flush=True)


def sha_file(p, chunk=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def ids_sha(a):
    return hashlib.sha256(np.asarray(a).astype(np.int64).tobytes()).hexdigest()[:16]


def close(a, b, rtol=1e-9, atol=1e-12):
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, dict):
        return isinstance(b, dict) and set(a) == set(b) and all(close(a[k], b[k], rtol, atol) for k in a)
    if isinstance(a, (list, tuple, np.ndarray)):
        a, b = np.asarray(a, float), np.asarray(b, float)
        return a.shape == b.shape and bool(np.allclose(a, b, rtol=rtol, atol=atol))
    if isinstance(a, str) or isinstance(b, str):
        return a == b
    return bool(np.isclose(float(a), float(b), rtol=rtol, atol=atol))


def pctl(x, level):
    a = 100 * (1 - level) / 2
    lo, hi = np.percentile(x, [a, 100 - a])
    return [float(lo), float(hi)]


def parse_frozen_at(s):
    s = re.sub(r" ([+-]\d\d)$", r" \g<1>00", s.strip())
    try:
        return datetime.strptime(s, "%Y-%m-%d %H:%M:%S %z").timestamp()
    except ValueError:
        return None


# ------------------------------------------------------------------------------------------------ setup
cfg_path = (ROOT / A.config) if not Path(A.config).is_absolute() else Path(A.config)
cfg = yaml.safe_load(cfg_path.read_bytes())
RES = Path(A.results) if A.results else ROOT / cfg["out"]
if A.smoke:
    assert "smoke" in cfg["out"], "--smoke needs a smoke config"
FZ = ROOT / "configs" / "stage4.frozen.json"
print(f"verifying {RES} with {cfg_path.relative_to(ROOT)}{' (smoke)' if A.smoke else ''}", flush=True)

complete = []
for s in cfg["seeds"]:
    if not (RES / f"seed{s}" / "manifest.json").exists():
        break
    complete.append(s)
pending = [s for s in cfg["seeds"] if s not in complete]
check(None, "complete seeds (manifest present), taken in order", bool(complete),
      f"complete {complete}" + (f"; not complete {pending}" if pending else ""))

# ------------------------------------------------------------------------------------------------ record
if A.smoke:
    check(None, "protocol values, freeze and data fingerprint", "SKIP", "smoke run")
    fz_epoch = None
else:
    bad = {k: [cfg.get(k), v] for k, v in PROTOCOL.items() if cfg.get(k) != v}
    check(None, "config values = the protocol's stated values", not bad,
          bad or "seeds, sizes, draws, grid, level, streams, bootstrap, thresholds")
    exp = {s: ("configs/inpainting_full.yaml" if s <= 3 else "configs/inpainting_stage3b.yaml",
               f"results/inpainting_full/seed{s}" if s <= 3 else f"results/inpainting_stage3b/seed{s}")
           for s in PROTOCOL["seeds"]}
    check(None, "seeds 1-3 use the Stage 3 models, seeds 4-6 the Stage 3b models",
          all((cfg["stage_of_seed"][s]["config"], cfg["stage_of_seed"][s]["dir"]) == exp[s] for s in exp))
    fz = json.loads(FZ.read_text())
    want = ["docs/stage4_protocol.md", "configs/stage4.yaml", "scripts/run_stage4.py", "scripts/analyze_stage4.py"] \
        + sorted(f"src/{p.name}" for p in (ROOT / "src").glob("*.py"))
    check(None, "freeze covers the protocol, config, both Stage 4 scripts and every src/*.py",
          sorted(fz["files"]) == sorted(want), f"{len(fz['files'])} files")
    changed = [r for r, h in fz["files"].items() if sha_file(ROOT / r) != h]
    check(None, "every frozen file unchanged since the freeze", not changed, changed or "all hashes match")
    check(None, "protocol file marked FROZEN", "FROZEN" in (ROOT / "docs/stage4_protocol.md").read_text().splitlines()[0])
    data_sha = sha_file(image_data.CACHE / "images.npy")
    check(None, "SHA-256 of the image cache = the frozen data fingerprint", data_sha == fz["data_images_sha256"],
          data_sha[:16])
    fz_epoch = parse_frozen_at(fz["frozen_at"])
    check(None, "freeze time readable", fz_epoch is not None or "WARN", fz["frozen_at"])

# ------------------------------------------------------------------------------------------------ data
cache, _ = image_data.load_cache()
_, ident = image_data.read_identities(image_data.CELEBA_DIR / "identity_CelebA.txt")
grid = np.round(cfg["scale_grid"]["start"] + cfg["scale_grid"]["step"] *
                np.arange(int(round((cfg["scale_grid"]["stop"] - cfg["scale_grid"]["start"]) /
                                    cfg["scale_grid"]["step"])) + 1), 6)
SEED = {}
gpus, launch_ok = set(), None

for s in complete:
    sdir_out = RES / f"seed{s}"
    sc = cfg["stage_of_seed"][s]
    scfg = yaml.safe_load((ROOT / sc["config"]).read_bytes())
    sdir = ROOT / sc["dir"]
    sub, split = s3.subsets(ident, s, scfg)
    fz3 = json.loads((ROOT / sc["frozen"]).read_text())
    check(s, "Stage 3/3b subsets recomputed = their frozen hashes", s3.subset_hashes(sub, ident) == fz3["subsets"][str(s)])

    # evaluation images: test-split people never in the seed's Stage 3/3b test evaluation, <= max per person
    used = np.unique(ident[sub["test"]])
    pool = split["test"][~np.isin(ident[split["test"]], used)]
    order = np.random.default_rng(cfg["streams"]["choose_eval"] + s).permutation(pool)
    allowed = set(np.unique(ident[pool])[: cfg["max_people"]].tolist()) if cfg.get("max_people") else None
    taken, keep = {}, []
    for i in order.tolist():
        p = int(ident[i])
        if (allowed is None or p in allowed) and taken.get(p, 0) < cfg["max_images_per_person"]:
            keep.append(i)
            taken[p] = taken.get(p, 0) + 1
    ev = np.array(sorted(keep), dtype=np.int64)
    ev_people = np.unique(ident[ev])
    d = dict(np.load(sdir_out / "eval_arrays.npz"))
    check(s, "evaluation images re-chosen from the protocol's definition = the stored ids",
          d["ids"].shape == ev.shape and bool((d["ids"] == ev).all()), f"{len(ev)} images, {len(ev_people)} people")
    pool_people, pool_cnt = np.unique(ident[pool], return_counts=True)
    elig = pool_people if allowed is None else pool_people[np.isin(pool_people, list(allowed))]
    got = {int(p): int(c) for p, c in zip(*np.unique(ident[ev], return_counts=True))}
    elig_set = set(elig.tolist())
    cap_ok = all(got.get(int(p), 0) == min(cfg["max_images_per_person"], int(c))
                 for p, c in zip(pool_people, pool_cnt) if int(p) in elig_set)
    check(s, "every eligible person keeps min(cap, own images); nobody else", cap_ok and len(got) == len(elig))
    if not A.smoke:
        check(s, "image and people counts = the protocol's table", (len(ev), len(ev_people)) == PROTOCOL_COUNTS[s],
              f"{len(ev)} / {len(ev_people)}")
    s3_ids = set()
    for f in sorted(sdir.glob("test_*.npz")):
        z = np.load(f)
        if "id" in z.files:
            s3_ids |= set(z["id"].tolist())
    check(s, "the Stage 3/3b test arrays hold exactly the seed's test subset", s3_ids == set(sub["test"].tolist()),
          f"{len(s3_ids)} ids")
    overlap = {k: int(np.isin(ev_people, ident[v]).sum()) for k, v in
               (("stage3_test_arrays", np.array(sorted(s3_ids))), ("expert_train", sub["expert_train"]),
                ("gate_fit", sub["gate_fit"]), ("val", sub["val"]), ("train_split", split["train"]),
                ("val_split", split["val"]))}
    check(s, "no evaluation person in any Stage 3/3b test array, training, gate-fitting or validation set",
          not any(overlap.values()), overlap)
    fitj = json.loads((sdir_out / "fit.json").read_text())
    fit_ids = np.sort(np.random.default_rng(cfg["streams"]["choose_fit"] + s).permutation(sub["gate_fit"])
                      [: cfg["n_fit_images"]]).astype(np.int64)
    check(s, "fitting images re-chosen = the recorded hash; none shares a person with the evaluation images",
          ids_sha(fit_ids) == fitj["fit_ids_sha"] and fitj["n_fit_images"] == cfg["n_fit_images"]
          and not np.isin(ident[fit_ids], ev_people).any(), f"{len(fit_ids)} images")

    sel = json.loads((sdir / "frozen_selection.json").read_text())["selected"]["lookup"]
    lname = None if sel == "B1" else sel
    w = None
    if lname:
        w = np.array(json.loads((sdir / "gates" / "constant_lookup.json").read_text())["w"][lname], dtype=float)
        check(s, "lookup weights = the deployed Stage 3/3b test weights",
              w.shape == (K,) and np.allclose(w, np.load(sdir / "weights_test.npz")[lname][0]), lname)

    # ---------------------------------------------------------------- record (per seed)
    man = json.loads((sdir_out / "manifest.json").read_text())
    check(s, "manifest: evaluation-image hash, counts and lookup as re-derived",
          man["eval_ids_sha"] == ids_sha(ev) and man["n_eval_images"] == len(ev)
          and man["n_eval_people"] == len(ev_people) and man["lookup"] == lname, f"lookup {lname}")
    if not A.smoke:
        check(s, "manifest: frozen freeze file, not smoke, CUDA with TF32 off, frozen config",
              man["frozen_file_sha256"] == sha_file(FZ) and man["smoke"] is False and man["device"] == "cuda"
              and man["tf32_off"] is True and man["config"] == json.loads(json.dumps(cfg, default=str)), man.get("gpu"))
        gpus.add(man.get("gpu"))
        first = min(p.stat().st_mtime for p in sdir_out.iterdir())
        if fz_epoch is not None:
            check(s, "no output of this seed predates the freeze", first > fz_epoch,
                  f"first output {datetime.fromtimestamp(first).isoformat(timespec='seconds')}")

    # ---------------------------------------------------------------- arrays
    chunks = sorted(sdir_out.glob("eval_chunk_*.npz"))
    ck = [dict(np.load(f)) for f in chunks]
    cat = {k: np.concatenate([c[k] for c in ck]) for k in ck[0]}
    check(s, "merged arrays = the chunks; identities = the identity file's",
          len(chunks) == -(-len(ev) // cfg["chunk_images"]) and set(cat) | {"identities"} == set(d)
          and all(np.array_equal(cat[k], d[k]) for k in cat) and np.array_equal(d["identities"], ident[d["ids"]]),
          f"{len(chunks)} chunks")
    preds = [p for p in PRED_ORDER if p != "LOOKUP" or lname]
    want_keys = {f"{t}__{p}" for p in preds for t in ("es_search", "es_score", "cov", "width")} | {"ids", "identities"}
    check(s, "expected arrays present (LOOKUP only with a lookup)", set(d) == want_keys,
          sorted(set(d) ^ want_keys) or f"{len(preds)} predictors")
    arr_ok = all(d[k].shape == (len(ev), K) and np.isfinite(d[k]).all() for k in want_keys - {"ids", "identities"})
    covs = np.stack([d[f"cov__{p}"] for p in preds])
    check(s, "every array [images, 64] and finite; coverage in [0, 1] on the k/192 grid",
          arr_ok and covs.min() >= 0 and covs.max() <= 1 and np.abs(covs * D - np.round(covs * D)).max() < 1e-3)
    f_w = np.asarray(fitj["W_width_per_position"], float)
    f_h = np.array([fitj["W_hedge_per_region"][r] for r in REG])[REG_ID]
    f_r = np.array([fitj["W_recal_per_region"][r] for r in REG])[REG_ID]
    for name, fac in (("W_width", f_w), ("W_hedge", f_h), ("W_recal", f_r)):
        err = float(np.abs(d[f"width__{name}"] / d["width__B1"] / fac[None, :] - 1).max())
        check(s, f"{name}: stored width = fitted factor x B1's width at every position", err < 1e-4,
              f"max rel err {err:.1e}")

    # ---------------------------------------------------------------- fit structure
    on_grid = lambda v: bool(np.isclose(grid, v, atol=1e-9).any())  # noqa: E731
    hits = {k: [r for r in REG if np.isclose(fitj[f"{k}_per_region"][r], grid[[0, -1]], atol=1e-9).any()]
            for k in ("W_recal", "W_hedge")}
    check(s, "fit: grid as declared; region factors on it; boundary hits as recorded",
          np.allclose(fitj["grid"], grid) and all(on_grid(v) for k in ("W_recal", "W_hedge")
                                                   for v in fitj[f"{k}_per_region"].values())
          and hits == fitj["boundary_hits"] and f_w.shape == (K,) and np.isfinite(f_w).all() and f_w.min() > 0,
          f"W-hedge {fitj['W_hedge_per_region']}, W-recal {fitj['W_recal_per_region']}, "
          f"W-width {f_w.min():.3f}-{f_w.max():.3f}, boundary {hits}")
    SEED[s] = {"d": d, "ev": ev, "lname": lname, "w": w, "preds": preds, "fit": fitj, "fit_ids": fit_ids,
               "sdir": sdir, "factors": {"W_width": f_w, "W_hedge": f_h, "W_recal": f_r}}

if not A.smoke and complete:
    check(None, "one GPU model for all seeds", len(gpus) == 1, sorted(map(str, gpus)))
    lg = RES / "logs" / "launch.log"
    if lg.exists():
        t = lg.read_text()
        buses = set(re.findall(r"start on (\S+)", t))
        starts = [int(x) for x in re.findall(r"seed (\d) start", t)]
        check(None, "launch log: one card, seeds started in order 1, 2, ...", len(buses) == 1
              and starts[: len(complete)] == complete, f"card {sorted(buses)}, seed starts {starts}")
    else:
        check(None, "launch log", "SKIP", "logs/launch.log not present")


# ------------------------------------------------------------------------------------------------ analysis
def boot_counts(rng, n_id, B):
    """Resample counts [B, n_id]: how often each person is drawn in each bootstrap resample."""
    idx = rng.integers(0, n_id, size=(B, n_id))
    return np.stack([np.bincount(r, minlength=n_id) for r in idx]).astype(float)


def recompute(d, preds, inv, n_id, C, half):
    n = len(inv)
    cnt = np.bincount(inv, minlength=n_id).astype(float)
    W = C @ cnt
    q, qb = {}, {}
    for p in preds:
        es = d[f"es_score__{p}"].astype(np.float64)
        sel = np.argmax(d[f"es_search__{p}"], axis=1)
        piw_i = es[np.arange(n), sel]
        R = es.mean(0)
        per_id = np.stack([np.bincount(inv, weights=es[:, m], minlength=n_id) for m in range(K)], 1)
        Rb = (C @ per_id) / W[:, None]
        cov, wid = d[f"cov__{p}"].astype(np.float64), d[f"width__{p}"].astype(np.float64)
        a = half[inv]
        Ra, Rh = es[a].mean(0), es[~a].mean(0)
        q[p] = {"PIW": piw_i.mean(), "WP": R.max(), "WP_position": int(np.argmax(R)),
                "WP_crossfit": 0.5 * (Rh[np.argmax(Ra)] + Ra[np.argmax(Rh)]), "AVG": R.mean(),
                **{r: R[m].mean() for r, m in REG.items()},
                "cov_random": cov.mean(), "width_random": wid.mean(),
                "cov_at_oracle": cov[np.arange(n), sel].mean(), "width_at_oracle": wid[np.arange(n), sel].mean(),
                "oracle_pick_share": {r: m[sel].mean() for r, m in REG.items()},
                "per_position_es": R, "per_position_cov": cov.mean(0)}
        qb[p] = {"PIW": (C @ np.bincount(inv, weights=piw_i, minlength=n_id)) / W, "WP": Rb.max(1),
                 "AVG": Rb.mean(1), **{r: Rb[:, m].mean(1) for r, m in REG.items()}}
    return q, qb


def derived(q, qb, preds, level, thr):
    out = {"vs_B1": {p: {k: {"pct": 100 * (q[p][k] / q["B1"][k] - 1),
                             "ci": pctl(100 * (qb[p][k] / qb["B1"][k] - 1), level)}
                         for k in ("PIW", "WP", "AVG", *REG)} for p in preds if p != "B1"}}
    g = out["vs_B1"]["B3"]["WP"]["pct"] - out["vs_B1"]["B3"]["PIW"]["pct"]
    gb = 100 * (qb["B3"]["WP"] / qb["B1"]["WP"]) - 100 * (qb["B3"]["PIW"] / qb["B1"]["PIW"])
    c = pctl(gb, level)
    out["H1"] = {"gap_points": g, "ci": c, "threshold": thr["h1_gap_points"],
                 "answer": "YES" if c[0] > thr["h1_gap_points"] else "NO"}
    for h, p, t in (("H2", "W_width", thr["h2_share"]), ("H3", "W_hedge", thr["h3_share"])):
        den = q["B1"]["PIW"] - q["B3"]["PIW"]
        if den <= 0:
            out[h] = {"share": None, "ci": None, "threshold": t, "answer": "NO"}
            continue
        sb = (qb["B1"]["PIW"] - qb[p]["PIW"]) / (qb["B1"]["PIW"] - qb["B3"]["PIW"])
        c = pctl(sb, level)
        out[h] = {"share": (q["B1"]["PIW"] - q[p]["PIW"]) / den, "ci": c, "threshold": t,
                  "answer": "YES" if c[0] > t else "NO"}
    out["secondary_WP_B3_minus_B1"] = {"diff": q["B3"]["WP"] - q["B1"]["WP"], "ci": pctl(qb["B3"]["WP"] - qb["B1"]["WP"], level)}
    out["secondary_corner_B3_minus_B1"] = {"diff": q["B3"]["corner"] - q["B1"]["corner"],
                                           "ci": pctl(qb["B3"]["corner"] - qb["B1"]["corner"], level)}
    return out


res_path = RES / "summary" / "results.json"
thr = cfg["hypotheses"] if A.smoke else PROTOCOL["hypotheses"]
B, level = cfg["bootstrap"]["n"], cfg["bootstrap"]["level"]
if not res_path.exists():
    check(None, "analysis results present", "SKIP" if not complete else False, str(res_path))
else:
    resj = json.loads(res_path.read_text())
    check(None, "seeds analysed = the complete seeds, in order", resj["seeds_analysed"] == complete,
          resj["seeds_analysed"])
    mine = {}
    for s in complete:
        S_ = SEED[s]
        d, preds = S_["d"], S_["preds"]
        rec = resj["per_seed"][str(s)]
        u, inv = np.unique(d["identities"], return_inverse=True)
        n_id = len(u)
        C = boot_counts(np.random.default_rng(cfg["streams"]["bootstrap"] + s), n_id, B)
        half = np.random.default_rng(cfg["streams"]["bootstrap"] + 100 + s).permutation(n_id) < n_id // 2
        q, qb = recompute(d, preds, inv, n_id, C, half)
        dv = derived(q, qb, preds, level, thr)
        mine[s] = {"q": q, "dv": dv, "n": len(inv), "n_id": n_id}
        check(s, "people / images as recorded", (rec["n_people"], rec["n_images"]) == (n_id, len(inv)),
              f"{n_id} / {len(inv)}")
        bad = [f"{p}.{k}" for p in preds for k in q[p] if not close(q[p][k], rec["quantities"][p][k])]
        check(s, "every per-predictor quantity recomputed = recorded (PIW, WP, cross-fit WP, AVG, regions, "
                 "coverage, width, oracle picks, 8x8 maps)", not bad and set(rec["quantities"]) == set(preds),
              bad[:6] or f"{len(preds)} predictors")
        bad = [f"{p}.{k}" for p in dv["vs_B1"] for k in dv["vs_B1"][p] if not close(dv["vs_B1"][p][k], rec["vs_B1"][p][k])]
        check(s, "every change against B1 and its interval recomputed = recorded (same resamples, own code)",
              not bad and set(rec["vs_B1"]) == set(dv["vs_B1"]), bad[:6] or f"{len(dv['vs_B1'])} predictors x 6")
        for h in ("H1", "H2", "H3"):
            r, m = rec[h], dv[h]
            same = all(close(m[k], r.get(k)) for k in m)
            v = m.get("gap_points", m.get("share"))
            check(s, f"{h}: value, interval, threshold and answer recomputed = recorded", same,
                  f"{v:+.3f} [{m['ci'][0]:+.3f}, {m['ci'][1]:+.3f}] -> {m['answer']}" if v is not None else
                  f"B3 does not improve the per-image oracle -> {m['answer']}")
        for k in ("secondary_WP_B3_minus_B1", "secondary_corner_B3_minus_B1"):
            check(s, f"{k} recomputed = recorded", close(dv[k], rec[k]), f"{dv[k]['diff']:+.4f}")

        # independent bootstrap: another stream; intervals should agree to Monte Carlo error
        C2 = boot_counts(np.random.default_rng(INDEP_BOOT_STREAM + s), n_id, B)
        q2, qb2 = recompute(d, preds, inv, n_id, C2, half)
        dv2 = derived(q2, qb2, preds, level, thr)
        gaps = []
        for h in ("H1", "H2", "H3"):
            if dv[h]["ci"] is not None:
                sd_ = (dv[h]["ci"][1] - dv[h]["ci"][0]) / (2 * 1.96)
                gaps.append(max(abs(a - b) for a, b in zip(dv[h]["ci"], dv2[h]["ci"])) / sd_ if sd_ > 0 else 0)
        flips = [h for h in ("H1", "H2", "H3") if dv[h]["answer"] != dv2[h]["answer"]]
        check(s, "independent bootstrap (another stream): same H1-H3 answers", not flips or "WARN",
              (f"answers that change: {flips}; " if flips else "") +
              f"max endpoint gap {max(gaps) if gaps else 0:.2f} SD; independent: " +
              ", ".join(f"{h} [{dv2[h]['ci'][0]:+.3f}, {dv2[h]['ci'][1]:+.3f}]" for h in ("H1", "H2", "H3")
                        if dv2[h]["ci"] is not None))
    enough = all(s in complete for s in (1, 2, 3)) or A.smoke
    summ = {h: ("SUPPORTED" if enough and complete and all(mine[s]["dv"][h]["answer"] == "YES" for s in complete)
                else "NOT SUPPORTED" if enough and complete else "NO CLAIM (seeds 1-3 incomplete)")
            for h in ("H1", "H2", "H3")}
    check(None, "summary rule re-applied = recorded", summ == resj["summary"], summ)

    # tables.md rows regenerated from the recomputed numbers
    tp = RES / "summary" / "tables.md"
    if tp.exists():
        T = tp.read_text().splitlines()
        f1 = lambda r: f"{r['pct']:+.1f} [{r['ci'][0]:+.1f}, {r['ci'][1]:+.1f}]"  # noqa: E731
        hh = lambda x: (f"{x['share']:.2f} [{x['ci'][0]:.2f}, {x['ci'][1]:.2f}] {x['answer']}"  # noqa: E731
                        if x["share"] is not None else f"n/a {x['answer']}")
        rows = [f"Seeds analysed: {complete}. Summary: {summ}"]
        for s in complete:
            m = mine[s]
            dv, q = m["dv"], m["q"]
            rows.append(f"| {s} | {m['n_id']} / {m['n']} | {dv['H1']['gap_points']:+.1f} [{dv['H1']['ci'][0]:+.1f}, "
                        f"{dv['H1']['ci'][1]:+.1f}] {dv['H1']['answer']} | {hh(dv['H2'])} | {hh(dv['H3'])} |")
            for p, v in dv["vs_B1"].items():
                rows.append(f"| {s} | {p} | {f1(v['PIW'])} | {f1(v['WP'])} | {f1(v['AVG'])} | {f1(v['corner'])} | "
                            f"{f1(v['border'])} | {f1(v['interior'])} |")
            for p in SEED[s]["preds"]:
                v = q[p]
                rows.append(f"| {s} | {p} | {v['cov_random']:.3f} | {v['cov_at_oracle']:.3f} | {v['width_random']:.3f} |")
        missing = [r for r in rows if r not in T]
        check(None, "tables.md: every hypothesis, change-against-B1 and coverage row regenerated and found",
              not missing, missing[:3] or f"{len(rows)} rows")


# ------------------------------------------------------------------------------------------------ replay
def own_images(ids):
    x = torch.from_numpy(np.stack([np.asarray(cache[int(i)]) for i in ids])).permute(0, 3, 1, 2).float() / 255.0
    return ((x - 0.5) / 0.5).contiguous()


def own_noise(stream, ids, S):
    zs, es = [], []
    for i in ids:
        g = torch.Generator().manual_seed(int(stream) * 1_000_003 + int(i) * 101)
        zs.append(torch.randn(S, LATENT, 1, 1, generator=g))
        es.append(torch.randn(S, D, generator=g))
    return torch.stack(zs), torch.stack(es)


def square(m):
    r, c = divmod(int(m), G)
    return slice(PATCH * r, PATCH * r + PATCH), slice(PATCH * c, PATCH * c + PATCH)


@torch.no_grad()
def own_draws(imp, x, z, e, dev, cap):
    """Draws [n, K, S, D] at every position, with own masks (hidden pixels zeroed by assignment); truth [n, K, D]."""
    n, S = x.shape[0], z.shape[1]
    out, ys = torch.empty(n, K, S, D), torch.empty(n, K, D, dtype=torch.float64)
    per = max(1, cap // S)
    for m in range(K):
        rs, cs = square(m)
        om = torch.ones(n, 3, 64, 64, dtype=torch.bool)
        om[:, :, rs, cs] = False
        vals = torch.where(om, x, torch.zeros(()))
        ys[:, m] = x[:, :, rs, cs].reshape(n, D).double()
        for a in range(0, n, per):
            b = min(n, a + per)
            smp = imp.sample_patch(vals[a:b].to(dev), om[a:b].to(dev), torch.full((b - a,), m, dtype=torch.long),
                                   z[a:b].to(dev), e[a:b].to(dev))[0]
            out[a:b, m] = smp.float().cpu()
    return out, ys


def first_t(X, y):
    return torch.linalg.vector_norm(X - y[..., None, :], dim=-1).mean(-1)


def cd(X, Y):
    sh = X.shape
    return torch.cdist(X.reshape(-1, *sh[-2:]), Y.reshape(-1, *sh[-2:]),
                       compute_mode="donot_use_mm_for_euclid_dist").reshape(*sh[:-2], sh[-2], sh[-2])


def pair_t(X):
    S = X.shape[-2]
    return cd(X, X).sum((-1, -2)) / (S * (S - 1))


def es_own(X, y):
    return first_t(X, y) - 0.5 * pair_t(X)


def widen_own(X, fac):
    mu = X.mean(-2, keepdim=True)
    return mu + torch.as_tensor(fac, dtype=X.dtype, device=X.device).view(1, -1, 1, 1) * (X - mu)


def interval_own(X, level):
    lo, hi = np.quantile(X.numpy(), [(1 - level) / 2, (1 + level) / 2], axis=-2)
    return torch.from_numpy(lo), torch.from_numpy(hi)


def load_model(path, dev):
    from src.vaeac_adapter import VAEACImputer
    m = VAEACImputer(dev)
    m.load_state(torch.load(path, map_location=dev, weights_only=False))
    m.model.eval()
    return m


if (A.replay_batches or A.replay_fit) and complete:
    dev = A.device
    if dev == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    cap = cfg["cap_rows"] if dev == "cuda" else min(cfg["cap_rows"], 1024)
    sdev = "cuda" if dev == "cuda" else "cpu"                     # MPS has no float64
    from src import patch_gates as pg  # the runner's sampling path, used only for the leakage test
    for s in complete:
        S_ = SEED[s]
        d, ev, preds = S_["d"], S_["ev"], S_["preds"]
        b1 = load_model(S_["sdir"] / "checkpoints" / "B1.pt", dev)
        b3 = load_model(S_["sdir"] / "checkpoints" / "B3.pt", dev)
        if A.replay_batches:
            # sampling batches exactly as formed by the run (chunks, then batches): the LOOKUP coins are keyed
            # by each batch's first image id
            starts = [b for c in range(0, len(ev), cfg["chunk_images"])
                      for b in range(c, min(c + cfg["chunk_images"], len(ev)), cfg["batch"])]
            pick = np.sort(np.random.default_rng(REPLAY_STREAM + s).choice(len(starts), min(A.replay_batches, len(starts)),
                                                                           replace=False))
            worst, cov_max, cov_share = {}, {}, {}
            t0 = time.perf_counter()
            for bi in pick:
                a = starts[bi]
                b = min(a + cfg["batch"], (a // cfg["chunk_images"] + 1) * cfg["chunk_images"], len(ev))
                ids = ev[a:b]
                x = own_images(ids)
                for tag, stream, S in (("search", cfg["streams"]["search"], cfg["s_search"]),
                                       ("score", cfg["streams"]["score"], cfg["s_score"])):
                    z, e = own_noise(stream + s, ids, S)
                    X1, y = own_draws(b1, x, z, e, dev, cap)
                    X3, _ = own_draws(b3, x, z, e, dev, cap)
                    X1, X3 = X1.double(), X3.double()
                    es = {"B1": es_own(X1, y), "B3": es_own(X3, y)}
                    for k, fac in S_["factors"].items():
                        es[k] = es_own(widen_own(X1, fac), y)
                    if S_["lname"]:
                        wt = torch.as_tensor(S_["w"].astype(np.float32), dtype=torch.float64).view(1, -1)
                        A0, A1, B00, B11 = first_t(X1, y), first_t(X3, y), pair_t(X1), pair_t(X3)
                        cr = cd(X1, X3)
                        B01 = (cr.sum((-1, -2)) - cr.diagonal(dim1=-2, dim2=-1).sum(-1)) / (S * (S - 1))
                        es["LOOKUP"] = ((1 - wt) * A0 + wt * A1
                                        - 0.5 * ((1 - wt) ** 2 * B00 + wt ** 2 * B11 + 2 * wt * (1 - wt) * B01))
                    for k, v in es.items():
                        ref = d[f"es_{tag}__{k}"][a:b].astype(np.float64)
                        err = float(np.abs(v.numpy() - ref).max() / np.abs(ref).mean())
                        worst[f"es_{tag}__{k}"] = max(worst.get(f"es_{tag}__{k}", 0.0), err)
                    if tag == "score":
                        sets = {"B1": X1, "B3": X3, **{k: widen_own(X1, f) for k, f in S_["factors"].items()}}
                        if S_["lname"]:
                            g = torch.Generator().manual_seed((cfg["streams"]["mix_coin"] + s) * 1_000_003 + int(ids[0]) * 101)
                            coin = torch.rand((len(ids), K, S), generator=g) < torch.tensor(S_["w"], dtype=torch.float32).view(1, -1, 1)
                            sets["LOOKUP"] = torch.where(coin[..., None], X3, X1)
                        for k, X in sets.items():
                            lo, hi = interval_own(X, cfg["level"])
                            cov = ((y >= lo) & (y <= hi)).double().mean(-1).numpy()
                            wid = (hi - lo).mean(-1).numpy()
                            dc = np.abs(cov - d[f"cov__{k}"][a:b])
                            cov_max[k] = max(cov_max.get(k, 0.0), float(dc.max()))
                            cov_share[k] = max(cov_share.get(k, 0.0), float((dc > 1e-6).mean()))
                            ref = d[f"width__{k}"][a:b].astype(np.float64)
                            worst[f"width__{k}"] = max(worst.get(f"width__{k}", 0.0),
                                                       float(np.abs(wid - ref).max() / np.abs(ref).mean()))
                if bi == pick[0]:
                    # leakage: the runner's sampling path, each (image, position) with its hidden square replaced by
                    # noise, must give exactly the draws of the clean images
                    S = cfg["s_search"]
                    z, e = own_noise(cfg["streams"]["search"] + s, ids, S)
                    n = len(ids)
                    rows, pls = torch.arange(n).repeat_interleave(K), torch.arange(K).repeat(n)
                    xc = x[rows].clone()
                    gl = torch.Generator().manual_seed(LEAK_STREAM + s)
                    for j in range(len(rows)):
                        rs, cs = square(pls[j])
                        xc[j, :, rs, cs] = torch.rand(3, PATCH, PATCH, generator=gl) * 2 - 1
                    with torch.no_grad():
                        clean, _ = pg.sample_pairs(b1, x.to(dev), rows, pls, z, e, cap)
                        dirty, _ = pg.sample_pairs(b1, xc.to(dev), torch.arange(len(rows)), pls, z[rows], e[rows], cap)
                    own1, _ = own_draws(b1, x, z, e, dev, cap)
                    leak = float((clean - dirty).abs().max())
                    same = float((clean.cpu().reshape(n, K, S, D) - own1).abs().max())
                    check(s, "no leakage: hidden squares replaced by noise give identical draws (runner's path)",
                          leak < 1e-6, f"max |diff| {leak:.1e} over {len(rows)} image-positions")
                    check(s, "runner's sampling path = own masking (hidden pixels zeroed)", same < 1e-5,
                          f"max |diff| {same:.1e}")
            es_bad = {k: f"{v:.1e}" for k, v in worst.items() if k.startswith("es_") and v > 1e-4}
            check(s, f"replay of {len(pick)} sampling batches: every stored ES (search and score, all predictors) "
                     "= own float64 rescoring", not es_bad,
                  es_bad or f"max rel err {max(v for k, v in worst.items() if k.startswith('es_')):.1e}; "
                            f"{time.perf_counter() - t0:.0f} s")
            cv_bad = {k: (cov_max[k], cov_share[k]) for k in cov_max
                      if cov_max[k] > 2 / D + 1e-6 or cov_share[k] > 0.01}
            wd_bad = {k: f"{v:.1e}" for k, v in worst.items() if k.startswith("width__") and v > 1e-4}
            check(s, "replay: every stored coverage and width = own quantiles (explicit widening, own coins)",
                  not cv_bad and not wd_bad,
                  (cv_bad or wd_bad) or f"max coverage diff {max(cov_max.values()) * D:.0f}/192 px, share of "
                  f"entries differing {max(cov_share.values()):.4f}; width max rel err "
                  f"{max(v for k, v in worst.items() if k.startswith('width__')):.1e}")

        if A.replay_fit:
            t0 = time.perf_counter()
            fit_ids, fitj = S_["fit_ids"], S_["fit"]
            esg, w1s, w3s = [], [], []
            for a in range(0, len(fit_ids), cfg["batch"]):
                ids = fit_ids[a:a + cfg["batch"]]
                x = own_images(ids)
                z, e = own_noise(cfg["streams"]["fit"] + s, ids, cfg["s_fit"])
                X1, y = own_draws(b1, x, z, e, dev, cap)
                X3, _ = own_draws(b3, x, z, e, dev, cap)
                X1, X3 = X1.double(), X3.double()
                X1s, ys = X1.to(sdev), y.to(sdev)                     # float64 scoring on CUDA if available
                esg.append(torch.stack([es_own(widen_own(X1s, np.full(K, gv)), ys) for gv in grid], -1).cpu().numpy())
                for X, acc in ((X1, w1s), (X3, w3s)):
                    lo, hi = interval_own(X, cfg["level"])
                    acc.append((hi - lo).mean(-1).numpy())
            esg, w1s, w3s = np.concatenate(esg), np.concatenate(w1s), np.concatenate(w3s)   # [n, K, grid], [n, K]
            sw = w3s.mean(0) / w1s.mean(0)
            err = float(np.abs(sw / np.asarray(fitj["W_width_per_position"]) - 1).max())
            check(s, "fit replay: W-width (B3 / B1 mean width per position) = recorded", err < 1e-4, f"max rel err {err:.1e}")
            obj_r = {r: esg[:, m].mean((0, 1)) for r, m in REG.items()}
            own_r = {r: float(grid[int(np.argmin(o))]) for r, o in obj_r.items()}
            rec_r = fitj["W_recal_per_region"]
            tie = all(abs(obj_r[r][int(np.argmin(np.abs(grid - rec_r[r])))] - obj_r[r].min()) <= 1e-6 * abs(obj_r[r].min())
                      for r in REG)
            check(s, "fit replay: W-recal (region-average ES minimiser) = recorded",
                  own_r == rec_r or ("PASS" if tie else False),
                  f"own {own_r}" + ("" if own_r == rec_r else f", recorded {rec_r}: " + ("near-tie" if tie else "not a tie")))
            Mx = [esg[:, m].max(1) for m in REG.values()]                                   # [n, grid] per region
            V = np.stack([np.maximum(np.maximum(Mx[0][:, ia, None, None], Mx[1][:, :, None]), Mx[2][:, None, :]).mean(0)
                          for ia in range(len(grid))])                                       # [grid, grid, grid]
            cand = np.argwhere(V <= V.min() + 1e-12)
            ia, ib, ic = min(map(tuple, cand))                                               # ties: smallest factors
            own_h = dict(zip(REG, (float(grid[ia]), float(grid[ib]), float(grid[ic]))))
            rec_h = fitj["W_hedge_per_region"]
            ri = [int(np.argmin(np.abs(grid - rec_h[r]))) for r in REG]
            tie = abs(V[tuple(ri)] - V.min()) <= 1e-6 * abs(V.min())
            check(s, "fit replay: W-hedge (joint per-image-oracle minimiser) = recorded",
                  own_h == rec_h or ("PASS" if tie else False),
                  f"own {own_h}" + ("" if own_h == rec_h else f", recorded {rec_h}: " + ("near-tie" if tie else "not a tie")))
            g1 = int(np.argmin(np.abs(grid - 1.0)))
            objs = {"W_hedge_per_image_oracle": float(V.min()), "B1_per_image_oracle": float(esg[:, :, g1].max(1).mean())}
            oerr = max(abs(objs[k] / fitj["fit_objectives"][k] - 1) for k in objs)
            check(s, "fit replay: fit objectives = recorded", oerr < 1e-4,
                  f"max rel err {oerr:.1e}; {time.perf_counter() - t0:.0f} s")
        del b1, b3

# ------------------------------------------------------------------------------------------------ report
counts = {k: sum(c["status"] == k for c in CHECKS) for k in ("PASS", "FAIL", "WARN", "SKIP")}
suffix = ("_replay" if A.replay_batches else "") + ("_fit" if A.replay_fit else "")
(RES / "summary").mkdir(parents=True, exist_ok=True)
outp = RES / "summary" / f"verification{suffix}.json"
outp.write_text(json.dumps({"results": str(RES), "config": str(cfg_path), "smoke": A.smoke, "seeds": complete,
                            "replay_batches": A.replay_batches, "replay_fit": A.replay_fit, "device": A.device,
                            "time": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "counts": counts, "checks": CHECKS},
                           indent=1, default=str))
print(f"\n{counts}  ->  {outp}")
sys.exit(1 if counts["FAIL"] else 0)
