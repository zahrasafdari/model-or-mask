"""Stage 4 follow-up, EXPLORATORY (docs/stage4_decomposition_plan.md): does B3's per-image-oracle gain come
from its completions (centre) or from its spread? One image per person of each seed's Stage 4 evaluation set;
the same 16 search and 200 scoring draws as Stage 4 (noise keyed per image id), drawn with the frozen Stage 4
code, so B1, B3, W-width and W-hedge rescore to the stored Stage 4 values.

    python scripts/run_stage4_decomp.py --seed S --device cuda
    python scripts/run_stage4_decomp.py --seed S --device mps --smoke --max-images 16    # laptop smoke test
    python scripts/run_stage4_decomp.py --write-freeze                                   # hash plan + scripts

Predictors, from B1 draws X1 and B3 draws X3 (shared noise) at each image and position; m = mean over draws,
D = X - m, r = B3's mean 90% width over B1's at that image and position:
  B1 = m1 + D1   B3 = m3 + D3   C3S1 = m3 + D1   C1S3 = m1 + D3   W_adapt = m1 + r D1   C1S3n = m1 + D3 / r
  W_width, W_hedge: the Stage 4 widening baselines (Stage 4 fit.json), for reference.
The fair ES pair term is translation-invariant and scales with |factor|, so it is taken from B1's or B3's
own pair term; --smoke checks this against a direct computation.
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
sys.path.insert(0, str(ROOT / "scripts"))
import run_stage4 as R  # noqa: E402  (frozen Stage 4 runner: Seed, draws, ES terms, quantiles)
from src.inpaint_core import load_images  # noqa: E402

STAGE4 = ROOT / "results/stage4_worst_position"
OUT = ROOT / "results/stage4_decomposition"
STREAM_PICK, STREAM_BOOT = 33000, 34000
FREEZE = ROOT / "configs/stage4_decomp.frozen.json"
FREEZE_FILES = ["docs/stage4_decomposition_plan.md", "scripts/run_stage4_decomp.py",
                "scripts/analyze_stage4_decomp.py", "scripts/launch_stage4_decomp.sh"]
VARIANTS = ["B1", "B3", "C3S1", "C1S3", "W_adapt", "C1S3n", "W_width", "W_hedge"]


def write_freeze():
    d = {"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S %z"), "status": "exploratory, post-hoc",
         "files": {f: R.sha(ROOT / f) for f in FREEZE_FILES},
         "stage4_frozen_json_sha256": R.sha(ROOT / "configs/stage4.frozen.json")}
    FREEZE.write_text(json.dumps(d, indent=1))
    print(json.dumps(d, indent=1))


def check_freeze():
    d = json.loads(FREEZE.read_text())
    for f, h in d["files"].items():
        assert R.sha(ROOT / f) == h, f"{f} changed since {FREEZE.name} was written"
    assert R.sha(ROOT / "configs/stage4.frozen.json") == d["stage4_frozen_json_sha256"]
    return R.sha(FREEZE)


def pick_one_per_person(eval_idx, ident, seed):
    perm = np.random.default_rng(STREAM_PICK + seed).permutation(eval_idx)
    seen, keep = set(), []
    for i in perm:
        p = int(ident[i])
        if p not in seen:
            seen.add(p)
            keep.append(int(i))
    return np.sort(np.array(keep))


@torch.no_grad()
def decomp_batch(sd, ids, fit, smoke=False):
    cfg, dev, level = sd.cfg, sd.dev, sd.cfg["level"]
    x = load_images(sd.cache, ids, dev)
    reg = torch.as_tensor(R.REGION, device=dev)
    s_w = torch.tensor(fit["W_width_per_position"], dtype=torch.float32, device=dev)
    s_h = torch.tensor([fit["W_hedge_per_region"][r] for r in R.REGION_NAMES], dtype=torch.float32, device=dev)[reg]
    out, checks = {}, []
    for tag, stream, S in (("search", cfg["streams"]["search"], cfg["s_search"]),
                           ("score", cfg["streams"]["score"], cfg["s_score"])):
        X1, X3, y = sd.draws(x, ids, stream, S)
        m1, m3 = X1.mean(-2, keepdim=True), X3.mean(-2, keepdim=True)
        D1, D3 = X1 - m1, X3 - m3
        p1, p3 = R.pair_term(X1), R.pair_term(X3)
        lo1, hi1 = R.quantiles(X1, level)
        lo3, hi3 = R.quantiles(X3, level)
        r = (hi3 - lo3).mean(-1) / (hi1 - lo1).mean(-1).clamp_min(1e-12)          # [n, K]
        rv = r[..., None, None]
        make = {"B1": lambda: (X1, p1), "B3": lambda: (X3, p3),
                "C3S1": lambda: (m3 + D1, p1), "C1S3": lambda: (m1 + D3, p3),
                "W_adapt": lambda: (m1 + rv * D1, r * p1), "C1S3n": lambda: (m1 + D3 / rv, p3 / r),
                "W_width": lambda: (R.widen(X1, s_w), s_w.view(1, -1) * p1),
                "W_hedge": lambda: (R.widen(X1, s_h), s_h.view(1, -1) * p1)}
        for k in VARIANTS:
            X, p = make[k]()
            out[f"es_{tag}__{k}"] = (R.first_term(X, y) - 0.5 * p).float().cpu().numpy()
            if smoke:
                pd = R.pair_term(X)
                checks.append(float(((pd - p).abs() / pd.abs().clamp_min(1e-12)).max()))
            if tag == "score":
                lo, hi = R.quantiles(X, level)
                out[f"cov__{k}"] = ((y >= lo) & (y <= hi)).float().mean(-1).cpu().numpy()
                out[f"width__{k}"] = (hi - lo).mean(-1).float().cpu().numpy()
            del X
        if tag == "score":
            out["r"] = r.float().cpu().numpy()
            for k, X, m, p in (("B1", X1, m1, p1), ("B3", X3, m3, p3)):
                out[f"err__{k}"] = ((m[..., 0, :] - y) ** 2).mean(-1).float().cpu().numpy()   # centre MSE / pixel
                out[f"first__{k}"] = R.first_term(X, y).float().cpu().numpy()
                out[f"pair__{k}"] = p.float().cpu().numpy()
        del X1, X3, D1, D3
    return out, checks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int)
    ap.add_argument("--device", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--max-images", type=int, default=None, help="smoke only")
    ap.add_argument("--out", default=None, help="smoke only; must contain 'smoke'")
    ap.add_argument("--write-freeze", action="store_true")
    a = ap.parse_args()
    if a.write_freeze:
        write_freeze()
        return
    cfg = yaml.safe_load((ROOT / "configs/stage4.yaml").read_bytes())
    R.verify_frozen(ROOT / "configs/stage4.frozen.json")                         # Stage 4 code unchanged
    if a.smoke:
        assert a.out and "smoke" in a.out, "--smoke needs --out with 'smoke' in it"
        out_root, fz_sha = Path(a.out), None
    else:
        assert a.max_images is None and a.out is None, "--max-images / --out are for --smoke only"
        out_root, fz_sha = OUT, check_freeze()
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if dev == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    out = out_root / f"seed{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "manifest.json").exists():
        print("already complete:", out)
        return
    T0 = time.perf_counter()
    man4 = json.loads((STAGE4 / f"seed{a.seed}" / "manifest.json").read_text())
    sd = R.Seed(cfg, a.seed, dev)
    assert hashlib.sha256(sd.eval_idx.astype(np.int64).tobytes()).hexdigest()[:16] == man4["eval_ids_sha"], \
        "the Stage 4 evaluation set does not reproduce"
    fit = json.loads((STAGE4 / f"seed{a.seed}" / "fit.json").read_text())
    ids = pick_one_per_person(sd.eval_idx, sd.ident, a.seed)
    assert len(np.unique(sd.ident[ids])) == len(ids) == len(np.unique(sd.ident[sd.eval_idx]))
    if a.max_images:
        ids = ids[: a.max_images]
    print(f"seed {a.seed}: {len(ids)} images (one per person) of {len(sd.eval_idx)}; device {dev}", flush=True)
    ch, bs = cfg["chunk_images"], cfg["batch"]
    files, checks = [], []
    t0 = time.perf_counter()
    for c in range(0, len(ids), ch):
        f = out / f"chunk_{c // ch:03d}.npz"
        files.append(f)
        if f.exists():
            continue
        ids_c = ids[c:c + ch]
        parts = []
        for b in range(0, len(ids_c), bs):
            o, ck = decomp_batch(sd, ids_c[b:b + bs], fit, smoke=a.smoke)
            parts.append(o)
            checks += ck
        d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        d["ids"] = ids_c
        np.savez_compressed(f, **d)
        print(f"seed {a.seed}: {min(c + ch, len(ids))}/{len(ids)} images, {time.perf_counter() - t0:.0f} s", flush=True)
    parts = [dict(np.load(f)) for f in files]
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    assert (d["ids"] == ids).all()
    d["identities"] = sd.ident[d["ids"]]
    for k, v in d.items():
        if k not in ("ids", "identities"):
            assert np.isfinite(v).all(), k
    np.savez_compressed(out / "arrays.npz", **d)
    man = {"seed": a.seed, "status": "exploratory, post-hoc", "device": dev,
           "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else None, "torch": torch.__version__,
           "python": platform.python_version(), "platform": platform.platform(),
           "tf32_off": dev != "cuda" or not torch.backends.cuda.matmul.allow_tf32,
           "decomp_frozen_sha256": fz_sha, "stage4_frozen_sha256": R.sha(ROOT / "configs/stage4.frozen.json"),
           "smoke": a.smoke, "n_images": int(len(ids)), "n_stage4_images": int(len(sd.eval_idx)),
           "ids_sha": hashlib.sha256(ids.astype(np.int64).tobytes()).hexdigest()[:16],
           "pair_identity_max_rel_err": max(checks) if checks else None,
           "eval_seconds": time.perf_counter() - t0, "wall_seconds": time.perf_counter() - T0,
           "cuda_max_allocated_mb": torch.cuda.max_memory_allocated() / 2**20 if dev == "cuda" else None}
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    print(f"seed {a.seed} done in {man['wall_seconds']:.0f} s"
          + (f"; pair-term identity max rel err {max(checks):.2e}" if checks else ""), flush=True)


if __name__ == "__main__":
    main()
