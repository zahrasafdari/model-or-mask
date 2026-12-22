"""Stage 4 runner (docs/stage4_protocol.md): worst-position score and widening-only baselines on people never
used in any earlier test evaluation. One seed per call:

    python scripts/run_stage4.py configs/stage4.yaml --seed S [--device cuda]

Phases, both cached and resumable:
  fit   widening factors of B1 (W-width, W-hedge, W-recal) on 500 gate-fitting images, 64 draws per expert.
  eval  for every evaluation image and all 64 positions: 16 search + 200 scoring draws of B1 and B3 (shared
        noise); ES / 90% coverage / width for B1, B3, LOOKUP (frozen Stage 3/3b lookup), W-width, W-hedge,
        W-recal. Search-draw ES is kept for the per-image-oracle selection.
The run refuses to start unless configs/stage4.frozen.json matches every frozen file (skipped only with
--smoke, which also requires a config whose output directory name contains "smoke").
Hidden pixels never reach the models: src.patch_gates.sample_pairs sanitizes each image's hidden patch.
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
from src import image_data, inpaint_stage3 as s3, patch_gates as pg, patch_masks  # noqa: E402
from src.energy_scores import _pair_sum  # noqa: E402
from src.inpaint_core import keyed_gen, keyed_noise, load_images  # noqa: E402
from src.mask_mixture import qval, quad_coeffs  # noqa: E402
from src.vaeac_adapter import VAEACImputer  # noqa: E402

K, D = patch_masks.N_PLACEMENTS, patch_masks.HIDDEN_DIMS
G = patch_masks.GRID
ROW, COL = np.divmod(np.arange(K), G)
EDGE = (ROW == 0) | (ROW == G - 1) | (COL == 0) | (COL == G - 1)
CORNER = ((ROW == 0) | (ROW == G - 1)) & ((COL == 0) | (COL == G - 1))
REGION = np.where(CORNER, 0, np.where(EDGE, 1, 2))          # 0 corner, 1 border, 2 interior
REGION_NAMES = ("corner", "border", "interior")
FROZEN_FILES = ["docs/stage4_protocol.md", "configs/stage4.yaml", "scripts/run_stage4.py",
                "scripts/analyze_stage4.py"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def frozen_file_list():
    return FROZEN_FILES + sorted(str(p.relative_to(ROOT)) for p in (ROOT / "src").glob("*.py"))


def verify_frozen(path):
    d = json.loads(Path(path).read_text())
    assert sorted(d["files"]) == sorted(frozen_file_list()), "frozen file list differs"
    for rel, h in d["files"].items():
        assert sha(ROOT / rel) == h, f"{rel} changed since the freeze"
    return d


def choose_eval_images(split, sub, identities, seed, cfg):
    """Test-split images of people never used in any Stage 3/3b test evaluation; <= max per person."""
    used = np.unique(identities[sub["test"]])
    pool = split["test"][~np.isin(identities[split["test"]], used)]
    perm = np.random.default_rng(cfg["streams"]["choose_eval"] + seed).permutation(pool)
    people = np.unique(identities[pool])
    if cfg.get("max_people"):                                   # smoke runs only
        people = people[: cfg["max_people"]]
    keep, count = [], {}
    allowed = set(people.tolist())
    for i in perm:
        p = int(identities[i])
        if p in allowed and count.get(p, 0) < cfg["max_images_per_person"]:
            keep.append(i)
            count[p] = count.get(p, 0) + 1
    out = np.sort(np.array(keep))
    assert not np.isin(identities[out], used).any()
    assert np.isin(out, split["test"]).all()
    return out


def scale_grid(cfg):
    g = cfg["scale_grid"]
    n = int(round((g["stop"] - g["start"]) / g["step"])) + 1
    return np.round(g["start"] + g["step"] * np.arange(n), 6)


def quantiles(X, level):
    """Per-pixel central interval of draws X [..., S, D] (linear interpolation, as torch.quantile)."""
    S = X.shape[-2]
    srt = X.sort(dim=-2).values
    out = []
    for q in ((1 - level) / 2, (1 + level) / 2):
        pos = q * (S - 1)
        lo, hi, f = int(np.floor(pos)), int(np.ceil(pos)), pos - np.floor(pos)
        out.append(srt[..., lo, :] * (1 - f) + srt[..., hi, :] * f)
    return out


class Seed:
    def __init__(self, cfg, seed, dev):
        self.cfg, self.seed, self.dev = cfg, seed, dev
        sc = cfg["stage_of_seed"][seed]
        self.scfg = yaml.safe_load((ROOT / sc["config"]).read_bytes())
        self.sdir = ROOT / sc["dir"]
        self.cache, _ = image_data.load_cache()
        _, self.ident = image_data.read_identities(image_data.CELEBA_DIR / "identity_CelebA.txt")
        self.sub, self.split = s3.subsets(self.ident, seed, self.scfg)
        fz = json.loads((ROOT / sc["frozen"]).read_text())
        assert s3.subset_hashes(self.sub, self.ident) == fz["subsets"][str(seed)], "Stage 3/3b subsets differ"
        self.eval_idx = choose_eval_images(self.split, self.sub, self.ident, seed, cfg)
        fit_pool = self.sub["gate_fit"]
        self.fit_idx = np.sort(np.random.default_rng(cfg["streams"]["choose_fit"] + seed).permutation(fit_pool)
                               [: cfg["n_fit_images"]])
        assert not np.isin(self.ident[self.fit_idx], self.ident[self.eval_idx]).any()
        sel = json.loads((self.sdir / "frozen_selection.json").read_text())["selected"]["lookup"]
        self.lookup_name = None if sel == "B1" else sel
        if self.lookup_name:
            w = np.array(json.loads((self.sdir / "gates" / "constant_lookup.json").read_text())["w"][sel])
            wt = np.load(self.sdir / "weights_test.npz")[sel][0]
            assert w.shape == (K,) and np.allclose(w, wt), "lookup weights differ from the deployed ones"
            self.w_lookup = torch.tensor(w, dtype=torch.float32, device=dev)
        self.b1, self.b3 = self.load("B1"), self.load("B3")

    def load(self, arm):
        m = VAEACImputer(self.dev)
        m.load_state(torch.load(self.sdir / "checkpoints" / f"{arm}.pt", map_location=self.dev, weights_only=False))
        m.model.eval()
        return m

    @torch.no_grad()
    def draws(self, x, ids, stream, S):
        """B1 and B3 draws (shared noise) at all 64 positions: [n, K, S, D] each, truth [n, K, D]."""
        n = len(ids)
        rows, pls = torch.arange(n).repeat_interleave(K), torch.arange(K).repeat(n)
        z, e = keyed_noise(stream + self.seed, ids, S, extra=0)
        cap = self.cfg["cap_rows"]
        s1, y = pg.sample_pairs(self.b1, x, rows, pls, z, e, cap)
        s3_, _ = pg.sample_pairs(self.b3, x, rows, pls, z, e, cap)
        return s1.reshape(n, K, S, D), s3_.reshape(n, K, S, D), y.reshape(n, K, D)


def first_term(X, y):
    return (X - y[..., None, :]).norm(dim=-1).mean(-1)


def pair_term(X):
    S = X.shape[-2]
    return _pair_sum(X) / (S * (S - 1))


def widen(X, s):
    """X [n, K, S, D]; s [K] (per position): mean + s (X - mean)."""
    m = X.mean(-2, keepdim=True)
    return m + s.view(1, -1, 1, 1) * (X - m)


# ---------------------------------------------------------------- fit phase
def phase_fit(sd, out):
    f = out / "fit.json"
    if f.exists():
        return json.loads(f.read_text())
    cfg, dev = sd.cfg, sd.dev
    grid = scale_grid(cfg)
    gt = torch.tensor(grid, dtype=torch.float32, device=dev)
    es_grid, w1, w3 = [], [], []
    t0 = time.perf_counter()
    for c in range(0, len(sd.fit_idx), cfg["batch"]):
        ids = sd.fit_idx[c:c + cfg["batch"]]
        x = load_images(sd.cache, ids, dev)
        s1, s3_, y = sd.draws(x, ids, cfg["streams"]["fit"], cfg["s_fit"])
        p1 = pair_term(s1)
        m = s1.mean(-2, keepdim=True)
        es_grid.append(torch.stack([first_term(m + g * (s1 - m), y) - 0.5 * g * p1 for g in gt], -1).cpu())
        for X, acc in ((s1, w1), (s3_, w3)):
            lo, hi = quantiles(X, cfg["level"])
            acc.append((hi - lo).mean(-1).cpu())
    es_grid = torch.cat(es_grid).double().numpy()                # [n, K, n_grid]
    w1, w3 = torch.cat(w1).double().numpy(), torch.cat(w3).double().numpy()
    # W-width: per position, B3's mean width over B1's (not tuned on any score)
    s_width = w3.mean(0) / w1.mean(0)
    # W-recal: per region, minimise the average ES over the region's positions
    recal_idx = [int(np.argmin(es_grid[:, REGION == r].mean((0, 1)))) for r in range(3)]
    # W-hedge: per region, jointly minimise the per-image oracle score (max over positions)
    M = [es_grid[:, REGION == r].max(1) for r in range(3)]       # [n, n_grid] per region
    best, best_val = None, np.inf
    for a in range(len(grid)):
        v = np.maximum(np.maximum(M[0][:, a, None, None], M[1][:, :, None]), M[2][:, None, :]).mean(0)
        b, c = np.unravel_index(np.argmin(v), v.shape)
        if v[b, c] < best_val - 1e-12:
            best, best_val = (a, int(b), int(c)), float(v[b, c])
    hedge_idx = list(best)
    res = {
        "grid": grid.tolist(),
        "W_width_per_position": s_width.tolist(),
        "W_recal_per_region": {REGION_NAMES[r]: float(grid[recal_idx[r]]) for r in range(3)},
        "W_hedge_per_region": {REGION_NAMES[r]: float(grid[hedge_idx[r]]) for r in range(3)},
        "boundary_hits": {"W_recal": [REGION_NAMES[r] for r in range(3) if recal_idx[r] in (0, len(grid) - 1)],
                          "W_hedge": [REGION_NAMES[r] for r in range(3) if hedge_idx[r] in (0, len(grid) - 1)]},
        "fit_objectives": {"W_hedge_per_image_oracle": best_val,
                           "B1_per_image_oracle": float(es_grid[:, :, int(np.argmin(np.abs(grid - 1)))].max(1).mean())},
        "n_fit_images": int(len(sd.fit_idx)), "fit_ids_sha": hashlib.sha256(sd.fit_idx.astype(np.int64).tobytes()).hexdigest()[:16],
        "seconds": time.perf_counter() - t0,
    }
    f.write_text(json.dumps(res, indent=1))
    return res


# ---------------------------------------------------------------- eval phase
@torch.no_grad()
def eval_batch(sd, ids, fit):
    cfg, dev = sd.cfg, sd.dev
    x = load_images(sd.cache, ids, dev)
    reg = torch.as_tensor(REGION, device=dev)
    s_w = torch.tensor(fit["W_width_per_position"], dtype=torch.float32, device=dev)
    s_h = torch.tensor([fit["W_hedge_per_region"][r] for r in REGION_NAMES], dtype=torch.float32, device=dev)[reg]
    s_r = torch.tensor([fit["W_recal_per_region"][r] for r in REGION_NAMES], dtype=torch.float32, device=dev)[reg]
    widened = {"W_width": s_w, "W_hedge": s_h, "W_recal": s_r}
    out = {}
    for tag, stream, S in (("search", cfg["streams"]["search"], cfg["s_search"]),
                           ("score", cfg["streams"]["score"], cfg["s_score"])):
        s1, s3_, y = sd.draws(x, ids, stream, S)
        p1, p3 = pair_term(s1), pair_term(s3_)
        es = {"B1": first_term(s1, y) - 0.5 * p1, "B3": first_term(s3_, y) - 0.5 * p3}
        for k, s in widened.items():
            es[k] = first_term(widen(s1, s), y) - 0.5 * s.view(1, -1) * p1
        if sd.lookup_name:
            t = {k: v.cpu() for k, v in pg.paired_terms(s1, s3_, y).items()}
            es["LOOKUP"] = torch.as_tensor(qval(quad_coeffs(t), sd.w_lookup.cpu().double().numpy()[None, :]))
        for k, v in es.items():
            out[f"es_{tag}__{k}"] = v.float().cpu().numpy()
        if tag == "score":
            m1 = s1.mean(-2)
            lo1, hi1 = quantiles(s1, cfg["level"])
            sets = {"B1": (lo1, hi1), "B3": quantiles(s3_, cfg["level"])}
            for k, s in widened.items():                       # quantiles are affine-equivariant
                sv = s.view(1, -1, 1)
                sets[k] = (m1 + sv * (lo1 - m1), m1 + sv * (hi1 - m1))
            if sd.lookup_name:
                g = keyed_gen(cfg["streams"]["mix_coin"] + sd.seed, int(ids[0]))
                coin = (torch.rand(s1.shape[:-1], generator=g) < sd.w_lookup.cpu().view(1, -1, 1)).to(dev)
                sets["LOOKUP"] = quantiles(torch.where(coin[..., None], s3_, s1), cfg["level"])
            for k, (lo, hi) in sets.items():
                out[f"cov__{k}"] = ((y >= lo) & (y <= hi)).float().mean(-1).cpu().numpy()
                out[f"width__{k}"] = (hi - lo).mean(-1).float().cpu().numpy()
    return out


def phase_eval(sd, out, fit):
    cfg = sd.cfg
    ch = cfg["chunk_images"]
    files = []
    t0 = time.perf_counter()
    for c in range(0, len(sd.eval_idx), ch):
        f = out / f"eval_chunk_{c // ch:03d}.npz"
        files.append(f)
        if f.exists():
            continue
        ids_c = sd.eval_idx[c:c + ch]
        parts = [eval_batch(sd, ids_c[b:b + cfg["batch"]], fit) for b in range(0, len(ids_c), cfg["batch"])]
        d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        d["ids"] = ids_c
        np.savez_compressed(f, **d)
        print(f"seed {sd.seed}: {min(c + ch, len(sd.eval_idx))}/{len(sd.eval_idx)} images, "
              f"{time.perf_counter() - t0:.0f} s", flush=True)
    parts = [dict(np.load(f)) for f in files]
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    assert (d["ids"] == sd.eval_idx).all()
    d["identities"] = sd.ident[d["ids"]]
    for k, v in d.items():
        if k.startswith(("es_", "cov__", "width__")):
            assert np.isfinite(v).all(), k
    np.savez_compressed(out / "eval_arrays.npz", **d)
    return time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--frozen", default=str(ROOT / "configs/stage4.frozen.json"))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_bytes())
    if a.smoke:
        assert "smoke" in cfg["out"], "--smoke needs a smoke config"
        fz_sha = None
    else:
        verify_frozen(a.frozen)
        fz_sha = sha(a.frozen)
    assert a.seed in cfg["seeds"]
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if dev == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    out = ROOT / cfg["out"] / f"seed{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "manifest.json").exists():
        print("already complete:", out)
        return
    T0 = time.perf_counter()
    sd = Seed(cfg, a.seed, dev)
    print(f"seed {a.seed}: {len(sd.eval_idx)} evaluation images of {len(np.unique(sd.ident[sd.eval_idx]))} people; "
          f"lookup {sd.lookup_name}; device {dev}", flush=True)
    fit = phase_fit(sd, out)
    print("fit:", {k: fit[k] for k in ("W_recal_per_region", "W_hedge_per_region", "boundary_hits")},
          "W_width range", (round(min(fit["W_width_per_position"]), 3), round(max(fit["W_width_per_position"]), 3)),
          flush=True)
    t_eval = phase_eval(sd, out, fit)
    man = {"seed": a.seed, "device": dev, "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else None,
           "torch": torch.__version__, "python": platform.python_version(), "platform": platform.platform(),
           "tf32_off": dev != "cuda" or not torch.backends.cuda.matmul.allow_tf32,
           "frozen_file_sha256": fz_sha, "smoke": a.smoke, "config": cfg,
           "n_eval_images": int(len(sd.eval_idx)), "n_eval_people": int(len(np.unique(sd.ident[sd.eval_idx]))),
           "eval_ids_sha": hashlib.sha256(sd.eval_idx.astype(np.int64).tobytes()).hexdigest()[:16],
           "lookup": sd.lookup_name, "fit_seconds": fit["seconds"], "eval_seconds": t_eval,
           "wall_seconds": time.perf_counter() - T0,
           "cuda_max_allocated_mb": torch.cuda.max_memory_allocated() / 2**20 if dev == "cuda" else None}
    (out / "manifest.json").write_text(json.dumps(man, indent=1, default=str))
    print(f"seed {a.seed} done in {man['wall_seconds']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
