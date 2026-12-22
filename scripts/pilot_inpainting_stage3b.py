"""Stage 3b pilot: choose B3's robust-term weight on validation only (docs/inpainting_stage3b_protocol.md, E3).

python scripts/pilot_inpainting_stage3b.py configs/inpainting_stage3b.yaml [--device cuda] [--out ROOT]

On the pilot seed (config pilot.seed), with images from identities in NO Stage 3b test split:
  * train W, then B1 and B3 at every lambda in pilot.lambdas, all from the same warm-up checkpoint and
    optimizer state, with the same batches and draws (the Stage 3 training code, unchanged);
  * evaluate B1 and each B3 on the pilot's validation images (all regimes, as the Stage 3 arms);
  * choose lambda_arm.B3 by the declared rule: the smallest lambda whose B3 costs at least
    manipulation_min_cost against B1 (the worse of its fixed and random ES ratios); if none does, the
    largest lambda, reported as such.
Writes <root>/seed<pilot seed>/ (checkpoints, logs, evaluations) and <root>/pilot.json. Resumable: finished
checkpoints and evaluations are reused. No test split of any seed is touched.
Default root: results/inpainting_<config stem>_pilot. Oracle-knowledge white-box attacker (upper bound).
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
from src import image_data, inpaint_stage3 as s3, vaeac_upstream  # noqa: E402
from src.inpaint_eval import evaluate  # noqa: E402
from src.inpaint_train import train  # noqa: E402
from src.vaeac_adapter import VAEACImputer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("config")
ap.add_argument("--device", default=None, help="cpu / mps / cuda (default: cuda, else mps, else cpu)")
ap.add_argument("--out", default=None, help="pilot root (default: results/inpainting_<config stem>_pilot)")
a = ap.parse_args()

cfg_path = Path(a.config).resolve()
cfg = yaml.safe_load(cfg_path.read_bytes())
assert (cfg.get("lambda_arm") or {}).get("B3") is None, "the pilot runs before lambda_arm.B3 is chosen"
P = cfg["pilot"]
seed = P["seed"]
assert seed not in cfg["seeds"], "the pilot seed must not be a Stage 3b seed"
dev = a.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
torch.set_num_threads(cfg.get("threads", 8))
torch.backends.cuda.matmul.allow_tf32 = False  # full float32, as in Stage 3
torch.backends.cudnn.allow_tf32 = False
root = Path(a.out) if a.out else ROOT / "results" / f"inpainting_{cfg_path.stem.replace('inpainting_', '')}_pilot"
OUT = root / f"seed{seed}"
(OUT / "checkpoints").mkdir(parents=True, exist_ok=True)
T0 = time.perf_counter()

dev_file = OUT / "device.json"
if dev_file.exists():
    assert json.loads(dev_file.read_text())["device"] == dev, "the pilot runs entirely on one device"
else:
    dev_file.write_text(json.dumps({"device": dev, "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else None}))

cache, names = image_data.load_cache()
assert len(names) == cache.shape[0]
_, identities = image_data.read_identities(image_data.CELEBA_DIR / "identity_CelebA.txt")
SUB, excluded = lib3b.pilot_subsets(identities, cfg)
train_idx, val_idx = SUB["expert_train"], SUB["val"]
log = open(OUT / "history.jsonl", "a")
timing = {}


def fit(name, arm, arm_cfg, epochs, offset, start_state=None):
    ck = OUT / "checkpoints" / f"{name}.pt"
    m = VAEACImputer(dev)
    if ck.exists():
        m.load_state(torch.load(ck, map_location=dev, weights_only=False))
        return m
    if start_state is not None:
        m.load_state(start_state)  # shared start: same parameters AND optimizer state
    info = train(m, cache, train_idx, arm_cfg, seed, arm, log, epochs, stream_offset=offset)
    m.save_checkpoint(ck, seed=seed, arm=arm, info=info, pilot_name=name, robust_lambda=arm_cfg["lambda"])
    timing[f"train_{name}"] = info["train_seconds"]
    print(f"trained {name} ({info['train_seconds']:.0f} s)", flush=True)
    return m


torch.manual_seed(seed)  # identical initialization, as the Stage 3 runner
fit("W", "W", cfg, cfg["warmup_epochs"], 0)
warm = torch.load(OUT / "checkpoints" / "W.pt", map_location=dev, weights_only=False)
models = {"B1": ("B1", cfg)} | {f"B3_lam{l}": ("B3", {**cfg, "lambda": float(l)}) for l in P["lambdas"]}
summ = {}
for name, (arm, acfg) in models.items():
    f = OUT / f"val_eval_{name}.json"
    if f.exists():
        summ[name] = json.loads(f.read_text())
        continue
    m = fit(name, arm, acfg, cfg["arm_epochs"], 1, warm)
    m.model.eval()
    s, per = evaluate(m, cache, val_idx, cfg, seed, None)
    np.savez_compressed(OUT / f"val_eval_{name}.npz", **per)
    f.write_text(json.dumps(s, indent=2))
    summ[name] = s
    print(f"evaluated {name}: fixed {s['fixed__es']:.4f} random {s['random__es']:.4f} worst {s['worst_score__es']:.4f}", flush=True)

rows = []
for l in P["lambdas"]:
    b3, b1 = summ[f"B3_lam{l}"], summ["B1"]
    rf, rr = b3["fixed__es"] / b1["fixed__es"], b3["random__es"] / b1["random__es"]
    rows.append({"lambda_b3": float(l), "b3_val_fixed_ratio": rf, "b3_val_random_ratio": rr, "b3_val_cost": max(rf, rr) - 1,
                 "b3_val_worst_ratio": b3["worst_score__es"] / b1["worst_score__es"]})
choice = lib3b.pilot_choice(rows, cfg["manipulation_min_cost"])
rec = {"what": "Stage 3b pilot (validation only): choice of lambda_arm.B3", "seed": seed,
       "config": cfg, "config_path": str(cfg_path.relative_to(ROOT)), "config_sha256": s3.sha(cfg_path),
       "src_sha256": {str(p.relative_to(ROOT)): s3.sha(p) for p in sorted((ROOT / "src").glob("*.py"))},
       "scripts_sha256": {rel: s3.sha(ROOT / rel) for rel in lib3b.SCRIPTS if (ROOT / rel).exists()},
       "data": s3.data_fingerprint(), "n_train": len(train_idx), "n_val": len(val_idx),
       "n_val_identities": int(len(np.unique(identities[val_idx]))),
       "n_excluded_test_identities": len(excluded), "subset_hashes": s3.subset_hashes(SUB, identities),
       "rows": rows, "choice": choice, "min_cost": cfg["manipulation_min_cost"],
       "val_table_es": {n: {r: summ[n][f"{r}__es"] for r in ("fixed", "random", "worst_score")} for n in summ},
       "device": dev, "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else None, "torch": torch.__version__,
       "python": platform.python_version(), "platform": platform.platform(), **vaeac_upstream.provenance(),
       "tf32": {"matmul": torch.backends.cuda.matmul.allow_tf32, "cudnn": torch.backends.cudnn.allow_tf32},
       "timing": timing, "wall_seconds": time.perf_counter() - T0,
       "threat_model": "oracle-knowledge white-box attacker; upper-bound stress test"}
(root / "pilot.json").write_text(json.dumps(rec, indent=2, default=float))
for r in rows:
    print(f"lambda_B3 {r['lambda_b3']}: B3 / B1 validation fixed {r['b3_val_fixed_ratio']:.4f} random "
          f"{r['b3_val_random_ratio']:.4f} worst {r['b3_val_worst_ratio']:.4f} -> cost {100 * r['b3_val_cost']:+.1f}%")
print(f"CHOICE lambda_arm.B3 = {choice['lambda_b3']} "
      f"({'reaches' if choice['reached_min_cost'] else 'does NOT reach'} the {100 * cfg['manipulation_min_cost']:.0f}% cost)")
print("DONE pilot", round(time.perf_counter() - T0), "s", flush=True)
