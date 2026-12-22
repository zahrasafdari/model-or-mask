"""Inpainting Stage 1 runner (premise check): warm-up W, arms B0-B3, validation evaluation.

python scripts/run_inpainting.py configs/inpainting_smoke.yaml --device mps
python scripts/run_inpainting.py configs/inpainting_pilot.yaml --device cuda
Outputs results/<config name>/: manifest.json, config.json, history.jsonl, checkpoints/,
eval_<model>.json and eval_<model>.npz (per image), mining_stability.json, summary.json.
Resumable: existing checkpoints and evaluations are reused (their hashes are recorded).
Validation only; never touches the test split.
"""
import argparse
import hashlib
import json
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import image_data, vaeac_upstream  # noqa: E402
from src.inpaint_eval import evaluate, mining_stability  # noqa: E402
from src.inpaint_train import ARMS, train  # noqa: E402
from src.vaeac_adapter import VAEACImputer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("config")
ap.add_argument("--device", default=None, help="cpu / mps / cuda (default: cuda if available, else mps, else cpu)")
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
seed = cfg["seed"]
OUT = Path(a.out) if a.out else ROOT / "results" / f"inpainting_{cfg_path.stem.replace('inpainting_', '')}"
(OUT / "checkpoints").mkdir(parents=True, exist_ok=True)
T0 = time.perf_counter()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def peak_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    m = {"process_rss_mb": r / 2**20 if sys.platform == "darwin" else r / 2**10}
    if dev == "cuda":
        m["cuda_max_allocated_mb"] = torch.cuda.max_memory_allocated() / 2**20
    if dev == "mps":
        m["mps_driver_allocated_mb"] = torch.mps.driver_allocated_memory() / 2**20
    return m


# ---------------------------------------------------------------- data and splits
cache, names = image_data.load_cache()
assert len(names) == cache.shape[0]
data_sha = (image_data.CACHE / "images.npy.sha256").read_text().split()[0]
_, identities = image_data.read_identities(image_data.CELEBA_DIR / "identity_CelebA.txt")
split = image_data.identity_split(identities, seed)
image_data.assert_identity_disjoint(split, identities)
pick = np.random.default_rng(seed + 50)
train_idx = np.sort(pick.permutation(split["train"])[:cfg["n_train"]])
val_idx = np.sort(pick.permutation(split["val"])[:cfg["n_val"]])
assert not set(identities[train_idx]) & set(identities[val_idx])
code = {str(p.relative_to(ROOT)): sha(p) for p in sorted((ROOT / "src").glob("*.py")) + [Path(__file__)]}
manifest = {"config": cfg, "config_sha256": hashlib.sha256(cfg_bytes).hexdigest(), "device": dev,
            "torch": torch.__version__, "python": platform.python_version(), "platform": platform.platform(),
            "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else None,
            **vaeac_upstream.provenance(), "data_cache_sha256": data_sha,
            "split_hashes": image_data.split_hashes(split, identities),
            "subset": {"train": hashlib.sha256(train_idx.tobytes()).hexdigest()[:16],
                       "val": hashlib.sha256(val_idx.tobytes()).hexdigest()[:16]},
            "code_sha256": code, "timing": {}}
np.savez(OUT / "subset_ids.npz", train=train_idx, val=val_idx)


def write_manifest():
    manifest["wall_seconds"] = time.perf_counter() - T0
    manifest["memory"] = peak_mb()
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))


lpips_fn = None
if cfg.get("lpips", True):
    import lpips
    lpips_fn = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
log = open(OUT / "history.jsonl", "a")


def eval_and_save(imp, name):
    f = OUT / f"eval_{name}.json"
    if f.exists():
        return json.loads(f.read_text())
    summ, per = evaluate(imp, cache, val_idx, cfg, seed, lpips_fn)
    np.savez_compressed(OUT / f"eval_{name}.npz", **per)
    f.write_text(json.dumps(summ, indent=2))
    manifest["timing"][f"eval_{name}"] = summ["eval_seconds"]
    write_manifest()
    print(name, {k: round(v, 4) for k, v in summ.items() if k.endswith("__es") or k.startswith("agree")}, flush=True)
    return summ


# ---------------------------------------------------------------- warm-up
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
warm_state = {k: v for k, v in torch.load(wck, map_location=dev, weights_only=False).items()}
results = {"W": eval_and_save(imp, "W")}

# ---------------------------------------------------------------- mining stability (training rows, W)
if not (OUT / "mining_stability.json").exists():
    ms = cfg["stability"]
    stab_idx = train_idx[:ms["n_images"]]
    rows = [mining_stability(imp, cache, stab_idx, cfg, seed, c, ms["ref_draws"], cfg["n_cand"]) for c in ms["cheap_draws"]]
    (OUT / "mining_stability.json").write_text(json.dumps(rows, indent=2))

# ---------------------------------------------------------------- arms
for arm in cfg["arms"]:
    assert arm in ARMS
    ck = OUT / "checkpoints" / f"{arm}.pt"
    m = VAEACImputer(dev)
    if ck.exists():
        m.load_state(torch.load(ck, map_location=dev, weights_only=False))
    else:
        m.load_state(warm_state)  # shared start: same parameters AND optimizer state
        info = train(m, cache, train_idx, cfg, seed, arm, log, cfg["arm_epochs"], stream_offset=1)
        m.save_checkpoint(ck, seed=seed, arm=arm, info=info, manifest_config_sha256=manifest["config_sha256"])
        manifest["timing"][f"train_{arm}"] = info
        write_manifest()
    results[arm] = eval_and_save(m, arm)

(OUT / "summary.json").write_text(json.dumps(results, indent=2))
write_manifest()
print("DONE", round(time.perf_counter() - T0), "s")
