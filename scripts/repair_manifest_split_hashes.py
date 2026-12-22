"""Restore per-seed split hashes lost by the old pipeline (it kept only the last seed).

Hashes are recomputed from <run>/splits/<dataset>_s<seed>.npz with the same rule as
src.data.Split.hashes(), and cross-checked against the split_hashes stored in every
checkpoint of that dataset/seed. The original file is kept as manifest_original.json.
python scripts/repair_manifest_split_hashes.py results/learnedvar_synthetic
"""
import datetime
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

run = Path(sys.argv[1])
man_path = run / "manifest.json"
orig = run / "manifest_original.json"
if not orig.exists():
    shutil.copy2(man_path, orig)
man = json.loads(orig.read_text())
log = []
for f in sorted((run / "splits").glob("*_s*.npz")):
    name, seed = f.stem.rsplit("_s", 1)
    z = np.load(f)
    h = {k: hashlib.sha256(np.sort(z[k]).astype(np.int64).tobytes()).hexdigest()[:16] for k in ("train", "val", "test")}
    for ck in sorted((run / "checkpoints").glob(f"{name}_s{seed}_*.pt")):
        stored = torch.load(ck, map_location="cpu", weights_only=False).get("split_hashes")
        assert stored == h, f"{ck.name}: checkpoint split hashes {stored} != recomputed {h}"
    entry = man["datasets"][name]
    before = entry.get("split_hashes", {}).get(seed)
    if before is not None:
        assert before == h, f"manifest hash for seed {seed} disagrees with split file"
    entry.setdefault("split_hashes", {})[seed] = h
    log.append({"dataset": name, "seed": seed, "already_present": before is not None,
                "checkpoints_checked": len(list((run / "checkpoints").glob(f"{name}_s{seed}_*.pt")))})
for entry in man["datasets"].values():
    entry["split_hashes"] = dict(sorted(entry["split_hashes"].items()))
man["repairs"] = [{"date": datetime.date.today().isoformat(),
                   "what": "restored per-seed split_hashes (the old pipeline overwrote them each seed)",
                   "source": "recomputed from splits/*.npz; verified equal to split_hashes in every checkpoint",
                   "script": "scripts/repair_manifest_split_hashes.py", "original": "manifest_original.json",
                   "details": log}]
man_path.write_text(json.dumps(man, indent=2, default=str))
print(json.dumps(log, indent=1))
