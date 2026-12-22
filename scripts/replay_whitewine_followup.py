"""Replay a saved white-wine test result from frozen artifacts (no training, no re-selection).

Copies seed<k>/{validation_selection.json, frozen_selection.json, gate_*.pt} into a fresh output
root, reruns the frozen test stage there, and compares all per-record arrays and metrics with
the saved results/whitewine_followup/seed<k>/.
python scripts/replay_whitewine_followup.py --seed 2 --tmp /path/to/empty/folder
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=2)
ap.add_argument("--tmp", required=True)
a = ap.parse_args()
src = ROOT / "results" / "whitewine_followup" / f"seed{a.seed}"
dst = Path(a.tmp) / f"seed{a.seed}"
assert not dst.exists(), "use an empty --tmp folder"
dst.mkdir(parents=True)
for f in ("validation_selection.json", "frozen_selection.json", "gate_Gcontext_l0.5_e100.pt"):
    shutil.copy2(src / f, dst / f)
subprocess.run([sys.executable, str(ROOT / "scripts" / "run_whitewine_followup.py"), "--seed", str(a.seed),
                "--stage", "test", "--out-root", str(Path(a.tmp))], check=True, capture_output=True)
old, new = np.load(src / "test_per_record.npz"), np.load(dst / "test_per_record.npz")
diff = {k: float(np.abs(old[k].astype(float) - new[k].astype(float)).max()) for k in old.files}
ro, rn = json.loads((src / "test_results.json").read_text()), json.loads((dst / "test_results.json").read_text())
mdiff = max(abs(ro["test"][p][k] - rn["test"][p][k]) for p in ro["test"] for k in ("benign", "uniform", "worst"))
masks_same = all(np.array_equal(old[k], new[k]) for k in old.files if k.endswith("ctx_score"))
print(json.dumps({"seed": a.seed, "max_abs_per_record_diff": max(diff.values()), "max_abs_metric_diff": mdiff,
                  "selected_masks_identical": masks_same, "primary_answer_same": ro["primary"]["answer_yes"] == rn["primary"]["answer_yes"],
                  "mask_only_minus_constant_worst": [ro["primary"]["mask_only_minus_constant_worst"]["diff"],
                                                     rn["primary"]["mask_only_minus_constant_worst"]["diff"]]}, indent=1))
