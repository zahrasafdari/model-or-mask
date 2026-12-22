"""Compare a replayed Stage 3 test stage with the original (review archive; docs/inpainting_protocol.md, step 5).

python scripts/compare_stage3_replay.py ORIGINAL_SEED_DIR REPLAY_SEED_DIR [--out report.json]

For every test-stage file of the seed: each array's maximum absolute difference (placements: the share of
rows that differ), and for test_results.json every number and every answer. The replay recomputes from
the frozen checkpoints and gates, so differences can only come from GPU non-determinism (expected ≤ 1e-5
per image); any changed answer, selection or interval endpoint beyond that is reported.
"""
import argparse
import json
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("orig")
ap.add_argument("replay")
ap.add_argument("--out", default=None)
a = ap.parse_args()
O, P = Path(a.orig), Path(a.replay)
rep = {"arrays": {}, "numbers": {}, "answers": {}}

for f in sorted(O.glob("test_*.npz")) + [O / "weights_test.npz"]:
    d0, d1 = np.load(f), np.load(P / f.name)
    assert sorted(d0.files) == sorted(d1.files), f"{f.name}: different arrays"
    worst_val, worst_pl = 0.0, 0.0
    for k in d0.files:
        x, y = d0[k], d1[k]
        assert x.shape == y.shape, f"{f.name}:{k} shape"
        if "placement" in k or k == "id":
            worst_pl = max(worst_pl, float((x != y).mean()))
        else:
            worst_val = max(worst_val, float(np.abs(x.astype(np.float64) - y.astype(np.float64)).max()))
    rep["arrays"][f.name] = {"max_abs_diff": worst_val, "max_share_placements_differ": worst_pl}


def walk(x, y, path=""):
    if isinstance(x, dict):
        for k in x:
            if k in ("frozen_at",) or "seconds" in k:  # timings differ by construction
                continue
            walk(x[k], y[k], f"{path}/{k}")
    elif isinstance(x, list):
        for i, (u, v) in enumerate(zip(x, y)):
            walk(u, v, f"{path}[{i}]")
    elif isinstance(x, bool) or isinstance(x, str) or x is None:
        if x != y:
            rep["answers"][path] = [x, y]
    elif isinstance(x, (int, float)):
        rep["numbers"][path] = abs(float(x) - float(y))


r0 = json.loads((O / "test_results.json").read_text())
r1 = json.loads((P / "test_results.json").read_text())
r0["diagnostics"].pop("fit", None), r1["diagnostics"].pop("fit", None)  # identical inputs; timings inside
walk(r0, r1)
nums = rep["numbers"]
summary = {"max_array_diff": max(v["max_abs_diff"] for v in rep["arrays"].values()),
           "max_share_placements_differ": max(v["max_share_placements_differ"] for v in rep["arrays"].values()),
           "max_number_diff": max(nums.values()), "n_numbers": len(nums),
           "max_interval_endpoint_diff": max((v for k, v in nums.items() if k.endswith(("/lo", "/hi"))), default=0.0),
           "changed_answers_or_labels": rep["answers"],
           "primary": [r0["primary"]["answer"], r1["primary"]["answer"]],
           "S1": [r0["S1_lookup_vs_constant"]["answer"], r1["S1_lookup_vs_constant"]["answer"]],
           "S3": [r0["S3_ordinary_risk_matched"]["answer"], r1["S3_ordinary_risk_matched"]["answer"]]}
rep["summary"] = summary
print(json.dumps(summary, indent=2))
for k, v in sorted(rep["arrays"].items()):
    print(f"  {k:28s} max |diff| {v['max_abs_diff']:.2e}  placements differ {100 * v['max_share_placements_differ']:.2f}%")
if a.out:
    Path(a.out).write_text(json.dumps(rep, indent=2))
