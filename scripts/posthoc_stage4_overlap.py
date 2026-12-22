"""POST HOC, EXPLORATORY: overlap of the Stage 4 evaluation people across seeds, and a sensitivity re-analysis.

Stage 4 (docs/stage4_protocol.md) evaluates, for each seed, the people of that seed's test split who were not in
that seed's Stage 3 / 3b test subset. The identity splits differ across seeds, so a person can appear in several
seeds' Stage 4 sets, and can have been in another seed's Stage 3 / 3b test subset. This script counts:
  - person-seed pairs, distinct people and distinct images over the six seeds;
  - Stage 4 people (and image-seed pairs) that were in ANY seed's Stage 3 / 3b test subset;
and re-runs the frozen Stage 4 analysis (scripts/analyze_stage4.analyse_seed, same bootstrap streams) on the people
who were never in any seed's Stage 3 / 3b test subset.

    python scripts/posthoc_stage4_overlap.py      (CPU; needs the CelebA identity file)
Writes results/posthoc_stage4_overlap.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src import image_data, inpaint_stage3 as s3  # noqa: E402
import analyze_stage4 as A  # noqa: E402

cfg4 = yaml.safe_load((ROOT / "configs/stage4.yaml").read_bytes())
_, ident = image_data.read_identities(image_data.CELEBA_DIR / "identity_CelebA.txt")
S4 = ROOT / cfg4["out"]
seeds = cfg4["seeds"]

tested_people, tested_images, s4 = {}, {}, {}
for s in seeds:
    sc = cfg4["stage_of_seed"][s]
    scfg = yaml.safe_load((ROOT / sc["config"]).read_bytes())
    sub, _ = s3.subsets(ident, s, scfg)
    fz = json.loads((ROOT / sc["frozen"]).read_text())
    assert s3.subset_hashes(sub, ident) == fz["subsets"][str(s)], f"seed {s}: subsets differ from the frozen hashes"
    tested_images[s] = set(sub["test"].tolist())
    tested_people[s] = set(ident[sub["test"]].tolist())
    d = dict(np.load(S4 / f"seed{s}" / "eval_arrays.npz"))
    assert (ident[d["ids"]] == d["identities"]).all()
    assert not set(d["identities"].tolist()) & tested_people[s], "Stage 4 people must be unseen in their own seed"
    s4[s] = d

any_tested_people = set().union(*tested_people.values())
any_tested_images = set().union(*tested_images.values())
pairs = sum(len(set(s4[s]["identities"].tolist())) for s in seeds)
people = set().union(*(set(s4[s]["identities"].tolist()) for s in seeds))
images = set().union(*(set(s4[s]["ids"].tolist()) for s in seeds))
img_pairs = sum(len(s4[s]["ids"]) for s in seeds)
people_tested_elsewhere = {p for p in people if p in any_tested_people}
img_pairs_scored_elsewhere = sum(int(np.isin(s4[s]["ids"], list(any_tested_images)).sum()) for s in seeds)
never = people - any_tested_people

res = {"status": "POST HOC, EXPLORATORY",
       "person_seed_pairs": pairs, "distinct_people": len(people), "image_seed_pairs": img_pairs,
       "distinct_images": len(images),
       "people_in_some_seeds_stage3_test": len(people_tested_elsewhere),
       "image_seed_pairs_in_some_seeds_stage3_test": img_pairs_scored_elsewhere,
       "people_never_in_any_stage3_test": len(never), "per_seed": {}}
for s in seeds:
    d = s4[s]
    keep = np.isin(d["identities"], list(never))
    dd = {k: (v[keep] if hasattr(v, "shape") and v.shape[:1] == keep.shape else v) for k, v in d.items()}
    r = A.analyse_seed(dd, s, cfg4)
    res["per_seed"][str(s)] = {
        "n_images": r["n_images"], "n_people": r["n_people"],
        "H1": {k: r["H1"][k] for k in ("gap_points", "ci", "answer")},
        "H2": {k: r["H2"][k] for k in ("share", "ci", "answer")},
        "H3": {k: r["H3"][k] for k in ("share", "ci", "answer")},
        "B3_vs_B1": {k: r["vs_B1"]["B3"][k] for k in ("PIW", "WP", "AVG")}}
OUT = ROOT / "results" / "posthoc_stage4_overlap.json"
OUT.write_text(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items() if k != "per_seed"}, indent=1))
for s, r in res["per_seed"].items():
    print(s, r["n_people"], r["n_images"], "H1", round(r["H1"]["gap_points"], 1), [round(x, 1) for x in r["H1"]["ci"]],
          r["H1"]["answer"], "H2", round(r["H2"]["share"], 2), r["H2"]["answer"], "H3", round(r["H3"]["share"], 2),
          [round(x, 3) for x in r["H3"]["ci"]], r["H3"]["answer"])
