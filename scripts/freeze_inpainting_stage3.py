"""Freeze the Stage 3 protocol BEFORE any Stage 3 model exists, or write a dated amendment to a freeze.

python scripts/freeze_inpainting_stage3.py configs/inpainting_full.yaml
Writes <config>.frozen.json: SHA-256 of the protocol, the config, the Stage 3 scripts, every src module,
the vendored upstream code and the VAEAC runtime patches; the data fingerprint; and each seed's subset
hashes. Refuses to overwrite an existing freeze file or to freeze once the results folder exists.

python scripts/freeze_inpainting_stage3.py configs/inpainting_full.yaml --amend configs/inpainting_full.frozen.json \
    --affected-seeds 3 --note "..."
Writes <config>.amend<N>.frozen.json for a dated amendment (described in the protocol): the same record
for the amended files, plus the SHA-256 of the freeze file it amends and the seeds the amendment affects.
The data and every seed's subsets must be unchanged. Selections frozen under the earlier freeze stand
only for seeds the amendment does not list as affected (src/inpaint_stage3.selection_accepted).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import image_data, inpaint_stage3 as s3  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("config")
ap.add_argument("--frozen", default=None, help="default: <config>.frozen.json (amendment: <config>.amend<N>.frozen.json)")
ap.add_argument("--out", default=None, help="results root that must not exist yet (default as the runner)")
ap.add_argument("--amend", default=None, help="freeze file this amendment replaces")
ap.add_argument("--affected-seeds", type=int, nargs="+", default=None, help="amendment: seeds whose results it affects")
ap.add_argument("--note", default=None, help="amendment: one-line description (details in the protocol)")
a = ap.parse_args()


def rel_or_abs(p):
    p = Path(p).resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


cfg_path = Path(a.config).resolve()
cfg_rel = str(cfg_path.relative_to(ROOT))
out_root = Path(a.out) if a.out else ROOT / "results" / f"inpainting_{cfg_path.stem.replace('inpainting_', '')}"
cfg = yaml.safe_load(cfg_path.read_bytes())

_, identities = image_data.read_identities(image_data.CELEBA_DIR / "identity_CelebA.txt")
subsets = {}
for seed in cfg["seeds"]:
    sub, _ = s3.subsets(identities, seed, cfg)
    subsets[str(seed)] = s3.subset_hashes(sub, identities)
data = s3.data_fingerprint()

if a.amend is None:
    assert a.affected_seeds is None and a.note is None, "--affected-seeds / --note only with --amend"
    frozen_path = Path(a.frozen) if a.frozen else cfg_path.with_suffix(".frozen.json")
    assert not out_root.exists(), f"{out_root} exists: freezing must precede every Stage 3 model"
    note = "Verified by scripts/run_inpainting_stage3.py at every start. Written before any Stage 3 model."
    extra = {}
else:
    prev_path = Path(a.amend).resolve()
    prev = json.loads(prev_path.read_text())
    chain = s3.freeze_chain(prev_path)  # also checks the earlier chain is intact
    frozen_path = Path(a.frozen) if a.frozen else cfg_path.with_suffix(f".amend{len(chain)}.frozen.json")
    assert prev["config"] == cfg_rel, "an amendment keeps the config file"
    assert prev["results_root"] == rel_or_abs(out_root), "an amendment keeps the results root"
    assert prev["data"] == data, "data changed: not an amendment"
    assert prev["subsets"] == subsets, "subsets changed: not an amendment"
    assert a.affected_seeds and set(a.affected_seeds) <= set(cfg["seeds"]), "--affected-seeds must name frozen seeds"
    assert a.note, "--note is required for an amendment"
    note = f"AMENDMENT {len(chain)}: {a.note}"
    extra = {"amends": {"path": rel_or_abs(prev_path), "sha256": s3.sha(prev_path),
                        "affected_seeds": sorted(set(a.affected_seeds)), "note": a.note}}
assert not frozen_path.exists(), f"{frozen_path} exists: already frozen"

frozen = {"frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "note": note, "config": cfg_rel,
          "results_root": rel_or_abs(out_root),
          "files": {rel: s3.sha(ROOT / rel) for rel in s3.frozen_file_list(cfg_rel)},
          "data": data, "subsets": subsets, **extra}
frozen_path.write_text(json.dumps(frozen, indent=2))
print(f"frozen {len(frozen['files'])} files -> {frozen_path}")
if a.amend is not None:
    changed = sorted(k for k in frozen["files"] if prev["files"].get(k) != frozen["files"][k])
    print("amended files:", changed)
