"""Freeze Stage 3b AFTER the pilot and BEFORE any Stage 3b model exists (docs/inpainting_stage3b_protocol.md).

python scripts/freeze_inpainting_stage3b.py configs/inpainting_stage3b.yaml

Writes <config>.frozen.json: SHA-256 of the protocol, the config, the Stage 3b scripts, every src module,
the vendored upstream code and the VAEAC runtime patches; the data fingerprint; each seed's subset hashes;
and the pilot record that chose lambda_arm.B3. Refuses unless:
  * the protocol is final (its status line says "Status: final") and the results root does not exist;
  * the pilot has finished (<pilot root>/pilot.json) and lambda_arm.B3 in the config equals its choice;
  * the config is the pilot's config with only lambda_arm.B3 filled in;
  * every src/*.py file and the data are unchanged since the pilot ran.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import stage3b_lib as lib3b  # noqa: E402
from src import image_data, inpaint_stage3 as s3  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("config")
ap.add_argument("--frozen", default=None, help="default: <config>.frozen.json")
ap.add_argument("--out", default=None, help="results root that must not exist yet (default as the runner)")
ap.add_argument("--pilot", default=None, help="pilot root (default: <results root>_pilot)")
a = ap.parse_args()


def rel_or_abs(p):
    p = Path(p).resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


cfg_path = Path(a.config).resolve()
cfg_rel = str(cfg_path.relative_to(ROOT))
out_root = Path(a.out) if a.out else ROOT / "results" / f"inpainting_{cfg_path.stem.replace('inpainting_', '')}"
pilot_root = Path(a.pilot) if a.pilot else out_root.with_name(out_root.name + "_pilot")
frozen_path = Path(a.frozen) if a.frozen else cfg_path.with_suffix(".frozen.json")
cfg = yaml.safe_load(cfg_path.read_bytes())

assert "Status: final" in (ROOT / lib3b.PROTOCOL).read_text().split("\n## ")[0], "protocol is not final"
assert not out_root.exists(), f"{out_root} exists: freezing must precede every Stage 3b model"
assert not frozen_path.exists(), f"{frozen_path} exists: already frozen"
pilot = json.loads((pilot_root / "pilot.json").read_text())
lam = (cfg.get("lambda_arm") or {}).get("B3")
assert lam is not None and float(lam) == float(pilot["choice"]["lambda_b3"]), \
    f"lambda_arm.B3 = {lam} but the pilot chose {pilot['choice']['lambda_b3']}"
assert {**cfg, "lambda_arm": None} == {**pilot["config"], "lambda_arm": None}, \
    "the config differs from the pilot's config in more than lambda_arm"
assert pilot["data"] == s3.data_fingerprint(), "data changed since the pilot"
changed = [rel for rel, h in pilot["src_sha256"].items() if s3.sha(ROOT / rel) != h]
assert not changed and sorted(pilot["src_sha256"]) == sorted(
    str(p.relative_to(ROOT)) for p in (ROOT / "src").glob("*.py")), f"src changed since the pilot: {changed}"

_, identities = image_data.read_identities(image_data.CELEBA_DIR / "identity_CelebA.txt")
subsets = {str(seed): s3.subset_hashes(s3.subsets(identities, seed, cfg)[0], identities) for seed in cfg["seeds"]}
frozen = {"stage": "3b", "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
          "note": "Verified by scripts/run_inpainting_stage3b.py at every start. Written after the pilot and "
                  "before any Stage 3b model.",
          "config": cfg_rel, "results_root": rel_or_abs(out_root),
          "files": {rel: s3.sha(ROOT / rel) for rel in lib3b.frozen_file_list(cfg_rel)},
          "data": s3.data_fingerprint(), "subsets": subsets,
          "pilot": {"path": rel_or_abs(pilot_root / "pilot.json"), "sha256": s3.sha(pilot_root / "pilot.json"),
                    "lambda_b3": float(lam), "reached_min_cost": pilot["choice"]["reached_min_cost"]}}
frozen_path.write_text(json.dumps(frozen, indent=2))
print(f"frozen {len(frozen['files'])} files, lambda_arm.B3 = {lam} -> {frozen_path}")
