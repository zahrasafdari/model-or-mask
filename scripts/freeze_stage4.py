"""Freeze Stage 4 (docs/stage4_protocol.md): write configs/stage4.frozen.json with the SHA-256 of the protocol,
the config, both Stage 4 scripts and every src/*.py file, plus the data-cache fingerprint. Refuses to overwrite.

    python scripts/freeze_stage4.py
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_stage4 import frozen_file_list, sha  # noqa: E402

out = ROOT / "configs/stage4.frozen.json"
assert not out.exists(), f"{out} exists: Stage 4 is already frozen (changes need a dated amendment)"
files = {rel: sha(ROOT / rel) for rel in frozen_file_list()}
data = (ROOT / "data/processed/celeba64/images.npy.sha256").read_text().split()[0]
out.write_text(json.dumps({"stage": "stage4", "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
                           "files": files, "data_images_sha256": data}, indent=1))
print("frozen:", out, len(files), "files")
