"""Run a configured experiment: python scripts/run_experiment.py configs/pilot.yaml [--out results/<id>]"""
import argparse
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline import run  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("config")
p.add_argument("--out")
p.add_argument("--device")
a = p.parse_args()
cfg = yaml.safe_load(open(a.config))
if a.device:
    cfg["device"] = a.device
out = Path(a.out) if a.out else ROOT / "results" / f"{Path(a.config).stem}_{time.strftime('%Y%m%d_%H%M%S')}"
print("writing to", out, flush=True)
run(cfg, out)
