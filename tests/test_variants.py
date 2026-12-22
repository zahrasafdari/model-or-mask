import json
import subprocess
import sys
from pathlib import Path

import torch

PROBE = Path(__file__).with_name("variant_probe.py")


def _probe(sets, init_out="-", init_in="-", pred_out=None):
    out = subprocess.run([sys.executable, str(PROBE), ",".join(sets), str(init_out), str(init_in), str(pred_out)],
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_variants_leak_free_and_identical_at_matched_init(tmp_path):
    base = _probe(["runtime", "numerical"], tmp_path / "init.pt", "-", tmp_path / "fixed.pt")
    assert base["leak_free"]
    ref = torch.load(tmp_path / "fixed.pt")
    for name, sets in {"learned": ["runtime", "numerical", "model"],
                       "global": ["runtime", "numerical", "model_global"]}.items():
        r = _probe(sets, "-", tmp_path / "init.pt", tmp_path / f"{name}.pt")
        assert r["leak_free"], name
        assert abs(r["var_min"] - 0.1) < 1e-6 and abs(r["var_max"] - 0.1) < 1e-6, (name, r)
        got = torch.load(tmp_path / f"{name}.pt")
        assert torch.allclose(got["knots"], ref["knots"], atol=1e-6), name
        assert torch.allclose(got["samples"], ref["samples"], atol=1e-6), name
