"""Stage 3b (docs/inpainting_stage3b_protocol.md): B3's own robust-term weight, the freeze, the manipulation
check, the pilot rule and the pilot's identity exclusion. CPU, synthetic data."""
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from src import inpaint_stage3 as s3
from src.inpaint_train import train
from src.vaeac_adapter import VAEACImputer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import stage3b_lib as lib3b  # noqa: E402

CACHE = np.random.default_rng(0).integers(0, 256, size=(24, 64, 64, 3), dtype=np.uint8)
TCFG = {"batch_size": 8, "n_cand": 4, "s_mine": 2, "s_train": 2, "lambda": 1.0, "cap_rows": 256,
        "streams": {"mine": 6000, "train_noise": 7000}, "lambda_arm": {"B3": 3.0}}


def test_arm_cfg_changes_only_b3():
    for arm in ("W", "B0", "B1", "B2"):
        assert lib3b.arm_cfg(TCFG, arm) is TCFG
    c = lib3b.arm_cfg(TCFG, "B3")
    assert c["lambda"] == 3.0 and TCFG["lambda"] == 1.0  # the input config is not modified
    assert {k: v for k, v in c.items() if k != "lambda"} == {k: v for k, v in TCFG.items() if k != "lambda"}
    assert lib3b.arm_cfg({**TCFG, "lambda_arm": {"B3": None}}, "B3")["lambda"] == 1.0
    assert lib3b.arm_cfg({k: v for k, v in TCFG.items() if k != "lambda_arm"}, "B3")["lambda"] == 1.0
    with pytest.raises(AssertionError):
        lib3b.arm_cfg({**TCFG, "lambda_arm": {"W": 2.0}}, "W")


def _one_step_robust(cfg):
    """Robust term of B3's first (only) update from a fixed start: 8 images, batch 8."""
    torch.set_num_threads(1)
    torch.manual_seed(5)
    imp = VAEACImputer("cpu")
    log = io.StringIO()
    train(imp, CACHE, np.arange(8), cfg, seed=1, arm="B3", log=log, epochs=1, stream_offset=1)
    return json.loads(log.getvalue().splitlines()[-1])["robust"]


def test_training_uses_the_arm_weight():
    r1 = _one_step_robust(lib3b.arm_cfg({**TCFG, "lambda_arm": {}}, "B3"))
    r3 = _one_step_robust(lib3b.arm_cfg(TCFG, "B3"))
    assert r1 > 0 and abs(r3 / r1 - 3.0) < 1e-5  # same start, batch, mined placement and draws: exactly 3x


def test_runner_passes_arm_cfg_and_nothing_else_changed():
    a = (ROOT / "scripts" / "run_inpainting_stage3.py").read_text().splitlines()
    b = (ROOT / "scripts" / "run_inpainting_stage3b.py").read_text().splitlines()
    assert "lib3b.arm_cfg(cfg, arm)" in "\n".join(b)
    assert not any("train(m, cache, train_idx, cfg," in ln for ln in b)
    import difflib
    code = lambda lines: [ln for ln in lines if ln.strip() and not ln.lstrip().startswith(("#", "*", "python scripts"))]
    added = [ln[1:] for ln in difflib.unified_diff(code(a), code(b), lineterm="", n=0)
             if ln.startswith("+") and not ln.startswith("+++")]
    allowed = ("lib3b", "stage3b", "lambda_arm", "manip", "manipulation", "Stage 3b", "(scripts/run_inpainting_stage3.py)",
               "weight (config", "records lambda_arm", "f\"{manip", "f\"{'passes'", "B3 trains with", "Every start verifies",
               "scripts, code, upstream", "Per seed, in order", "the Stage 3b freeze file", 'str(ROOT / "scripts")')
    unexpected = [ln for ln in added if not any(t in ln for t in allowed)]
    assert not unexpected, unexpected


def test_manipulation_check_and_pilot_rule():
    T = {"B1": {"fixed": 1.0, "random": 2.0}, "B3": {"fixed": 1.06, "random": 1.98}}
    m = lib3b.manipulation_check(T, 0.05)
    assert m["passes"] and abs(m["b3_val_cost"] - 0.06) < 1e-12
    assert not lib3b.manipulation_check({**T, "B3": {"fixed": 1.04, "random": 2.08}}, 0.05)["passes"]  # 4% and 4%
    rows = [{"lambda_b3": 4.0, "b3_val_cost": 0.09}, {"lambda_b3": 2.0, "b3_val_cost": 0.06}]
    assert lib3b.pilot_choice(rows, 0.05) == {"lambda_b3": 2.0, "reached_min_cost": True}
    rows[1]["b3_val_cost"] = 0.03
    assert lib3b.pilot_choice(rows, 0.05) == {"lambda_b3": 4.0, "reached_min_cost": True}
    rows[0]["b3_val_cost"] = 0.04
    assert lib3b.pilot_choice(rows, 0.05) == {"lambda_b3": 4.0, "reached_min_cost": False}


def test_pilot_subsets_avoid_every_test_identity():
    ids = np.repeat(np.arange(400), 6)[np.random.default_rng(0).permutation(2400)]
    cfg = {"seeds": [4, 5, 6], "n_train": 200, "n_fit": 40, "n_val": 60, "n_test": 60, "gate_identity_frac": 0.2,
           "pilot": {"seed": 101},
           "streams": {"subset_identity": 9900, "subset_expert": 9910, "subset_gate": 9920, "subset_val": 9930,
                       "subset_test": 9940}}
    sub, excluded = lib3b.pilot_subsets(ids, cfg)
    test_ids = set()
    for s in cfg["seeds"]:
        test_ids |= set(ids[s3.subsets(ids, s, cfg)[0]["test"]].tolist())
    assert set(excluded) == test_ids
    for v in sub.values():
        assert not set(ids[v].tolist()) & test_ids
    assert not set(ids[sub["expert_train"]].tolist()) & set(ids[sub["val"]].tolist())
    assert len(sub["expert_train"]) == 200 and len(sub["val"]) == 60


def test_frozen_file_list_and_verify(tmp_path):
    rel = "configs/inpainting_stage3b.yaml"
    files = lib3b.frozen_file_list(rel)
    for f in [lib3b.PROTOCOL, rel, *lib3b.SCRIPTS, "src/patch_gates.py", "src/inpaint_train.py"]:
        assert f in files
    assert "docs/inpainting_protocol.md" not in files and "scripts/run_inpainting_stage3.py" not in files
    good = {"stage": "3b", "files": {f: s3.sha(ROOT / f) for f in files}, "data": s3.data_fingerprint()}
    p = tmp_path / "f.json"
    p.write_text(json.dumps(good))
    lib3b.verify_frozen(p, rel)
    for mutate, msg in ((lambda d: d["files"].__setitem__("scripts/stage3b_lib.py", "0" * 64), "changed after freezing"),
                        (lambda d: d["files"].pop("src/patch_gates.py"), "set of frozen files"),
                        (lambda d: d["data"].__setitem__("images_npy_sha256", "x"), "data changed"),
                        (lambda d: d.pop("stage"), "not a Stage 3b freeze")):
        bad = json.loads(json.dumps(good))
        mutate(bad)
        p.write_text(json.dumps(bad))
        with pytest.raises(AssertionError, match=msg):
            lib3b.verify_frozen(p, rel)


def test_stage3_freeze_still_verifies():
    s3.verify_frozen(ROOT / "configs" / "inpainting_full.amend1.frozen.json", "configs/inpainting_full.yaml")
