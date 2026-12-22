"""Stage 3b helpers (docs/inpainting_stage3b_protocol.md). Lives in scripts/, not src/: Stage 3's freeze
hashes every src/*.py file, so Stage 3b adds no file there and changes none.

- arm_cfg: the only training change against Stage 3, B3's own robust-term weight (lambda_arm).
- frozen_file_list / verify_frozen: the Stage 3b freeze (protocol, config, Stage 3b scripts, src, upstream,
  patches, data, subsets). Amendment chains, if ever needed, use src/inpaint_stage3.freeze_chain.
- manipulation_check: B3's validation cost against B1, decided before test (protocol, "Hypothesis").
- pilot_subsets: identity-disjoint pilot images that avoid every identity of the Stage 3b test splits.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import image_data, inpaint_stage3 as s3  # noqa: E402

PROTOCOL = "docs/inpainting_stage3b_protocol.md"
SCRIPTS = ["scripts/run_inpainting_stage3b.py", "scripts/freeze_inpainting_stage3b.py", "scripts/stage3b_lib.py",
           "scripts/pilot_inpainting_stage3b.py"]


def arm_cfg(cfg, arm):
    """Config for training one arm: Stage 3's, with lambda replaced by lambda_arm[arm] when given."""
    lam = (cfg.get("lambda_arm") or {}).get(arm)
    if lam is None:
        return cfg
    assert arm in ("B1", "B2", "B3"), f"lambda_arm for {arm}: only robust arms have a robust term"
    return {**cfg, "lambda": float(lam)}


def frozen_file_list(config_rel):
    rel = [PROTOCOL, config_rel, *SCRIPTS]
    rel += sorted(str(p.relative_to(ROOT)) for p in (ROOT / "src").glob("*.py"))
    rel += sorted(str(p.relative_to(ROOT)) for p in (ROOT / "third_party" / "vaeac").rglob("*.py")
                  if "__pycache__" not in p.parts and ".git" not in p.parts)
    rel += sorted(str(p.relative_to(ROOT)) for p in (ROOT / "patches" / "vaeac_runtime").rglob("*") if p.is_file())
    return rel


def verify_frozen(frozen_path, config_rel):
    """Refuse to run unless every frozen file, the data fingerprint and the file list itself match."""
    fz = json.loads(Path(frozen_path).read_text())
    assert sorted(fz["files"]) == sorted(frozen_file_list(config_rel)), "set of frozen files changed"
    for rel, h in fz["files"].items():
        assert s3.sha(ROOT / rel) == h, f"{rel} changed after freezing"
    assert fz["data"] == s3.data_fingerprint(), "data changed after freezing"
    assert fz.get("stage") == "3b", "not a Stage 3b freeze file"
    s3.freeze_chain(frozen_path)
    return fz


def manipulation_check(table_es, min_cost):
    """B3's validation cost against B1: the worse of its fixed and random ES ratios. Passes if >= 1 + min_cost."""
    rf = table_es["B3"]["fixed"] / table_es["B1"]["fixed"]
    rr = table_es["B3"]["random"] / table_es["B1"]["random"]
    return {"b3_val_fixed_ratio": rf, "b3_val_random_ratio": rr, "b3_val_cost": max(rf, rr) - 1,
            "min_cost": min_cost, "passes": bool(max(rf, rr) - 1 >= min_cost)}


def pilot_choice(rows, min_cost):
    """rows: [{"lambda_b3": l, "b3_val_cost": c}, ...]. The smallest lambda whose B3 costs >= min_cost;
    if none does, the largest lambda (reported as such)."""
    rows = sorted(rows, key=lambda r: r["lambda_b3"])
    ok = [r for r in rows if r["b3_val_cost"] >= min_cost]
    return {"lambda_b3": (ok[0] if ok else rows[-1])["lambda_b3"], "reached_min_cost": bool(ok)}


def pilot_subsets(identities, cfg):
    """Pilot images: expert-training and validation images from the pilot seed's identity split, drawn only
    from identities that are in NO Stage 3b test split (so the pilot sees no future test person).
    Sizes n_train and n_val, as the main run. Identity-disjoint, asserted."""
    p = cfg["pilot"]
    excluded = set()
    for seed in cfg["seeds"]:
        sub, _ = s3.subsets(identities, seed, cfg)
        excluded |= set(np.unique(identities[sub["test"]]).tolist())
    split = image_data.identity_split(identities, p["seed"])
    keep = ~np.isin(identities, list(excluded))
    st = cfg["streams"]
    out = {}
    for k, pool, n, stream in (("expert_train", split["train"], cfg["n_train"], st["subset_expert"]),
                               ("val", split["val"], cfg["n_val"], st["subset_val"])):
        pool = pool[keep[pool]]
        assert len(pool) >= n, f"pilot {k}: pool of {len(pool)} images < {n}"
        out[k] = np.sort(np.random.default_rng(stream + p["seed"]).permutation(pool)[:n])
    image_data.assert_identity_disjoint(out, identities)
    for v in out.values():
        assert not set(np.unique(identities[v]).tolist()) & excluded, "pilot uses a Stage 3b test identity"
    return out, sorted(excluded)
