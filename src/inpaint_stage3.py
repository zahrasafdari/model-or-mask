"""Stage 3 helpers: identity-disjoint image subsets, freeze manifest, identity-cluster bootstrap,
Monte Carlo error of paired differences. See docs/inpainting_protocol.md."""
import hashlib
import json
from pathlib import Path

import numpy as np

from . import image_data

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- subsets

def subsets(identities, seed, cfg):
    """Per seed: expert-training, gate-fitting, validation and test image indices (sorted).

    The seed's TRAIN identities are split by stream subset_identity + seed: a share gate_identity_frac
    is held out for gate fitting; the experts train on n_train images of the other identities. The gate
    is fitted on n_fit images of the held-out identities. Validation / test: n_val / n_test images of
    the seed's validation / test splits. Every pair of subsets is identity-disjoint (asserted)."""
    split = image_data.identity_split(identities, seed)
    image_data.assert_identity_disjoint(split, identities)
    st = cfg["streams"]
    train_ids = np.unique(identities[split["train"]])
    perm = np.random.default_rng(st["subset_identity"] + seed).permutation(train_ids)
    gate_ids = perm[: int(round(cfg["gate_identity_frac"] * len(train_ids)))]
    in_gate = np.isin(identities[split["train"]], gate_ids)
    pools = {"expert_train": (split["train"][~in_gate], cfg["n_train"], st["subset_expert"]),
             "gate_fit": (split["train"][in_gate], cfg["n_fit"], st["subset_gate"]),
             "val": (split["val"], cfg["n_val"], st["subset_val"]),
             "test": (split["test"], cfg["n_test"], st["subset_test"])}
    out = {}
    for k, (pool, n, stream) in pools.items():
        assert len(pool) >= n, f"{k}: pool of {len(pool)} images < {n}"
        out[k] = np.sort(np.random.default_rng(stream + seed).permutation(pool)[:n])
    image_data.assert_identity_disjoint(out, identities)
    return out, split


def subset_hashes(sub, identities):
    h = lambda a: hashlib.sha256(np.sort(np.asarray(a)).astype(np.int64).tobytes()).hexdigest()[:16]
    return {**{f"{k}_images": h(v) for k, v in sub.items()},
            **{f"{k}_identities": h(np.unique(identities[v])) for k, v in sub.items()}}


# ---------------------------------------------------------------- uncertainty

def cluster_bootstrap(d, clusters, n_boot, seed, level=0.95):
    """Percentile interval for mean(d), resampling clusters (identities) with replacement.
    The same seed gives the same resamples for every comparison (common resamples)."""
    d = np.asarray(d, dtype=np.float64)
    u, inv = np.unique(np.asarray(clusters), return_inverse=True)
    sums = np.bincount(inv, weights=d, minlength=len(u))
    cnt = np.bincount(inv, minlength=len(u)).astype(np.float64)
    idx = np.random.default_rng(seed).integers(0, len(u), size=(n_boot, len(u)))
    means = sums[idx].sum(1) / cnt[idx].sum(1)
    a = (1 - level) / 2
    lo, hi = np.quantile(means, [a, 1 - a])
    return {"diff": float(d.mean()), "lo": float(lo), "hi": float(hi), "boot_sd": float(means.std(ddof=1)),
            "n": int(len(d)), "n_clusters": int(len(u)), "n_boot": int(n_boot), "level": level}


def cluster_bootstrap_ratio(a, b, clusters, n_boot, seed, level=0.95):
    """Percentile interval for mean(a) / mean(b) (paired rows), resampling clusters."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    u, inv = np.unique(np.asarray(clusters), return_inverse=True)
    sa = np.bincount(inv, weights=a, minlength=len(u))
    sb = np.bincount(inv, weights=b, minlength=len(u))
    idx = np.random.default_rng(seed).integers(0, len(u), size=(n_boot, len(u)))
    r = sa[idx].sum(1) / sb[idx].sum(1)
    q = (1 - level) / 2
    lo, hi = np.quantile(r, [q, 1 - q])
    return {"ratio": float(a.mean() / b.mean()), "lo": float(lo), "hi": float(hi)}


def mc_se_of_mean_diff(d, d_rep):
    """Monte Carlo SE of mean(d) from two independent scoring passes of the same paired difference:
    per-row MC variance (d - d_rep)^2 / 2, summed, over n^2."""
    d, d_rep = np.asarray(d, np.float64), np.asarray(d_rep, np.float64)
    return float(np.sqrt(np.sum((d - d_rep) ** 2) / 2) / len(d))


# ---------------------------------------------------------------- freeze

def frozen_file_list(config_rel):
    """Files whose SHA-256 is frozen: protocol, config, Stage 3 scripts, all src modules, the vendored
    upstream (code files) and the VAEAC runtime patches."""
    rel = ["docs/inpainting_protocol.md", config_rel, "scripts/run_inpainting_stage3.py",
           "scripts/freeze_inpainting_stage3.py"]
    rel += sorted(str(p.relative_to(ROOT)) for p in (ROOT / "src").glob("*.py"))
    rel += sorted(str(p.relative_to(ROOT)) for p in (ROOT / "third_party" / "vaeac").rglob("*.py")
                  if "__pycache__" not in p.parts and ".git" not in p.parts)
    rel += sorted(str(p.relative_to(ROOT)) for p in (ROOT / "patches" / "vaeac_runtime").rglob("*") if p.is_file())
    return rel


def data_fingerprint():
    return {"images_npy_sha256": (image_data.CACHE / "images.npy.sha256").read_text().split()[0],
            "identity_file_sha256": sha(image_data.CELEBA_DIR / "identity_CelebA.txt")}


def verify_frozen(frozen_path, config_rel):
    """Refuse to run unless every frozen file, the data fingerprint and the file list itself match."""
    fz = json.loads(Path(frozen_path).read_text())
    assert sorted(fz["files"]) == sorted(frozen_file_list(config_rel)), "set of frozen files changed"
    for rel, h in fz["files"].items():
        assert sha(ROOT / rel) == h, f"{rel} changed after freezing"
    assert fz["data"] == data_fingerprint(), "data changed after freezing"
    freeze_chain(frozen_path)  # every earlier freeze file of an amendment is intact
    return fz


def freeze_chain(frozen_path):
    """[(path, sha256, seeds affected by the amendment that replaced it)] from the given freeze file back to
    the original one. Each amendment names the file it amends with that file's SHA-256, checked here."""
    path, out = Path(frozen_path), []
    while True:
        fz = json.loads(path.read_text())
        am = fz.get("amends")
        out.append((path, sha(path), None if am is None else sorted(am["affected_seeds"])))
        if am is None:
            return out
        prev = ROOT / am["path"]
        assert sha(prev) == am["sha256"], f"{am['path']} changed: amendment chain broken"
        path = prev


def selection_accepted(frozen_path, seed, selection_sha):
    """A seed's frozen selection stands under the current freeze file if it was frozen under it, or under an
    earlier freeze file of the chain AND no later amendment lists the seed as affected."""
    affected = set()
    for _, h, aff in freeze_chain(frozen_path):
        if h == selection_sha:
            return seed not in affected
        affected |= set(aff or [])
    return False
