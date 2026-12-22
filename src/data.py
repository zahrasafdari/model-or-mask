"""Public/synthetic numerical datasets, de-duplication, 60/20/20 row splits, train-only scaling."""
import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
WINE_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
WINE_SHA256 = "4a402cf041b025d4566d954c3b9ba8635a3a8a01e039005d97d6a710278cf05e"
WHITE_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-white.csv"
WHITE_SHA256 = "76c3f809815c17c07212622f776311faeb31e87610d52c26d87d6e361b169836"
SYNTH_SEED = 20261008
SYNTH_N = 3000
SYNTH_COEF = np.array([2.0, 0.8, 0.0, 0.0, 0.0])
SYNTH_NOISE_SD = 0.2


@dataclass
class Split:
    name: str
    columns: list
    target: int            # fixed evaluation target index H
    raw: np.ndarray        # de-duplicated raw records, original units
    train_idx: np.ndarray  # row ids into raw
    val_idx: np.ndarray
    test_idx: np.ndarray
    center: np.ndarray     # fitted on train rows only
    scale: np.ndarray
    source: dict

    def tensor(self, part):
        idx = {"train": self.train_idx, "val": self.val_idx, "test": self.test_idx}[part]
        return torch.tensor((self.raw[idx] - self.center) / self.scale, dtype=torch.float32)

    def hashes(self):
        return {k: hashlib.sha256(np.sort(v).astype(np.int64).tobytes()).hexdigest()[:16]
                for k, v in (("train", self.train_idx), ("val", self.val_idx), ("test", self.test_idx))}


def synthetic():
    rng = np.random.default_rng(SYNTH_SEED)
    c = rng.normal(size=(SYNTH_N, 5))
    y = c @ SYNTH_COEF + rng.normal(0, SYNTH_NOISE_SD, SYNTH_N)
    cols = ["c1", "c2", "c3", "c4", "c5", "y"]
    src = {"source": f"y = 2 c1 + 0.8 c2 + N(0, 0.2^2), c ~ N(0, I_5); numpy seed {SYNTH_SEED}",
           "rows": SYNTH_N}
    return np.column_stack([c, y]), cols, "y", src


def red_wine(cache=ROOT / "data" / "raw"):
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / "winequality-red.csv"
    if not path.exists():
        path.write_bytes(urllib.request.urlopen(WINE_URL, timeout=60).read())
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if sha != WINE_SHA256:
        raise RuntimeError(f"unexpected wine file hash {sha}")
    frame = pd.read_csv(path, sep=";")
    n_raw = len(frame)
    feats = frame.drop(columns=["quality"])  # label excluded from the imputer
    feats = feats.drop_duplicates().reset_index(drop=True)  # before splitting
    src = {"source": WINE_URL, "sha256": sha, "rows_raw": n_raw, "rows_dedup": len(feats),
           "preprocessing": "drop 'quality'; drop exact duplicate feature rows; train-only standardization",
           "citation": "Cortez et al., Decision Support Systems 47(4):547-553, 2009 (CC BY 4.0, UCI)"}
    return feats.to_numpy(dtype=np.float64), list(feats.columns), "alcohol", src


def white_wine(cache=ROOT / "data" / "raw"):
    """UCI white wine, preprocessed exactly like red_wine (quality dropped, duplicates removed)."""
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / "winequality-white.csv"
    if not path.exists():
        path.write_bytes(urllib.request.urlopen(WHITE_URL, timeout=60).read())
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if sha != WHITE_SHA256:
        raise RuntimeError(f"unexpected white wine file hash {sha}")
    frame = pd.read_csv(path, sep=";")
    n_raw = len(frame)
    feats = frame.drop(columns=["quality"]).drop_duplicates().reset_index(drop=True)
    src = {"source": WHITE_URL, "sha256": sha, "rows_raw": n_raw, "rows_dedup": len(feats),
           "preprocessing": "drop 'quality'; drop exact duplicate feature rows; train-only standardization",
           "citation": "Cortez et al., Decision Support Systems 47(4):547-553, 2009 (CC BY 4.0, UCI)"}
    return feats.to_numpy(dtype=np.float64), list(feats.columns), "alcohol", src


def load(name, seed, target=None):
    raw, cols, default_target, src = {"synthetic": synthetic, "redwine": red_wine, "whitewine": white_wine}[name]()
    target = target or default_target
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(raw))
    a, b = int(0.6 * len(raw)), int(0.8 * len(raw))
    tr, va, te = idx[:a], idx[a:b], idx[b:]
    center = raw[tr].mean(0)
    scale = raw[tr].std(0)
    scale[scale < 1e-12] = 1.0
    return Split(name, cols, cols.index(target), raw, tr, va, te, center, scale, src)


def save_split(split, path):
    np.savez(path, train=split.train_idx, val=split.val_idx, test=split.test_idx,
             center=split.center, scale=split.scale, columns=np.array(split.columns),
             target=split.target)
