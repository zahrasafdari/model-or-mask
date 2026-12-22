"""CelebA loading, 64x64 preprocessing, identity-disjoint splits and split hashing.

Source: CelebA aligned images (Liu et al., ICCV 2015), files img_align_celeba/*.jpg,
identity_CelebA.txt and list_eval_partition.txt (non-commercial research use only).
Preprocessing (fixed once): upstream VAEAC's CenterCrop(128) of the 178x218 aligned image,
then resize to 64x64 (bilinear, antialiased), stored as uint8; tensors use upstream's
Normalize(0.5, 0.5) scale, i.e. pixel values in [-1, 1].
Splits are by IDENTITY, never by image: identities are permuted with numpy default_rng(seed)
and assigned 60/20/20 to train/val/test, so no person appears in two splits.
"""
import hashlib
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
CELEBA_DIR = ROOT / "data" / "raw" / "celeba" / "celeba"
CACHE = ROOT / "data" / "processed" / "celeba64"


def read_identities(path):
    names, ids = [], []
    for line in Path(path).read_text().split("\n"):
        if line.strip():
            f, i = line.split()
            names.append(f)
            ids.append(int(i))
    return names, np.array(ids)


def read_partition(path):
    names, part = [], []
    for line in Path(path).read_text().split("\n"):
        if line.strip():
            f, p = line.split()
            names.append(f)
            part.append(int(p))
    return names, np.array(part)


def official_partition_overlap(identities, partition):
    """Number of identities appearing in more than one official partition (0 train, 1 val, 2 test)."""
    sets = [set(identities[partition == k]) for k in (0, 1, 2)]
    return {"train_val": len(sets[0] & sets[1]), "train_test": len(sets[0] & sets[2]),
            "val_test": len(sets[1] & sets[2])}


def identity_split(identities, seed, fractions=(0.6, 0.2, 0.2)):
    """Image indices per split; identities (not images) are partitioned 60/20/20."""
    uniq = np.unique(identities)
    perm = np.random.default_rng(seed).permutation(uniq)
    a = int(round(fractions[0] * len(uniq)))
    b = a + int(round(fractions[1] * len(uniq)))
    groups = {"train": set(perm[:a].tolist()), "val": set(perm[a:b].tolist()), "test": set(perm[b:].tolist())}
    return {k: np.flatnonzero(np.isin(identities, list(v))) for k, v in groups.items()}


def split_hashes(split, identities):
    h = lambda a: hashlib.sha256(np.sort(np.asarray(a)).astype(np.int64).tobytes()).hexdigest()[:16]
    return {**{f"{k}_images": h(v) for k, v in split.items()},
            **{f"{k}_identities": h(np.unique(identities[v])) for k, v in split.items()}}


def assert_identity_disjoint(split, identities):
    ids = {k: set(identities[v].tolist()) for k, v in split.items()}
    for a in ids:
        for b in ids:
            if a < b:
                assert not (ids[a] & ids[b]), f"identity overlap between {a} and {b}"
    idx = np.concatenate(list(split.values()))
    assert len(idx) == len(np.unique(idx)), "image in two splits"


def preprocess(src=CELEBA_DIR, out=CACHE, limit=None):
    """Crop/resize every aligned image once; writes images.npy (uint8 [N,64,64,3]) and filenames.txt."""
    from PIL import Image
    from torchvision.transforms import functional as TF
    names, _ = read_identities(Path(src) / "identity_CelebA.txt")
    names = names[:limit] if limit else names
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    arr = np.lib.format.open_memmap(out / "images.npy", mode="w+", dtype=np.uint8, shape=(len(names), 64, 64, 3))
    for i, f in enumerate(names):
        img = Image.open(Path(src) / "img_align_celeba" / f).convert("RGB")
        img = TF.resize(TF.center_crop(img, 128), [64, 64], antialias=True)
        arr[i] = np.asarray(img, dtype=np.uint8)
    arr.flush()
    (out / "filenames.txt").write_text("\n".join(names) + "\n")
    return out


def load_cache(out=CACHE):
    images = np.load(Path(out) / "images.npy", mmap_mode="r")
    names = (Path(out) / "filenames.txt").read_text().split()
    return images, names


def to_tensor(uint8_hwc):
    """uint8 [n, 64, 64, 3] -> float [n, 3, 64, 64] in [-1, 1] (upstream Normalize(0.5, 0.5))."""
    x = torch.as_tensor(np.asarray(uint8_hwc)).permute(0, 3, 1, 2).float() / 255.0
    return (x - 0.5) / 0.5
