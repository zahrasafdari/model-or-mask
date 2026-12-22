"""Build and import the pinned upstream VAEAC code with explicit, hashed patches.

Upstream: https://github.com/tigvarts/vaeac (Oleg Ivanov; linked from the ICLR 2019 paper,
"The code is available at https://github.com/tigvarts/vaeac", p. 6), MIT License.
third_party/vaeac stays unmodified; the files below are copied into
build/vaeac_patched_<hash12>/ and the patch files are applied with `patch -p1`.
Upstream uses flat imports (`from prob_utils import ...`), so the build directory is put
on sys.path and modules are imported by their upstream names. One variant per process.
"""
import hashlib
import importlib
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "third_party" / "vaeac"
URL = "https://github.com/tigvarts/vaeac"
PINNED_COMMIT = "80110ba55ed6b6362ddeea988980c007bb4f23f9"
LICENSE = "MIT License, Copyright (c) 2020 Oleg Ivanov"
PATCH_SETS = {
    # Runtime-only: uint8 mask indexing -> bool (torch >= 2 rejects uint8 masks). No semantic change.
    "runtime": sorted((ROOT / "patches" / "vaeac_runtime").glob("*.patch")),
}
REUSED_FILES = ["VAEAC.py", "nn_utils.py", "prob_utils.py", "train_utils.py", "train.py"]
MODULES = ["VAEAC", "nn_utils", "prob_utils", "train_utils"]


def upstream_commit():
    try:
        out = subprocess.run(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def patch_hash(sets=("runtime",)):
    h = hashlib.sha256()
    for name in sets:
        for p in PATCH_SETS[name]:
            h.update(p.name.encode())
            h.update(p.read_bytes())
    return h.hexdigest()


def build(sets=("runtime",), force=False):
    target = ROOT / "build" / f"vaeac_patched_{patch_hash(sets)[:12]}"
    if target.exists() and not force:
        return target
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    for rel in REUSED_FILES:
        shutil.copy2(UPSTREAM / rel, target / rel)
    for name in sets:
        for p in PATCH_SETS[name]:
            subprocess.run(["patch", "-s", "-p1", "-d", str(target), "-i", str(p)], check=True)
    return target


def load(sets=("runtime",)):
    """Import the patched upstream modules; returns a dict name -> module."""
    path = build(sets).resolve()
    for name in MODULES:
        m = sys.modules.get(name)
        if m is not None and not Path(m.__file__).resolve().is_relative_to(path):
            raise RuntimeError(f"{name} already imported from {m.__file__}; run each VAEAC variant in its own process")
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    mods = {name: importlib.import_module(name) for name in MODULES}
    for m in mods.values():
        assert Path(m.__file__).resolve().is_relative_to(path), m.__file__
    return mods


def provenance(sets=("runtime",)):
    return {"upstream_url": URL, "upstream_commit": upstream_commit(), "upstream_pinned": PINNED_COMMIT,
            "upstream_license": LICENSE, "patch_sets": list(sets), "patch_sha256": patch_hash(sets)}
