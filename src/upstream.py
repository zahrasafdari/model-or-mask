"""Build and import the pinned upstream U-VAE code with explicit, hashed patches.

third_party/uvae is kept unmodified. This module copies the two upstream files we
reuse (modules/model.py, modules/train.py) into build/uvae_patched/ and applies the
patch files listed in PATCH_SETS with the system `patch` tool. Nothing is installed
and nothing logs in; wandb is optional and unused.
"""
import hashlib
import importlib
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "third_party" / "uvae"
PINNED_COMMIT = "19cf305c996068c8c534f9d4ec5a35d23c356511"
PATCH_SETS = {
    # Runtime-only: constructor name fix, optional wandb. No objective/prediction change.
    "runtime": sorted((ROOT / "patches" / "runtime").glob("*.patch")),
    # Numerical fix of the inverse quantile (changes the objective in edge cases). Not in the pilot.
    "numerical": sorted((ROOT / "patches" / "numerical").glob("*.patch")),
    # Architecture change: context-dependent (learned) prior variance. Diagnostic only.
    "model": sorted((ROOT / "patches" / "model").glob("*.patch")),
    # Control: learned prior variance that does NOT depend on context. Diagnostic only.
    "model_global": sorted((ROOT / "patches" / "model_global").glob("*.patch")),
}
REUSED_FILES = ["modules/model.py", "modules/train.py"]


def upstream_commit():
    try:
        out = subprocess.run(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"],
                             capture_output=True, text=True, check=True)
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
    """Create build/uvae_patched_<hash12> and return its path."""
    target = ROOT / "build" / f"uvae_patched_{patch_hash(sets)[:12]}"
    if target.exists() and not force:
        return target
    if target.exists():
        shutil.rmtree(target)
    (target / "modules").mkdir(parents=True)
    for rel in REUSED_FILES:
        shutil.copy2(UPSTREAM / rel, target / rel)
    (target / "modules" / "__init__.py").write_text("")
    for name in sets:
        for p in PATCH_SETS[name]:
            subprocess.run(["patch", "-s", "-p1", "-d", str(target), "-i", str(p)], check=True)
    return target


def load(sets=("runtime",)):
    """Import patched upstream `modules.model` and `modules.train`.

    Python caches `modules.*` per process, so one process can hold only one patch
    variant. Loading a different variant raises instead of silently reusing the first.
    """
    path = str(build(sets))
    loaded = sys.modules.get("modules.model")
    if loaded is not None and not Path(loaded.__file__).resolve().is_relative_to(Path(path).resolve()):
        raise RuntimeError(f"patch variant {sets} requested but {loaded.__file__} is already "
                           "imported; run each variant in a separate process")
    if path not in sys.path:
        sys.path.insert(0, path)
    model = importlib.import_module("modules.model")
    train = importlib.import_module("modules.train")
    assert Path(model.__file__).resolve().is_relative_to(Path(path)), model.__file__
    return model, train
