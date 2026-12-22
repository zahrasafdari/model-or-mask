"""Subprocess helper for the VAEAC adapter equivalence test (CPU, 1 thread).

mode 'upstream': runs the pinned, patched upstream train.py UNMODIFIED via runpy, injecting only
its inputs (a `datasets` module with synthetic 64x64 images and a model module built from
src/vaeac_celeba64.py with a single-patch mask generator).
mode 'adapter': replays upstream's loop structure (same DataLoaders, the same validation-IWAE
calls, which consume the global RNG) but performs every update with VAEACImputer.base_loss.
Both write the final model and optimizer state to `out`.
"""
import os
import runpy
import sys
import tempfile
import types
from math import ceil
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import patch_masks, vaeac_upstream  # noqa: E402
from src import vaeac_celeba64 as arch  # noqa: E402

mode, out = sys.argv[1], sys.argv[2]
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
g = torch.Generator().manual_seed(123)
TRAIN = [t for t in torch.rand(24, 3, 64, 64, generator=g) * 2 - 1]
VAL = [t for t in torch.rand(8, 3, 64, 64, generator=g) * 2 - 1]
BATCH, EPOCHS, IWAE_K, VALS_PER_EPOCH = 4, 2, 2, 2


def mask_generator(batch):
    """Upstream convention (1 = unobserved): one uniformly placed 8x8 patch per image (global RNG)."""
    p = torch.randint(patch_masks.N_PLACEMENTS, (batch.shape[0],))
    return (~patch_masks.observed_mask(p)).float()


mods = vaeac_upstream.load()
torch.manual_seed(0)
if mode == "upstream":
    proposal, prior, generative = arch.build_networks(mods)
    pkg = types.ModuleType("eqmodel")
    m = types.ModuleType("eqmodel.model")
    m.reconstruction_log_prob = mods["prob_utils"].GaussianLoss(arch.MIN_SIGMA)
    m.proposal_network, m.prior_network, m.generative_network = proposal, prior, generative
    m.optimizer, m.batch_size, m.mask_generator, m.vlb_scale_factor = arch.optimizer, BATCH, mask_generator, arch.VLB_SCALE_FACTOR
    pkg.model = m
    ds = types.ModuleType("datasets")
    ds.load_dataset = lambda name: {"tr": TRAIN, "va": VAL}[name]
    sys.modules.update({"eqmodel": pkg, "eqmodel.model": m, "datasets": ds})
    work = tempfile.mkdtemp()
    os.makedirs(Path(work) / "eqmodel")
    os.chdir(work)
    sys.argv = ["train.py", "--model_dir", "eqmodel", "--epochs", str(EPOCHS), "--train_dataset", "tr",
                "--validation_dataset", "va", "--validation_iwae_num_samples", str(IWAE_K),
                "--validations_per_epoch", str(VALS_PER_EPOCH)]
    g_ = runpy.run_path(str(vaeac_upstream.build() / "train.py"), run_name="__main__")
    torch.save({"model": g_["model"].state_dict(), "optimizer": g_["optimizer"].state_dict()}, out)
else:
    from torch.utils.data import DataLoader
    from src.vaeac_adapter import VAEACImputer
    tu = mods["train_utils"]
    imp = VAEACImputer("cpu")
    dataloader = DataLoader(TRAIN, batch_size=BATCH, shuffle=True, drop_last=False, num_workers=0)
    val_dataloader = DataLoader(VAL, batch_size=BATCH, shuffle=True, drop_last=False, num_workers=0)
    validation_batches = ceil(len(dataloader) / VALS_PER_EPOCH)
    for epoch in range(EPOCHS):
        for i, batch in enumerate(dataloader):
            if mode == "adapter" and any([i == 0 and epoch == 0, i % validation_batches == validation_batches - 1,
                                          i + 1 == len(dataloader)]):  # mode 'adapter_novalid': negative control
                tu.get_validation_iwae(val_dataloader, mask_generator, BATCH, imp.model, IWAE_K, False)
            batch = tu.extend_batch(batch, dataloader, BATCH)
            mask = mask_generator(batch)
            imp.optimizer.zero_grad()
            loss, _ = imp.base_loss(batch, mask)
            loss.backward()
            imp.optimizer.step()
    torch.save({"model": imp.model.state_dict(), "optimizer": imp.optimizer.state_dict()}, out)
