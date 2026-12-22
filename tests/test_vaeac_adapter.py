"""VAEAC port: adapter equivalence with upstream, and the inference-path leakage guarantees.

The equivalence test is pinned to CPU with one thread and deterministic algorithms: bit-identity
of parameters is only meaningful where kernels are deterministic (MPS/CUDA reductions need not be).
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

PROBE = Path(__file__).with_name("vaeac_equivalence_probe.py")
# Upstream train.py moves the model to CUDA whenever a GPU is visible; hide it so both modes run on CPU.
CPU_ENV = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}


def test_adapter_two_epochs_bit_identical_to_upstream_train_py(tmp_path):
    outs = {}
    for mode in ("upstream", "adapter"):
        outs[mode] = tmp_path / f"{mode}.pt"
        r = subprocess.run([sys.executable, str(PROBE), mode, str(outs[mode])], capture_output=True, text=True, env=CPU_ENV)
        assert r.returncode == 0, r.stderr[-2000:]
    a, b = torch.load(outs["upstream"]), torch.load(outs["adapter"])
    assert a["model"].keys() == b["model"].keys()
    for k in a["model"]:
        assert torch.equal(a["model"][k], b["model"][k]), k  # includes BatchNorm buffers
    sa, sb = a["optimizer"]["state"], b["optimizer"]["state"]
    assert sa.keys() == sb.keys()
    for k in sa:
        for n in ("exp_avg", "exp_avg_sq", "step"):
            assert torch.equal(torch.as_tensor(sa[k][n]), torch.as_tensor(sb[k][n])), (k, n)
    # Negative control: the same replica without upstream's validation passes (which consume the
    # global RNG and update BatchNorm statistics) must NOT match, so the test is not vacuous.
    neg = tmp_path / "neg.pt"
    r = subprocess.run([sys.executable, str(PROBE), "adapter_novalid", str(neg)], capture_output=True, text=True, env=CPU_ENV)
    assert r.returncode == 0, r.stderr[-2000:]
    c = torch.load(neg)
    assert any(not torch.equal(a["model"][k], c["model"][k]) for k in a["model"])


@pytest.fixture(scope="module")
def imp():
    pytest.importorskip("torchvision")
    from src.vaeac_adapter import VAEACImputer
    torch.manual_seed(0)
    m = VAEACImputer("cpu")
    from src import patch_masks
    x = torch.rand(8, 3, 64, 64) * 2 - 1
    for _ in range(3):  # populate BatchNorm running statistics
        p = torch.randint(64, (8,))
        loss, _ = m.base_loss(x, (~patch_masks.observed_mask(p)).float())
        m.optimizer.zero_grad(); loss.backward(); m.optimizer.step()
    return m


def test_hidden_patch_never_reaches_inference(imp):
    from src import patch_masks
    g = torch.Generator().manual_seed(1)
    x = torch.rand(4, 3, 64, 64, generator=g) * 2 - 1
    p = 27
    mask = patch_masks.observed_mask(torch.full((4,), p))
    patch_masks.assert_legal(mask)
    z = torch.randn(4, 5, 256, 1, 1, generator=g)
    e = torch.randn(4, 5, patch_masks.HIDDEN_DIMS, generator=g)
    sl = torch.full((4,), p)
    a = imp.sample_patch(x, mask, sl, z, e)[0]
    # gathered patch equals the corresponding pixels of the full generated image
    r, c = patch_masks.patch_slices(p)
    assert torch.equal(patch_masks.flat_index([p])[0], torch.arange(3 * 64 * 64).reshape(3, 64, 64)[:, r, c].reshape(-1))
    for fill in (float("nan"), 1e6, -1e6):
        x2 = x.clone()
        x2[~mask] = fill
        b = imp.sample_patch(x2, mask, sl, z, e)[0]
        assert torch.equal(a, b), fill
    # a visible pixel does change the prediction (sanity)
    x3 = x.clone(); x3[:, :, 0, 0] += 1
    assert not torch.equal(a, imp.sample_patch(x3, mask, sl, z, e)[0])


def test_prediction_independent_of_batch_companions(imp):
    """Eval-mode sampling: an image's predictive draws do not depend on other images in the batch."""
    from src import patch_masks
    g = torch.Generator().manual_seed(2)
    x = torch.rand(6, 3, 64, 64, generator=g) * 2 - 1
    mask = patch_masks.observed_mask(torch.full((6,), 10))
    sl = torch.full((6,), 10)
    z = torch.randn(6, 3, 256, 1, 1, generator=g)
    e = torch.randn(6, 3, 192, generator=g)
    full = imp.sample_patch(x, mask, sl, z, e)[0]
    part = imp.sample_patch(x[:2], mask[:2], sl[:2], z[:2], e[:2])[0]
    assert torch.allclose(full[:2], part, rtol=1e-5, atol=1e-5)
    assert imp.model.training  # sampling restores the training flag
