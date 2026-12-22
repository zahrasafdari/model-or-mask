"""Runner-level guarantees for the inpainting experiment (CPU, synthetic uint8 cache)."""
import io

import numpy as np
import torch

from src import patch_masks
from src.inpaint_core import keyed_noise
from src.inpaint_eval import score_at
from src.inpaint_train import train
from src.vaeac_adapter import VAEACImputer

CFG = {"batch_size": 8, "n_cand": 4, "s_mine": 2, "s_train": 2, "lambda": 1.0, "cap_rows": 256,
       "streams": {"mine": 6000, "train_noise": 7000}}
CACHE = np.random.default_rng(0).integers(0, 256, size=(40, 64, 64, 3), dtype=np.uint8)


def _run(arm, start=None):
    torch.manual_seed(5)
    imp = VAEACImputer("cpu")
    if start is not None:
        imp.load_state(start)
    info = train(imp, CACHE, np.arange(24), CFG, seed=1, arm=arm, log=io.StringIO(), epochs=1,
                 stream_offset=0 if arm == "W" else 1)
    return imp, info


def test_fixed_seed_reproduces_training_exactly():
    torch.set_num_threads(1)
    a, _ = _run("W")
    b, _ = _run("W")
    for k, v in a.model.state_dict().items():
        assert torch.equal(v, b.model.state_dict()[k]), k


def test_arms_share_streams_and_differ_only_in_robust_term():
    torch.set_num_threads(1)
    w, _ = _run("W")
    start = w.state()
    _, i0 = _run("B0", start)
    _, i1 = _run("B1", start)
    _, i1b = _run("B1", start)
    assert i0["steps"] == i1["steps"] == 3  # 24 images / batch 8, same updates for every arm
    assert i1["placement_counts"] == i1b["placement_counts"] and sum(i1["placement_counts"]) == 24
    assert sum(i0["placement_counts"]) == 0  # B0 draws the streams but never uses the robust term


def test_search_and_scoring_draws_independent():
    ids = torch.arange(5)
    zs, es = keyed_noise(3000 + 1, ids, 4)
    zc, ec = keyed_noise(4000 + 1, ids, 4)
    assert not torch.allclose(zs, zc) and not torch.allclose(es, ec)
    torch.manual_seed(0)
    imp = VAEACImputer("cpu")
    x = torch.rand(5, 3, 64, 64) * 2 - 1
    pl = torch.full((5,), patch_masks.FIXED_PLACEMENT)
    a = score_at(imp, x, ids, pl, 4001, 6)["es"]
    keyed_noise(3001, ids, 16)  # a search in between must not change scoring draws
    b = score_at(imp, x, ids, pl, 4001, 6)["es"]
    assert torch.equal(a, b)
