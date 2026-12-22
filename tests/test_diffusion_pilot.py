"""CPU checks of the diffusion pilot's geometry and keyed seeds (no diffusers, no GPU, no data needed)."""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import diffusion_pilot_lib as L  # noqa: E402
from src import patch_masks  # noqa: E402


def test_cells_are_vaeac_cells_scaled_by_4():
    for p in range(64):
        r256, c256 = L.cell_slices(p)
        r64, c64 = patch_masks.patch_slices(p)
        assert (r256.start, r256.stop, c256.start, c256.stop) == (4 * r64.start, 4 * r64.stop, 4 * c64.start, 4 * c64.stop)


def test_mask_hides_exactly_one_cell():
    m = L.observed_mask256(torch.arange(64))
    assert ((~m).reshape(64, -1).sum(1) == 32 * 32).all()
    assert (L.observed_mask256([27])[0, 0] == F.interpolate(patch_masks.observed_mask([27])[:, :1].float(),
                                                             scale_factor=4).bool()[0, 0]).all()


def test_pooled_patch_matches_vaeac_patch_order():
    x = torch.randn(3, 3, 256, 256)
    x64 = F.avg_pool2d(x, 4)
    for p in (0, 4, 27, 63):
        pooled = L.pool_native(L.extract_native(x, [p] * 3))
        assert torch.allclose(pooled, patch_masks.extract_patch(x64, p), atol=1e-6)


def test_sanitize_assigns_zero_even_for_nan():
    x = torch.full((1, 3, 256, 256), float("nan"))
    m = L.observed_mask256([5])
    s = L.sanitize(x, m)
    assert (s[~m.expand_as(s)] == 0).all()


def test_draw_seeds_are_keyed_and_distinct():
    assert L.draw_seed(13000, 5, 0) == L.draw_seed(13000, 5, 0)
    seeds = {L.draw_seed(st, i, d) for st in (13000, 14000) for i in range(50) for d in range(64)}
    assert len(seeds) == 2 * 50 * 64
