import math

import numpy as np
import torch

from src import image_data, patch_masks
from src.energy_scores import (bernoulli_mixture_draws, energy_score_fair, mixture_es, mixture_terms,
                               stratified_mixture_draws)
from src.scores import crps_fair, crps_gauss_mixture


def test_energy_score_reduces_to_crps_and_matches_bruteforce():
    g = torch.Generator().manual_seed(0)
    s = torch.randn(5, 30, 1, generator=g, dtype=torch.float64)
    y = torch.randn(5, 1, generator=g, dtype=torch.float64)
    assert torch.allclose(energy_score_fair(s, y), crps_fair(s[..., 0], y[:, 0]), atol=1e-12)
    s = torch.randn(7, 4, generator=g, dtype=torch.float64)  # S=7, D=4
    y = torch.randn(4, generator=g, dtype=torch.float64)
    S = 7
    brute = sum((s[i] - y).norm() for i in range(S)) / S - sum(
        (s[i] - s[j]).norm() for i in range(S) for j in range(S) if i != j) / (2 * S * (S - 1))
    assert torch.allclose(energy_score_fair(s, y), brute)
    # N(0, 1) at y = 0 in D = 1: (sqrt(2) - 1) / sqrt(pi)
    big = torch.randn(400, 2000, 1, generator=g, dtype=torch.float64)
    est = energy_score_fair(big, torch.zeros(400, 1, dtype=torch.float64)).mean()
    assert abs(float(est) - (math.sqrt(2) - 1) / math.sqrt(math.pi)) < 0.005


def test_mixture_quadratic_matches_pooled_bernoulli_and_endpoints():
    g = torch.Generator().manual_seed(1)
    s0 = torch.randn(3, 16, 5, generator=g, dtype=torch.float64)
    s1 = torch.randn(3, 16, 5, generator=g, dtype=torch.float64) + 1
    y = torch.randn(3, 5, generator=g, dtype=torch.float64)
    t = mixture_terms(s0, s1, y, fair=True)
    assert torch.allclose(mixture_es(torch.tensor(0., dtype=torch.float64), t), energy_score_fair(s0, y))
    assert torch.allclose(mixture_es(torch.tensor(1., dtype=torch.float64), t), energy_score_fair(s1, y))


def _known_mixture(w, mu1=3.0, sd1=0.5):
    """1-D mixture (1-w) N(0,1) + w N(mu1, sd1^2): exact ES (= CRPS) at y = 0.4."""
    # exact CRPS of the 2-component mixture, written as an equally weighted Gaussian mixture
    k = int(round(w * 1000))
    mu = torch.cat([torch.zeros(1000 - k), torch.full((k,), mu1)])[None].double()
    sd = torch.cat([torch.ones(1000 - k), torch.full((k,), sd1)])[None].double()
    return float(crps_gauss_mixture(mu, sd, torch.tensor([0.4], dtype=torch.float64)))


def test_bernoulli_mixture_unbiased_and_stratified_biased():
    w, S, R = 0.5, 4, 20000
    truth = _known_mixture(w)
    g = torch.Generator().manual_seed(2)
    s0 = torch.randn(R, S, 1, generator=g, dtype=torch.float64)
    s1 = 3.0 + 0.5 * torch.randn(R, S, 1, generator=g, dtype=torch.float64)
    y = torch.full((R, 1), 0.4, dtype=torch.float64)
    bern = energy_score_fair(bernoulli_mixture_draws(s0, s1, w, g), y)
    strat = energy_score_fair(stratified_mixture_draws(s0, s1, w), y)
    se_b, se_s = float(bern.std() / math.sqrt(R)), float(strat.std() / math.sqrt(R))
    assert abs(float(bern.mean()) - truth) < 4 * se_b, (float(bern.mean()), truth, se_b)
    assert abs(float(strat.mean()) - truth) > 10 * se_s, (float(strat.mean()), truth, se_s)


def test_masks_hide_exactly_one_grid_patch_and_streams_identical():
    for p in range(patch_masks.N_PLACEMENTS):
        m = patch_masks.observed_mask(torch.tensor([p]))
        patch_masks.assert_legal(m)
        assert int((~m).sum()) == patch_masks.HIDDEN_DIMS == 192
    x = torch.rand(2, 3, 64, 64)
    assert patch_masks.extract_patch(x, 27).shape == (2, 192)
    ids = torch.arange(100, 140)
    a = patch_masks.random_placements(ids, 77)
    b = torch.cat([patch_masks.random_placements(ids[:13], 77), patch_masks.random_placements(ids[13:], 77)])
    assert torch.equal(a, b) and not torch.equal(a, patch_masks.random_placements(ids, 78))
    assert a.min() >= 0 and a.max() < 64


def test_identity_disjoint_split_on_synthetic_identities():
    rng = np.random.default_rng(0)
    ids = rng.integers(0, 500, size=5000)
    for seed in (1, 2, 3):
        sp = image_data.identity_split(ids, seed)
        image_data.assert_identity_disjoint(sp, ids)
        assert sum(len(v) for v in sp.values()) == len(ids)
        n_id = {k: len(np.unique(ids[v])) for k, v in sp.items()}
        assert abs(n_id["train"] / len(np.unique(ids)) - 0.6) < 0.01
        assert image_data.split_hashes(sp, ids) == image_data.split_hashes(image_data.identity_split(ids, seed), ids)
    # an image-level split would overlap identities: the assertion must catch it
    bad = {"train": np.arange(0, 3000), "val": np.arange(3000, 4000), "test": np.arange(4000, 5000)}
    try:
        image_data.assert_identity_disjoint(bad, ids)
        raise AssertionError("overlap not detected")
    except AssertionError as e:
        assert "overlap" in str(e)


def test_identity_disjoint_on_real_celeba_if_present():
    import pytest
    f = image_data.CELEBA_DIR / "identity_CelebA.txt"
    if not f.exists():
        pytest.skip("CelebA identity file not downloaded yet")
    _, ids = image_data.read_identities(f)
    for seed in (1, 2, 3):
        image_data.assert_identity_disjoint(image_data.identity_split(ids, seed), ids)
