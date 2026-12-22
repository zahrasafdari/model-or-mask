import copy

import pytest
import torch

from src import upstream
from src.attacks import model_attack, model_candidate_stats, objective
from src.evaluate import model_summary
from src.masks import assert_legal, base_mask, candidate_masks
from src.train import ARMS, finetune
from src.uvae_adapter import EncodedInfo, UVAEImputer

D, J = 6, 5
CFG = dict(latent_dim=8, batch_size=64)


@pytest.fixture
def imp():
    torch.manual_seed(0)
    m = UVAEImputer(D, CFG)
    x = torch.randn(256, D)
    for _ in range(30):  # make the network non-trivial
        loss, _ = m.base_loss(x)
        m.optimizer.zero_grad(); loss.backward(); m.optimizer.step()
    return m


def _noise(n, s, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, s, CFG["latent_dim"], generator=g), torch.rand(n, s, generator=g)


def test_adapter_base_loss_equals_upstream_training_step():
    _, train_mod = upstream.load()
    x = torch.randn(150, D)
    torch.manual_seed(3)
    a = UVAEImputer(D, CFG)
    b = UVAEImputer(D, CFG)
    b.load_state(copy.deepcopy(a.state()))
    loader = torch.utils.data.DataLoader(x, batch_size=CFG["batch_size"])
    torch.manual_seed(4)
    train_mod.train_function(a.model, loader, {**a.cfg, "epochs": 2}, a.optimizer, a.device)
    torch.manual_seed(4)
    for _ in range(2):
        # upstream's DataLoader iterator draws one base seed from the global RNG per epoch
        torch.empty((), dtype=torch.int64).random_()
        for xb in x.split(CFG["batch_size"]):
            loss, _ = b.base_loss(xb)
            b.optimizer.zero_grad(); loss.backward(); b.optimizer.step()
    for p, q in zip(a.model.parameters(), b.model.parameters()):
        assert torch.equal(p, q)


def test_hidden_values_and_target_truth_cannot_affect_predictions(imp):
    x = torch.randn(20, D)
    mask = candidate_masks(D, J, 1)[torch.arange(20) % 5]
    zn, al = _noise(20, 8)
    k1, s1 = imp.predict_target(x, mask, J, zn, al)
    x2 = x.clone()
    x2[~mask] = float("nan")  # includes target truth and attacker-hidden values
    k2, s2 = imp.predict_target(x2, mask, J, zn, al)
    x3 = x.clone()
    x3[~mask] = 1e3
    k3, s3 = imp.predict_target(x3, mask, J, zn, al)
    assert torch.equal(k1, k2) and torch.equal(s1, s2) and torch.equal(k1, k3)
    # attack scoring: truth changes the selected objective, never the predictive stats
    m1, v1, _ = model_candidate_stats(imp, x, candidate_masks(D, J, 1), J, 8, noise=_noise(20, 8))
    x4 = x.clone(); x4[:, J] += 5
    m4, v4, _ = model_candidate_stats(imp, x4, candidate_masks(D, J, 1), J, 8, noise=_noise(20, 8))
    assert torch.equal(m1, m4) and torch.equal(v1, v4)


def test_budget_zero_equals_benign_and_masks_are_legal(imp):
    x = torch.randn(30, D)
    c0 = candidate_masks(D, J, 0)
    assert c0.shape[0] == 1 and torch.equal(c0[0], base_mask(D, J))
    a = model_summary(imp, x, c0.expand(30, D), J, 32, torch.Generator().manual_seed(1))
    b = model_summary(imp, x, base_mask(D, J).expand(30, D), J, 32, torch.Generator().manual_seed(1))
    assert all(torch.equal(a[k], b[k]) for k in a)
    for budget in (1, 2):
        cands = candidate_masks(D, J, budget)
        for name in ("error", "score", "conf"):
            masks, _, _ = model_attack(imp, x, cands, J, name, 8, torch.Generator().manual_seed(2))
            assert_legal(masks, D, J, budget)


def test_enumeration_matches_bruteforce_reference(imp):
    x = torch.randn(6, D)
    cands = candidate_masks(D, J, 1)
    zn, al = _noise(6, 16)
    m, v, c = model_candidate_stats(imp, x, cands, J, 16, noise=(zn, al))
    from src.scores import crps_fair, knot_moments
    for i in range(6):
        best, best_k = -1, None
        for k in range(len(cands)):
            vals = torch.where(cands[k], x[i], torch.zeros(D))[None]
            knots, s = imp.predict_target(vals, cands[k][None], J, zn[i:i + 1], al[i:i + 1])
            mm, vv = knot_moments(knots, imp.delta)
            cc = crps_fair(s, x[i:i + 1, J])
            assert torch.allclose(mm, m[i, k], atol=1e-5) and torch.allclose(cc, c[i, k], atol=1e-5)
            score = float((mm - x[i, J]) ** 2 / (vv + 0.01))
            if score > best:
                best, best_k = score, k
        assert int(objective("conf", m, v, c, x[:, J, None]).argmax(1)[i]) == best_k


def test_final_eval_independent_of_search_noise_and_reload(imp, tmp_path):
    x = torch.randn(25, D)
    masks = base_mask(D, J).expand(25, D)
    a = model_summary(imp, x, masks, J, 64, torch.Generator().manual_seed(9))
    model_attack(imp, x, candidate_masks(D, J, 1), J, "conf", 16, torch.Generator().manual_seed(123))
    b = model_summary(imp, x, masks, J, 64, torch.Generator().manual_seed(9))
    assert all(torch.equal(a[k], b[k]) for k in a)
    imp.save_checkpoint(tmp_path / "c.pt")
    imp2, _ = UVAEImputer.load_checkpoint(tmp_path / "c.pt")
    c = model_summary(imp2, x, masks, J, 64, torch.Generator().manual_seed(9))
    assert all(torch.equal(a[k], c[k]) for k in a)


def test_quantile_function_monotone(imp):
    zn, al = _noise(50, 16)
    knots, _ = imp.predict_target(torch.randn(50, D), base_mask(D, J).expand(50, D), J, zn, al)
    assert (knots[..., 1:] >= knots[..., :-1] - 1e-6).all()


def test_all_arms_update_parameters_with_finite_losses(imp, tmp_path):
    x = torch.randn(96, D)
    cfg = dict(budget=1, ft_batch_size=32, mine_draws=4, train_draws=4, ft_epochs=1, val_every_ft=1,
               tau=0.1, **{"lambda": 1.0})
    start = copy.deepcopy(imp.state())
    for arm in ARMS:
        m = UVAEImputer(D, CFG)
        m.load_state(copy.deepcopy(start))
        with open(tmp_path / "h.jsonl", "w") as log:
            info = finetune(m, arm, x, x[:32], J, cfg, seed=1, log=log)
        assert info["updates"] == 3
        assert all(p.requires_grad for p in m.model.parameters())
        changed = any(not torch.equal(p, q) for p, q in
                      zip(m.model.state_dict().values(), start["model"].values()))
        assert changed, arm
