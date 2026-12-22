"""Minimal numerical checks of upstream U-VAE semantics (audit items E, F, G).

Writes results/audit/audit_checks.json. Uses the runtime-patched upstream code only.
"""
import json
import sys
from collections import namedtuple
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import upstream  # noqa: E402

model_mod, train_mod = upstream.load()
EI = namedtuple("EI", ["num_features", "num_continuous_features", "num_categories"])
CFG = dict(latent_dim=8, step=0.1, prior_var=0.1, threshold=1e-8, batch_size=64, beta=0.1)
out = {"upstream_commit": upstream.upstream_commit(), "patch_sha256": upstream.patch_hash()}
torch.manual_seed(0)


def integrated_crps(Q_grid, alphas, y):
    """Standard CRPS = int_0^1 2 * pinball_alpha(y - Q(alpha)) d alpha (trapezoid)."""
    u = y - Q_grid
    pin = torch.maximum(alphas * u, (alphas - 1) * u)
    return torch.trapezoid(2 * pin, alphas, dim=-1)


# ---- F: continuous_CRPS versus standard CRPS (values and gradients) ----
m = model_mod.UVAE(CFG, EI(1, 1, []), torch.device("cpu"))
z = torch.randn(400, CFG["latent_dim"])
gamma, beta, _ = m.quantile_parameter(z)
q0 = gamma[0].detach()
q1 = m.quantile_function(torch.ones(400, 1), gamma, beta, 0).detach()
# y spread from below Q(0) to above Q(1)
y = (q0 + (q1 - q0) * (torch.rand(400, 1) * 1.6 - 0.3)).detach()
alpha_tilde = m.quantile_inverse(y, gamma, beta)
up = train_mod.continuous_CRPS(m, y, alpha_tilde, gamma, beta, 0)
upd = up.detach()
alphas = torch.linspace(0, 1, 20001)
Qg = m.quantile_function(alphas[None, :, None].expand(400, -1, 1).reshape(-1, 1),
                         [g.repeat_interleave(len(alphas), 0) for g in gamma],
                         [b.repeat_interleave(len(alphas), 0) for b in beta], 0).reshape(400, -1)
std = integrated_crps(Qg, alphas, y)[:, None]
inside = ((y > q0) & (y < q1)).squeeze(1)
below = (y <= q0).squeeze(1)
above = (y >= q1).squeeze(1)
flipped = above & (alpha_tilde[0] < 0.5).squeeze(1)  # y above support but alpha_tilde ~ 0
resid = (upd - 0.5 * (std + y)).abs().squeeze(1)
out["F_crps"] = {
    "max_abs_diff_upstream_vs_standard": float((upd - std).abs().max()),
    "max_abs_diff_vs_half_standard_plus_half_y": {
        "inside_support": float(resid[inside].max()), "below_Q0": float(resid[below].max()),
        "above_Q1_correct_alpha": float(resid[above & ~flipped].max()),
        "above_Q1_flipped_alpha": float(resid[flipped].max()) if flipped.any() else None},
    "counts": {"inside": int(inside.sum()), "below": int(below.sum()), "above": int(above.sum()),
               "above_with_alpha_tilde_flipped_to_threshold": int(flipped.sum())},
}
params = list(m.decoder.parameters())
for name, rows in (("inside_support", inside), ("all_rows", torch.ones_like(inside)),
                   ("rows_without_flip", ~flipped)):
    g_up = torch.autograd.grad(up[rows].sum(), params, retain_graph=True)
    g_std = torch.autograd.grad(0.5 * std[rows].sum(), params, retain_graph=True)
    out["F_crps"][f"max_rel_grad_diff_vs_0.5_standard_{name}"] = max(
        float((a - b).norm() / (b.norm() + 1e-12)) for a, b in zip(g_up, g_std))
out["F_crps"]["conclusion"] = ("continuous_CRPS = 0.5 * (CRPS + y): the extra 0.5*y term is target-only "
                               "(zero parameter gradient) whenever alpha_tilde is the correct inverse. Reported 'recon' "
                               "is a shifted, scaled surrogate, not CRPS. Exception: if y >= Q(1) and the "
                               "phantom slope sum_{l<=L} beta_l is 0 up to float error, the denominator "
                               "(sum beta + threshold) can be negative and alpha_tilde is clipped to "
                               "threshold instead of 1; value and gradient are then wrong.")

# ---- G: monotonicity, flat segments, inverse near zero, x above Q(1) ----
knots = torch.stack([m.quantile_function(torch.full((400, 1), float(dk)), gamma, beta, 0)[:, 0]
                     for dk in m.delta[0]], 1).detach()
slopes = knots[:, 1:] - knots[:, :-1]
out["G_quantile"] = {"monotone_violations": int((slopes < -1e-7).sum()),
                     "flat_segments_fraction_random_init": float((slopes.abs() < 1e-12).float().mean()),
                     "knot_count": int(m.delta.numel())}
# Edge case: an exact-zero knot value <= x is dropped by `.type(torch.bool)`.
g0 = [torch.zeros(1, 1)]
b0 = [torch.tensor([[1.0] + [0.0] * 10])]  # Q(alpha) = alpha
a_t = m._quantile_inverse(torch.tensor([[0.5]]), g0, b0, 0)
a_shift = m._quantile_inverse(torch.tensor([[0.5 + 1e-3]]), [g0[0] + 1e-3], b0, 0)
out["G_quantile"]["inverse_with_exact_zero_knot"] = {"x": 0.5, "true_alpha": 0.5,
                                                     "upstream_alpha": float(a_t),
                                                     "same_case_shifted_by_1e-3": float(a_shift)}
a_hi = m._quantile_inverse(q1 + 1.0, gamma, beta, 0)[:5]
a_lo = m._quantile_inverse(q0 - 1.0, gamma, beta, 0)[:5]
out["G_quantile"]["above_Q1_alpha"] = a_hi[:, 0].detach().tolist()
out["G_quantile"]["below_Q0_alpha"] = a_lo[:, 0].detach().tolist()

# ---- E: Gumbel sign and categorical output_mask indexing (not used in numeric pilot) ----
logits = torch.tensor([[2.0, 0.0, -1.0]]).repeat(200000, 1)
soft = torch.softmax(logits[0], 0)
G = m.gumbel_sampling(logits.shape)
_, up_draw = (torch.log_softmax(logits, 1) + G).max(1)
std_G = -torch.log(-torch.log(torch.rand(logits.shape) + 1e-20) + 1e-20)
_, std_draw = (torch.log_softmax(logits, 1) + std_G).max(1)
out["E_gumbel"] = {"softmax": soft.tolist(),
                   "upstream_frequencies": torch.bincount(up_draw, minlength=3).div(len(up_draw)).tolist(),
                   "standard_gumbel_max_frequencies": torch.bincount(std_draw, minlength=3).div(len(std_draw)).tolist(),
                   "note": "upstream returns log(-log U) = NEGATIVE of a standard Gumbel draw"}
# output_mask columns are feature indices (continuous first). train.py loops
# `for j, dim in enumerate(num_categories)` and indexes output_mask[:, j].
cont_dim = 2
output_mask = torch.tensor([[True, False, False], [False, True, True]])  # col 2 = categorical
j_local = 0
out["E_categorical_index"] = {
    "rows_selected_by_upstream_index_output_mask[:, j]": output_mask[:, j_local].tolist(),
    "rows_where_categorical_feature_is_masked_output_mask[:, cont_dim + j]": output_mask[:, cont_dim + j_local].tolist(),
    "note": "with continuous features present, upstream selects CE rows by a continuous column's mask",
}

dst = ROOT / "results" / "audit"
dst.mkdir(parents=True, exist_ok=True)
(dst / "audit_checks.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
