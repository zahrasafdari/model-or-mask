"""Evaluation of one checkpoint: fixed / random / worst placement regimes.

* fixed  : the canonical placement for every image (patch_masks.FIXED_PLACEMENT).
* random : one uniform placement per image, keyed by (stream, image id), identical for all arms.
* worst  : exhaustive search over all 64 placements with S_search CRN draws (search stream
           3000 + seed); attack objectives J_score (energy score) and J_error. J_conf is computed
           only as a diagnostic ranking. The selected placements are re-scored with S_score
           FRESH draws from the independent scoring stream (4000 + seed); a second independent
           scoring stream (4100 + seed) measures Monte Carlo error. Selection-time values are
           never reported as results.
Oracle-knowledge, white-box attacker: an upper-bound stress test, not a realistic adversary.
"""
import time

import numpy as np
import torch

from . import patch_masks
from .energy_scores import energy_score_fair, pixel_metrics, psnr
from .inpaint_core import SQRT_D, keyed_noise, load_images, patches_of, placement_stats


@torch.no_grad()
def score_at(imp, x, ids, placements, stream, S, extra=0):
    """Fresh-draw evaluation of each image at its own placement. Returns per-image dict."""
    z, e = keyed_noise(stream, ids, S, extra)
    om = patch_masks.observed_mask(placements).to(x.device)
    samples, mu, _ = imp.sample_patch(patch_masks.sanitize(x, om), om, placements, z.to(x.device), e.to(x.device))
    y = patches_of(x, placements)
    es = energy_score_fair(samples, y)
    pm = pixel_metrics(samples.float(), y.float())
    return {"es": es.cpu(), "rmse": pm["rmse"].cpu(), "pix_cov90": pm["coverage"].cpu(), "pix_width90": pm["width"].cpu(),
            "psnr": psnr(pm["mean_completion"], y).cpu(), "mean_completion": pm["mean_completion"].cpu(),
            "first_sample": samples[:, 0].cpu()}


def _complete(x, placements, patch):
    out = x.clone().reshape(x.shape[0], -1)
    out.scatter_(1, patch_masks.flat_index(placements).to(x.device), patch.to(x.device))
    return out.reshape(x.shape)


def evaluate(imp, cache, idx, cfg, seed, lpips_fn=None):
    """Evaluate on image rows idx (validation or test). Returns (summary dict, per-image arrays)."""
    dev = imp.device
    st = cfg["streams"]
    t0 = time.perf_counter()
    per = {"id": np.asarray(idx)}
    bs = cfg["eval_batch"]
    chosen = {"fixed": [], "random": [], "worst_score": [], "worst_error": [], "conf_diag": []}
    scores = {}
    for s in range(0, len(idx), bs):
        ids = torch.as_tensor(np.asarray(idx[s:s + bs]))
        x = load_images(cache, ids.numpy(), dev)
        n = len(ids)
        allp = torch.arange(patch_masks.N_PLACEMENTS)[None].expand(n, -1)
        z, e = keyed_noise(st["search"] + seed, ids, cfg["s_search"])
        ps = placement_stats(imp, x, allp, z, e, tau=cfg["tau"], cap_rows=cfg["cap_rows"])
        regimes = {"fixed": torch.full((n,), patch_masks.FIXED_PLACEMENT),
                   "random": patch_masks.random_placements(ids, st["eval_random"] + seed),
                   "worst_score": ps["es"].argmax(1), "worst_error": ps["err"].argmax(1)}
        chosen["conf_diag"].append(ps["conf"].argmax(1))
        for name, pl in regimes.items():
            chosen[name].append(pl)
            for tag, stream in (("", st["score"] + seed), ("_rep", st["score_rep"] + seed)):
                r = score_at(imp, x, ids, pl, stream, cfg["s_score"])
                key = name + tag
                scores.setdefault(key, {}).setdefault("es", []).append(r["es"])
                if tag == "":
                    for k in ("rmse", "pix_cov90", "pix_width90", "psnr"):
                        scores[key].setdefault(k, []).append(r[k])
                    if lpips_fn is not None:
                        with torch.no_grad():
                            lp_mean = lpips_fn(_complete(x, pl, r["mean_completion"]), x).reshape(-1).cpu()
                            lp_samp = lpips_fn(_complete(x, pl, r["first_sample"]), x).reshape(-1).cpu()
                        scores[key].setdefault("lpips_mean_completion", []).append(lp_mean)
                        scores[key].setdefault("lpips_sample_completion", []).append(lp_samp)
    for k, v in chosen.items():
        per[f"placement_{k}"] = torch.cat(v).numpy()
    summary = {"n_images": len(idx), "s_search": cfg["s_search"], "s_score": cfg["s_score"]}
    for key, d in scores.items():
        for m, v in d.items():
            arr = torch.cat(v).numpy()
            per[f"{key}__{m}"] = arr
            if not key.endswith("_rep"):
                summary[f"{key}__{m}"] = float(arr.mean())
    for name in ("fixed", "random", "worst_score", "worst_error"):
        a, b = per[f"{name}__es"], per[f"{name}_rep__es"]
        summary[f"{name}__es_per_sqrtD"] = float(a.mean() / SQRT_D)
        # Monte Carlo error of the per-image ES estimate (two independent scoring streams)
        summary[f"{name}__mc_sd_per_image"] = float(np.std(a - b) / np.sqrt(2))
        summary[f"{name}__mc_se_of_mean"] = float(np.std(a - b) / np.sqrt(2) / np.sqrt(len(a)))
        summary[f"{name}__record_se_of_mean"] = float(np.std(a) / np.sqrt(len(a)))
    summary["agree_worst_score_vs_error"] = float((per["placement_worst_score"] == per["placement_worst_error"]).mean())
    summary["agree_worst_score_vs_conf_diag"] = float((per["placement_worst_score"] == per["placement_conf_diag"]).mean())
    summary["eval_seconds"] = time.perf_counter() - t0
    return summary, per


def mining_stability(imp, cache, idx, cfg, seed, cheap_draws, ref_draws, n_cand):
    """Does a cheap mining search (n_cand of 64 placements, cheap_draws) pick the expensive search's
    placement (all 64, ref_draws)? Reports agreement and regret (relative loss of objective)."""
    dev = imp.device
    rows = []
    for s in range(0, len(idx), cfg["eval_batch"]):
        ids = torch.as_tensor(np.asarray(idx[s:s + cfg["eval_batch"]]))
        x = load_images(cache, ids.numpy(), dev)
        n = len(ids)
        allp = torch.arange(64)[None].expand(n, -1)
        zr, er = keyed_noise(cfg["streams"]["stability_ref"] + seed, ids, ref_draws)
        ref = placement_stats(imp, x, allp, zr, er, cap_rows=cfg["cap_rows"])["es"]
        g = torch.Generator().manual_seed(cfg["streams"]["stability_cand"] + seed + s)
        cand = torch.stack([torch.randperm(64, generator=g)[:n_cand] for _ in range(n)])
        zc, ec = keyed_noise(cfg["streams"]["stability_cheap"] + seed, ids, cheap_draws)
        cheap = placement_stats(imp, x, cand, zc, ec, cap_rows=cfg["cap_rows"])["es"]
        pick = cand[torch.arange(n), cheap.argmax(1)]
        best = ref.max(1).values
        got = ref[torch.arange(n), pick]
        # also: cheap search over ALL 64 (isolates draw noise from candidate subsampling)
        cheap_all = placement_stats(imp, x, allp, zc, ec, cap_rows=cfg["cap_rows"])["es"].argmax(1)
        rows.append(torch.stack([(pick == ref.argmax(1)).float(), (best - got) / best,
                                 (cheap_all == ref.argmax(1)).float(),
                                 (best - ref[torch.arange(n), cheap_all]) / best], 1))
    r = torch.cat(rows)
    return {"n_images": len(idx), "n_cand": n_cand, "cheap_draws": cheap_draws, "ref_draws": ref_draws,
            "agree_subsampled_vs_ref": float(r[:, 0].mean()), "mean_rel_regret_subsampled": float(r[:, 1].mean()),
            "agree_all64_cheap_vs_ref": float(r[:, 2].mean()), "mean_rel_regret_all64_cheap": float(r[:, 3].mean())}
