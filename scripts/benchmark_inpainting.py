"""SOFTWARE CHECK / BENCHMARK ONLY (synthetic tensors, never reported as a result).

Times the operations that dominate the inpainting project on a given device and writes
results/inpainting_benchmark/benchmark_<device>.json. Image content does not affect timing.
python scripts/benchmark_inpainting.py --device cpu
python scripts/benchmark_inpainting.py --device mps
"""
import argparse
import json
import resource
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import patch_masks  # noqa: E402
from src.energy_scores import energy_score_fair, mixture_terms  # noqa: E402
from src.vaeac_adapter import VAEACImputer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cpu")
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--s-train", type=int, default=8)
ap.add_argument("--n-cand", type=int, default=8)
ap.add_argument("--s-mine", type=int, default=8)
ap.add_argument("--s-search", type=int, nargs="+", default=[16, 32])
ap.add_argument("--s-score", type=int, nargs="+", default=[100, 200, 400])
ap.add_argument("--reps", type=int, default=5)
a = ap.parse_args()
torch.set_num_threads(a.threads)
dev = torch.device(a.device)


def sync():
    if dev.type == "mps":
        torch.mps.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize()


def timed(fn, reps=a.reps):
    fn(); sync()  # warm-up
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    sync()
    return (time.perf_counter() - t) / reps


def peak_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    cpu = r / 2**20 if sys.platform == "darwin" else r / 2**10
    gpu = torch.mps.driver_allocated_memory() / 2**20 if dev.type == "mps" else None
    return {"process_peak_rss_mb": cpu, "mps_driver_allocated_mb": gpu}


torch.manual_seed(0)
imp = VAEACImputer(a.device)
B = a.batch
x = (torch.rand(B, 3, 64, 64) * 2 - 1).to(dev)
L, D = imp.latent_dim, patch_masks.HIDDEN_DIMS
out = {"device": a.device, "threads": a.threads, "torch": torch.__version__, "batch": B,
       "params": sum(p.numel() for p in imp.model.parameters()), "note": "synthetic tensors; software benchmark only"}


def base_step():
    p = torch.randint(64, (B,))
    m = (~patch_masks.observed_mask(p)).float().to(dev)
    imp.optimizer.zero_grad()
    loss, _ = imp.base_loss(x, m)
    loss.backward(); imp.optimizer.step()


def robust_step():
    p = torch.randint(64, (B,))
    um = (~patch_masks.observed_mask(p)).float().to(dev)
    place = torch.randint(64, (B,))
    om = patch_masks.observed_mask(place).to(dev)
    tgt = torch.stack([patch_masks.extract_patch(x[i:i + 1].cpu(), int(place[i]))[0] for i in range(B)]).to(dev)
    imp.optimizer.zero_grad()
    loss, _ = imp.base_loss(x, um)
    z = torch.randn(B, a.s_train, L, 1, 1, device=dev)
    e = torch.randn(B, a.s_train, D, device=dev)
    loss = loss + imp.predictive_es_loss(patch_masks.sanitize(x, om), om, place, tgt, z, e)
    loss.backward(); imp.optimizer.step()


def mine():
    """Score n_cand candidate placements per image with S_mine CRN draws (no_grad, eval mode)."""
    cand = torch.stack([torch.randperm(64)[:a.n_cand] for _ in range(B)])          # [B, n_cand]
    flat = cand.reshape(-1)
    xx = x.repeat_interleave(a.n_cand, 0)
    om = patch_masks.observed_mask(flat).to(dev)
    z = torch.randn(B, a.s_mine, L, 1, 1, device=dev).repeat_interleave(a.n_cand, 0)
    e = torch.randn(B, a.s_mine, D, device=dev).repeat_interleave(a.n_cand, 0)
    s, mu, _ = imp.sample_patch(patch_masks.sanitize(xx, om), om, flat, z, e)
    tgt = torch.stack([patch_masks.extract_patch(xx[i:i + 1].cpu(), int(flat[i]))[0] for i in range(len(flat))]).to(dev)
    es = energy_score_fair(s, tgt).reshape(B, a.n_cand)
    return es.argmax(1)


def search_one_image(S):
    """All 64 placements of ONE image with S CRN draws: ES objective per placement."""
    pl = torch.arange(64)
    xx = x[:1].repeat(64, 1, 1, 1)
    om = patch_masks.observed_mask(pl).to(dev)
    z = torch.randn(1, S, L, 1, 1, device=dev).expand(64, -1, -1, -1, -1)
    e = torch.randn(1, S, D, device=dev).expand(64, -1, -1)
    s, _, _ = imp.sample_patch(patch_masks.sanitize(xx, om), om, pl, z, e)
    tgt = torch.zeros(64, D, device=dev)
    return energy_score_fair(s, tgt)


def score_images(S, n=B):
    """S fresh draws for n images at one placement each, both experts, plus mixture terms (pairwise O(S^2 D))."""
    pl = torch.randint(64, (n,))
    om = patch_masks.observed_mask(pl).to(dev)
    xs = patch_masks.sanitize(x[:n], om)
    s0, _, _ = imp.sample_patch(xs, om, pl, torch.randn(n, S, L, 1, 1, device=dev), torch.randn(n, S, D, device=dev))
    s1, _, _ = imp.sample_patch(xs, om, pl, torch.randn(n, S, L, 1, 1, device=dev), torch.randn(n, S, D, device=dev))
    return mixture_terms(s0, s1, torch.zeros(n, D, device=dev))


out["sec_per_step_B0_base"] = timed(base_step)
out["sec_per_step_B1_base_plus_robust"] = timed(robust_step)
out["sec_mining_per_step"] = timed(mine)
out["sec_per_step_B3_with_mining"] = out["sec_per_step_B1_base_plus_robust"] + out["sec_mining_per_step"]
out["mining_multiplier_over_B1"] = out["sec_per_step_B3_with_mining"] / out["sec_per_step_B1_base_plus_robust"]
for S in a.s_search:
    out[f"sec_search_64_placements_per_image_S{S}"] = timed(lambda: search_one_image(S), reps=3)
for S in a.s_score:
    out[f"sec_score_two_experts_per_image_S{S}"] = timed(lambda: score_images(S), reps=3) / B
out["memory"] = peak_mb()
dst = ROOT / "results" / "inpainting_benchmark"
dst.mkdir(parents=True, exist_ok=True)
(dst / f"benchmark_{a.device}.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
