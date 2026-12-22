"""VAEAC side of the diffusion pilot (EXPLORATORY): the Stage 3 seed-1 standard expert B1 on the pilot's images.

For each evaluation image of the pilot it computes, with the ORIGINAL Stage 3 keyed streams and draw counts:
* search ES at all 64 placements (search stream 3000 + seed, 16 CRN draws), whose argmax must reproduce the
  saved Stage 3 attack placement (placement_worst_score);
* scoring-stream ES at all 64 placements (stream 4000 + seed, 200 draws, common across placements), which
  must reproduce the saved Stage 3 per-image fixed / random / worst ES. Because the scoring draws do not
  depend on the placement, the value at the diffusion attacker's placement is exactly the fresh-draw
  evaluation of VAEAC there (diffusion -> VAEAC transfer); its draws are independent of the diffusion search.
No model is trained or changed; Stage 3 files are only read. Output: results/diffusion_pilot/vaeac_side.npz/json.
Usage: python scripts/vaeac_side_diffusion_pilot.py --project-root /path/to/deepgen-project --n N [--device cpu]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import inpaint_core, patch_masks  # noqa: E402
from src.inpaint_core import keyed_noise, load_images, placement_stats  # noqa: E402
from src.vaeac_adapter import VAEACImputer  # noqa: E402

OUT = ROOT / "results" / "diffusion_pilot"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", required=True, help="folder with data/ and results/inpainting_full/ (Stage 3)")
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=4)
    args = ap.parse_args()
    pr = Path(args.project_root)
    s3 = yaml.safe_load((ROOT / "configs" / "inpainting_full.yaml").read_text())
    m = json.loads((OUT / "data_manifest.json").read_text())
    seed, arm = m["source_seed"], "B1"
    ids = np.asarray(m["eval_order"][: args.n])
    saved = np.load(pr / "results" / "inpainting_full" / f"seed{seed}" / f"test_eval_{arm}.npz")
    pos = {int(i): k for k, i in enumerate(saved["id"])}
    rows = np.array([pos[int(i)] for i in ids])
    torch.set_num_threads(s3["threads"])
    imp = VAEACImputer(args.device)
    imp.load_state(torch.load(pr / "results" / "inpainting_full" / f"seed{seed}" / "checkpoints" / f"{arm}.pt",
                              map_location=args.device, weights_only=False))
    cache = np.load(pr / "data" / "processed" / "celeba64" / "images.npy", mmap_mode="r")
    st = s3["streams"]
    search, scoring = [], []
    t0 = time.perf_counter()
    for s in range(0, len(ids), args.batch):
        b = torch.as_tensor(ids[s:s + args.batch])
        x = load_images(cache, b.numpy(), imp.device)
        allp = torch.arange(64)[None].expand(len(b), -1)
        z, e = keyed_noise(st["search"] + seed, b, s3["s_search"])
        search.append(placement_stats(imp, x, allp, z, e, tau=s3["tau"], cap_rows=s3["cap_rows"])["es"])
        z, e = keyed_noise(st["score"] + seed, b, s3["s_score"])
        scoring.append(placement_stats(imp, x, allp, z, e, tau=s3["tau"], cap_rows=s3["cap_rows"])["es"])
        print(f"{s + len(b)}/{len(ids)} images, {time.perf_counter() - t0:.0f}s", flush=True)
    search, scoring = torch.cat(search).numpy(), torch.cat(scoring).numpy()
    worst_rep = search.argmax(1)
    checks = {"search_argmax_equals_saved_worst": float((worst_rep == saved["placement_worst_score"][rows]).mean())}
    for reg, key in (("fixed", None), ("random", "placement_random"), ("worst_score", "placement_worst_score")):
        pl = np.full(len(ids), patch_masks.FIXED_PLACEMENT) if key is None else saved[key][rows]
        got = scoring[np.arange(len(ids)), pl]
        ref = saved[f"{reg}__es"][rows]
        checks[f"{reg}_es_max_abs_diff_vs_saved"] = float(np.abs(got - ref).max())
    np.savez_compressed(OUT / "vaeac_side.npz", id=ids, search_es=search, scoring_es=scoring,
                        saved_fixed_es=saved["fixed__es"][rows], saved_random_es=saved["random__es"][rows],
                        saved_worst_es=saved["worst_score__es"][rows],
                        saved_placement_random=saved["placement_random"][rows],
                        saved_placement_worst=saved["placement_worst_score"][rows],
                        **{f"saved_{r}__{k}": saved[f"{r}__{k}"][rows] for r in ("fixed", "random", "worst_score")
                           for k in ("rmse", "pix_cov90", "pix_width90", "psnr")})
    info = {"arm": arm, "seed": seed, "n": int(len(ids)), "s_search": s3["s_search"], "s_score": s3["s_score"],
            "device": args.device, "seconds": time.perf_counter() - t0, "checks": checks,
            "note": "Stage 3 seed-1 B1 re-evaluated on the pilot images with the original keyed streams; "
                    "values must reproduce the saved Stage 3 test results (up to float differences CPU vs GPU)."}
    (OUT / "vaeac_side.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(checks, indent=1))


if __name__ == "__main__":
    main()
