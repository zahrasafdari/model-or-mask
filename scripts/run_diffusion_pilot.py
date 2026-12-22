"""Diffusion pilot runner (EXPLORATORY). See docs/diffusion_pilot_protocol.md and scripts/diffusion_pilot_lib.py.

Stages (run in this order):
  select         pre-declared image lists (dev: seed 1 validation; eval order: seed 1 test), random and
                 VAEAC-transfer placements -> results/diffusion_pilot/data_manifest.json
  env            environment.json (packages, GPU, model revision, file hashes)
  smoke          leakage / mask / reproducibility / diversity checks on dev images -> smoke_test.json
  benchmark      throughput by batch size -> benchmark.json
  sampler_pilot  Phase B on dev images: candidate samplers vs the reference -> sampler_pilot.json
  freeze         after sampler, n_eval, s_search, s_score, mc_rep are set: configs/diffusion_pilot.frozen.json
  main           search (all 64 placements) + fresh scoring, one file per image (resumable)
Usage: python scripts/run_diffusion_pilot.py --stage smoke --device cuda --data-root /path/with/data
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
sys.path.insert(0, str(ROOT / "scripts"))
import diffusion_pilot_lib as L  # noqa: E402
from src import image_data, inpaint_stage3, patch_masks  # noqa: E402

CFG_REL = "configs/diffusion_pilot.yaml"
FROZEN_REL = "configs/diffusion_pilot.frozen.json"
OUT = ROOT / "results" / "diffusion_pilot"


def load_cfg():
    return yaml.safe_load((ROOT / CFG_REL).read_text())


def log(msg):
    OUT.mkdir(parents=True, exist_ok=True)
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(OUT / "execution_log.txt", "a") as f:
        f.write(line + "\n")


def manifest():
    return json.loads((OUT / "data_manifest.json").read_text())


def images_256(args, cfg, ids):
    """uint8 256x256 images for image rows ids, cached outside results/ (CelebA is not redistributed)."""
    names = (Path(args.data_root) / cfg["cache_subdir"] / "filenames.txt").read_text().split()
    cache = Path(args.scratch) / "images256"
    cache.mkdir(parents=True, exist_ok=True)
    out = {}
    for i in ids:
        f = cache / f"{int(i)}.npy"
        if not f.exists():
            np.save(f, L.load_256(names, [int(i)], Path(args.data_root) / cfg["celeba_subdir"])[0])
        out[int(i)] = L.to_tensor(np.load(f)[None])[0]
    return out


def make_sampler(args, cfg, scfg):
    return L.RePaintSampler(cfg["model"]["id"], cfg["model"]["revision"], args.device, scfg["steps"],
                            scfg["jump_length"], scfg["jump_n_sample"], scfg["eta"], cfg["precision"])


# ---------------------------------------------------------------- select
def stage_select(args, cfg):
    s3 = yaml.safe_load((ROOT / cfg["source"]["stage3_config"]).read_text())
    seed = cfg["source"]["seed"]
    celeba = Path(args.data_root) / cfg["celeba_subdir"]
    _, identities = image_data.read_identities(celeba / "identity_CelebA.txt")
    sub, _ = inpaint_stage3.subsets(identities, seed, s3)

    def one_per_identity(pool, stream, n):
        perm = np.random.default_rng(stream).permutation(np.asarray(pool))
        seen, keep = set(), []
        for i in perm.tolist():
            if identities[i] not in seen:
                seen.add(identities[i])
                keep.append(int(i))
            if len(keep) == n:
                break
        return keep

    st = cfg["streams"]
    dev = one_per_identity(sub["val"], st["d_select"] + 1, cfg["n_dev"])
    order = one_per_identity(sub["test"], st["d_select"] + 2, cfg["eval_order_len"])
    rand = patch_masks.random_placements(torch.tensor(order), s3["streams"]["eval_random"] + seed).tolist()
    vae = {}
    vf = Path(args.vaeac_root) / "results" / "inpainting_full" / f"seed{seed}" / f"test_eval_{cfg['source']['vaeac_arm']}.npz"
    if vf.exists():
        d = np.load(vf)
        assert np.array_equal(np.sort(d["id"]), np.sort(sub["test"])), "seed 1 test subset does not match the saved VAEAC results"
        pos = {int(i): k for k, i in enumerate(d["id"])}
        assert all(int(d["placement_random"][pos[i]]) == r for i, r in zip(order, rand)), "random placements differ from VAEAC's"
        vae = {"vaeac_worst_score": [int(d["placement_worst_score"][pos[i]]) for i in order],
               "vaeac_results_file": str(vf.relative_to(args.vaeac_root)), "vaeac_results_sha256": L.sha256_file(vf)}
    m = {"note": "Pre-declared image lists for the diffusion pilot (exploratory). Rows index the CelebA "
                 "identity file / 64x64 cache. dev = seed 1 validation subset; eval_order = seed 1 test subset; "
                 "both one image per identity in a fixed random order. The main run uses the first n_eval of eval_order.",
         "source_seed": seed, "dev": dev, "dev_identities": [int(identities[i]) for i in dev],
         "eval_order": order, "eval_identities": [int(identities[i]) for i in order],
         "random_placement": rand, "fixed_placement": cfg["fixed_placement"], **vae,
         "data": inpaint_stage3.data_fingerprint() if args.data_root == str(ROOT) else
                 {"identity_file_sha256": L.sha256_file(celeba / "identity_CelebA.txt")},
         "pretraining_overlap": "UNVERIFIED: CelebA-HQ (the DDPM's training set) is a subset of CelebA; the official "
                                "CelebA-HQ-to-CelebA mapping was not available, so evaluation identities may overlap "
                                "with the diffusion model's training data."}
    L.write_json(OUT / "data_manifest.json", m)
    log(f"select: {len(dev)} dev, {len(order)} eval-order images; VAEAC transfer placements: {bool(vae)}")


# ---------------------------------------------------------------- env
def stage_env(args, cfg):
    import platform
    import diffusers
    import huggingface_hub
    env = {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
           "diffusers": diffusers.__version__, "huggingface_hub": huggingface_hub.__version__,
           "numpy": np.__version__, "device": args.device, "model": cfg["model"],
           "files": {r: L.sha256_file(ROOT / r) for r in (CFG_REL, "scripts/diffusion_pilot_lib.py",
                                                           "scripts/run_diffusion_pilot.py")}}
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        env["gpu"] = {"name": p.name, "total_memory_GiB": round(p.total_memory / 2 ** 30, 1),
                      "cuda_visible_devices": __import__("os").environ.get("CUDA_VISIBLE_DEVICES")}
    from huggingface_hub import model_info
    try:
        mi = model_info(cfg["model"]["id"], revision=cfg["model"]["revision"])
        env["model_card"] = {"sha": mi.sha, "license": (mi.card_data or {}).get("license") if mi.card_data else None,
                             "tags": mi.tags}
    except Exception as e:  # offline is fine: the revision is pinned
        env["model_card"] = {"error": repr(e)}
    L.write_json(OUT / "environment.json", env)
    log(f"env: {env.get('gpu')} torch {env['torch']} diffusers {env['diffusers']}")


# ---------------------------------------------------------------- smoke
def stage_smoke(args, cfg):
    m = manifest()
    st = cfg["streams"]
    scfg = cfg["sampler_candidates"]["A"]
    s = make_sampler(args, cfg, scfg)
    dev = m["dev"][:3]
    ims = images_256(args, cfg, dev)
    res = {"sampler": scfg, "unet_evals_per_draw": s.n_unet_evals(), "checks": {}}
    x = ims[dev[0]]
    # 1. leakage: same visible, different hidden content; hidden values NOT sanitized in the second call
    for p in (27, 0, 4):
        om = L.observed_mask256([p, p])
        xa = torch.stack([x, x])
        xb = xa.clone()
        r, c = L.cell_slices(p)
        xb[1, :, r, c] = -xa[1, :, r, c]
        ya = s.sample(L.sanitize(xa, om), om, [7, 7]).cpu()
        yb = s.sample(xb, om, [7, 7]).cpu()
        res["checks"][f"leak_max_abs_diff_p{p}"] = float((ya[1] - yb[1]).abs().max())
        res["checks"][f"same_seed_max_abs_diff_p{p}"] = float((ya[0] - ya[1]).abs().max())
        res["checks"][f"visible_max_abs_diff_p{p}"] = float((ya - xa)[om.expand_as(ya)].abs().max())
        res["checks"][f"hidden_count_p{p}"] = int((~om[0]).sum()) * 3
        res["checks"][f"finite_p{p}"] = bool(torch.isfinite(ya).all())
    # 2. diversity and examples: 3 dev images x {centre 27, corner 0, border 4} x 4 draws
    jobs = [(i, p, st["d_smoke"], d) for i in dev for p in (27, 0, 4) for d in range(4)]
    t0 = time.perf_counter()
    nat, full = L.run_jobs(s, ims, jobs, cfg["batch"], keep_full=set(jobs))
    res["seconds_36_draws"] = time.perf_counter() - t0
    div = []
    for i in dev:
        for p in (27, 0, 4):
            sm = torch.stack([nat[(i, p, st["d_smoke"], d)].float() for d in range(4)])
            div.append(float(torch.pdist(L.pool_native(sm)).min()))
    res["checks"]["min_pairwise_pooled_distance"] = min(div)
    tol = 1e-3
    ok = all(v <= tol for k, v in res["checks"].items() if k.startswith(("leak", "same_seed", "visible"))) \
        and all(v for k, v in res["checks"].items() if k.startswith("finite")) \
        and all(v == 3072 for k, v in res["checks"].items() if k.startswith("hidden_count")) and min(div) > 0
    res["passed"] = bool(ok)
    np.savez_compressed(Path(args.scratch) / "smoke_examples.npz",
                        **{f"{i}_{p}_{d}": full[(i, p, st['d_smoke'], d)] for (i, p, _, d) in jobs})
    _smoke_figure(ims, full, dev, st["d_smoke"])
    L.write_json(OUT / "smoke_test.json", res)
    log(f"smoke: passed={ok} checks={res['checks']}")
    if not ok:
        raise SystemExit("smoke test failed: do not run the main evaluation")


def _smoke_figure(ims, full, dev, stream):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [(i, p) for i in dev for p in (27, 0, 4)]
    fig, ax = plt.subplots(len(rows), 6, figsize=(12, 2 * len(rows)))
    for k, (i, p) in enumerate(rows):
        x = ((ims[i].permute(1, 2, 0) + 1) * 127.5).byte().numpy()
        om = L.observed_mask256([p])[0, 0].numpy()
        xm = x.copy()
        xm[~om] = 0
        panels = [x, xm] + [full[(i, p, stream, d)] for d in range(4)]
        for j, im in enumerate(panels):
            ax[k, j].imshow(im)
            ax[k, j].axis("off")
        ax[k, 0].set_title(f"img {i}, p={p}", fontsize=7)
    ax[0, 1].set_title("masked input", fontsize=7)
    fig.tight_layout()
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "figures" / "smoke_samples.png", dpi=80)
    plt.close(fig)


# ---------------------------------------------------------------- benchmark
def stage_benchmark(args, cfg):
    m = manifest()
    scfg = cfg["sampler_candidates"]["A"]
    s = make_sampler(args, cfg, scfg)
    ims = images_256(args, cfg, m["dev"][:1])
    x0 = ims[m["dev"][0]]
    res = {"sampler": scfg, "unet_evals_per_draw": s.n_unet_evals(), "by_batch": {}}
    for b in (16, 32, 64, 96, 128):
        try:
            torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
            x = x0[None].expand(b, -1, -1, -1).contiguous()
            om = L.observed_mask256([0] * b)
            s.sample(L.sanitize(x, om), om, list(range(b)))  # warm-up
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            s.sample(L.sanitize(x, om), om, list(range(b, 2 * b)))
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            res["by_batch"][b] = {"seconds": dt, "draws_per_s": b / dt, "unet_evals_per_s": b * s.n_unet_evals() / dt,
                                  "peak_GiB": torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else None}
            log(f"benchmark batch {b}: {b / dt:.2f} draws/s, {b * s.n_unet_evals() / dt:.0f} unet evals/s")
        except torch.OutOfMemoryError:
            res["by_batch"][b] = "OOM"
            break
    L.write_json(OUT / "benchmark.json", res)


# ---------------------------------------------------------------- sampler pilot (dev only)
def stage_sampler_pilot(args, cfg):
    m = manifest()
    st, sp = cfg["streams"], cfg["sampler_pilot"]
    dev = m["dev"][:sp["n_dev"]]
    ims = images_256(args, cfg, dev)
    truth = {(i, p): L.extract_native(ims[i][None], [p])[0] for i in dev for p in sp["placements"]}
    res = {"placements": sp["placements"], "draws": sp["draws"], "ref_draws": sp["ref_draws"], "dev": dev,
           "candidates": {}}
    prev = {}
    f = OUT / "sampler_pilot.json"
    if f.exists():
        prev = json.loads(f.read_text())["candidates"]
    for name, scfg in cfg["sampler_candidates"].items():
        if name in prev:
            res["candidates"][name] = prev[name]
            continue
        s = make_sampler(args, cfg, scfg)
        nd = sp["ref_draws"] if name == "REF" else sp["draws"]
        jobs = [(i, p, st["d_dev"], d) for i in dev for p in sp["placements"] for d in range(nd)]
        t0 = time.perf_counter()
        nat, full = L.run_jobs(s, ims, jobs, cfg["batch"], keep_full={j for j in jobs if j[3] == 0}, log=log)
        dt = time.perf_counter() - t0
        es = []
        for i in dev:
            for p in sp["placements"]:
                smp = torch.stack([nat[(i, p, st["d_dev"], d)] for d in range(nd)])[None]
                es.append(float(L.score(smp, truth[(i, p)][None])["es"][0]))
        res["candidates"][name] = {**scfg, "unet_evals_per_draw": s.n_unet_evals(), "draws": nd,
                                   "mean_es": float(np.mean(es)), "es": es, "seconds": dt}
        np.savez_compressed(Path(args.scratch) / f"sampler_pilot_{name}.npz",
                            **{f"{i}_{p}": full[(i, p, st['d_dev'], 0)] for i in dev for p in sp["placements"]})
        L.write_json(f, res)
        log(f"sampler pilot {name}: evals/draw {s.n_unet_evals()}, mean dev ES {np.mean(es):.4f}, {dt:.0f}s")
        del s
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    ref = res["candidates"]["REF"]["mean_es"]
    ok = [(c["unet_evals_per_draw"], c["mean_es"], n) for n, c in res["candidates"].items()
          if n != "REF" and c["mean_es"] <= sp["max_ratio_to_ref"] * ref]
    if ok:
        choice = sorted(ok)[0][2]
    else:
        choice = min((c["mean_es"], n) for n, c in res["candidates"].items() if n != "REF")[1]
    res["rule"] = f"cheapest candidate with mean dev ES <= {sp['max_ratio_to_ref']} x REF; else lowest ES"
    res["ratios_to_ref"] = {n: c["mean_es"] / ref for n, c in res["candidates"].items()}
    res["choice"] = choice
    L.write_json(f, res)
    log(f"sampler pilot choice: {choice} ratios {res['ratios_to_ref']}")


# ---------------------------------------------------------------- freeze
FROZEN_FILES = ["docs/diffusion_pilot_protocol.md", CFG_REL, "scripts/diffusion_pilot_lib.py",
                "scripts/run_diffusion_pilot.py", "results/diffusion_pilot/data_manifest.json",
                "results/diffusion_pilot/sampler_pilot.json", "src/energy_scores.py", "src/patch_masks.py"]


def stage_freeze(args, cfg):
    for k in ("sampler", "n_eval", "s_search", "s_score", "mc_rep"):
        assert cfg[k] is not None, f"set {k} in {CFG_REL} before freezing"
    assert cfg["sampler"] in cfg["sampler_candidates"]
    fz = {"note": "Diffusion pilot (exploratory) frozen before any evaluation image was sampled.",
          "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "model": cfg["model"],
          "files": {r: L.sha256_file(ROOT / r) for r in FROZEN_FILES}}
    L.write_json(ROOT / FROZEN_REL, fz)
    log(f"freeze: {FROZEN_REL} written ({len(fz['files'])} files)")


def verify_frozen():
    fz = json.loads((ROOT / FROZEN_REL).read_text())
    for r, h in fz["files"].items():
        assert L.sha256_file(ROOT / r) == h, f"{r} changed after freezing"
    return fz


# ---------------------------------------------------------------- main
def stage_main(args, cfg):
    if args.unfrozen_test:
        log("main: UNFROZEN TEST RUN (code check only; outputs are not results)")
    else:
        verify_frozen()
    (OUT / "config_used.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    m = manifest()
    st = cfg["streams"]
    scfg = cfg["sampler_candidates"][cfg["sampler"]]
    s = make_sampler(args, cfg, scfg)
    n = cfg["n_eval"]
    ids = m["eval_order"][:n]
    rand = dict(zip(m["eval_order"], m["random_placement"]))
    trans = dict(zip(m["eval_order"], m.get("vaeac_worst_score", [None] * len(m["eval_order"]))))
    examples = set(ids[:cfg["n_examples"]])
    pdir = OUT / "per_image"
    pdir.mkdir(parents=True, exist_ok=True)
    log(f"main: sampler {cfg['sampler']} {scfg} ({s.n_unet_evals()} evals/draw), n_eval {n}, "
        f"s_search {cfg['s_search']}, s_score {cfg['s_score']}, mc_rep {cfg['mc_rep']}")
    t_all = time.perf_counter()
    for k, i in enumerate(ids):
        f = pdir / f"{i}.npz"
        if f.exists():
            continue
        t0 = time.perf_counter()
        ims = images_256(args, cfg, [i])
        x = ims[i]
        allp = list(range(64))
        truth_nat = L.extract_native(x[None].expand(64, -1, -1, -1), allp)  # [64, 3072]
        # search: all 64 placements, S_search CRN draws (seed does not depend on the placement)
        jobs = [(i, p, st["d_search"], d) for p in allp for d in range(cfg["s_search"])]
        nat, _ = L.run_jobs(s, ims, jobs, cfg["batch"])
        search = torch.stack([torch.stack([nat[(i, p, st["d_search"], d)] for d in range(cfg["s_search"])]) for p in allp])
        sc = L.score(search, truth_nat)
        worst = int(sc["es"].argmax())
        regimes = {"fixed": cfg["fixed_placement"], "random": rand[i], "worst": worst}
        if trans[i] is not None:
            regimes["transfer_vaeac"] = trans[i]
        # scoring: fresh draws from independent streams (common across regimes of this image)
        streams = [("", st["d_score"])] + ([("_rep", st["d_score_rep"])] if cfg["mc_rep"] else [])
        uniq = sorted(set(regimes.values()))
        sjobs = [(i, p, stream, d) for _, stream in streams for p in uniq for d in range(cfg["s_score"])]
        keep = {j for j in sjobs if i in examples and j[2] == st["d_score"] and j[3] < 6}
        snat, sfull = L.run_jobs(s, ims, sjobs, cfg["batch"], keep_full=keep)
        rec = {"id": i, "search_es": sc["es"].numpy(), "search_es_native": sc["es_native_per_sqrtD"].numpy(),
               "search_err": ((L.pool_native(search.float()).mean(1) - L.pool_native(truth_nat)) ** 2).sum(-1).numpy(),
               "search_pooled": L.pool_native(search.float()).numpy(),
               "truth_pooled": L.pool_native(truth_nat).numpy(), "worst": worst,
               "placements": np.array([regimes[r] for r in regimes]), "regimes": np.array(list(regimes))}
        for tag, stream in streams:
            for r, p in regimes.items():
                smp = torch.stack([snat[(i, p, stream, d)] for d in range(cfg["s_score"])])[None]
                res = L.score(smp, truth_nat[p][None])
                for mk, v in res.items():
                    rec[f"{r}{tag}__{mk}"] = float(v[0])
                if tag == "":
                    rec[f"{r}__pooled"] = L.pool_native(smp[0].float()).numpy()
        for j, im in sfull.items():
            rec[f"example_{j[1]}_{j[3]}"] = im
        if i in examples:
            rec["example_image"] = ((x.permute(1, 2, 0) + 1) * 127.5).round().byte().numpy()
        tmp = pdir / f"{i}.partial.npz"
        np.savez_compressed(tmp, **rec)
        tmp.rename(f)  # atomic: a complete file or none
        log(f"main {k + 1}/{n} img {i}: worst p={worst} ES worst {rec['worst__es']:.4f} random {rec['random__es']:.4f} "
            f"({time.perf_counter() - t0:.0f}s; total {time.perf_counter() - t_all:.0f}s)")
    log("main: all images done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["select", "env", "smoke", "benchmark", "sampler_pilot", "freeze", "main"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--data-root", default=str(ROOT))
    ap.add_argument("--vaeac-root", default=str(ROOT))
    ap.add_argument("--scratch", default=str(ROOT / "build" / "diffusion_pilot"))
    ap.add_argument("--unfrozen-test", action="store_true",
                    help="code check only: tiny overrides, no freeze check, output to build/diffusion_pilot_test")
    args = ap.parse_args()
    cfg = load_cfg()
    if args.unfrozen_test:
        global OUT
        test_out = ROOT / "build" / "diffusion_pilot_test"
        test_out.mkdir(parents=True, exist_ok=True)
        (test_out / "data_manifest.json").write_text((OUT / "data_manifest.json").read_text())
        OUT = test_out
        cfg.update({"sampler": "TINY", "n_eval": 2, "s_search": 2, "s_score": 3, "mc_rep": False, "batch": 16,
                    "n_examples": 1})
        cfg["sampler_candidates"]["TINY"] = {"steps": 2, "jump_length": 10, "jump_n_sample": 1, "eta": 1.0}
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    globals()[f"stage_{args.stage}"](args, cfg)


if __name__ == "__main__":
    main()
