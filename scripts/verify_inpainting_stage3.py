"""Independent check of the Stage 3 results (CPU only, reads the cached arrays; trains and scores nothing).

python scripts/verify_inpainting_stage3.py [results/inpainting_full]
python scripts/verify_inpainting_stage3.py --stage 3b [results/inpainting_stage3b]

For every seed it re-derives, with its own short implementations where practical, what the runner
recorded, and compares:
  provenance   freeze chain, TF32 off, one device per seed, selection hashes and the protocol freeze each
               selection was made under, every selection frozen before the first test computation
  data         subsets recomputed from the identity file match the frozen hashes; identity-disjoint
  gates        lookup weights: training risks and feasibility recomputed from the fitting terms; the
               recorded certificates (gap <= tol, violation 0); content-gate saturation
  selection    the frozen choices re-derived from the validation arrays with the declared rule
  test         deployed weights equal the frozen ones; every worst placement re-derived as the argmax of
               a + b w + c w^2 over the 64 placements; fixed / random / transfer placements as declared;
               all scores finite; mean ES tables, ratios, the primary / S1 / S3 / S4 differences and
               the YES/NO answers recomputed; every bootstrap interval reproduced exactly from the arrays
               and approximately by an independent bootstrap; the Monte Carlo rule re-applied
Stage 3b (docs/inpainting_stage3b_protocol.md) adds: the Stage 3b freeze verifies; the pilot record is the one
frozen, and its images avoid every Stage 3b test identity; B3 trained with lambda_arm.B3 (manifest; its logged
robust term against B2's); the manipulation check re-derived from the validation arrays.
Prints one line per check and writes <results>/summary/verification.json. Exit code 1 if any check fails.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import image_data, inpaint_stage3 as s3  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("results", nargs="?", default=None)
ap.add_argument("--stage", choices=["3", "3b"], default="3")
ap.add_argument("--config", default=None, help="Stage 3b only (default configs/inpainting_stage3b.yaml)")
ap.add_argument("--frozen", default=None, help="Stage 3b only (default <config>.frozen.json)")
A = ap.parse_args()
STAGE3B = A.stage == "3b"
if STAGE3B:
    sys.path.insert(0, str(ROOT / "scripts"))
    import stage3b_lib as lib3b  # noqa: E402
    CFG_REL = A.config or "configs/inpainting_stage3b.yaml"
    RES_DEFAULT = f"inpainting_{Path(CFG_REL).stem.replace('inpainting_', '')}"
    FZ_LAST = Path(A.frozen) if A.frozen else (ROOT / CFG_REL).with_suffix(".frozen.json")
    CHAIN = [s3.sha(FZ_LAST)]
    SEL_SHA = lambda seed: CHAIN[0]  # noqa: E731
else:
    CFG_REL, RES_DEFAULT = "configs/inpainting_full.yaml", "inpainting_full"
    FZ_ORIG = ROOT / "configs" / "inpainting_full.frozen.json"
    FZ_LAST = ROOT / "configs" / "inpainting_full.amend1.frozen.json"
    CHAIN = [s3.sha(FZ_LAST), s3.sha(FZ_ORIG)]
    SEL_SHA = lambda seed: CHAIN[0] if seed == 3 else CHAIN[1]  # noqa: E731  (Amendment 1 affects seed 3)
RES = Path(A.results) if A.results else ROOT / "results" / RES_DEFAULT
CFG = yaml.safe_load((ROOT / CFG_REL).read_text())
FIX, K = 27, 64
ALLOW, LIM = CFG["allowance"], CFG["allowance"] - CFG["delta"]
SPECS = [f"lam{l}" for l in CFG["lambdas"]] + [f"con{a}" for a in CFG["train_allowances"]]
CANDS = {"constant": [f"constant_con{a}" for a in CFG["train_allowances"]],
         "lookup": [f"lookup_{t}" for t in SPECS], "content": [f"content_{t}" for t in SPECS]}
CANDS["any"] = sum(CANDS.values(), [])
report, failures = {}, []


def check(seed, name, ok, detail=""):
    report.setdefault(str(seed), {})[name] = {"ok": bool(ok), "detail": detail}
    print(f"[{'ok' if ok else 'FAIL'}] seed {seed} {name}{': ' + str(detail) if detail else ''}", flush=True)
    if not ok:
        failures.append((seed, name, detail))


def q(p, w):  # mixture energy-score quadratic a + b w + c w^2, w broadcast to p[..., 0]
    return p[..., 0] + p[..., 1] * w + p[..., 2] * w * w


def rule(table, cands, limit):  # declared selection rule, written out again
    best = None
    for c in cands:
        ok = (table[c]["fixed"] / table["B1"]["fixed"] <= limit and table[c]["random"] / table["B1"]["random"] <= limit)
        if ok and (best is None or table[c]["worst"] < table[best]["worst"]):
            best = c
    return best or "B1"


def indep_boot(d, clusters, n_boot, level, rng):
    """Identity-cluster percentile bootstrap, written differently from s3.cluster_bootstrap (own RNG)."""
    ids, inv = np.unique(clusters, return_inverse=True)
    s, n = np.zeros(len(ids)), np.zeros(len(ids))
    np.add.at(s, inv, d)
    np.add.at(n, inv, 1)
    m = np.empty(n_boot)
    for b in range(n_boot):
        c = np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids))
        m[b] = (c * s).sum() / (c * n).sum()
    return np.quantile(m, [(1 - level) / 2, (1 + level) / 2]), m.std(ddof=1)


def walk_boot(obj, path=""):  # every bootstrap record in test_results.json
    if isinstance(obj, dict):
        if "mc_se" in obj and "boot_sd" in obj:
            yield path, obj
        for k, v in obj.items():
            yield from walk_boot(v, f"{path}/{k}")


_, identities = image_data.read_identities(image_data.CELEBA_DIR / "identity_CelebA.txt")
fz_last = json.loads(FZ_LAST.read_text())
check("all", "freeze chain intact", [h for _, h, _ in s3.freeze_chain(FZ_LAST)] == CHAIN, " -> ".join(h[:12] for h in CHAIN))
if STAGE3B:
    try:
        lib3b.verify_frozen(FZ_LAST, CFG_REL)
        ok, why = True, ""
    except AssertionError as e:
        ok, why = False, str(e)
    check("all", "Stage 3b freeze verifies (protocol, config, scripts, src, upstream, patches, data)", ok, why)
    pr = fz_last["pilot"]
    pilot = json.loads((ROOT / pr["path"]).read_text())
    check("all", "pilot record is the frozen one; lambda_arm.B3 = its choice",
          s3.sha(ROOT / pr["path"]) == pr["sha256"] and float(CFG["lambda_arm"]["B3"]) == float(pilot["choice"]["lambda_b3"]),
          f"lambda_B3 {CFG['lambda_arm']['B3']}, rows {[(r['lambda_b3'], round(r['b3_val_cost'], 4)) for r in pilot['rows']]}")
    psub, pexcl = lib3b.pilot_subsets(identities, CFG)
    check("all", "pilot images: frozen subsets, no Stage 3b test identity",
          s3.subset_hashes(psub, identities) == pilot["subset_hashes"] and len(pexcl) == pilot["n_excluded_test_identities"],
          f"{len(pexcl)} test identities excluded")
sel_times = {}

for seed in CFG["seeds"]:
    D = RES / f"seed{seed}"
    B = CFG["bootstrap"]
    bseed = CFG["streams"]["bootstrap"] + seed
    # ------------------------------------------------ provenance
    dev = json.loads((D / "device.json").read_text())
    check(seed, "one device (cuda, L40S)", dev["device"] == "cuda" and "L40S" in (dev["gpu"] or ""), dev)
    for stg in ("experts", "gates", "select", "test"):
        m = json.loads((D / f"manifest_{stg}.json").read_text())
        tf = m.get("tf32")
        check(seed, f"manifest_{stg}: cuda, TF32 off", m["device"] == "cuda" and tf == {"matmul": False, "cudnn": False}, tf)
    mt = json.loads((D / "manifest_test.json").read_text())
    check(seed, "test ran under the latest freeze", mt["frozen_file_sha256"] == CHAIN[0]
          and [c["sha256"] for c in mt["freeze_chain"]] == CHAIN)
    fz = json.loads((D / "frozen_selection.json").read_text())
    check(seed, "selection frozen under the expected protocol freeze", fz["frozen_protocol_sha256"] == SEL_SHA(seed),
          fz["frozen_protocol_sha256"][:12])
    check(seed, "selection accepted by the freeze chain", s3.selection_accepted(FZ_LAST, seed, fz["frozen_protocol_sha256"]))
    if STAGE3B:
        lam_ok = all(json.loads((D / f"manifest_{stg}.json").read_text())["lambda_arm"] == CFG["lambda_arm"]
                     for stg in ("experts", "gates", "select", "test"))
        hist = {}
        for ln in (D / "history.jsonl").read_text().splitlines():
            r_ = json.loads(ln)
            hist.setdefault(r_["arm"], []).append(r_["robust"])
        ratio_b3_b2 = float(np.mean(hist["B3"]) / np.mean(hist["B2"]))
        check(seed, "B3 trained with lambda_arm.B3 (manifests; logged robust term vs B2's)",
              lam_ok and (ratio_b3_b2 > 1.0 if float(CFG["lambda_arm"]["B3"]) > 1 else True),
              f"lambda_arm {CFG['lambda_arm']}, mean robust term B3 / B2 = {ratio_b3_b2:.2f}")
    bad = [rel for rel, h in fz["hashes"].items() if s3.sha(D / rel) != h]
    check(seed, f"{len(fz['hashes'])} files hashed at selection unchanged", not bad, bad)
    sel_times[seed] = fz["frozen_at"]
    # ------------------------------------------------ data
    sub, _ = s3.subsets(identities, seed, CFG)
    check(seed, "subsets match frozen hashes", s3.subset_hashes(sub, identities) == fz_last["subsets"][str(seed)])
    idsets = {k: set(np.unique(identities[v]).tolist()) for k, v in sub.items()}
    overl = {f"{a}&{b}": len(idsets[a] & idsets[b]) for i, a in enumerate(idsets) for b in list(idsets)[i + 1:]}
    check(seed, "identity-disjoint expert/gate/val/test", not any(overl.values()), overl)
    test_idx, clusters = sub["test"], identities[sub["test"]]
    # ------------------------------------------------ gates
    p_fit = np.load(D / "fit_terms.npz")["p"]
    gl = json.loads((D / "gates" / "constant_lookup.json").read_text())
    F0, R0 = p_fit[:, FIX, 0].mean(), p_fit[..., 0].mean()
    for k, w in gl["w"].items():
        w = np.asarray(w)
        qq = q(p_fit, np.broadcast_to(w, p_fit.shape[:2]))
        rf, rr, rw = qq[:, FIX].mean() / F0, qq.mean() / R0, qq.max(1).mean()
        inf = gl["info"][k]
        if k.startswith("lookup"):
            # only the training-constrained candidates carry the ratio constraint; lambda candidates are
            # unconstrained in training and screened by the selection rule on validation
            feas = inf["lambda"] is not None or (rf <= inf["allowance"] + 1e-12 and rr <= inf["allowance"] + 1e-12)  # 1 ulp: summation order
            obj = rw if inf["lambda"] is None else (1 - inf["lambda"]) * 0.5 * (qq[:, FIX].mean() + qq.mean()) + inf["lambda"] * rw
            ok = (inf["rel_gap"] <= CFG["lookup"]["tol"] and inf["train_violation"] == 0.0 and feas
                  and abs(obj - inf["upper_bound"]) <= 1e-9 * abs(obj) and 0 <= w.min() and w.max() <= 1)
            check(seed, f"{k} certified, {'feasible, ' if inf['lambda'] is None else ''}recomputed objective = recorded", ok,
                  f"gap {inf['rel_gap']:.2e}, ratios {rf:.6f}/{rr:.6f}, path {inf.get('solver_path', 'augmented_lagrangian (pre-amendment code)')}")
        else:
            al = float(k.rsplit("_con", 1)[1])
            check(seed, f"{k} feasible on training terms", rf <= al + 1e-12 and rr <= al + 1e-12, f"w {w[0]:.4f}, ratios {rf:.6f}/{rr:.6f}")
    vsel = json.loads((D / "validation_selection.json").read_text())
    sat = {k: round(v["saturated_frac"], 4) for k, v in vsel["fit"].items() if k.startswith("content")}
    check(seed, "no content gate failed (saturation < 0.99)", max(sat.values()) < CFG["content_gate"]["dead_saturated_share"], sat)
    # ------------------------------------------------ selection, re-derived from the validation arrays
    ev = np.load(D / "eval_val.npz")
    names = sorted({k.split("|")[0] for k in ev.files})
    Tv = {n: {r: float(ev[f"{n}|{r}|es"].mean()) for r in ("fixed", "random", "worst")} for n in names}
    check(seed, "validation table = recorded table",
          all(abs(Tv[n][r] - vsel["table_es"][n][r]) < 1e-12 for n in vsel["table_es"] for r in Tv[n]))
    re_sel = {f: rule(Tv, c, LIM) for f, c in CANDS.items()}
    re_zero = {f: rule(Tv, c, ALLOW) for f, c in CANDS.items()}
    check(seed, "selection re-derived = frozen", re_sel == fz["selected"] and re_zero == fz["zero_margin_selected"], re_sel)
    if STAGE3B:
        mc = lib3b.manipulation_check(Tv, CFG["manipulation_min_cost"])
        rec_mc = fz["manipulation_check"]
        check(seed, "manipulation check re-derived = frozen = reported",
              mc["passes"] == rec_mc["passes"] and abs(mc["b3_val_cost"] - rec_mc["b3_val_cost"]) < 1e-12
              and json.loads((D / "test_results.json").read_text())["manipulation_check"] == rec_mc,
              f"B3 validation cost {100 * mc['b3_val_cost']:+.2f}% -> {'passes' if mc['passes'] else 'FAILS'}")
    # ------------------------------------------------ test: weights and placements
    Wt = np.load(D / "weights_test.npz")
    proj = json.loads((D / "gates" / "projections.json").read_text())
    okw = (np.all(Wt["B1"] == 0) and np.all(Wt["B3"] == 1)
           and all(np.array_equal(Wt[k], np.broadcast_to(np.asarray(v), Wt[k].shape)) for k, v in gl["w"].items())
           and all(np.allclose(Wt[k + "_projected"], np.asarray(v)[None], rtol=0, atol=0) for k, v in proj.items()))
    check(seed, "deployed test weights = frozen lookups/constants/projections", okw)
    ps = np.load(D / "test_search_terms.npz")["p"]
    G = np.load(D / "test_eval_gates.npz")
    arm = {a: np.load(D / f"test_eval_{a}.npz") for a in ["W"] + CFG["arms"]}
    rand = arm["B1"]["placement_random"]
    transfer = arm["B0"]["placement_worst_score"]
    bad_att, mism = [], []
    for n in Wt.files:
        w = Wt[n]
        att = q(ps, w).argmax(1)
        if not np.array_equal(att, G[f"{n}|worst|placement"]):
            bad_att.append((n, int((att != G[f"{n}|worst|placement"]).sum())))
        if not (np.all(G[f"{n}|fixed|placement"] == FIX) and np.array_equal(G[f"{n}|random|placement"], rand)
                and np.array_equal(G[f"{n}|transfer|placement"], transfer)):
            mism.append(n)
    check(seed, f"worst placements re-derived as argmax over 64 ({len(Wt.files)} predictors)", not bad_att, bad_att)
    check(seed, "fixed=27, random and transfer placements shared as declared", not mism, mism)
    check(seed, "arm ids = test subset", all(np.array_equal(arm[a]["id"], test_idx) for a in arm))
    nonfin = [k for k in G.files if not np.isfinite(G[k]).all()] + [f"{a}:{k}" for a in arm for k in arm[a].files
                                                                       if not np.isfinite(arm[a][k]).all()]
    check(seed, f"all test arrays finite ({len(G.files)} gate + {sum(len(a.files) for a in arm.values())} arm arrays)",
          not nonfin, nonfin[:5])
    # ------------------------------------------------ test: tables, answers, intervals
    R = json.loads((D / "test_results.json").read_text())
    REG = ("fixed", "random", "worst", "transfer")
    T = {n: {r: float(G[f"{n}|{r}|es"].mean()) for r in REG} for n in Wt.files}
    check(seed, "test ES table = recorded", all(abs(T[n][r] - R["table_es"][n][r]) < 1e-12 for n in T for r in REG))
    ratio = lambda n, r: T[n][r] / T["B1"][r]
    S = fz["selected"]
    c_, l_, k_ = S["content"], S["lookup"], S["constant"]
    rng = np.random.default_rng(20261113 + seed)

    def comp(name, x, y, r, rec):
        d = G[f"{x}|{r}|es"] - G[f"{y}|{r}|es"]
        d_rep = G[f"{x}|{r}|es_rep"] - G[f"{y}|{r}|es_rep"]
        exact = s3.cluster_bootstrap(d, clusters, B["n"], bseed, B["level"])
        (lo, hi), sd = indep_boot(d, clusters, B["n"], B["level"], rng)
        mc = np.sqrt(((d - d_rep) ** 2).sum() / 2) / len(d)
        ok = (abs(d.mean() - rec["diff"]) < 1e-12 and exact["lo"] == rec["lo"] and exact["hi"] == rec["hi"]
              and (max(abs(lo - rec["lo"]), abs(hi - rec["hi"])) < 0.5 * sd if sd > 0 else lo == rec["lo"] and hi == rec["hi"])
              and abs(mc - rec["mc_se"]) < 1e-12)
        check(seed, f"{name}: {x} - {y} {r}", ok, f"{d.mean():+.4f} [{rec['lo']:+.4f}, {rec['hi']:+.4f}]; "
              f"independent [{lo:+.4f}, {hi:+.4f}] (max endpoint gap {max(abs(lo - rec['lo']), abs(hi - rec['hi'])) / sd if sd > 0 else 0.0:.2f} SD)")
        return rec

    pw = comp("primary", c_, l_, "worst", R["primary"]["worst_diff"])
    yes = pw["hi"] < 0 and ratio(c_, "fixed") <= ALLOW and ratio(c_, "random") <= ALLOW
    check(seed, "primary answer re-derived", ("YES" if yes else "NO") == R["primary"]["answer"], R["primary"]["answer"])
    s1 = comp("S1", l_, k_, "worst", R["S1_lookup_vs_constant"]["worst_diff"])
    yes1 = s1["hi"] < 0 and ratio(l_, "fixed") <= ALLOW and ratio(l_, "random") <= ALLOW
    check(seed, "S1 answer re-derived", ("YES" if yes1 else "NO") == R["S1_lookup_vs_constant"]["answer"], R["S1_lookup_vs_constant"]["answer"])
    S3r = R["S3_ordinary_risk_matched"]
    s3r = comp("S3", "content_lam0.5", "lookup_lam0.5", "random", S3r["random_diff"])
    s3w = comp("S3", "content_lam0.5", "lookup_lam0.5", "worst", S3r["worst_diff"])
    margin = CFG["s3"]["noninferiority_rel"] * T["lookup_lam0.5"]["worst"]
    yes3 = s3r["hi"] < 0 and s3w["hi"] < margin
    check(seed, "S3 answer re-derived", ("YES" if yes3 else "NO") == S3r["answer"] and abs(margin - S3r["noninferiority_margin"]) < 1e-12, S3r["answer"])
    s2 = {f"{fam}|{rule_}": all(R["S2_boundary"][f"{fam}|{rule_}"][f"{r}_ratio"] == ratio(R["S2_boundary"][f"{fam}|{rule_}"]["selected"], r)
                                for r in ("fixed", "random")) for fam in S for rule_ in ("margin", "zero_margin")}
    within = {k: v["within_allowance"] for k, v in R["S2_boundary"].items()}
    check(seed, "S2 ratios recomputed", all(s2.values()), {k: v for k, v in within.items() if not v} or "all within 1.02")
    # S4 arms
    for x, y in (("B3", "B1"), ("B2", "B1")):
        r = "worst_score"
        d = (arm[x][f"{r}__es"] - arm[y][f"{r}__es"]).astype(np.float64)  # as the runner: float32 difference, float64 mean
        rec = R["S4_arms"]["comparisons"][f"{x} - {y}"][r]
        ex = s3.cluster_bootstrap(d, clusters, B["n"], bseed, B["level"])
        check(seed, f"S4: {x} - {y} {r}", abs(d.mean() - rec["diff"]) < 1e-12 and ex["lo"] == rec["lo"] and ex["hi"] == rec["hi"],
              f"{d.mean():+.4f} [{rec['lo']:+.4f}, {rec['hi']:+.4f}]")
    # Monte Carlo rule over every bootstrap record
    recs = list(walk_boot(R))
    # the rule's flag must be computed correctly everywhere; a comparison it flags is REPORTED as not
    # interpretable (protocol), which is a finding, not an error, except for the primary and S1
    wrong = [p for p, o in recs if o["interpretable"] != (o["mc_se"] <= CFG["mc_rule_max_ratio"] * o["boot_sd"])]
    check(seed, f"Monte Carlo rule flag computed correctly for all {len(recs)} comparisons", not wrong, wrong[:5])
    flagged = [p for p, o in recs if not o["interpretable"]]
    check(seed, "primary and S1 interpretable under the Monte Carlo rule",
          R["primary"]["worst_diff"]["interpretable"] and R["S1_lookup_vs_constant"]["worst_diff"]["interpretable"],
          f"{len(flagged)} of {len(recs)} comparisons flagged not interpretable (reported as such): {flagged}")
    cons = R["diagnostics"]["gate_vs_arm_scoring_max_abs_diff"]
    check(seed, "gate vs arm scoring consistency <= 1e-5", max(cons.values()) <= 1e-5, f"max {max(cons.values()):.1e}")
    check(seed, "test size and identities", R["n_test"] == CFG["n_test"] and R["n_test_identities"] == len(np.unique(clusters)),
          f"{R['n_test']} images, {R['n_test_identities']} identities")

# order of events, on the server clock: frozen_at (server local time) vs the run log's first test start
starts = [ln[:19] for ln in (RES / "logs" / "run.log").read_text().splitlines() if " START seed " in ln and " test" in ln]
check("all", "every selection frozen before the first test stage started (server clock)",
      bool(starts) and max(sel_times.values()) < min(starts).replace(" ", "T"),
      {"selections_frozen_at": sel_times, "first_test_start": min(starts) if starts else None})

# checksums of every result file (for the review archive)
sums = {str(f.relative_to(RES)): hashlib.sha256(f.read_bytes()).hexdigest()
        for f in sorted(RES.rglob("*")) if f.is_file() and "summary" not in f.parts}
out = RES / "summary"
out.mkdir(exist_ok=True)
(out / "verification.json").write_text(json.dumps({"checks": report, "failures": failures, "n_failures": len(failures),
                                                   "result_file_sha256": sums}, indent=2, default=str))
print(f"\n{sum(len(v) for v in report.values())} checks, {len(failures)} failed; {len(sums)} result files checksummed "
      f"-> {out / 'verification.json'}")
sys.exit(1 if failures else 0)
