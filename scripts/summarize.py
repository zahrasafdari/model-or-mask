"""Summarize a run: per-seed tables, seed mean/sd, paired record bootstrap, figures.

python scripts/summarize.py results/pilot [--tag _relabeled] [--no-figures]
Writes <run>/summary<tag>.md, <run>/bootstrap<tag>.csv, <run>/figures/*.png.
Draw-budget labels are read from <run>/config.json.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--tag", default="", help="suffix for output files, e.g. to leave existing outputs untouched")
ap.add_argument("--no-figures", action="store_true")
args = ap.parse_args()
run = Path(args.run)
cfg = json.loads((run / "config.json").read_text())
m = pd.read_csv(run / "metrics.csv")
# older runs used *_S64 names for the search_draws_check budget, whatever its value
m = m.rename(columns={"agree_with_S64": "agree_with_check", "crps_with_S64_masks": "crps_with_check_masks",
                      "coverage90_with_S64_masks": "coverage90_with_check_masks",
                      "S64_search_seconds": "check_search_seconds"})
ADV = ["error", "score", "conf"]
ATT = ["none", "random"] + ADV
ORDER = ["ORACLE", "W", "B0", "B0S", "B1", "B2", "B3", "P"]
COLS = ["crps", "rmse", "coverage90", "width90_mean", "interval_score90", "mean_sd", "confident_error_rate"]
lines = [f"# Summary of `{run.name}`\n",
         f"Units: train-standardized target. CRPS = fair estimator ({cfg['eval_draws']} fresh draws) for learned models, "
         "exact Gaussian CRPS for ORACLE. `adv_mean` = unweighted mean over the error, score and conf attacks "
         "(each attack recomputed against that checkpoint). W = shared warm-up checkpoint before fine-tuning.\n"]


def fmt(df):
    return df.to_markdown(floatfmt=".3f")


# aggregate row
adv = m[m.attack.isin(ADV)].groupby(["dataset", "seed", "method"], as_index=False)[COLS].mean()
adv["attack"] = "adv_mean"
mm = pd.concat([m, adv], ignore_index=True)

for ds in mm.dataset.unique():
    d = mm[mm.dataset == ds]
    lines.append(f"\n## {ds}\n")
    for metric in ["crps", "coverage90", "width90_mean", "rmse"]:
        t = d.pivot_table(index="method", columns="attack", values=metric, aggfunc=["mean", "std"], dropna=False)
        mean = t["mean"].reindex(columns=ATT + ["adv_mean"]).reindex([o for o in ORDER if o in t.index])
        sd = t["std"].reindex(columns=ATT + ["adv_mean"]).reindex(mean.index)
        cell = mean.map(lambda v: f"{v:.3f}") + " ± " + sd.map(lambda v: f"{v:.3f}" if pd.notna(v) else "-")
        lines.append(f"\n### {metric}: mean ± sd over seeds\n\n" + cell.to_markdown() + "\n")
    lines.append("\n### Per-seed CRPS\n")
    per = d.pivot_table(index=["method", "seed"], columns="attack", values="crps").reindex(columns=ATT + ["adv_mean"])
    per = per.reindex([i for o in ORDER for i in per.index if i[0] == o])
    lines.append(fmt(per) + "\n")
    lines.append("\n### Per-seed coverage90 / width90\n")
    per = d.pivot_table(index=["method", "seed"], columns="attack", values=["coverage90", "width90_mean"])
    per = per.reindex([i for o in ORDER for i in per.index if i[0] == o])
    lines.append(fmt(per) + "\n")
    other = d[d.attack.isin(ATT)].groupby(["method", "attack"])[["mae_orig", "rmse_orig", "crps_orig",
                                                                  "interval_score90", "confident_error_rate",
                                                                  "rc_rmse_50", "rc_rmse_80", "aurc_mse"]].mean()
    lines.append("\n### Other metrics (seed means; *_orig in original target units)\n\n" + fmt(other) + "\n")
    if "oracle_same_masks_crps" in d and d.oracle_same_masks_crps.notna().any():
        o = d[d.attack.isin(ATT) & d.method.ne("ORACLE")].groupby(["method", "attack"])[
            ["crps", "oracle_same_masks_crps", "coverage90", "oracle_same_masks_coverage90"]].mean()
        o["excess_crps_vs_oracle"] = o.crps - o.oracle_same_masks_crps
        lines.append("\n### Model vs exact oracle on the SAME masks (information-loss control)\n\n" + fmt(o) + "\n")
    if "agree_with_check" in d:
        s = d[d.attack.isin(ADV) & d.method.ne("ORACLE")].groupby(["method", "attack"])[
            ["agree_with_check", "crps", "crps_with_check_masks", "coverage90", "coverage90_with_check_masks",
             "search_seconds", "candidates_scored", "stochastic_forward_draws"]].mean()
        lines.append(f"\n### Attack search stability (S={cfg['search_draws']} vs S={cfg['search_draws_check']} "
                     "search draws) and cost\n\n" + fmt(s) + "\n")
    rm = [c for c in d.columns if c.startswith("rm_")]
    r = d[d.attack.isin(ADV + ["random"]) & d.method.isin(["W", "B3", "P", "ORACLE"])].groupby(
        ["method", "attack"])[rm].mean().dropna(axis=1, how="all")
    lines.append("\n### Feature-removal frequencies (seed means)\n\n" + fmt(r) + "\n")

# ---- paired bootstrap by record (within seed); masks may differ, records are identical ----
rng = np.random.default_rng(0)
pairs = [("P", "B3"), ("P", "B2"), ("P", "B1"), ("B3", "B1"), ("B1", "B0"), ("P", "B0")]
boot = []
pred = run / "predictions"
for ds in m.dataset.unique():
    for seed in sorted(m.seed.unique()):
        for a, b in pairs:
            per_attack = {}
            for att in ATT:
                fa, fb = pred / f"{ds}_s{seed}_{a}_{att}.npz", pred / f"{ds}_s{seed}_{b}_{att}.npz"
                if not (fa.exists() and fb.exists()):
                    continue
                A, B = np.load(fa), np.load(fb)
                assert (A["row_id"] == B["row_id"]).all()
                per_attack[att] = A["crps"] - B["crps"]
            if not per_attack:
                continue
            per_attack["adv_mean"] = np.mean([per_attack[x] for x in ADV], 0)
            n = len(per_attack["none"])
            idx = rng.integers(0, n, size=(2000, n))  # resample records, all attacks together
            for att, diff in per_attack.items():
                bs = diff[idx].mean(1)
                boot.append(dict(dataset=ds, seed=seed, comparison=f"{a}-{b}", attack=att, mean_diff=diff.mean(),
                                 ci_low=np.quantile(bs, 0.025), ci_high=np.quantile(bs, 0.975)))
boot = pd.DataFrame(boot)
boot.to_csv(run / f"bootstrap{args.tag}.csv", index=False)
lines.append("\n## Paired record bootstrap of CRPS differences (negative = first method better)\n\n"
             "Within each training seed, 2000 resamples of test records; all attacks for a record kept "
             "together. Seeds are reported separately and not pooled; these CIs reflect test-record "
             "sampling only, not training-seed variation. `bootstrap.csv` covers only these own-mask comparisons "
             "(per attack and adv_mean); identical-mask, worst-deletion and uniform-deletion intervals, when "
             "computed, are in `mask_audit/comparisons.csv`.\n")
for comp in [f"{a}-{b}" for a, b in pairs]:
    t = boot[(boot.comparison == comp) & boot.attack.isin(["none", "adv_mean", "conf", "score", "error"])]
    if len(t):
        t = t.assign(ci=t.apply(lambda r: f"{r.mean_diff:+.4f} [{r.ci_low:+.4f}, {r.ci_high:+.4f}]", axis=1))
        lines.append(f"\n### {comp}\n\n" + t.pivot_table(index=["dataset", "seed"], columns="attack", values="ci",
                                                         aggfunc="first").to_markdown() + "\n")

# ---- figures ----
if args.no_figures:
    (run / f"summary{args.tag}.md").write_text("\n".join(lines))
    sys.exit(0)
fig_dir = run / "figures"
fig_dir.mkdir(exist_ok=True)
hist = [json.loads(l) for l in open(run / "history.jsonl") if '"phase"' in l]
h = pd.DataFrame(hist)
for ds in h.dataset.unique():
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    w = h[(h.dataset == ds) & (h.phase == "warmup")]
    for seed, g in w.groupby("seed"):
        axes[0].plot(g.epoch, g.val_crps_none, label=f"seed {seed}")
    axes[0].set(title=f"{ds}: warm-up, val benign CRPS", xlabel="epoch")
    axes[0].legend(fontsize=7)
    f = h[(h.dataset == ds) & (h.phase == "finetune")]
    for k, col in enumerate(["val_crps_none", "val_crps_conf"]):
        for arm, g in f.groupby("arm"):
            gg = g.groupby("epoch")[col].mean()
            axes[k + 1].plot(gg.index, gg.values, label=arm)
        axes[k + 1].set(title=f"fine-tune: {col} (seed mean)", xlabel="epoch")
    axes[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / f"curves_{ds}.png", dpi=130)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for k, att in enumerate(["none", "conf"]):
        for meth in ["ORACLE", "W", "B1", "B3", "P"]:
            curves = [np.load(p)["rc_curve"] for p in sorted(pred.glob(f"{ds}_s*_{meth}_{att}.npz"))]
            if curves:
                axes[k].plot(np.round(np.arange(0.1, 1.01, 0.1), 2), np.mean(curves, 0), marker="o", ms=3, label=meth)
        axes[k].set(title=f"{ds}: risk-coverage, attack={att}", xlabel="retained fraction (lowest SD first)",
                    ylabel="RMSE of retained")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / f"risk_coverage_{ds}.png", dpi=130)
    plt.close(fig)

(run / f"summary{args.tag}.md").write_text("\n".join(lines))
print("\n".join(lines[:60]))
