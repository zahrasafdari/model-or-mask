"""Aggregate results/whitewine_followup/seed*/ (no recomputation) into summary.md, summary.csv, comparisons.csv."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "whitewine_followup"
PRED = ["B1", "B3", "constant", "mask_only", "Gcontext"]
K = ["benign", "uniform", "worst", "benign_ratio", "uniform_ratio", "feasible", "attack_error", "attack_conf", "attack_mean",
     "benign_cov90", "benign_width90", "benign_is90", "uniform_cov90", "uniform_width90", "uniform_is90",
     "worst_cov90", "worst_width90", "worst_is90"]
rows, comps, lines = [], [], ["# White-wine follow-up: aggregate (frozen protocol; test evaluated once per seed)\n"]
for sd in sorted(p for p in R.glob("seed*") if p.is_dir()):
    seed = int(sd.name[4:])
    sel = json.loads((sd / "validation_selection.json").read_text())
    lines.append(f"\n## Seed {seed}\n")
    m = sel["mask_only"]
    lines.append(f"- Validation selection: constant w = {sel['constant_w']:.4f}; mask-only = {m['selected']} "
                 f"(fallback to B1: {m['fallback_to_B1']}; feasible candidates: {m['feasible_candidates']}); "
                 f"weights {[round(x, 3) for x in m['weights']]}")
    lines.append(f"- Gcontext (λ = 0.5, epoch 100) validation-feasible: {sel['Gcontext']['validation_feasible']} "
                 f"(benign ratio {sel['validation']['Gcontext']['benign_ratio']:.4f}, uniform ratio "
                 f"{sel['validation']['Gcontext']['uniform_ratio']:.4f})")
    for k, c in m["candidates"].items():
        v = c["validation"]
        lines.append(f"  - candidate {k}: solver gap {c['solver']['gap']:.1e}, violation {c['solver']['train_constraint_violation']:.1e}, "
                     f"iterations {c['solver']['iterations']}; validation worst {v['worst']:.4f}, ratios "
                     f"{v['benign_ratio']:.4f}/{v['uniform_ratio']:.4f}, feasible {v['feasible']}")
    vkey = {p: p for p in PRED} | {"mask_only": m["selected"] or "B1"}  # validation stores candidates by name
    for p in PRED:
        rows.append({"seed": seed, "split": "validation", "predictor": p,
                     **{k: sel["validation"][vkey[p]].get(k) for k in K}})
    tr = sd / "test_results.json"
    if not tr.exists():
        lines.append("- TEST NOT EVALUATED")
        continue
    t = json.loads(tr.read_text())
    for p in PRED:
        rows.append({"seed": seed, "split": "test", "predictor": p, **{k: t["test"][p].get(k) for k in K}})
    for name, d in t["comparisons"].items():
        for met, v in d.items():
            comps.append({"seed": seed, "comparison": name, "metric": met, **v})
    pr, se = t["primary"], t["secondary"]
    lines.append(f"- PRIMARY (test): mask-only − constant worst = {pr['mask_only_minus_constant_worst']['diff']:+.4f} "
                 f"[{pr['mask_only_minus_constant_worst']['low']:+.4f}, {pr['mask_only_minus_constant_worst']['high']:+.4f}]; "
                 f"ratios {pr['mask_only_benign_ratio']:.4f} / {pr['mask_only_uniform_ratio']:.4f}; fallback {pr['mask_only_is_B1_fallback']}; "
                 f"answer: {'YES' if pr['answer_yes'] else 'NO'}")
    lines.append(f"- SECONDARY (test): Gcontext − mask-only worst = {se['Gcontext_minus_mask_only_worst']['diff']:+.4f} "
                 f"[{se['Gcontext_minus_mask_only_worst']['low']:+.4f}, {se['Gcontext_minus_mask_only_worst']['high']:+.4f}]; "
                 f"Gcontext ratios {se['Gcontext_benign_ratio']:.4f} / {se['Gcontext_uniform_ratio']:.4f}, feasible on test {se['Gcontext_feasible_on_test']}")
df = pd.DataFrame(rows)
df.to_csv(R / "summary.csv", index=False)
pd.DataFrame(comps).to_csv(R / "comparisons.csv", index=False)
for split in ("validation", "test"):
    t = df[df.split == split].set_index(["seed", "predictor"])[["benign", "uniform", "worst", "benign_ratio", "uniform_ratio",
                                                               "benign_cov90", "benign_width90", "benign_is90",
                                                               "uniform_is90", "worst_cov90", "worst_is90"]]
    if len(t):
        lines.append(f"\n## {split.capitalize()} metrics\n\n" + t.to_markdown(floatfmt=".4f") + "\n")
c = pd.DataFrame(comps)
if len(c):
    c = c[c.metric.isin(["worst", "benign", "uniform"]) | c.metric.str.startswith("worst_on_")]
    c["ci"] = c.apply(lambda r: f"{r['diff']:+.4f} [{r['low']:+.4f}, {r['high']:+.4f}]", axis=1)
    lines.append("\n## Test paired-record bootstrap (conditional on experts, frozen selections and masks)\n\n" +
                 c.pivot_table(index=["comparison", "metric"], columns="seed", values="ci", aggfunc="first").to_markdown() + "\n")
(R / "summary.md").write_text("\n".join(lines))
print("\n".join(lines))
