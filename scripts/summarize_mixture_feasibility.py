"""Aggregate results/mixture_feasibility/seed*/ into summary.md and summary.csv (no recomputation)."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "mixture_feasibility"
K = ["benign", "uniform", "worst", "attack_error", "attack_conf", "attack_mean", "benign_cov90", "benign_width90",
     "benign_is90", "uniform_cov90", "uniform_is90", "worst_cov90", "worst_width90", "worst_is90",
     "mean_weight_benign", "mean_weight_deletions"]
rows, lines, boots = [], ["# Mixture feasibility pilot: aggregate (validation only)\n"], []
for sd in sorted(p for p in R.glob("seed*") if p.is_dir()):
    seed = int(sd.name[4:])
    A = json.loads((sd / "stageA_screen.json").read_text())
    stab = json.loads((sd / "stageA_stability.json").read_text())
    B = json.loads((sd / "stageB_report.json").read_text()) if (sd / "stageB_report.json").exists() else None
    runA = json.loads((sd / "stageA_run.json").read_text())
    runB = json.loads((sd / "stageB_run.json").read_text()) if (sd / "stageB_run.json").exists() else {}
    lines.append(f"\n## Seed {seed}\n")
    lines.append(f"- Stability: " + "; ".join(f"{c['draws']} draws: |dR_worst| = {c['max_abs_Rworst_diff_stream_a_vs_b']:.4f}"
                                             f" ({'triggered' if c['rule_triggered'] else 'ok'})" for c in stab["checks"])
                 + f"; gate training used {stab['train_loss_draws_used']} draws.")
    lines.append(f"- Stage A pass: {A['stage_A_pass']} (wall {runA['wall_seconds']:.0f} s, peak RSS {runA['peak_rss_mb']:.0f} MB)")
    for s in ("set1", "set2"):
        a = A["sets"][s]
        lines.append(f"  - {s}: best feasible constant w = {a['best_feasible_constant']['w']:.1f}; target-informed diagnostic gain "
                     f"{a['diag_gain_over_best_constant']:.4f} (required {a['required_gain']:.4f}), feasible {a['diagnostic']['feasible']}")
        for name, m in [("B1", a["B1"]), ("B3", a["B3"]), (f"best const w={a['best_feasible_constant']['w']:.1f}",
                                                           a["best_feasible_constant"]), ("diagnostic (target-informed)", a["diagnostic"])]:
            rows.append({"seed": seed, "set": s, "predictor": name, **{k: m[k] for k in K}})
    if B:
        lines.append(f"- Stage B (wall {runB.get('wall_seconds', float('nan')):.0f} s): continuation "
                     f"{'PASS' if B['continue_to_seeds_2_3'] else 'fail'}")
        for c in B["continuation"]:
            lines.append(f"  - {json.dumps(c)}")
        for g, sel in B["selected"].items():
            if sel is None:
                lines.append(f"  - {g}: no feasible checkpoint")
                continue
            for s in ("set1", "set2"):
                rows.append({"seed": seed, "set": s, "predictor": f"{g} (lambda={sel['lambda']}, epoch={sel['epoch']})",
                             **{k: sel[s][k] for k in K}, "feasible": sel[s]["feasible"]})
        for s, d in B.get("bootstrap", {}).items():
            for g, comp in d.items():
                for name, v in comp.items():
                    boots.append({"seed": seed, "set": s, "predictor": g, "comparison": name, **v})
df = pd.DataFrame(rows)
df.to_csv(R / "summary.csv", index=False)
pd.DataFrame(boots).to_csv(R / "bootstrap.csv", index=False)
for s in ("set2",):
    t = df[df.set == s].set_index(["seed", "predictor"])[["benign", "uniform", "worst", "attack_mean", "benign_cov90",
                                                         "benign_width90", "benign_is90", "uniform_is90", "worst_is90"]]
    lines.append(f"\n## Validation metrics, {s} (reporting streams)\n\n" + t.to_markdown(floatfmt=".4f") + "\n")
b = pd.DataFrame(boots)
if len(b):
    b = b[b.set == "set2"]
    b["ci"] = b.apply(lambda r: f"{r['diff']:+.4f} [{r['low']:+.4f}, {r['high']:+.4f}]", axis=1)
    lines.append("\n## Paired record bootstrap, set 2 (conditional on models, selection, masks)\n\n" +
                 b.pivot_table(index=["predictor", "comparison"], columns="seed", values="ci", aggfunc="first").to_markdown() + "\n")
(R / "summary.md").write_text("\n".join(lines))
print("\n".join(lines))
