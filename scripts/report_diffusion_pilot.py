"""Render results/diffusion_pilot/summary_tables.md from test_results.json (no hand-copied numbers).
Usage: python scripts/report_diffusion_pilot.py [--out results/diffusion_pilot]"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def ci(r, pct=False):
    if pct:
        return f"{(r['ratio'] - 1) * 100:+.1f}% [{(r['lo'] - 1) * 100:+.1f}, {(r['hi'] - 1) * 100:+.1f}]"
    return f"{r['ratio']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "diffusion_pilot"))
    out = Path(ap.parse_args().out)
    res = json.loads((out / "test_results.json").read_text())
    ver = out / "verification.json"
    R, m, n = res["ratios"], res["means"], res["n_images"]
    L = [f"# Diffusion pilot: summary tables (EXPLORATORY; generated from test_results.json)", "",
         f"- **Images:** {n} test images, {res['n_identities']} identities (Stage 3 seed 1 test subset).",
         f"- **Diffusion sampler:** {res['sampler']}.",
         f"- **Draws:** {res['s_search']} search draws per placement, {res['s_score']} fresh scoring draws.",
         "- **Intervals:** 95% identity-cluster bootstrap, 2000 resamples."]
    if ver.exists():
        v = json.loads(ver.read_text())
        L.append(f"- **Independent verification:** {v['n_checks']} checks, {v['n_failed']} failed.")
    L += ["", "## Main table (same images; absolute ES not comparable across models)", "",
          "| model | fixed ES | random ES | attacked ES | attack ratio (attacked / random) [95% CI] | "
          "random coverage | attacked coverage |",
          "|---|---:|---:|---:|---|---:|---:|"]
    if "vaeac_same_images" in res:
        v = res["vaeac_same_images"]
        L.append(f"| VAEAC B1 (64×64, 200 draws) | {v['means']['fixed']:.3f} | {v['means']['random']:.3f} | "
                 f"{v['means']['worst']:.3f} | {ci(R['vaeac_worst_over_random'])} | {v['coverage']['random']:.1%} | "
                 f"{v['coverage']['worst_score']:.1%} |")
    L.append(f"| Diffusion, RePaint C (256×256, pooled to 192 values, {res['s_score']} draws) | "
             f"{m['fixed']['es']:.3f} | {m['random']['es']:.3f} | {m['worst']['es']:.3f} | "
             f"{ci(R['diffusion_worst_over_random'])} | {m['random']['pix_cov90']:.1%} | {m['worst']['pix_cov90']:.1%} |")
    L += ["", "## Diffusion: secondary metrics", "", "| regime | ES | RMSE | coverage 90% | width 90% | PSNR (dB) | "
          "native ES / √D |", "|---|---:|---:|---:|---:|---:|---:|"]
    for reg, d in m.items():
        L.append(f"| {reg} | {d['es']:.3f} | {d['rmse']:.3f} | {d['pix_cov90']:.1%} | {d['pix_width90']:.3f} | "
                 f"{d['psnr']:.2f} | {d['es_native_per_sqrtD']:.4f} |")
    cc = res["coverage_change_pp"]
    L += ["", "## Changes under attack (diffusion unless stated)", "",
          f"- **Attacked vs random ES:** {ci(R['diffusion_worst_over_random'], True)}; "
          f"attacked vs fixed {ci(R['diffusion_worst_over_fixed'], True)}.",
          f"- **Native-resolution ES, attacked vs random:** {ci(R['diffusion_native_worst_over_random'], True)}.",
          f"- **Coverage change:** {cc['diffusion_worst_minus_random']['diff']:+.1f} pp "
          f"[{cc['diffusion_worst_minus_random']['lo']:+.1f}, {cc['diffusion_worst_minus_random']['hi']:+.1f}]"
          + (f"; VAEAC on the same images {cc['vaeac_worst_minus_random']['diff']:+.1f} pp "
             f"[{cc['vaeac_worst_minus_random']['lo']:+.1f}, {cc['vaeac_worst_minus_random']['hi']:+.1f}]."
             if "vaeac_worst_minus_random" in cc else "."),
          f"- **Interval width, attacked / random:** {ci(res['width_ratio']['diffusion_worst_over_random'])}.",
          f"- **RMSE, attacked / random:** {ci(res['rmse_ratio']['diffusion_worst_over_random'])}."]
    if "diffusion_transfer_from_vaeac_over_random" in R:
        L += ["", "## Transfer between architectures (ratios to the target's random-square ES)", "",
              "| target | own attacker | other model's attacker | transfer / own |", "|---|---|---|---|",
              f"| diffusion | {ci(R['diffusion_worst_over_random'])} | VAEAC's square: "
              f"{ci(R['diffusion_transfer_from_vaeac_over_random'])} | "
              f"{ci(R['diffusion_transfer_from_vaeac_over_own_worst'])} |"]
        if "vaeac_transfer_from_diffusion_over_random" in R:
            L.append(f"| VAEAC B1 | {ci(R['vaeac_worst_over_random'])} | diffusion's square: "
                     f"{ci(R['vaeac_transfer_from_diffusion_over_random'])} | "
                     f"{ci(R['vaeac_transfer_from_diffusion_over_own_worst'])} |")
    sp = res["spatial"]
    L += ["", "## Where the attacker hides the square", "", "| | corner | other border | interior |", "|---|---:|---:|---:|",
          f"| uniform (random squares) | {4 / 64:.0%} | {24 / 64:.0%} | {36 / 64:.0%} |",
          f"| diffusion attacker | {sp['diffusion_region_share']['corner']:.0%} | "
          f"{sp['diffusion_region_share']['other_border']:.0%} | {sp['diffusion_region_share']['interior']:.0%} |"]
    if "vaeac_region_share" in sp:
        L += [f"| VAEAC attacker (same images) | {sp['vaeac_region_share']['corner']:.0%} | "
              f"{sp['vaeac_region_share']['other_border']:.0%} | {sp['vaeac_region_share']['interior']:.0%} |", "",
              f"- **Same square chosen by both attackers:** {sp['exact_placement_agreement']:.0%} of images. "
              f"**Same region:** {sp['region_agreement']:.0%}.",
              f"- **Spearman correlation of the two mean search-ES maps (64 squares):** "
              f"ρ = {sp['spearman_mean_maps']['rho']:.2f} (p = {sp['spearman_mean_maps']['p']:.1g}). "
              f"**Median per-image ρ:** {sp['spearman_per_image_median']:.2f}."]
    ph = res.get("post_hoc_region_means")
    if ph:
        d = ph["diffusion"]
        cov_key = [k for k in d["corner"] if k.startswith("coverage90")][0]
        L += ["", "## Post hoc: are edges harder without an attacker? (no selection involved)", "",
              "| model, unselected | corner | other border | interior | corner ÷ interior ES |", "|---|---:|---:|---:|---:|",
              f"| diffusion mean ES (search draws) | {d['corner']['mean_search_es']:.3f} | "
              f"{d['other_border']['mean_search_es']:.3f} | {d['interior']['mean_search_es']:.3f} | "
              f"{d['corner_over_interior_es']:.2f} |",
              f"| diffusion coverage, {cov_key.split('_')[2]} draws (calibrated ≈ {d['calibrated_coverage_with_S_draws']:.0%}) | "
              f"{d['corner'][cov_key]:.0%} | {d['other_border'][cov_key]:.0%} | {d['interior'][cov_key]:.0%} | |"]
        if "vaeac" in ph:
            v = ph["vaeac"]
            L.append(f"| VAEAC B1 mean ES (200 fresh draws) | {v['corner']['mean_es_200_fresh_draws']:.3f} | "
                     f"{v['other_border']['mean_es_200_fresh_draws']:.3f} | {v['interior']['mean_es_200_fresh_draws']:.3f} | "
                     f"{v['corner_over_interior_es']:.2f} |")
    sd = res["search_diagnostics"]
    L += ["", "## Diagnostics", ""]
    if sd.get("half_search_argmax_agreement") is not None:
        L.append(f"- **Search stability:** two independent half-searches ({res['s_search'] // 2} draws each) pick the "
                 f"same square for {sd['half_search_argmax_agreement']:.0%} of images; mean relative regret "
                 f"{sd['half_search_mean_rel_regret']:.1%}.")
    L.append(f"- **Selection gap:** search ES at the chosen square {sd['selection_gap_search_es_at_worst']:.3f}, versus "
             f"fresh ES {sd['fresh_es_at_worst']:.3f}. This is why fresh draws are used.")
    for reg, d in res.get("monte_carlo", {}).items():
        L.append(f"- **Monte Carlo SE of the mean ES, {reg}:** ≈ {d['se_of_mean_approx']:.4f}, against a sampling SE "
                 f"of {d['sampling_se_of_mean']:.4f}.")
    (out / "summary_tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
