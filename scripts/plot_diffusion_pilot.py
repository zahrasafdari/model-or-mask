"""Figures for the diffusion pilot (EXPLORATORY). Reads test_results.json, bootstrap_results.json and per_image/.
Writes results/diffusion_pilot/figures/fig{1..5}_*.{png,pdf}.
Colours: reference categorical slots 1-2 (blue = VAEAC, orange = diffusion), single-hue blue ramp for maps.
Usage: python scripts/plot_diffusion_pilot.py [--out results/diffusion_pilot]
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#bdbdbd"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
RAMP = LinearSegmentedColormap.from_list("blue", ["#f3f8fe", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 220})


def save(fig, out, name):
    d = out / "figures"
    d.mkdir(parents=True, exist_ok=True)
    fig.savefig(d / f"{name}.png", bbox_inches="tight")
    fig.savefig(d / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def bar_ci(ax, x, r, color, label=None, width=0.6):
    ax.bar(x, r["ratio"], width, color=color, label=label, zorder=2)
    ax.errorbar(x, r["ratio"], yerr=[[r["ratio"] - r["lo"]], [r["hi"] - r["ratio"]]], fmt="none",
                ecolor=INK, elinewidth=1.2, capsize=4, zorder=3)
    ax.text(x, r["hi"] + 0.04, f"{r['ratio']:.2f}×\n[{r['lo']:.2f}, {r['hi']:.2f}]", ha="center", va="bottom",
            fontsize=9, color=INK)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "diffusion_pilot"))
    out = Path(ap.parse_args().out)
    res = json.loads((out / "test_results.json").read_text())
    n, R = res["n_images"], res["ratios"]
    smp = f"{list(res['sampler'])[0]}: {list(res['sampler'].values())[0]['steps']} steps"
    has_v = "vaeac_worst_over_random" in R
    tag = "EXPLORATORY PILOT"

    # ---- Fig 1: attack ratio (within-model), one axis
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    xs, labels = [], []
    if has_v:
        bar_ci(ax, 0, R["vaeac_worst_over_random"], BLUE)
        xs.append(0)
        labels.append("VAEAC (standard model B1)\n64×64, 200 scoring draws")
    bar_ci(ax, 1, R["diffusion_worst_over_random"], ORANGE)
    xs.append(1)
    labels.append(f"Diffusion (RePaint, CelebA-HQ DDPM)\n256×256, {res['s_score']} scoring draws")
    ax.axhline(1, color=INK2, lw=1, ls="--", zorder=1)
    ax.text(1.42, 1.0, "no effect", va="bottom", ha="right", fontsize=8.5, color=INK2)
    ax.set_xticks(xs, labels, fontsize=9)
    ax.set_xlim(-0.6, 1.6)
    top = max(R["diffusion_worst_over_random"]["hi"], R["vaeac_worst_over_random"]["hi"] if has_v else 0)
    ax.set_ylim(0, top * 1.25)
    ax.set_ylabel("Energy score: attacker's square / random square")
    ax.set_title(f"Attack effect within each model (same {n} test images)", fontsize=11.5, color=INK, loc="left")
    fig.text(0.01, -0.04, f"{tag}. Oracle attacker (exhaustive over 64 squares, knows the hidden patch): an upper bound. "
             f"Ratios of means, 95% identity-cluster bootstrap.\nScores on the hidden patch at 8×8×3 = 192 values "
             f"(diffusion: 32×32 patch average-pooled 4×4). Diffusion sampler {smp}. Absolute scores are not compared.",
             fontsize=7.5, color=INK2)
    save(fig, out, "fig1_attack_ratio")

    # ---- Fig 2: coverage of 90% intervals
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    m = res["means"]
    groups = []
    if has_v:
        v = res["vaeac_same_images"]["coverage"]
        groups.append(("VAEAC (B1)", v["random"], v["worst_score"], BLUE, 200))
    groups.append(("Diffusion (RePaint)", m["random"]["pix_cov90"], m["worst"]["pix_cov90"], ORANGE, res["s_score"]))
    for k, (name, cr, cw, col, S) in enumerate(groups):
        x = k * 1.0
        ax.bar(x - 0.18, cr * 100, 0.34, color=GRAY, zorder=2, label="random square" if k == 0 else None)
        ax.bar(x + 0.18, cw * 100, 0.34, color=col, zorder=2, label="attacker's square" if k == 0 else None)
        for dx, val in ((-0.18, cr), (0.18, cw)):
            ax.text(x + dx, val * 100 + 1, f"{val * 100:.0f}%", ha="center", fontsize=9, color=INK)
        ref = 90 * (S - 1) / (S + 1)
        ax.plot([x - 0.4, x + 0.4], [ref, ref], color=INK2, lw=1, ls=":", zorder=3)
        ax.text(x + 0.42, ref - 1, f"calibrated,\n{S} draws ≈{ref:.0f}%", fontsize=7, color=INK2, va="top")
    ax.axhline(90, color=INK, lw=1, ls="--", zorder=1)
    ax.text(len(groups) - 0.22, 91, "nominal 90%", fontsize=8, color=INK, ha="right")
    ax.set_xticks(range(len(groups)), [g[0] for g in groups])
    ax.set_xlim(-0.6, len(groups) - 0.2)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Pixels inside the central 90% interval (%)")
    ax.legend(frameon=False, loc="lower left", fontsize=9)
    ax.set_title(f"Coverage of 90% intervals, random vs attacker's square ({n} images)", fontsize=11, color=INK, loc="left")
    fig.text(0.01, -0.05, f"{tag}. Empirical per-pixel 5–95% quantiles of the draws. With S draws a calibrated model "
             "covers about 90·(S−1)/(S+1)% (dotted). Part of any drop under\nan oracle attack is selection: the attacker "
             "picks the square where the truth is least predictable.", fontsize=7.5, color=INK2)
    save(fig, out, "fig2_coverage")

    # ---- Fig 3: spatial maps
    sp = res["spatial"]
    cols = (["VAEAC (B1)"] if has_v else []) + ["Diffusion (RePaint)"]
    fig, axes = plt.subplots(2, len(cols), figsize=(3.3 * len(cols) + 0.6, 6.4), squeeze=False)
    for j, who in enumerate(cols):
        key = "vaeac" if who.startswith("VAEAC") else "diffusion"
        cnt = np.array(sp[f"{key}_selected_counts_8x8"])
        mp = np.array(sp[f"{key}_mean_search_es_8x8"])
        mp = mp / mp.mean()
        for i, (arr, title, fmt) in enumerate(((cnt, "attacker's choices (count)", "d"),
                                               (mp, "mean search ES / its average", ".2f"))):
            a = axes[i, j]
            im = a.imshow(arr, cmap=RAMP, vmin=0 if i == 0 else None)
            a.grid(False)
            a.set_xticks([])
            a.set_yticks([])
            for s_ in a.spines.values():
                s_.set_visible(False)
            for rr in range(8):
                for cc in range(8):
                    val = arr[rr, cc]
                    if i == 0 and val == 0:
                        continue
                    lum = im.norm(val)
                    a.text(cc, rr, format(val, fmt), ha="center", va="center", fontsize=6.5 if i else 7.5,
                           color="white" if lum > 0.55 else INK)
            a.set_title(f"{who}\n{title}", fontsize=9.5, color=INK)
    shares = f"corner/border/interior shares: diffusion {sp['diffusion_region_share']['corner']:.0%}/" \
             f"{sp['diffusion_region_share']['other_border']:.0%}/{sp['diffusion_region_share']['interior']:.0%}"
    if has_v:
        shares += f"; VAEAC {sp['vaeac_region_share']['corner']:.0%}/{sp['vaeac_region_share']['other_border']:.0%}/" \
                  f"{sp['vaeac_region_share']['interior']:.0%}; uniform 6%/38%/56%. Spearman of the mean maps " \
                  f"ρ = {sp['spearman_mean_maps']['rho']:.2f}; same square chosen for {sp['exact_placement_agreement']:.0%}" \
                  f", same region for {sp['region_agreement']:.0%} of images."
    fig.text(0.01, -0.02, f"{tag}, same {n} test images. " + shares, fontsize=7.5, color=INK2, wrap=True)
    fig.tight_layout()
    save(fig, out, "fig3_spatial")

    # ---- Fig 4: examples (first n_examples images of the pre-declared order)
    ex = []
    for f in sorted((out / "per_image").glob("*.npz")):
        d = np.load(f)
        if "example_image" in d.files:
            ex.append(d)
    if ex:
        man = json.loads((out / "data_manifest.json").read_text())
        order = {i: k for k, i in enumerate(man["eval_order"])}
        ex.sort(key=lambda d: order[int(d["id"])])
        ncol = 9
        fig, axes = plt.subplots(len(ex), ncol, figsize=(ncol * 1.25, len(ex) * 1.45), squeeze=False)
        for r, d in enumerate(ex):
            img = d["example_image"]
            regs = list(d["regimes"])
            pr, pw = int(d["placements"][regs.index("random")]), int(d["placements"][regs.index("worst")])

            def crop(a, p):
                rr, cc = divmod(p, 8)
                return a[32 * rr:32 * rr + 32, 32 * cc:32 * cc + 32]

            def masked(p):
                a = img.copy()
                rr, cc = divmod(p, 8)
                a[32 * rr:32 * rr + 32, 32 * cc:32 * cc + 32] = 0
                return a

            draws = [d[f"example_{pw}_{k}"] for k in range(4) if f"example_{pw}_{k}" in d.files]
            mean_pooled = d["worst__pooled"].mean(0).reshape(3, 8, 8).transpose(1, 2, 0)
            mean_img = np.clip((mean_pooled + 1) * 127.5, 0, 255).astype(np.uint8).repeat(4, 0).repeat(4, 1)
            truth_p = d["truth_pooled"][pw].reshape(3, 8, 8).transpose(1, 2, 0)
            panels = [(img, "image"), (masked(pr), f"random p={pr}\nES {float(d['random__es']):.2f}"),
                      (masked(pw), f"attacked p={pw}\nES {float(d['worst__es']):.2f}"), (crop(img, pw), "true patch"),
                      (np.clip((truth_p + 1) * 127.5, 0, 255).astype(np.uint8).repeat(4, 0).repeat(4, 1), "true, 8×8")]
            panels += [(crop(a, pw), f"draw {k + 1}") for k, a in enumerate(draws)]
            panels = panels[:ncol - 1] + [(mean_img, f"mean of {d['worst__pooled'].shape[0]}\n(8×8)")]
            for c, (a, t) in enumerate(panels):
                ax = axes[r, c]
                ax.imshow(a, interpolation="nearest")
                ax.set_xticks([])
                ax.set_yticks([])
                ax.grid(False)
                for s in ax.spines.values():
                    s.set_visible(c in (3, 4) or c >= 5)
                    s.set_color(ORANGE)
                ax.set_title(t, fontsize=7, color=INK)
        fig.text(0.01, -0.01, f"{tag}. The first {len(ex)} images of the pre-declared random evaluation order (not chosen "
                 "by appearance). Draws are fresh scoring draws at the attacker's square; ES of the fair energy score "
                 "on the 192-value pooled patch.", fontsize=7, color=INK2)
        fig.tight_layout()
        save(fig, out, "fig4_examples")

    # ---- Fig 5: transfer
    if has_v and "diffusion_transfer_from_vaeac_over_random" in R:
        fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.2), sharey=True)
        for a, (target, own, trans, ocol, tcol, src) in zip(axes, (
                ("Target: diffusion", R["diffusion_worst_over_random"], R["diffusion_transfer_from_vaeac_over_random"],
                 ORANGE, BLUE, "VAEAC's square"),
                ("Target: VAEAC (B1)", R["vaeac_worst_over_random"], R["vaeac_transfer_from_diffusion_over_random"],
                 BLUE, ORANGE, "diffusion's square"))):
            a.bar(0, 1, 0.6, color=GRAY, zorder=2)
            a.text(0, 1.04, "1.00×", ha="center", fontsize=9, color=INK)
            bar_ci(a, 1, own, ocol)
            bar_ci(a, 2, trans, tcol)
            a.axhline(1, color=INK2, lw=1, ls="--", zorder=1)
            a.set_xticks([0, 1, 2], ["random\nsquare", "own attacker's\nsquare", f"transferred:\n{src}"], fontsize=9)
            a.set_title(target, fontsize=11, color=INK, loc="left")
        top = max(R["diffusion_worst_over_random"]["hi"], R["vaeac_worst_over_random"]["hi"])
        axes[0].set_ylim(0, top * 1.3)
        axes[0].set_ylabel("Energy score / random square")
        fig.text(0.01, -0.06, f"{tag}, same {n} images. The source attacker still knows the hidden patch, so transfer is "
                 "not a black-box attack. Colour = the model whose attacker chose the square.", fontsize=7.5, color=INK2)
        fig.tight_layout()
        save(fig, out, "fig5_transfer")
    print("figures written to", out / "figures")


if __name__ == "__main__":
    main()
