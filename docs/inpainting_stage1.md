# Inpainting Stage 1 — premise check (pilot, one seed, validation only)

**Threat model.** The attacker is an oracle-knowledge white-box adversary: it sees the true hidden
patch and the deployed model and searches all 64 placements. This is an upper-bound stress test,
not a realistic attacker.

**Run.** `configs/inpainting_pilot.yaml` (frozen, sha256 `3eecd60d…72ac`), seed 1, 20 000 train /
1 000 validation images (identity-disjoint), warm-up 20 epochs then 5 epochs per arm from the
shared warm-up checkpoint and optimizer state. Laptop (Apple M4, MPS). Wall time 9.1 h
(train W 73 min, B0 37, B1 67, B2 123, B3 123; each evaluation ~20 min). Test split untouched.
Outputs: `results/inpainting_pilot/`; paired analysis: `scripts/analyze_inpainting_stage1.py` →
`results/inpainting_pilot/paired_analysis.json`.

## Mean energy score (raw, 192 hidden dims; lower is better)

| model | fixed | random | worst (J_score search) | worst / random |
|---|---|---|---|---|
| W (warm-up) | 1.365 | 1.526 | 4.628 | 3.03 |
| B0 (base only) | 1.300 | 1.427 | 4.403 | 3.09 |
| B1 (random robust) | 1.245 | 1.372 | 4.332 | 3.16 |
| B2 (J_error mined) | 1.243 | 1.379 | 3.940 | 2.86 |
| B3 (J_score mined) | 1.249 | 1.388 | **3.892** | 2.80 |

Normalized (ES/√192): fixed ≈ 0.09, random ≈ 0.10, worst ≈ 0.28–0.33.

## Paired differences (same 1 000 images, same scoring draws; ± paired SE)

| comparison | fixed | random | worst |
|---|---|---|---|
| B3 − B1 | +0.004 ± 0.007 (1.003×) | +0.016 ± 0.009 (1.012×) | **−0.440 ± 0.021 (0.898×)** |
| B2 − B1 | −0.002 ± 0.007 (0.999×) | +0.007 ± 0.009 (1.005×) | **−0.392 ± 0.022 (0.910×)** |
| B3 − B2 | +0.006 ± 0.004 (1.004×) | +0.010 ± 0.004 (1.007×) | −0.048 ± 0.010 (0.988×) |
| B1 − B0 | −0.055 ± 0.006 | −0.054 ± 0.010 | −0.071 ± 0.025 |
| B0 − W | −0.065 ± 0.006 | −0.099 ± 0.010 | −0.225 ± 0.025 |

Monte Carlo SE of each mean is 0.0003–0.0006 (200 scoring draws), far below every difference
discussed; the uncertainty that matters is image-to-image variation, which the paired SE covers.

## Go / no-go reading

1. **Worst placement is much worse than random: yes.** Worst-case ES is about 3× random for every
   model. About a third of worst placements are the four corner cells, and most of the rest are
   on the border (the least context, often background or hair).
2. **Mined training helps under attack: yes, clearly.** B3 cuts the worst-case ES by 10.2% against
   B1 (about 21 paired SE); B2 cuts it by 9.0%. B3 beats B2 by a small but clear margin
   (1.2%, about 4.7 SE).
3. **Cost on benign regimes: small.** On the fixed centre patch, B3 is the same as B1 (within
   noise). On random placements, B3 is 1.2% worse than B1 (about 1.7 SE, not conclusive) and 0.7%
   worse than B2 (about 2.3 SE). The trade-off exists but is small. This matters for Stage 2:
   a gate can only gain where there is a cost to avoid, and with a pre-declared margin δ the
   benign-regime cost here is close to the margin.
4. **Surrogates agree.** J_score and J_error choose the same worst placement for 91–94% of
   images; J_conf (diagnostic only) agrees with J_score for 49–61%.
5. **Mining stability.** With all 64 placements scored, 8 draws already agree with a 64-draw
   reference 95% of the time (97% with 16 draws), so the draw count is not the bottleneck. The
   trainer's 8-of-64 subsample finds the reference argmax only 11% of the time (mean relative
   regret 36%). So B2/B3 train against a much weaker attacker than the one used for evaluation,
   and still gain 9–10%. Larger `n_cand` is a clear candidate for improvement once on GPU.

**Against the stage table.** The Stage 1 requirement is "worst placement clearly worse than random,
and B3 beats B1 under attack while losing on fixed and random". The first two parts hold clearly.
The third holds only weakly: B3 is not distinguishable from B1 on the fixed placement (+0.3%,
0.6 SE) and is worse on random placements by 1.2% (1.7 SE, not conclusive). So the robustness /
ordinary-accuracy trade-off that the mixture exists to resolve is small on images, smaller than on
tables. This is reported as an ambiguity, not resolved by changing anything.

**Decision: proceed to Stage 2, with that caveat stated.** Stage 2 is still informative because
its constraints are relative to B1 with a pre-declared margin (δ = 0.01, so ratios must be ≤ 1.01),
and B3 alone fails that limit on random placements (1.012), so the gates have a real constraint to
work against. If Stage 2 shows that every gate collapses to "always B3" or "always B1", that is
reported as a consequence of the weak trade-off.

## Caveats

- **One seed, validation only.** Not a final result; Stage 3 (3 seeds, frozen protocol, test once)
  is the confirmatory run.
- **The warm-up was not converged.** VLB was still rising at epoch 20, and B0 keeps improving
  through its 5 epochs. All arms share the same budget, so comparisons are fair, but absolute
  numbers will move with longer training. Stage 3 should use a longer warm-up on GPU, fixed
  before freezing.
- **B1 − B0 is negative everywhere.** The energy-score term on random placements improves the
  model in every regime, not only under attack, so in this under-trained regime it acts partly as
  an extra proper-scoring-rule training signal. The fair robustness comparison is B2/B3 against
  B1, not against B0.
- **LPIPS is uninformative here.** One 8×8 patch on a 64×64 image changes LPIPS by about 0.002,
  so it is reported but not interpreted.
