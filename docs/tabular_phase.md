> **Note.** This was the project's original README, written during the first (tabular) phase on wine data,
> before the work moved to images. It is kept as the guide to that phase. Paths such as `results/pilot`
> refer to that phase's runs. Start from the main `README.md` instead.

# Reliable Generative Imputation under Adversarial Feature Hiding (pilot)

Graduate Deep Generative Networks project.

**Question.** Can an attacker who hides one additional observed feature at prediction time make a conditional generative imputer (U-VAE, AAAI 2026) produce confident errors? And does confidence-targeted mask mining during training help more than ordinary adversarial training?

**What this is not.** It is not a privacy guarantee, a calibration certificate, or a reproduction of the U-VAE paper.

- Results and interpretation: [docs/results.md](docs/results.md)
- Upstream audit and patches: [docs/upstream_audit.md](docs/upstream_audit.md)
- Threat model and protocol: [docs/threat_model.md](docs/threat_model.md)
- Validation pilot, adaptive B1/B3 mixture (with post-hoc audit reconciliation): [docs/mixture_feasibility.md](docs/mixture_feasibility.md)
- Frozen white-wine follow-up protocol: [docs/whitewine_followup_protocol.md](docs/whitewine_followup_protocol.md)

## Layout
```
third_party/uvae/      pinned upstream U-VAE @ 19cf305 (unmodified, MIT license kept)
patches/runtime/       minimal runtime fixes (applied): DImVAE constructor, optional wandb
patches/numerical/     inverse-quantile fix (NOT applied in the pilot; separate ablation)
patches/model/         learned context-dependent prior variance (architecture change; appendix A.7)
patches/model_global/  learned context-independent prior variance (control)
src/upstream.py        builds build/uvae_patched_<hash>/ from upstream + patches
src/uvae_adapter.py    conditional-prior sampler, upstream base loss, prior-predictive CRPS, checkpoints
src/data.py            synthetic Gaussian + UCI red wine, dedup, 60/20/20 split, train-only scaling
src/masks.py           legal masks (True = visible), exact budget
src/attacks.py         exhaustive error / CRPS / confidence attacks with common random numbers
src/oracle.py          exact conditional for the synthetic data
src/scores.py          fair CRPS, Gaussian/mixture CRPS, exact spline-mixture moments/CDF/quantiles
src/train.py           warm-up + arms B0, B0S, B1, B2, B3, P
src/evaluate.py        fresh-draw final evaluation and metrics
src/pipeline.py        end-to-end runner
src/adaptive_mixture.py  B1/B3 probabilistic mixture, exact mixture CRPS, Gmask/Gcontext gates (validation pilot)
src/mask_mixture.py    directly optimized mask-pattern weights (cutting-plane LP) and fine constant search (from the audit)
configs/{smoke,pilot,warmup_check,learnedvar_synthetic,learnedvar_redwine,mixture_feasibility}.yaml
scripts/run_experiment.py, summarize.py, audit_upstream.py, diagnose_inverse.py, attack_overlap.py,
                       diagnose_uncertainty.py, mining_stability.py, mask_audit.py, repair_manifest_split_hashes.py,
                       run_mixture_feasibility.py, summarize_mixture_feasibility.py, replay_mixture_feasibility.py,
                       reproduce_mask_baseline_redwine.py, run_whitewine_followup.py, summarize_whitewine_followup.py
tests/                 correctness checks (leakage, budget, CRPS references, equivalence to upstream, ...)
reference_pilot_bundle/ the separately authored CVAE feasibility bundle (reference only; not used)
```

## Reproduce
Requirements: macOS/Linux, conda, internet access for the first wine download. Uses the CPU only; no GPU is needed.
```bash
conda create -y -p ./.conda python=3.11
./.conda/bin/python -m pip install -r requirements.txt
git clone https://github.com/Optim-Lab/U-VAE third_party/uvae && git -C third_party/uvae checkout 19cf305c996068c8c534f9d4ec5a35d23c356511
./.conda/bin/python -m pytest -q tests                       # 22 correctness tests
./.conda/bin/python scripts/audit_upstream.py               # -> results/audit/audit_checks.json
./.conda/bin/python scripts/run_experiment.py configs/smoke.yaml --out results/smoke   # ~1 min, validation only
./.conda/bin/python scripts/run_experiment.py configs/pilot.yaml --out results/pilot   # pilot ~18 min on an Apple M4 CPU
./.conda/bin/python scripts/summarize.py results/pilot      # summary.md, bootstrap.csv, figures/
./.conda/bin/python scripts/diagnose_inverse.py results/pilot
./.conda/bin/python scripts/attack_overlap.py results/pilot
# follow-up uncertainty diagnostic: one patch variant per process, validation only, ~3 min each
./.conda/bin/python scripts/diagnose_uncertainty.py --patch-sets runtime --out results/diag_uncertainty/v1_fixed
./.conda/bin/python scripts/diagnose_uncertainty.py --patch-sets runtime numerical --out results/diag_uncertainty/v2_numfix_fixed
./.conda/bin/python scripts/diagnose_uncertainty.py --patch-sets runtime numerical --save-init results/diag_uncertainty/init_s1.pt --out results/diag_uncertainty/v2_numfix_fixed
./.conda/bin/python scripts/diagnose_uncertainty.py --patch-sets runtime numerical model --init-from results/diag_uncertainty/init_s1.pt --out results/diag_uncertainty/v3_numfix_learnedvar
./.conda/bin/python scripts/diagnose_uncertainty.py --patch-sets runtime numerical model_global --init-from results/diag_uncertainty/init_s1.pt --out results/diag_uncertainty/v4_numfix_globalvar
./.conda/bin/python scripts/mining_stability.py --checkpoint results/diag_uncertainty/v3_numfix_learnedvar/synthetic_s1.pt --part train --draws 8 16 32 64 128 --ref 1024 --out results/diag_uncertainty/mining_stability_v3_train.csv
# B2/B3/P on the learned-variance base model (~25 min)
./.conda/bin/python scripts/run_experiment.py configs/learnedvar_synthetic.yaml --out results/learnedvar_synthetic
./.conda/bin/python scripts/summarize.py results/learnedvar_synthetic && ./.conda/bin/python scripts/attack_overlap.py results/learnedvar_synthetic
./.conda/bin/python scripts/mask_audit.py results/learnedvar_synthetic   # post-hoc: identical masks, worst/uniform deletion
# Red wine B1/B2/B3/P on the same base model (config frozen; hash in configs/learnedvar_redwine.yaml.sha256)
./.conda/bin/python scripts/run_experiment.py configs/learnedvar_redwine.yaml --out results/learnedvar_redwine
./.conda/bin/python scripts/mask_audit.py results/learnedvar_redwine
./.conda/bin/python scripts/summarize.py results/learnedvar_redwine && ./.conda/bin/python scripts/attack_overlap.py results/learnedvar_redwine
```
A `--device` flag exists, but only `cpu` has been tested. All recorded results were produced on the CPU. `results/smoke` was produced before the batch size was frozen at 64; rerun it to match the current `configs/smoke.yaml`.

## Data
- **UCI Wine Quality, red** (P. Cortez et al., *Decision Support Systems* 47(4), 2009; CC BY 4.0).
  - Source: https://archive.ics.uci.edu/dataset/186/wine+quality
  - File: https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv
  - SHA-256: `4a402cf0…8cf05e`
  - 1599 rows; after dropping `quality` and exact duplicate feature rows, 1359 rows. Splits 815/272/272. Target: `alcohol`.
- **Synthetic.**
  - Generator: c ~ N(0, I₅), y = 2c₁ + 0.8c₂ + N(0, 0.2²). n = 3000 (numpy seed 20261008); splits 1800/600/600.

## Attribution
- U-VAE code: © 2025 Optim-Lab, MIT License (`third_party/uvae/LICENSE`).
- Paper: Lim, An, Jeon, *Impute Missing Entries with Uncertainty*, AAAI 2026.
