# Literature check: where the inpainting project sits (2026-11-08)

**What this is.** A quick positioning check for deciding whether the project can become a paper. It
is not a systematic review and not a results document. It makes no claims about the project's
results.

**How it was done.** About 20 web searches plus a few page fetches, on 2026-11-08. Abstracts and
listings were read, not full texts. Venues are as given by the proceedings or listing pages; entries
marked *(listing only)* were not checked beyond a search summary. Google Scholar and Semantic Scholar
were not searched systematically. Very recent arXiv work and non-English work may be missing. A proper
related-work search is still needed before writing a paper.

## The project in one paragraph (for comparison)

An oracle-knowledge, white-box attacker hides the single 8×8 patch (of 64) that makes a conditional
generative inpainter (VAEAC) do worst, judged by the energy score of its samples. Training against
mined worst-case placements is compared with training on random placements. Two such experts (B1
random-robust, B3 worst-case-robust) are then mixed, with the mixing weight set by a constant, a
64-weight placement lookup, or a small CNN that reads the visible image. The question is whether the
content-reading gate beats the placement lookup under ordinary-risk constraints. The tabular phase
asked the same questions with U-VAE on wine and synthetic data.

## Closest prior work, by thread

### 1. Adversarial feature deletion at test time (classification)
- Globerson and Roweis, *Nightmare at Test Time: Robust Learning by Feature Deletion*, ICML 2006.
  Minimax-robust linear classifiers when an adversary deletes features at test time.
  [mlanthology](https://mlanthology.org/icml/2006/globerson2006icml-nightmare)
- Dekel and Shamir, *Learning to Classify with Missing and Corrupted Features*, ICML 2008; extended
  with Xiao in Machine Learning 81 (2010). The adversary may know the classifier and chooses the
  missing or corrupted set per instance.
  [ICML](https://mlanthology.org/icml/2008/dekel2008icml-learning),
  [MLJ](https://mlanthology.org/mlj/2010/dekel2010mlj-learning)

These are the direct ancestors of "the attacker chooses what is missing". Both are about linear
classifiers and the classification loss. Neither covers generative imputers, proper scoring of
predictive distributions, or images.

### 2. Strategic withholding
- Krishnaswamy, Li, Rein, Zhang and Conitzer, *Classification with Strategically Withheld Data*,
  AAAI 2021. Applicants hide features (such as bad test scores) to get a better decision.
  [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/16694)

This is the strongest real-world motivation for an attacker who knows the hidden content: the data
owner decides what to hide. It is about classification and incentive compatibility, not imputation.

### 3. Adversarial missingness as a training-time attack
- Koyuncu, Gittens, Yener and Yung, *Deception by Omission: Using Adversarial Missingness to Poison
  Causal Structure Learning*, arXiv 2305.20043 (2023). [arXiv](https://arxiv.org/abs/2305.20043)
- Koyuncu, Gittens, Yener and Yung, *Exploiting Missing Data Remediation Strategies using Adversarial
  Missingness Attacks*, arXiv 2409.04407 (v2, Nov 2025). The adversary engineers missingness in the
  training data so that complete-case analysis, mean imputation or regression imputation fit a model
  of its choosing. [arXiv](https://arxiv.org/abs/2409.04407)
- Halder Lina and Silva, *Fair Graph Machine Learning under Adversarial Missingness Processes*, arXiv
  2311.01591. Worst-case imputation of sensitive attributes for fairness auditing. *(listing only: the
  search summary says it was accepted to ICLR 2026)* [arXiv](https://arxiv.org/abs/2311.01591)

Same words ("adversarial missingness"), different threat. These papers poison model fitting through
missingness. In this project the attacker acts at test time on one input to a trained imputer.

### 4. Robustness to missingness shift (prediction)
- *MIRRAMS* (arXiv 2507.08280), *StableMiss* (arXiv 2305.11197), and Rockenschaub et al., *Robust
  prediction under missingness shifts* (arXiv 2406.16484): prediction models robust to changes in the
  missingness distribution between training and deployment.
  [MIRRAMS](https://arxiv.org/abs/2507.08280), [StableMiss](https://arxiv.org/abs/2305.11197),
  [Rockenschaub](https://arxiv.org/abs/2406.16484)
- Xue, PhD thesis defense, Boston University, 22 May 2026: "mask-space distributionally robust
  optimization (MaDRO) to improve worst-case performance under adverse shifts in feature-availability
  patterns". Framed as prediction, not imputation. No paper was found.
  [BU event page](https://www.bu.edu/eng/academics/departments-and-divisions/biomedical-engineering/department-resources/bme-events/?eid=318630)

MaDRO is the closest in spirit: worst case over mask patterns, distributional rather than
per-instance and oracle. **Check its publications before submitting anything.**

### 5. Worst-case occlusion location on images (classifiers)
- Wu, Tong and Vorobeychik, *Defending Against Physically Realizable Attacks on Image Classification*,
  ICLR 2020 *(year differs between listings; check)*. Rectangular occlusion attack:
  - finds the worst location by exhaustive search over positions (or a cheaper gradient heuristic);
  - is then used for adversarial training (DOA).
  [arXiv 1909.09552](https://arxiv.org/abs/1909.09552)
- Saha et al., *Revisiting Image Classifier Training for Improved Certified Robust Defense Against
  Adversarial Patches*, TMLR 2023. Trains with worst-case mask locations and finds exhaustive search
  too expensive during training, so uses a greedy approximation ("Greedy Cutout").
  [mlanthology](https://mlanthology.org/tmlr/2023/saha2023tmlr-revisiting)

Methodologically, this is the closest thread: exhaustive placement search for evaluation, cheaper
search during training (our 8-of-64 candidate subsample is the same compromise). **A reviewer's first
question will be "is this DOA applied to inpainting?"** The difference to state: the victim is a
generative model scored by a proper scoring rule, and nothing is pasted in; the patch is removed.

### 6. Hard or adversarial masking for self-supervised pre-training
- Shi, Siddharth, Torr and Kosiorek, *Adversarial Masking for Self-Supervised Learning* (ADIOS),
  ICML 2022. [mlanthology](https://mlanthology.org/icml/2022/shi2022icml-adversarial)
- Wang et al., *Hard Patches Mining for Masked Image Modeling*, CVPR 2023.
  [CVF](https://openaccess.thecvf.com/content/CVPR2023/papers/Wang_Hard_Patches_Mining_for_Masked_Image_Modeling_CVPR_2023_paper.pdf)

These papers mine hard masks to learn better representations. They do not measure or defend the
completion quality under adversarial masks. They should be cited as the nearest "mining hard masks"
work on images.

### 7. Mixing a standard and a robust model
- Bai, Anderson, Kim and Sojoudi, *Improving the Accuracy-Robustness Trade-Off of Classifiers via
  Adaptive Smoothing*, arXiv 2301.12554. *(listing only: SIAM J. Math. Data Sci. 2024)* A learned,
  input-dependent mixing network between a standard and a robust classifier.
  [arXiv](https://arxiv.org/abs/2301.12554)
- Bai, Zhou, Patel and Sojoudi, *MixedNUTS*, arXiv 2402.02263. Training-free nonlinear mixing of the
  same two kinds of model. [arXiv](https://arxiv.org/abs/2402.02263)

This is the most important contrast for the gating result. In ℓ∞ classification, input-dependent
mixing helps. Here, a content-reading gate did not beat a placement-only lookup under attack, on
tables and (so far) on images. A paper would have to discuss why. One untested hypothesis: their gain
rests on the robust model's confidence gap between right and wrong predictions, and our tabular
results showed the imputer's spread barely tracks its error.

### 8. Proper scoring rules for imputation
- Näf, Spohn, Michel and Meinshausen, *Imputation Scores*, arXiv 2106.03742. Proper scores for
  ranking imputation methods. [arXiv](https://arxiv.org/abs/2106.03742)
- Näf and Josse, *What Is a Good Imputation Under MAR Missingness?*, arXiv 2403.19196.
  [arXiv](https://arxiv.org/abs/2403.19196)
- Näf, Grzesiak and Scornet, *How to rank imputation methods?*, arXiv 2507.11297. Energy-score-based
  imputation score. [arXiv](https://arxiv.org/abs/2507.11297)
- Yang, Zhang, Shen and Chen, *Emputation: Identification-Guided Neural Imputation Framework*, arXiv
  2607.05279 (July 2026). Trains generative imputers with an energy-score risk under missingness
  assumptions, including MNAR. No adversarial masks. [arXiv](https://arxiv.org/abs/2607.05279)

Using the energy score to judge distributional imputation is established and recent, which supports
our choice of score. None of these papers uses adversarially chosen masks.

### 9. Fair versus plug-in ensemble scores (our Stage 2 v1 bias)
- Ferro, *Fair scores for ensemble forecasts*, QJRMS 2014: the usual ensemble CRPS is "unfair" and
  depends on ensemble size; adjusted (fair) versions fix this.
  [Exeter repository](https://ore.exeter.ac.uk/repository/handle/10871/20641)
- Siegert, Ferro and Stephenson, finite-ensemble bias of the Ignorance score, arXiv 1410.8249.
  [arXiv](https://arxiv.org/abs/1410.8249)

The bias that pulled the v1 gates toward an even mixture is this known effect. A mixture of two
16-draw sets acts like a larger ensemble, and unfair scores reward larger ensembles. The consequence
for fitting mixture weights is a useful cautionary note. **It is not a new result and should not be
presented as a contribution.**

### 10. Other image work that came up
- Inpainting attacked by pixel perturbations to protect images: AdvPaint, ICLR 2025
  ([arXiv 2503.10081](https://arxiv.org/abs/2503.10081)). This is the opposite direction to ours.
- **Adversarial masks for latent diffusion inpainting (added 2026-11-29; closest prior work for the diffusion
  extension):** Vasilescu, Neacșu and Pesquet, *Unmasking Weaknesses: Adversarial Masks for Latent Diffusion
  Inpainting*, Research Square preprint, 2026, doi:10.21203/rs.3.rs-9806214/v1
  ([Research Square](https://www.researchsquare.com/article/rs-9806214/v1)).
  - **What it does:** an ℓ0 attack that optimises the inpainting mask itself against latent diffusion
    inpainting models, plus a sensitivity analysis of the backward diffusion process and defenses (including
    a step-wise sensitivity regularisation).
  - **How it differs from ours:** our attack picks one of 64 fixed squares, scored by a proper scoring rule
    on the predictive distribution, with interval coverage; we target a pixel-space DDPM (RePaint) and VAEAC,
    and study a mixture defense. Their threat model, objectives and defenses differ.
  - **Not verified:** only the abstract and listing pages were checked; whether it is peer-reviewed and
    whether code is public are unknown.
  - **What this means for our claims:** we cannot claim to be the first adversarial-mask attack on diffusion
    inpainting.
- Inpainting evaluated on hand-chosen hard mask families (RePaint, CVPR 2022,
  [arXiv 2201.09865](https://arxiv.org/abs/2201.09865)), not on a per-image worst-case search.
- Worst-case evaluation over dropped modalities in multimodal learning: McKinzie et al., *On Robustness
  in Multimodal Learning*, arXiv 2304.04385 ([arXiv](https://arxiv.org/abs/2304.04385)). Worst case
  over which modality is missing, for prediction.

## What was not found

Within these searches, no paper was found that does all four of the following:
1. attacks a trained conditional generative imputer or inpainter at test time by choosing which part
   of the input to hide;
2. scores the result with a proper multivariate scoring rule;
3. trains against mined worst-case masks and measures the ordinary-risk cost;
4. compares placement-only and content-dependent mixing of a standard and a robust generative model.

Each piece has close relatives: threads 1 and 5 for 1 and 3, thread 8 for 2, thread 7 for 4. **Any
novelty is in putting them together for generative imputation, not in a new idea.** That supports a
careful empirical paper (workshop or a venue like TMLR). It does not support a "new problem" or "new
method" framing.

## What this means for the paper and for Stage 3

- **Cite and contrast threads 1, 5 and 7 directly;** they are the reviewer's obvious comparisons.
- **The oracle attacker is the weak point.** Threads 2 and 3 show that withholding by the data owner
  is a recognised threat, which supports the "attacker knows the hidden content" half of the oracle.
  The "knows our exact model" half is what a transfer attacker would test. See the proposed secondary
  regime in the Stage 3 protocol draft.
- **The gating result is most interesting against thread 7.** "Input-dependent mixing helps
  classifiers but not generative imputers under worst-case masking" is a clean, checkable statement,
  if Stage 3 confirms it.
- **Before submission:** a systematic search (Scholar / Semantic Scholar) on "adversarial masking",
  "worst-case missingness", "robust imputation" and "mixture of experts robustness"; MaDRO's
  publications; and a check of every venue marked *(listing only)*.
