# Mixture feasibility pilot: aggregate (validation only)


## Seed 1

- Stability: 256 draws: |dR_worst| = 0.0079 (triggered); 512 draws: |dR_worst| = 0.0044 (ok); gate training used 512 draws.
- Stage A pass: True (wall 55 s, peak RSS 1789 MB)
  - set1: best feasible constant w = 0.2; target-informed diagnostic gain 0.0601 (required 0.0057), feasible True
  - set2: best feasible constant w = 0.2; target-informed diagnostic gain 0.0584 (required 0.0057), feasible True
- Stage B (wall 78 s): continuation PASS
  - {"gate": "Gmask", "lambda": 0.25, "epoch": 100, "feasible_both_sets": true, "improvement_over_best_const": {"set1": 0.02244579792022705, "set2": 0.021937549114227295}, "passes": true}
  - {"gate": "Gcontext", "lambda": 0.5, "epoch": 100, "feasible_both_sets": false, "improvement_over_best_const": {"set1": 0.040619850158691406, "set2": 0.03880816698074341}, "passes": false}

## Seed 2

- Stability: 256 draws: |dR_worst| = 0.0116 (triggered); 512 draws: |dR_worst| = 0.0031 (ok); gate training used 512 draws.
- Stage A pass: True (wall 57 s, peak RSS 1752 MB)
  - set1: best feasible constant w = 0.2; target-informed diagnostic gain 0.0592 (required 0.0060), feasible True
  - set2: best feasible constant w = 0.2; target-informed diagnostic gain 0.0587 (required 0.0060), feasible True
- Stage B (wall 83 s): continuation PASS
  - {"gate": "Gmask", "lambda": 0.25, "epoch": 100, "feasible_both_sets": true, "improvement_over_best_const": {"set1": 0.02017754316329956, "set2": 0.020651698112487793}, "passes": true}
  - {"gate": "Gcontext", "lambda": 0.5, "epoch": 100, "feasible_both_sets": true, "improvement_over_best_const": {"set1": 0.03468728065490723, "set2": 0.03466159105300903}, "passes": true}

## Seed 3

- Stability: 256 draws: |dR_worst| = 0.0112 (triggered); 512 draws: |dR_worst| = 0.0088 (triggered); gate training used 512 draws.
- Stage A pass: True (wall 64 s, peak RSS 1719 MB)
  - set1: best feasible constant w = 0.2; target-informed diagnostic gain 0.0798 (required 0.0055), feasible True
  - set2: best feasible constant w = 0.2; target-informed diagnostic gain 0.0779 (required 0.0055), feasible True
- Stage B (wall 88 s): continuation PASS
  - {"gate": "Gmask", "lambda": 0.25, "epoch": 100, "feasible_both_sets": true, "improvement_over_best_const": {"set1": 0.030246376991271973, "set2": 0.02939683198928833}, "passes": true}
  - {"gate": "Gcontext", "lambda": 0.5, "epoch": 50, "feasible_both_sets": true, "improvement_over_best_const": {"set1": 0.054656982421875, "set2": 0.05306053161621094}, "passes": true}

## Validation metrics, set2 (reporting streams)

|                                         |   benign |   uniform |   worst |   attack_mean |   benign_cov90 |   benign_width90 |   benign_is90 |   uniform_is90 |   worst_is90 |
|:----------------------------------------|---------:|----------:|--------:|--------------:|---------------:|-----------------:|--------------:|---------------:|-------------:|
| (1, 'B1')                               |   0.2927 |    0.3307 |  0.5837 |        0.5812 |         0.8934 |           1.8754 |        2.2825 |         2.5149 |       3.9303 |
| (1, 'B3')                               |   0.3281 |    0.3535 |  0.5270 |        0.5238 |         0.9118 |           2.1921 |        2.5357 |         2.6689 |       3.3886 |
| (1, 'best const w=0.2')                 |   0.2984 |    0.3337 |  0.5694 |        0.5672 |         0.8934 |           1.9468 |        2.3295 |         2.5388 |       3.7443 |
| (1, 'diagnostic (target-informed)')     |   0.2857 |    0.3146 |  0.5110 |        0.5055 |         0.9081 |           1.9322 |        2.2502 |         2.4312 |       3.3323 |
| (1, 'Gmask (lambda=0.25, epoch=100)')   |   0.2965 |    0.3347 |  0.5475 |        0.5446 |         0.8934 |           1.9238 |        2.3151 |         2.5459 |       3.5206 |
| (1, 'Gcontext (lambda=0.5, epoch=100)') |   0.2992 |    0.3331 |  0.5306 |        0.5257 |         0.9081 |           1.9763 |        2.3245 |         2.5245 |       3.3964 |
| (2, 'B1')                               |   0.3410 |    0.3694 |  0.6190 |        0.6161 |         0.8824 |           1.8630 |        2.7139 |         2.9138 |       4.7160 |
| (2, 'B3')                               |   0.3843 |    0.4017 |  0.5646 |        0.5630 |         0.9191 |           2.2320 |        3.0020 |         3.1291 |       4.0662 |
| (2, 'best const w=0.2')                 |   0.3474 |    0.3734 |  0.6041 |        0.6015 |         0.8971 |           1.9512 |        2.7644 |         2.9431 |       4.5011 |
| (2, 'diagnostic (target-informed)')     |   0.3315 |    0.3521 |  0.5454 |        0.5406 |         0.9154 |           1.9328 |        2.6631 |         2.8125 |       4.0172 |
| (2, 'Gmask (lambda=0.25, epoch=100)')   |   0.3451 |    0.3743 |  0.5834 |        0.5798 |         0.8971 |           1.9226 |        2.7459 |         2.9481 |       4.2712 |
| (2, 'Gcontext (lambda=0.5, epoch=100)') |   0.3476 |    0.3730 |  0.5694 |        0.5648 |         0.8860 |           1.9636 |        2.7664 |         2.9364 |       4.0978 |
| (3, 'B1')                               |   0.2884 |    0.3188 |  0.5723 |        0.5710 |         0.9154 |           1.8392 |        2.2487 |         2.4660 |       4.0998 |
| (3, 'B3')                               |   0.3234 |    0.3424 |  0.4924 |        0.4911 |         0.9449 |           2.2491 |        2.5450 |         2.6500 |       3.2950 |
| (3, 'best const w=0.2')                 |   0.2927 |    0.3205 |  0.5506 |        0.5496 |         0.9265 |           1.9365 |        2.2965 |         2.4810 |       3.7672 |
| (3, 'diagnostic (target-informed)')     |   0.2733 |    0.2942 |  0.4727 |        0.4688 |         0.9449 |           1.9228 |        2.2040 |         2.3581 |       3.2011 |
| (3, 'Gmask (lambda=0.25, epoch=100)')   |   0.2911 |    0.3195 |  0.5212 |        0.5194 |         0.9265 |           1.9044 |        2.2779 |         2.4743 |       3.4655 |
| (3, 'Gcontext (lambda=0.5, epoch=50)')  |   0.2936 |    0.3178 |  0.4976 |        0.4946 |         0.9265 |           1.9733 |        2.3147 |         2.4654 |       3.3585 |


## Paired record bootstrap, set 2 (conditional on models, selection, masks)

|                                                    | 1                          | 2                          | 3                          |
|:---------------------------------------------------|:---------------------------|:---------------------------|:---------------------------|
| ('Gcontext', 'common_masks_from_best_const_worst') | -0.0423 [-0.0515, -0.0339] | -0.0419 [-0.0524, -0.0321] | -0.0583 [-0.0705, -0.0462] |
| ('Gcontext', 'common_masks_from_gate_worst')       | -0.0323 [-0.0415, -0.0235] | -0.0226 [-0.0331, -0.0138] | -0.0445 [-0.0569, -0.0321] |
| ('Gcontext', 'minus_B1_benign')                    | +0.0064 [+0.0035, +0.0091] | +0.0066 [+0.0030, +0.0106] | +0.0052 [-0.0007, +0.0104] |
| ('Gcontext', 'minus_B1_uniform')                   | +0.0025 [-0.0007, +0.0055] | +0.0036 [-0.0001, +0.0075] | -0.0010 [-0.0059, +0.0036] |
| ('Gcontext', 'minus_B1_worst')                     | -0.0531 [-0.0651, -0.0422] | -0.0496 [-0.0630, -0.0373] | -0.0748 [-0.0906, -0.0592] |
| ('Gcontext', 'minus_B3_benign')                    | -0.0290 [-0.0343, -0.0238] | -0.0368 [-0.0461, -0.0280] | -0.0298 [-0.0365, -0.0228] |
| ('Gcontext', 'minus_B3_uniform')                   | -0.0204 [-0.0243, -0.0166] | -0.0287 [-0.0363, -0.0220] | -0.0246 [-0.0307, -0.0180] |
| ('Gcontext', 'minus_B3_worst')                     | +0.0037 [+0.0002, +0.0071] | +0.0048 [+0.0005, +0.0095] | +0.0052 [+0.0000, +0.0108] |
| ('Gcontext', 'minus_best_const_attack_mean')       | -0.0414 [-0.0511, -0.0326] | -0.0367 [-0.0473, -0.0270] | -0.0550 [-0.0671, -0.0427] |
| ('Gcontext', 'minus_best_const_benign')            | +0.0008 [-0.0013, +0.0028] | +0.0002 [-0.0026, +0.0033] | +0.0009 [-0.0032, +0.0048] |
| ('Gcontext', 'minus_best_const_uniform')           | -0.0005 [-0.0027, +0.0015] | -0.0004 [-0.0029, +0.0023] | -0.0027 [-0.0060, +0.0007] |
| ('Gcontext', 'minus_best_const_worst')             | -0.0388 [-0.0483, -0.0303] | -0.0347 [-0.0452, -0.0253] | -0.0531 [-0.0651, -0.0408] |
| ('Gcontext_minus_Gmask', 'benign')                 | +0.0027 [+0.0004, +0.0048] | +0.0025 [-0.0005, +0.0058] | +0.0025 [-0.0023, +0.0068] |
| ('Gcontext_minus_Gmask', 'uniform')                | -0.0016 [-0.0031, -0.0002] | -0.0013 [-0.0034, +0.0007] | -0.0016 [-0.0043, +0.0011] |
| ('Gcontext_minus_Gmask', 'worst')                  | -0.0169 [-0.0222, -0.0121] | -0.0140 [-0.0193, -0.0092] | -0.0237 [-0.0298, -0.0175] |
| ('Gmask', 'common_masks_from_best_const_worst')    | -0.0224 [-0.0269, -0.0182] | -0.0224 [-0.0278, -0.0173] | -0.0309 [-0.0372, -0.0246] |
| ('Gmask', 'common_masks_from_gate_worst')          | -0.0211 [-0.0257, -0.0170] | -0.0188 [-0.0244, -0.0137] | -0.0284 [-0.0348, -0.0222] |
| ('Gmask', 'minus_B1_benign')                       | +0.0037 [+0.0029, +0.0046] | +0.0041 [+0.0029, +0.0054] | +0.0027 [+0.0012, +0.0040] |
| ('Gmask', 'minus_B1_uniform')                      | +0.0041 [+0.0018, +0.0063] | +0.0050 [+0.0021, +0.0079] | +0.0007 [-0.0023, +0.0033] |
| ('Gmask', 'minus_B1_worst')                        | -0.0362 [-0.0433, -0.0296] | -0.0356 [-0.0441, -0.0275] | -0.0511 [-0.0611, -0.0414] |
| ('Gmask', 'minus_B3_benign')                       | -0.0316 [-0.0376, -0.0256] | -0.0392 [-0.0492, -0.0295] | -0.0323 [-0.0410, -0.0226] |
| ('Gmask', 'minus_B3_uniform')                      | -0.0188 [-0.0230, -0.0147] | -0.0274 [-0.0345, -0.0205] | -0.0230 [-0.0294, -0.0157] |
| ('Gmask', 'minus_B3_worst')                        | +0.0205 [+0.0146, +0.0267] | +0.0188 [+0.0122, +0.0263] | +0.0288 [+0.0204, +0.0371] |
| ('Gmask', 'minus_best_const_attack_mean')          | -0.0225 [-0.0272, -0.0184] | -0.0216 [-0.0269, -0.0163] | -0.0302 [-0.0365, -0.0240] |
| ('Gmask', 'minus_best_const_benign')               | -0.0019 [-0.0023, -0.0015] | -0.0023 [-0.0029, -0.0016] | -0.0016 [-0.0022, -0.0009] |
| ('Gmask', 'minus_best_const_uniform')              | +0.0011 [+0.0000, +0.0021] | +0.0009 [-0.0002, +0.0021] | -0.0010 [-0.0021, +0.0000] |
| ('Gmask', 'minus_best_const_worst')                | -0.0219 [-0.0266, -0.0178] | -0.0207 [-0.0260, -0.0156] | -0.0294 [-0.0356, -0.0232] |
