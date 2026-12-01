## Table 1_cohort

|  | Duke | I-SPY1 | I-SPY2 | NACT-Pilot |
|---|---|---|---|---|
| Patients | 277 | 170 | 980 | 64 |
| pCR | 63 (23%) | 49 (29%) | 316 (32%) | 11 (17%) |
| Age, median (IQR) | 47 (42-55) | 49 (42-54) | 49 (41-56) | 48 (40-54) |
| Age missing | 0 | 0 | 3 | 0 |
| Race white | 173 (62%) | 128 (75%) | 784 (80%) | 45 (70%) |
| Race black | 82 (30%) | 31 (18%) | 116 (12%) | 3 (5%) |
| Race other | 22 (8%) | 11 (6%) | 77 (8%) | 7 (11%) |
| Race missing | 0 | 0 | 3 | 9 |
| Subtype HR+/HER2- | 119 (43%) | 67 (39%) | 381 (39%) | 21 (33%) |
| Subtype HER2+ | 78 (28%) | 54 (32%) | 241 (25%) | 15 (23%) |
| Subtype Triple-negative | 80 (29%) | 44 (26%) | 358 (37%) | 11 (17%) |
| Subtype Unknown | 0 (0%) | 5 (3%) | 0 (0%) | 17 (27%) |
| Anthracycline or taxane | not recorded | not recorded | 928 (95%) | 64 (100%) |
| Anti-HER2 | 76 (27%) | not recorded | 290 (30%) | 0 (0%) |
| Platinum or PARP inhibitor | not recorded | not recorded | 70 (7%) | 0 (0%) |
| Immunotherapy | not recorded | not recorded | 69 (7%) | 0 (0%) |
| Other targeted | not recorded | not recorded | 424 (43%) | 0 (0%) |

## Table 2_models

| Model | C_strat (95% CI) | Trial-balanced C_strat | AUC | PR-AUC | Brier | dC_strat vs B1 (95% CI) | p (Holm) |
|---|---|---|---|---|---|---|---|
| B1 clinical model | 0.600 (0.561 to 0.639) | 0.599 | 0.707 | 0.499 | 0.186 |  |  |
| B2 clinical + tumour size | 0.658 (0.620 to 0.694) | 0.613 | 0.723 | 0.530 | 0.182 | +0.058 (+0.030 to +0.085) | 0.001 (0.010) |
| B3 clinical + radiomics | 0.611 (0.575 to 0.648) | 0.599 | 0.700 | 0.485 | 0.189 | +0.012 (-0.031 to +0.053) | 0.597 (1.000) |
| B5 2D ViT (published method, retrained) | 0.520 (0.482 to 0.557) | 0.507 | 0.521 | 0.327 | 0.211 | -0.080 (-0.136 to -0.024) | 0.008 (0.040) |
| B6 3D ResNet | 0.587 (0.548 to 0.623) | 0.529 | 0.575 | 0.363 | 0.207 | -0.013 (-0.069 to +0.040) | 0.608 (1.000) |
| B7 clinical + 3D shape | 0.658 (0.621 to 0.695) | 0.605 | 0.721 | 0.531 | 0.182 | +0.058 (+0.029 to +0.086) | 0.001 (0.010) |
| B9 clinical + MRI-CORE features | 0.611 (0.577 to 0.646) | 0.561 | 0.711 | 0.507 | 0.186 | +0.011 (-0.023 to +0.042) | 0.529 (1.000) |
| Method 2 (habitats and shells) | 0.610 (0.573 to 0.648) | 0.601 | 0.712 | 0.503 | 0.186 | +0.011 (-0.009 to +0.028) | 0.267 (1.000) |
| Method 4 (kinetic surface profiles) | 0.657 (0.620 to 0.693) | 0.610 | 0.726 | 0.528 | 0.182 | +0.057 (+0.028 to +0.086) | 0.001 (0.010) |
| Both (Methods 2 and 4) | 0.654 (0.618 to 0.690) | 0.606 | 0.724 | 0.520 | 0.182 | +0.055 (+0.024 to +0.083) | 0.002 (0.014) |
| E1 stacked ensemble | 0.659 (0.622 to 0.694) | 0.604 | 0.726 | 0.530 | 0.181 | +0.059 (+0.023 to +0.092) | 0.004 (0.024) |
| Final pipeline (E1 in every split) | 0.659 (0.622 to 0.694) | 0.604 | 0.726 | 0.530 | 0.181 | +0.059 (+0.024 to +0.092) | 0.003 |

## Table 3_ablations

| Run | Compared with | Patients | C_strat | Difference (95% CI) | Gain over B1 |
|---|---|---|---|---|---|
| B7, 1 mm geometry (7.5) | B7 clinical + 3D shape | 1427 | 0.656 | -0.001 (-0.005 to +0.002) | +0.057 |
| E1 with Method 4 at lambda 0 | E1 stacked ensemble | 1427 | 0.661 | +0.003 (-0.002 to +0.007) | +0.062 |
| E1 with the 1 mm variants (7.5) | E1 stacked ensemble | 1427 | 0.658 | -0.000 (-0.006 to +0.005) | +0.059 |
| E1 with the reference-normalised variants (7.5) | E1 stacked ensemble | 1427 | 0.657 | -0.001 (-0.010 to +0.008) | +0.058 |
| Method 2, A1 concatenation fusion | Method 2 (habitats and shells) | 1427 | 0.606 | -0.004 (-0.025 to +0.016) | +0.006 |
| Method 2, A2 no FiLM | Method 2 (habitats and shells) | 1427 | 0.617 | +0.007 (-0.008 to +0.021) | +0.017 |
| Method 2, A3 lambda 0 | Method 2 (habitats and shells) | 1427 | 0.609 | -0.001 (-0.006 to +0.004) | +0.009 |
| Method 2, A4 image score alone | Method 2 (habitats and shells) | 1427 | 0.562 | -0.048 (-0.087 to -0.008) | -0.038 |
| Method 2, A5 clinical model trained jointly | Method 2 (habitats and shells) | 1427 | 0.604 | -0.006 (-0.021 to +0.007) | +0.004 |
| Method 2, H2 habitats only | Method 2 (habitats and shells) | 1427 | 0.630 | +0.020 (+0.003 to +0.037) | +0.030 |
| Method 2, H3 shells only | Method 2 (habitats and shells) | 1427 | 0.601 | -0.009 (-0.028 to +0.011) | +0.002 |
| Method 2, H5 k = 2 | Method 2 (habitats and shells) | 1427 | 0.612 | +0.002 (-0.007 to +0.011) | +0.012 |
| Method 2, H5 k = 4 | Method 2 (habitats and shells) | 1427 | 0.605 | -0.005 (-0.017 to +0.007) | +0.006 |
| Method 2, H6 automatic masks | Method 2 (habitats and shells) | 1425 | 0.610 | -0.000 (-0.018 to +0.017) | +0.010 |
| Method 2, reference-normalised kinetics (7.5) | Method 2 (habitats and shells) | 1427 | 0.599 | -0.011 (-0.028 to +0.008) | -0.000 |
| Method 4, A1 concatenation fusion | Method 4, A3 lambda 0 | 1427 | 0.660 | -0.001 (-0.022 to +0.017) | +0.061 |
| Method 4, A2 no FiLM | Method 4, A3 lambda 0 | 1427 | 0.668 | +0.006 (-0.004 to +0.015) | +0.068 |
| Method 4, A3 lambda 0 | Method 4 (kinetic surface profiles) | 1427 | 0.662 | +0.005 (-0.003 to +0.013) | +0.062 |
| Method 4, A4 image score alone | Method 4, A3 lambda 0 | 1427 | 0.637 | -0.025 (-0.059 to +0.008) | +0.037 |
| Method 4, A5 clinical model trained jointly | Method 4, A3 lambda 0 | 1427 | 0.661 | -0.001 (-0.011 to +0.008) | +0.062 |
| Method 4, 1 mm geometry (7.5) | Method 4, A3 lambda 0 | 1427 | 0.661 | -0.001 (-0.010 to +0.008) | +0.062 |
| Method 4, reference-normalised kinetics (7.5) | Method 4, A3 lambda 0 | 1427 | 0.668 | +0.006 (-0.007 to +0.018) | +0.068 |
| Method 4, S1 geometry only | Method 4, A3 lambda 0 | 1427 | 0.660 | -0.002 (-0.025 to +0.020) | +0.060 |
| Method 4, S2 kinetics at the surface only | Method 4, A3 lambda 0 | 1427 | 0.670 | +0.008 (-0.011 to +0.026) | +0.070 |
| Method 4, S3 inner rim | Method 4, A3 lambda 0 | 1427 | 0.665 | +0.003 (-0.008 to +0.015) | +0.066 |
| Method 4, S4 outer band | Method 4, A3 lambda 0 | 1427 | 0.667 | +0.005 (-0.011 to +0.022) | +0.067 |
| Method 4, S6 remesh 0.7 mm | Method 4, A3 lambda 0 | 1426 | 0.667 | +0.004 (-0.006 to +0.015) | +0.065 |
| Method 4, S6 remesh 1.5 mm | Method 4, A3 lambda 0 | 1427 | 0.669 | +0.007 (-0.002 to +0.015) | +0.069 |
| Method 4, S6 30 smoothing steps | Method 4, A3 lambda 0 | 1427 | 0.667 | +0.005 (-0.005 to +0.016) | +0.068 |
| Method 4, S7 automatic masks | Method 4, A3 lambda 0 | 1425 | 0.657 | -0.005 (-0.024 to +0.016) | +0.058 |

## Table 4_loto

| Held-out trial | Pipeline chosen | Patients | pCR | Pairs | C_strat | B1 | dC_strat (95% CI) | p (Holm) |
|---|---|---|---|---|---|---|---|---|
| I-SPY2 | Method 2 (habitats and shells) | 980 | 316 | 65315 | 0.554 | 0.548 | +0.007 (-0.031 to +0.045) | 0.734 (0.734) |
| Duke | Method 4 (kinetic surface profiles) | 277 | 63 | 4123 | 0.585 | 0.546 | +0.039 (-0.034 to +0.110) | 0.273 (0.546) |
| I-SPY1 | E1 stacked ensemble | 170 | 49 | 1586 | 0.555 | 0.641 | -0.086 (-0.195 to +0.018) | 0.111 (0.333) |
| Pooled (untested) | per trial | 1427 | 428 | 71024 | 0.556 | 0.550 | +0.006 (-0.028 to +0.040) |  |

## Table 5_nact_pilot

| Patients | pCR | Pairs | C_strat, final pipeline (E1) | C_strat, B1 | dC_strat (95% CI), descriptive | AUC, final pipeline | AUC, B1 |
|---|---|---|---|---|---|---|---|
| 64 | 11 | 138 | 0.435 | 0.536 | -0.101 (-0.304 to +0.080) | 0.583 | 0.616 |

## Table 6_segmentation

| Trial | Patients | Missed (no tumour found) | Dice | Dice, largest component | HD95, mm | ASSD, mm |
|---|---|---|---|---|---|---|
| Duke | 277 | 1 | 0.83 (0.65-0.90) | 0.85 (0.72-0.91) | 7.78 (3.39-29.69) | 1.49 (0.73-6.17) |
| I-SPY1 | 170 | 0 | 0.83 (0.71-0.89) | 0.84 (0.72-0.90) | 5.49 (2.81-23.66) | 1.31 (0.71-4.48) |
| I-SPY2 | 980 | 1 | 0.88 (0.78-0.92) | 0.89 (0.80-0.93) | 4.70 (2.12-17.67) | 0.89 (0.49-2.88) |
| NACT-Pilot | 64 | 0 | 0.88 (0.61-0.93) | 0.88 (0.61-0.93) | 4.26 (2.12-19.84) | 0.82 (0.46-4.07) |
