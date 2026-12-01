# Results

Summary results of the study, copied from the outputs folder by `reports/export_results.py`. Nothing here is
patient-level: per-patient predictions, scores, segmentation-quality rows and the explanation inputs stay local
(`MANIFEST.csv` lists every file and why any was left out). Numbers are the frozen analyses' outputs, unedited.

| Folder | What it holds | Protocol |
|---|---|---|
| `primary_test/` | the primary test: final pipeline (E1) against B1, C_strat 0.659 vs 0.600, dC_strat +0.059 (95% CI +0.024 to +0.092; p = 0.003); the final-pipeline choice per outer split | section 4, gate 3 |
| `secondary/` | every model against B1 (C_strat, trial-balanced C_strat, AUC with DeLong, PR-AUC, Brier), H3, AUC per subtype, calibration, decision curves, subgroups, run-to-run variability | sections 1 and 4 |
| `h2/` | transfer: leave-one-trial-out per held-out trial and pooled, and the external NACT-Pilot test | H2 |
| `gate3/` | ablations and trial-leakage variants on the outer folds; every image model against B2 (tumour size) | gate 3 readings |
| `ablations/` | inner-validation summaries of the ablations of B7, E1, Method 2 and Method 4 | section 6 |
| `gates/` | gate 1 and gate 2 decisions (inner validation only) | gates |
| `trial_leakage/` | how well the trial can be predicted from each input, default and the two sensitivity analyses | 7.5 |
| `robustness/` | ICC(3,1) of the 20 shape features under each perturbation, and the stable list used by B7 | B7 filter |
| `quality/` | automatic-against-expert mask agreement, summary only | segmentation quality |
| `b5_published/` | the BreastDCEDL check: the authors' released ViT predictions against our retrained B5 | B5 consistency |
| `paper/tables/` | the paper's tables as CSV and Markdown | section 10 |
| `paper/evidence/` | post hoc evidence for the manuscript: C_strat by trial and subtype, size within groups, size-matched pairs, score-volume correlation, every model under LOTO | post hoc |
| `paper/xai/` | the retrained Method 4 network used for the explanations (weights, training log, occlusion summary) | post hoc |
| `paper/figures/` | the first figure set (the manuscript's figures are made by `reports/bcr_figures.py`) | section 10 |

Main reading: imaging improves within-subtype ranking of pCR over the clinical model within trials, but tumour size
alone gives the same gain, Method 4's kinetic channels add nothing beyond its geometry, and the gain does not
transfer to held-out trials or NACT-Pilot. See `protocol/DECISIONS.md` for every decision and its reason.
