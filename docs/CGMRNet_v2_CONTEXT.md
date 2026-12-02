# CGMRNet v2 — project context

Last updated: 2026-12-02. Taking the project over? Read `docs/HANDOFF.md` first (current status, locations, rules, open items). Then start here. Authority runs `protocol/PROTOCOL.md` (the study protocol) > `protocol/DECISIONS.md` (why each choice was made) > this file > `protocol/supplemental_context_kaggle_workflow.md`. The shared plan doc for supervisors is [CGMRNet v2 Experiment Plan](https://claude.ai/artifact/9G4PJEdzByLW4FGscVU4gs).

---

## 1. Where the project stands

**Direction (fixed 2026-11-09):** one question — does pretreatment DCE-MRI rank pCR within a trial and receptor subtype better than the clinical model? — and one candidate claim: kinetics across the 3D tumour margin (Method 4) carry that signal. v1's segmentation, SimCLR, DINOv2, distillation, few-shot and explainability work is out of scope.

| State | Items |
|---|---|
| Done | Cohort and folds; MAMA-MIA clinical import (study cohort 1,427; chemotherapy classes); B1 refit; geometry pipeline and its I-SPY1 pilot; final direction, protocol draft, decision log, plan doc; **Kaggle feature build** (radiomics, expert geometry, crops, robustness settings, 2 mm closed versions, out-of-fold automatic masks and their geometry; NACT-Pilot included); **QA** (spacing rule passes; topology contingency applies, so B7 and Method 4 use the closed geometry); **B7's stable list** (10 of 20 shape features); segmentation-quality table; **second-repair patch merged** (closed expert geometry: 22 meshes rebuilt, 1 excluded from shape analyses, key 427; B7's list unchanged); **protocol frozen** (v1.0 then amendment v1.1, both 2026-11-27, before any model result) |
| Code written and tested (106 tests) | Method 1 frame, Method 2, Method 4, Both (`cgmr.both`: the two encoders trained together, embeddings concatenated); baselines B2, B3, B5, B6, B7; the B7 stability filter; radiomics; crops; gates; ablation switches; Kaggle bundle and notebook; MAMA-MIA image loader (`mamamia.load_case`, `sources`) and the Kaggle CPU feature kernel (`kaggle/features_run.py`); the second mesh repair and the patch merge (`cgmr.merge_geometry`); E1 (`cgmr.ensemble`), B9's runner (`cgmr.baselines --model B9`), the ablation summary (`cgmr.ablations`), the ID restore for runs made on Kaggle (`cgmr.build_bundle --restore`), Method 4's saved embeddings and outer-split parts (`--outers`, `fusion.merge_parts`), the primary test (`cgmr.primary_test`: the final-pipeline choice and a sealed check now, the test itself with `--unseal` at gate 3), the trial-leakage test (`cgmr.trial_leakage`) and its two sensitivity analyses (`build_geometry --setting iso1mm`, the reference statistics `cgmr.build_reference`, `--variant ISO`/`REF`, `ensemble --replace`), the secondary analyses (`cgmr.secondary`: a sealed check now, `--unseal` at gate 3), LOTO's and NACT-Pilot's tests (`cgmr.h2_test`) and NACT-Pilot as the external analysis's test (label-free inputs in `tables/external.csv`, `load_tables(external=True)`, `--analysis external` in every runner and E1), the B5 consistency check (`cgmr.b5_published`) |
| Running | Nothing. The H2 runs finished on 2026-12-01 (Kaggle kernels `taksimulhasandip/cgmrnet-v2-gpu-h2-both` and `cgmrnet-v2-gpu-h2-m4-b5-b6`, bundle version 5; laptop part B1, B3, B7, B9, Method 2). Done on Kaggle (2026-11-29): the sensitivity analyses' 1 mm geometry (`taksimulhasandip/cgmrnet-v2-features-iso1mm`, 78 min) and reference statistics (`cgmrnet-v2-features-reference`, 26 min), and Method 4's two variants (`cgmrnet-v2-gpu-m4-leakage`, 80 min on 2 x T4): originals in `runs/kaggle/gpu-m4-leakage`, copies with the real IDs restored in `runs/M4-ISO-mamamia-expert_iso1mm_close2/primary` and `runs/M4-REF/primary`. S6 (`taksimulhasandip/cgmrnet-v2-gpu-m4-s6` version 2, 154.0 min on 2 x T4, its geometry read from the three S6 kernels' outputs; version 1 stopped on a lookup bug, fixed in commit 221d3a5): originals in `runs/kaggle/gpu-m4-s6`, copies with the real IDs restored in `runs/M4-S6-mamamia-expert_<setting>_close2/primary`. S7 with Both (`cgmrnet-v2-gpu-both-s7`, 332.3 min on 2 x T4, Both's outer splits 0-2 and 3-4 joined): originals in `runs/kaggle/gpu-both-s7`, copies with the real IDs restored in `runs/Both/primary` and `runs/M4-S7-mamamia-auto_default_close2/primary`. Method 4's ablations A1-A5 and S1-S4 (`cgmrnet-v2-gpu-m4-ablations`, 407.9 min on 2 x T4): originals in `runs/kaggle/gpu-m4-ablations`, copies with the real IDs restored in `runs/M4-<variant>/primary`, summary `ablations/M4_primary_inner.csv`. S6's geometry (2026-11-28, kept there: `taksimulhasandip/cgmrnet-v2-features-s6-remesh07`, `-s6-remesh15` and `-s6-smooth30`, all exit 0, 1,491 cases; remesh07 has 1 failed patient); the run records are in `outputs/geometry_s6/kaggle-<setting>/run.json`, and the zips were not downloaded (the connection was too slow). Method 4 (`cgmrnet-v2-gpu-m4`, 146.6 min on 2 x T4, outer splits 0-2 and 3-4 joined): original in `runs/kaggle/gpu-m4`, copy with the real IDs restored and its embeddings in `runs/M4/primary`. Done on the laptop: Method 2 (`runs/M2/primary`) and its ten ablations (`runs/M2-<variant>/primary`, logs `runs/logs/M2-<variant>.log`, summary `ablations/M2_primary_inner.csv`). Done on Kaggle (taksimulhasandip, from 2026-11-27): B9 (`cgmrnet-v2-b9-mri-core`), from the crops rebuilt there (`cgmrnet-v2-features-crops`: 1,491 patients, 0 errors, same 2,286.5 MB as the first build); B5 and B6 (`cgmrnet-v2-gpu-b5-b6`, 271 min on 2 x T4, from the private bundle `cgmrnet-v2-tensors`): originals in `runs/kaggle/gpu-b5-b6`, copies with the real IDs restored in `runs/B5` and `runs/B6` |
| Waiting | Nothing queued on Kaggle. The supervisor approved the plan on 2026-11-27 and asked for more strategies: amendment v1.1 adds B9 (frozen MRI-CORE features) and E1 (stacked ensemble) |

**Gate 1 (2026-11-27, inner CV only): go.** B7 +0.059 and B3 +0.033 over B1 in 5 of 5 splits; B2 (size alone) +0.061, so the signal so far is mostly size. Outer folds stay sealed until gate 3. **Gate 2: go at the threshold** (Method 2 >= +0.02 over B1 in 3 of 5 splits, mean +0.026), but Method 2 is below B2 in every split: it sees no absolute size by design, so E1 (which includes B7's size features) is the test of anything beyond size. B9 (MRI-CORE, 1,491 embedded, weights SHA-256 0ca90aeb...) adds only +0.012 (4 of 5 splits). Gate 1 is complete with B5 and B6: the 2D ViT (B5) is below B1 in 5 of 5 splits (-0.055 to -0.072), the 3D ResNet (B6) above it in 3 of 5 (mean +0.004). **Method 4 (2026-11-28):** inner C_strat 0.660, above B1 in 5 of 5 splits (mean +0.066) and level with B2 (+0.005, above it in 3 of 5). **E1 with all seven components:** 0.674, above B2 in 5 of 5 splits (+0.009 to +0.035, mean +0.019), up from 0.664 with six; Method 4 gets weight 0.12-0.28. **Method 2's ablations (descriptive):** habitats alone (H2) and no FiLM (A2) beat the full model in 5 of 5 splits (+0.012, +0.007), the image score alone falls below B1 (A4), automatic masks match expert ones (H6, -0.001), and every variant stays below B2; Method 2 stays as frozen. **Method 4's ablations (descriptive, λ = 0):** a few kinetic channels beat all of them (S2, kinetics at the surface only, +0.013 over the full model at λ = 0; S4 +0.012; S3 +0.009), geometry alone equals the full model (S1), and the image score alone stays above B1 (A4, +0.036); Method 4 stays as frozen. **Both and S7 (2026-11-29, descriptive):** Both 0.658, level with Method 4 alone (-0.002) and B2 (+0.003) and below E1 in 5 of 5 splits; Method 4 on automatic masks (S7) loses 0.009 against expert masks at λ = 0. **Final pipeline:** the frozen rule picks E1 in all five splits (by 0.0003 in split 0, 0.006-0.024 in the others), so the primary test will use E1's outer predictions. **S6 (2026-11-29):** the three mesh settings move Method 4's inner C_strat by +0.001 to +0.004 against the default at λ = 0, within the protocol's ±0.02 (read on the five-split mean, fixed before the runs were opened). **Primary-test script (2026-11-29):** `python -m cgmr.primary_test` reproduces the choice from the repo (E1 in every split) and checks the chosen outer files without reading their predictions: all 1,427 patients once, paired with B1's own run; `--unseal` runs the test at gate 3. **Trial-leakage test (2026-11-29):** the trial is predictable from all three inputs (AUC 0.70 for the shape features, 0.90 for the kinetic maps and 0.90 for Method 4's embeddings; threshold 0.65), so both pre-declared sensitivity analyses run before gate 3: isotropic 1 mm resampling before meshing, and reference-normalised kinetic maps (scope in `DECISIONS.md`). **Sensitivity analyses (2026-11-29, descriptive):** neither removes the trial signal (1 mm: shape features 0.72, Method 4 0.90; normalised maps: kinetic maps 0.89, Method 4 0.87), and no model's inner C_strat moves by more than 0.008 on average (B7 -0.002, Method 2 -0.001, Method 4 -0.007 and +0.006 against λ = 0, E1 -0.004 and -0.003 against E1 at λ = 0). No rule changes; the variants' outer predictions stay sealed until gate 3, and LOTO and NACT-Pilot will be read knowing that every input carries the trial. **Secondary-analyses script (2026-11-29):** `python -m cgmr.secondary` checks all 11 outer files without reading them and writes the run-to-run SD (inner validation: 0.019 for B7 to 0.054 for B6, 0.031 for E1); `--unseal` writes every table at gate 3 (every model against B1, H3, AUC with DeLong, calibration, decision curves, subgroups; rules in `DECISIONS.md`). **LOTO's and NACT-Pilot's tests (2026-11-30):** `python -m cgmr.h2_test --analysis loto|external`, each choosing the final pipeline from its own inner runs: LOTO's dC_strat per held-out trial against B1's LOTO run (CI, Holm over the three, consistency when above 0 in at least 2 of 3) and NACT-Pilot's dC_strat (descriptive); sealed by default, `--unseal` once after the gate-3 runs. NACT-Pilot is now the external analysis's test: its label-free inputs (64 patients, `tables/external.csv` from MAMA-MIA's table) feed every runner and E1 under `--analysis external`, and only `h2_test --unseal` reads its labels. **B5 consistency check (2026-11-30, descriptive):** on the 349 study patients outside BreastDCEDL's training split, the authors' released ViT predictions reach AUC 0.52 (C_strat 0.56) and our retrained B5 0.59 (0.61) in inner validation; the difference (-0.07, CI -0.15 to +0.01) covers 0, so the retrained copy matches, and B5 stays as frozen. The released predictions do not reproduce the paper's figures (AUC 0.94 headline; 0.71 here on the same subgroup, 0.56 even on their model's training patients). **Novelty search (2026-11-30):** PubMed, Europe PMC preprints, arXiv and OpenAlex (609 records, `docs/novelty_search.py`) hold no model that learns pCR from kinetics across the 3D tumour margin as surface points, so the paper calls Method 4 new; the closest work is graph models of tumour and peritumoral regions for pCR, handcrafted margin kinetics (mostly for diagnosis) and point-cloud models of tumours in other cancers. **Gate 3 (2026-11-30):** code frozen (tag `gate3`) and the outer folds opened once. Primary test: success, the final pipeline (E1) reaches C_strat 0.659 against B1's 0.600, dC_strat +0.059 (95% CI +0.024 to +0.092), and H3 is supported (Method 4 over Method 2 by +0.047). But tumour size alone (B2, 0.658) matches it: final pipeline minus B2 +0.001 (CI -0.020 to +0.021); Method 4's kinetic channels add nothing beyond its surface geometry (S1 -0.002); and the trial-balanced C_strat gains only +0.006, with I-SPY1 below B1. **H2 (2026-12-01):** LOTO is consistent only on point estimates (dC_strat > 0 in 2 of 3 held-out trials, none significant; pooled +0.006, CI -0.028 to +0.040) and NACT-Pilot goes the other way (-0.101, CI -0.304 to +0.080; 11 pCR). Framing decided: an incremental-value study for Radiology: Artificial Intelligence, pending the supervisor (DECISIONS). **Manuscript (2026-12-01):** Breast Cancer Research, kept in `C:\BDCL\paper_BCR` and the private GitHub repository `HTanvir0011/cgmrnet-v2-paper`, apart from this code repository so it can go public without the manuscript (15 pages and a 4-page Additional file 1 after the supervisor's revision). Supplementary evidence from `reports/bcr_evidence.py` (`outputs/paper/evidence/`): size adds within every subtype; no model beats size in any trial or subtype or on size-matched pairs; under LOTO every image model loses in I-SPY1 and B7 transfers best (+0.032). The ablation study is a main-text table; a table compares published models (DECISIONS).

**Next steps:**

1. Done 2026-11-29: S6, downloaded into `runs/kaggle/gpu-m4-s6` (the laptop's connection was unstable on 2026-11-28: `kaggle kernels output` restarts broken downloads from zero), copied with the real IDs restored, and checked with `python -m cgmr.ablations --model M4 --reference A3`: all three settings within ±0.02 of the default. If the laptop copies of S6's geometry are ever wanted, download them into `outputs/geometry_s6/` (not `outputs/geometry/`, whose folders of the same names hold the 200-patient robustness sample).
2. Done 2026-11-27: the tables-only bundle is the private dataset `taksimulhasandip/cgmrnet-v2-tensors`; B5 and B6 ran from it with `kaggle/gpu_run.py` (built by `kaggle/build_gpu_kernel.py`); the crops are the output of `taksimulhasandip/cgmrnet-v2-features-crops`.
3. Week 4 done: B2, B3, B5, B6, B7 and B9; gate 1 complete and a go.
4. Done 2026-11-28: Method 4's ablations A1-A5 and S1-S4, copied from `runs/kaggle/gpu-m4-ablations`, restored (`python -m cgmr.build_bundle --restore <runs>`) and summarised (`python -m cgmr.ablations --model M4`); Method 4 stays as frozen. S7 and S6 done 2026-11-29 the same way (copied from `runs/kaggle/gpu-both-s7` and `runs/kaggle/gpu-m4-s6`).
5. Both was built on 2026-11-28 and ran with S7 (done 2026-11-29; with it, the final pipeline is E1 in every split). E1's external analysis exists since 2026-11-30 (`cgmr.ensemble --analysis external`); after G3, LOTO and the external analysis run all four candidates and E1's seven components (protocol 5.5). Its bundle was made with `python -m cgmr.build_bundle --bundle C:/BDCL/kaggle_bundle_v3_base --geometry C:/BDCL/outputs/geometry/mamamia-expert_default_close2`, then `python kaggle/extend_bundle.py --bundle C:/BDCL/kaggle_bundle_v3_base --out C:/BDCL/kaggle_bundle_v3 --geometry C:/BDCL/outputs/geometry/mamamia-auto_default_close2 --habitats C:/BDCL/outputs/geometry/mamamia-expert_default`.
6. Gate 3 done 2026-11-30: tag `gate3` (code 17184e42); `python -m cgmr.primary_test --unseal` and `python -m cgmr.secondary --unseal` ran once each (never again: `python -m cgmr.primary_test` alone repeats the choice and the sealed check); the outer-fold ablations, trial-leakage variants and the reading against B2 come from `reports/gate3_readings.py` (written after the freeze, outside `cgmr/`). The H2 runs, done 2026-12-01 (results in DECISIONS), were: B1 with `--analyses external`; under `--analysis loto` and `--analysis external`, E1's seven components (B3, B5, B6, B7, B9, Method 2, Method 4) and Both, then E1 (`cgmr.ensemble --analysis loto|external`), the Kaggle jobs from a bundle version that carries `tables/external.csv`; then `python -m cgmr.h2_test --analysis loto` and `--analysis external`, sealed first, then `--unseal` once each.

---

## 2. Where things are

| Item | Location | Notes |
|---|---|---|
| Code | `C:\BDCL\cgmrnet_v2` (git), mirrored to the private GitHub repo [HTanvir0011/cgmrnet-v2](https://github.com/HTanvir0011/cgmrnet-v2) (branch `main`) | README has the run order; this file is `docs/CGMRNet_v2_CONTEXT.md` |
| Data | `C:\BDCL\data` | `BreastDCEDL_metadata_min_crop.csv`, `v1_classification_df.csv`, `extracted/` (all three MinCrop archives, 23 GB) |
| Study outputs | `C:\BDCL\outputs` | `tables/` (cohort, folds), `runs/B1/` |
| Pilot outputs (code tests only, not study data) | `C:\BDCL\outputs_pilot` | I-SPY1 geometry (default, erode1, dilate1), robustness, radiomics (8 patients), crops |
| v1 code and results | `G:\.shortcut-targets-by-id\1i28B_JIy6U5QPpNBvnRtHSwxm4Ldza5H\CGMRNet` | Shared Drive folder: read-only |
| Full backup | `G:\.shortcut-targets-by-id\1tXSVIzM2wqjhqEmAO65MdBXb3NVOIc4x\CGMRNet_COMPLETE_BACKUP_20260923T122133Z` | 275 GB, read-only, patient-level files confidential |
| Published BreastDCEDL ViT weights | backup `02_Original_Dataset_Archives\BreastDCEDL_models.tar.gz`, extracted to `C:\BDCL\data\breastdcedl_models` | Hugging Face ViT-B/16 (fine-tuned from `facebook/vit-mae-base`), 224 × 224, 2 labels; may have seen our test patients; not rerun (the B5 check used the authors' released predictions instead) |
| BreastDCEDL authors' ViT predictions | `C:\BDCL\data\breastdcedl_predictions\BreastDCEDL_vit_pcr_predictions.csv` (from github.com/naomifridman/BreastDCEDL, downloaded 2026-11-30) | per-patient mean and min slice pCR probability for 1,452 patients; the published reference in the B5 consistency check |
| v1 supervisor report | `CGMRNet_Supervisor_Report_2026-10-10.pdf` (Telegram downloads) | v1's nested results; summarised in section 5 |

---

## 3. Machines and software

- **Laptop:** Windows 11, i7-12700H, 16 GB RAM, RTX 3050 4 GB (driver 555.97). The project venv `.venv` runs Python 3.14.6 with numpy 2.5.4, scipy 1.18.1, pandas 3.1.1, scikit-learn 1.9.1, scikit-image 0.26.0, nibabel 5.4.2, Open3D 0.20.0, PyMeshLab 2025.7.post1, PyTorch 2.15.0 (CPU build), MIRP 2.7.0 and Transformers 5.22.2 (`requirements-geom.txt` is the full freeze).
- **Laptop jobs:** B1–B3, B7, Method 2, QA, tests. Measured on MinCrop: geometry 10.6 s per patient; radiomics about 46 s per patient per worker; crops 1 s per patient.
- **Kaggle CPU sessions (from 2026-11-26):** geometry, crops, robustness settings, radiomics and S6's mesh settings from the attached MAMA-MIA copy (`kaggle/build_features_kernel.py` writes the kernel; `kaggle/features_run.py` runs it; one zip per step). No GPU quota used.
- **Kaggle (2 × T4, 16 GB each):** B5, B6 and Method 4 from the bundle (`cgmr.build_bundle`, `kaggle/cgmrnet_v2_gpu.ipynb`), on one account only (Kaggle forbids one person operating several).
- **Measured on Kaggle (2026-11-21, synthetic timing check, 1,450 patients, one T4 per job; Python 3.13, PyTorch 2.11):** about 30 s per epoch for B5, 5 s for B6 and 19 s for one Method 4 config. Projected with early stopping: B5 1.7–3.3 h, B6 0.6–1.1 h, Method 4 main grid 6–13 h, Method 4 ablations and LOTO/NACT-Pilot 34–68 h; about 50–100 single-T4 hours with reruns. A 2 × T4 session counts once against the quota (21 minutes cost 0.35 h), so that is about 25–50 quota hours, under two weeks of one account's 30 h/week. Actual (2026-11-28): the Method 4 main grid took 146.6 min on 2 × T4, run as two parts of outer splits, so each Method 4 ablation needs about 2.5 h.
- **Not available here:** PyRadiomics (no Windows wheels, no C compiler), hence MIRP; CUDA PyTorch on the laptop (CPU build installed).
- **MeshLab desktop:** inspecting flagged meshes and rendering figures.

---

## 4. Data facts that matter

1,450 patients have a pCR label and all three phases; the study cohort is the **1,427** with a MAMA-MIA case (I-SPY2 980, Duke 277, I-SPY1 170).

| Trial | Patients | pCR | Slice thickness, mm (median) | In-plane pixel, mm (median) | BreastDCEDL masks |
|---|---:|---:|---:|---:|---:|
| I-SPY2 | 982 | 316 | 2.0 | 0.7 | 982 |
| Duke | 296 | 63 | 2.0 | 0.7 | 0 |
| I-SPY1 | 172 | 49 | 2.3 | 0.8 | 172 |

- **Study images (from 2026-11-26)** are MAMA-MIA's own NIfTI volumes: pre = first phase, early = second, late = last; slice axis (the thickest) first; a 256 × 256 in-plane window around the tumour, as MinCrop; spacing from the NIfTI header, checked against the BreastDCEDL metadata.
- **Study masks** are MAMA-MIA's expert masks; automatic masks serve robustness, H6, S7 and the segmentation-quality table. The automatic masks come from MAMA-MIA's five nnU-Net fold models run out of fold (first post-contrast phase, no mirroring), cut to the expert window. MAMA-MIA's own "preliminary automatic segmentations" are not used: experts rated them and they agree with the expert masks at median Dice 0.90.
- **Topology:** 87.7% of expert masks are not genus 0, so the pre-declared 2 mm closing applies (folders `*_close2`); after it 72.7% are still not genus 0, because a 2 mm ball does not bridge gaps across 2–3 mm slices.
- **Mesh reproducibility:** the closed, automatic and robustness geometries rebuild bit for bit on another Kaggle machine; the unclosed expert geometry does not for about 1 in 6 patients (1–4 vertices; shape features ≤ 1.1%). Shape-excluded meshes after the second repair: key 427 (closed expert), 269 and 333 (unclosed), 1118 (automatic, closed).
- **Spacing:** header in-plane spacing matches BreastDCEDL within 2% in 97.5% of patients (rule ≥ 95%); the 36 outliers have non-square pixels. Duke's header slice spacing is half BreastDCEDL's `slice_thick`; mask volumes confirm the header.
- **Automatic masks:** median Dice 0.865 against the expert masks (I-SPY2 0.878, Duke 0.828, I-SPY1 0.828); 2 patients have an empty mask (keys 324 and 778) and sit out H6 and S7.
- **MAMA-MIA:** 1,506 cases (I-SPY1 171, I-SPY2 980, Duke 291, NACT-Pilot 64), CC BY-NC 4.0. We use the unofficial Kaggle copy `lethanhbinh2003/mama-mia-2025` (files named `.niigz`): images, expert masks, the clinical table and five nnU-Net fold models (`kfold_splits.csv`), but no automatic masks. Its pCR, HR and HER2 agree with ours for every matched patient. NACT-Pilot keys are 10000 + case number.
- **BreastDCEDL MinCrop** arrays are `(Z, 256, 256)` with identity affines and spongy enhancement masks (only 2 of 172 I-SPY1 masks are genus 0); Duke has none. They are used to build and test code only.
- **Menopause** is missing for every I-SPY1 patient, so it reveals the trial: never used.

---

## 5. v1 and the evidence that set the question

| v1 locked test set (n = 218) | v1 | Clinical logistic regression |
|---|---:|---:|
| AUC, all patients | 0.694 | 0.699 |
| Subtype-stratified AUC | 0.536 | 0.538 |

- **v1's own nested study** (supervisor report, 2026-10-10; 980 I-SPY patients, 3 × 3 folds): clinical regression mean fold AUC 0.689; MRI + clinical MIL 0.674; SimCLR-initialised fused MIL 0.578; MRI-only MIL 0.498. Segmentation Dice 0.737; SimCLR and the enhancement channels changed it by at most 0.004.
- **MAMA-MIA challenge, Task 2** ([arXiv 2603.01250](https://arxiv.org/abs/2603.01250)): image-only pCR models trained on these four collections reached AUC 0.46–0.57 (top three teams) at three unseen centres. There was no clinical baseline and no subtype analysis.
- **B1 here:** AUC 0.685 but C_strat 0.533. Nearly all clinical signal is subtype, so what imaging adds within a subtype is the open question.
- v1 explored all 1,450 patients, so internal CV and LOTO re-use explored data; NACT-Pilot is the only untouched cohort.

---

## 6. v2 design (summary of the protocol)

- **Primary endpoint — C_strat:** concordance over pCR / non-pCR pairs formed only within the same trial and receptor subtype (ties 0.5).
- **Primary test:** ΔC_strat of the final pipeline over B1 in pooled 5-fold nested CV (`cv_fold`, stratified by trial × subtype × pCR, seed 2026; 4 inner runs per outer fold; test = mean of inner runs). 95% CI from 2,000 bootstrap resamples within trial × subtype × pCR cells.
- **Outcomes:** success = lower CI bound above 0 (≥ 0.03 clinically meaningful); informative null = upper bound below 0.03; otherwise a benchmark.
- **Secondary:** LOTO (after gate 3), NACT-Pilot once, AUC, PR-AUC, calibration, decision curves (no F1-tuned thresholds), subgroups.
- **B1 bar (refit 2026-11-26 with the chemotherapy classes, 1,427 patients):** primary C_strat 0.600 [0.561–0.639], AUC 0.707 (I-SPY2 0.602, I-SPY1 0.657, Duke 0.537); LOTO 0.550 [0.509–0.587], AUC 0.683.
- **Models:** baselines B1–B7 (B4 dropped; B8 dropped in week 2); Method 1 = residual fusion `logit = g_clin + α · f_img`, α from 0, FiLM on HR/HER2, BCE + λ · within-stratum ranking loss; Method 2 = habitats + 3D shells (comparator); Method 4 = kinetic surface profiles (the claim). Method 3 and cross-attention are dropped.
- **Gates (inner CV only):** G1 end of week 4 (B3, B5, B6 or B7 beats B1 in ≥ 3 of 5 folds); G2 end of week 7 (Method 1 with Method 2 adds ≥ 0.02 in ≥ 3 of 5 folds); G3 start of week 12 (freeze, then LOTO and NACT-Pilot).
- **Target journal by outcome:** success with G2 → Medical Image Analysis (fallback CMIG); informative null → Radiology: Artificial Intelligence (fallback European Radiology).

---

## 7. 3D reconstruction module

### 7.1 What it adds, and what it does not

It gives spacing-correct meshes and millimetre distances, true 3D peritumoral shells, mesh QA, feature robustness (ICC), the candidate Method 4 representation, and figures. It is **not** novel to mesh masks, to use MeshLab or Open3D, or to compute standard shape features. Re-checked on 2026-11-30 (`docs/novelty_search.py`: PubMed, Europe PMC preprints, arXiv, and OpenAlex in place of Google Scholar; 609 records): no published model learns pCR from kinetics across the tumour margin as surface points, so Method 4 is claimed as new (DECISIONS). Rerun the script before submission.

### 7.2 Pipeline as built (`cgmr/geometry.py`, `cgmr/build_geometry.py`)

1. Keep the largest face-connected component (flag a second ≥ 10%); fill enclosed cavities (the outer margin is the surface of interest).
2. Pad by 2 voxels; scikit-image marching cubes at level 0.5 with the header spacing; coordinates in `(z, y, x)` mm.
3. PyMeshLab: repair non-manifold edges and vertices, close holes, isotropic remeshing to 1.0 mm, Taubin smoothing (λ 0.5, μ −0.53, 10 steps). A mesh that then fails the edge- or vertex-manifold check is repaired once more (no remeshing); if it is still not watertight and edge-manifold it loses its shape row (`excluded_shape`) but keeps its surface and voxel inputs.
4. Curvature: own NumPy quadric fit over vertices within 5 mm. One-ring discrete estimators failed the sphere test at 1 mm edges, and MeshLab's scale-dependent quadric filter crashed on real meshes.
5. QA per protocol section 7 (sphere test, spacing, crop truncation, watertight and edge-manifold, volume agreement, topology, second component). Pre-declared contingency: if most MAMA-MIA expert masks are not genus 0, B7 and Method 4 use a 2 mm closing. **It applies:** 87.7% of expert masks are not genus 0 (72.7% after closing), so B7 and Method 4 read `geometry/mamamia-expert_default_close2`.
6. Outputs per setting: `mesh_qa.csv`, `shape_features.csv` (20 features), `shells.csv`, `surface_profiles/<key>.npz`, `habitat_inputs/<key>.npz`, `meshes/<pid>.ply`.

### 7.3 Method 4 inputs and model

2,048 Poisson-disk points per tumour; 31 channels per point: wash-in, washout and SER at −4, −2, 0, +2, +4, +6, +8 mm along the normal (21), 2 inward-validity flags, shape index, curvedness, normal (3), centroid-relative position (3). DGCNN (k = 16; EdgeConv 64-64-128; first graph from positions, later ones dynamic; LayerNorm), FiLM, gated attention. Training: 1,024 points, random rotation or reflection applied to positions and normals together, 0.2 mm jitter; inference averages 8 fixed views.

### 7.4 Robustness and B7

200 of the 1,427, each trial in proportion to its size (137 I-SPY2, 39 Duke, 24 I-SPY1; seed 2026). Settings varied one at a time: automatic instead of expert mask, mask edge ±1 voxel (`erode1`, `dilate1`), smoothing 0 or 30 (`smooth0`, `smooth30`), remesh 0.7 or 1.5 mm (`remesh07`, `remesh15`). A shape feature enters B7 only if ICC(3,1) ≥ 0.75 under every setting (size features on a log scale). On the spongy pilot masks, 8 of 20 features passed ±1 voxel. **MAMA-MIA result (closed geometry):** 10 of 20 pass every setting: `area_mm2`, `least_axis_mm`, `major_axis_mm`, `max_diameter_mm`, `minor_axis_mm`, `shape_index_mean`, `shape_index_p10`, `shape_index_sd`, `surface_to_volume`, `volume_mm3` (`outputs/robustness/mamamia-expert_default_close2/stable_features.json`). The automatic mask is the binding setting; curvedness fails it (ICC about 0.3).

---

## 8. Code map

| Module | Does | Runs on |
|---|---|---|
| `common.py` | paths (laptop and Kaggle), seeding, run locking with code and protocol hashes | both |
| `metrics.py` | tie-aware AUC, AP, C_strat, stratified bootstrap | both |
| `data.py` | cohort, folds, split plans (the external plan tests NACT-Pilot), robustness sample; `load_tables(external=True)` appends NACT-Pilot's label-free inputs | both |
| `mamamia.py` | MAMA-MIA case IDs, chemotherapy classes, label cross-check, NACT-Pilot's label-free inputs (`tables/external.csv`), `load_case` (phases, window, header spacing) | both |
| `sources.py` | which patients a builder processes (study cohort or Kaggle case table) and where it reads them | both |
| `mincrop.py` | MinCrop reader and file index (code tests) | laptop |
| `geometry.py`, `build_geometry.py` | meshes, QA, shape, kinetics, surface profiles, shells; settings incl. `erode1`, `dilate1`, `iso1mm` (1 mm resampling before meshing); the reference normalisation of kinetic inputs | Kaggle CPU |
| `b1_clinical.py` | B1, and the clinical model reused by B2, B3, B7 and Method 1 | both |
| `baselines.py` | B2 (log size), B3 (LASSO on radiomics), B7 (stable shape) | laptop |
| `robustness.py` | ICC(3,1) over the 200-patient sample and B7's stable feature list | laptop |
| `qa.py` | the pre-declared QA rules on a geometry folder (spacing check, topology contingency, errors, second repairs, shape exclusions, truncation) | laptop |
| `merge_geometry.py` | merges a patch run of the geometry builder into a full run; stops unless the control patients are reproduced (`--accept-gaps` records the gaps instead) | laptop |
| `build_quality.py` | automatic vs expert masks: Dice, HD95, ASSD per trial | Kaggle CPU |
| `build_radiomics.py` | MIRP IBSI radiomics: 6 images × tumour and 0–5 mm shell, 1 mm isotropic | Kaggle CPU |
| `build_crops.py` | B5 slices (3 × RGB 224²) and B6 cubes (64 mm at 1 mm) | Kaggle CPU |
| `fusion.py` | Method 1 frame, shared training loop, nested CV, command line, ablation switches (`--variant`: A1–A5, H2–H6, S1–S7, and 7.5's ISO and REF) | both |
| `method2.py`, `method4.py` | Methods 2 and 4 | laptop, Kaggle |
| `both.py` | Both (5.5): Method 2's and Method 4's encoders trained together, each on its own main run's inputs (`--habitat-geometry` for Method 2's), embeddings concatenated | Kaggle |
| `b5_vit.py`, `b6_resnet3d.py` | B5 (retrained BreastDCEDL ViT-B/16) and B6 (3D ResNet-10), image only | Kaggle |
| `gates.py` | gates 1 and 2 from inner-validation predictions | laptop |
| `ensemble.py` | E1, the stacked ensemble over B1 (amendment v1.1), under `--analysis primary`, `loto` or `external` | laptop |
| `ablations.py` | inner-validation summary of a model's ablations against its main run and B1 (descriptive) | laptop |
| `primary_test.py` | the final-pipeline choice (5.5) from inner predictions, a sealed check of the chosen outer files, and with `--unseal` the primary test (section 4) at gate 3 | laptop |
| `trial_leakage.py` | the trial-leakage test (7.5): the trial predicted from B7's shape features, the kinetic maps and Method 4's embeddings; `--name` keeps the sensitivity analyses' reruns apart, `--kinetic-reference` normalises the maps | laptop |
| `build_reference.py` | per-patient quartiles of the kinetic maps over non-tumour tissue (SER's also over enhancing tissue), the reference for the normalised maps (7.5) | Kaggle CPU |
| `secondary.py` | the secondary analyses (sections 1 and 4): every model against B1, H3, trial-balanced C_strat, AUC (DeLong) and PR-AUC, AUC per subtype, calibration, decision curves, subgroups, run-to-run SD; a sealed check by default, the tables with `--unseal` at gate 3 | laptop |
| `b5_published.py` | the B5 consistency check: the authors' released BreastDCEDL ViT predictions against B5's inner-validation predictions on the patients outside BreastDCEDL's training split (descriptive) | laptop |
| `h2_test.py` | H2 (section 4): LOTO's dC_strat per held-out trial (CI, Holm, consistency in at least 2 of 3) and NACT-Pilot's descriptive dC_strat, each choosing the final pipeline from its own inner runs; a sealed check by default, `--unseal` once after the gate-3 runs | laptop |
| `build_bundle.py`, `kaggle/` | Kaggle input bundle (keys, derived tensors, code, protocol; NACT-Pilot's inputs under pseudonyms, without labels) and the restore of real IDs in runs made from it (`--restore`), GPU notebook, the CPU feature kernel (`build_features_kernel.py`, `features_run.py`), the automatic-mask kernel (`build_nnunet_kernel.py`, `nnunet_run.py`), the GPU kernel for B5 and B6, Method 4 or Both (`build_gpu_kernel.py --jobs b5b6|m4|m4abl|m4s6|both|leak`, `gpu_run.py`: job i on GPU i mod n, and a geometry missing from the bundle comes from an attached feature kernel's output), and the bundle extensions (`extend_bundle.py`: adds `geometry_inputs/` and, with `--habitats`, Method 2's habitat inputs, with `--reference` the kinetic reference table; it keeps the bundle's code) | laptop → Kaggle |

Every run writes `config.json` (code and protocol hashes), `inner_predictions.csv` (with B1's paired prediction), `selection.json` and `predictions.csv`. Outer-fold predictions stay unsummarised until gate 3.

---

## 9. Plan (weeks start Monday 2026-11-09)

| Weeks | Dates | Work | State |
|---|---|---|---|
| 1–3 | 9–29 Nov | MAMA-MIA, B1 with chemotherapy, geometry and QA for all patients, robustness, radiomics, crops, protocol freeze | MAMA-MIA imported, B1 refit; features built on Kaggle, QA done, B7 list fixed; B8 dropped; protocol v1.0 frozen 27 Nov |
| 4 | 30 Nov–6 Dec | Baselines B2–B7 → gate 1 | All done, B5 and B6 on Kaggle (27 Nov); gate 1 complete, go |
| 5–7 | 7–27 Dec | Method 1 with Method 2, A1–A5 → gate 2 | done 27 Nov: gate 2 go at the threshold; A1–A5 run |
| 8–10 | 28 Dec–17 Jan | Methods 2 and 4 in full, H and S ablations, representation choice | H ablations done 27 Nov; Method 4 main run done 28 Nov (inner C_strat 0.660); Method 4's ablations and S6 geometry done 28 Nov; S7, Both and S6 done 29 Nov: the representation choice gives E1 in every split, and S6 passes its ±0.02 check |
| 11 | 18–24 Jan | Robustness, trial-leakage test, figures | leakage test run 29 Nov, all three inputs above 0.65; both sensitivity analyses done 29 Nov: the trial signal stays, inner C_strat moves by less than 0.01 |
| 12 | 25–31 Jan | Gate 3 freeze; LOTO; NACT-Pilot once | primary-test and secondary-analyses scripts written 29 Nov, their sealed checks pass; LOTO's and NACT-Pilot's tests and E1's external analysis written 30 Nov (they run after the gate-3 runs); B5 consistency check and novelty search done 30 Nov; gate 3 done 30 Nov (primary test a success, matched by tumour size alone); LOTO and NACT-Pilot done 1 Dec (the gain does not transfer); figures and tables done 1 Dec (`outputs/paper/`); manuscript for Breast Cancer Research drafted 1 Dec (14 pages, outside the repo in `C:\BDCL\paper_BCR`; open items in DECISIONS) |
| 13–14 | 1–14 Feb | Writing, TRIPOD+AI and CLAIM, release | — |

---

## 10. Experiment register

| ID | What | Question |
|---|---|---|
| B1 | Clinical logistic regression (age, race, HR, HER2, HR × HER2, chemotherapy classes) | The bar |
| B2 | B1 + log volume and log longest diameter | Is imaging only measuring size? |
| B3 | LASSO on B1 inputs + MIRP radiomics | Standard non-deep comparator |
| B4 | Dropped (v1 re-run) | — |
| B5 | BreastDCEDL ViT-B/16, retrained, 3 largest slices | Published method on the same data |
| B6 | 3D ResNet-10 on a 64 mm cube | Why not plain 3D? |
| B7 | B1 + ICC-stable shape and curvature | Does shape alone add value? |
| B8 | Dropped (2026-11-21): no public challenge pCR code can run here within two days; the challenge's external results are cited | — |
| A1–A5 | Method 1 ablations: concatenation, no FiLM, λ = 0, image only, g_clin not frozen | Which parts of Method 1 matter |
| H2–H6 | Method 2: habitats only, shells only, both, k = 2 and 4, automatic masks | Which voxel regions carry signal |
| S1–S7 | Method 4: geometry only, d = 0 only, inner rim, outer band, full, three mesh settings, automatic masks | Where on the margin the signal sits |

---

## 11. Rules for anyone working on this (human or AI)

1. The protocol decides. It is frozen (v1.1, 2026-11-27, tags `protocol-v1.0` and `protocol-v1.1`; every run checks `protocol/PROTOCOL.sha256`). Changes go only to its deviation log with date and reason, and each is frozen again with the same stamp command (`cgmr.common.protocol_sha256`, LF line endings).
2. Decisions use inner-CV results only. Outer-fold results stay sealed until gate 3; NACT-Pilot is opened once.
3. Never print or read accuracy numbers from pilot runs on BreastDCEDL masks; they are code tests.
4. Fit anything learned from data on the training part only (scalers, k-means, the clinical model, thresholds).
5. Arrays have the slice axis first and spacing from the NIfTI header (MinCrop tests: `(slice_thick, xy_spacing, xy_spacing)`); all geometry is in millimetres.
6. Never use menopause or a missing-value flag.
7. Same folds, seeds and endpoint for every model; one change per experiment; report every pre-declared result.
8. Patient-level files stay on the laptop. Kaggle feature kernels get only keys, trials and MAMA-MIA case IDs; labels and clinical values go up only in the private bundle, after the licence check. One Kaggle account only.
9. Treat the v1 Drive folder and the backup as read-only.
10. Commit and push only when the project owner asks.

---

## 12. Risks

| Risk | Early sign | Response |
|---|---|---|
| The unofficial MAMA-MIA copy differs from Synapse | Check before submission | Labels already agree; re-run the feature build from the Synapse release if files differ |
| Imaging adds nothing within subtype | Gate 1 or 2 fails | The informative null is pre-declared and publishable |
| Geometry or kinetics encode the trial | Trial predictable from features (AUC > 0.65) | Pre-declared 1 mm resampling and reference-normalised sensitivity analyses. **Happened (29 Nov):** AUC 0.70 (shape), 0.90 (kinetic maps), 0.90 (Method 4); both analyses run 29 Nov and the signal stays (0.72 for 1 mm shapes; 0.89 and 0.87 for normalised maps and Method 4 on them), while inner C_strat moves by less than 0.01. Read LOTO and NACT-Pilot with this in mind |
| Spongy or fragmented expert masks | Most not genus 0 | Pre-declared 2 mm closing for B7 and Method 4 |
| No automatic masks in time | Synapse still closed and nnU-Net inference not run | Mask-source robustness, H6 and S7 reported as not done (deviation log) |
| Kaggle GPU quota or session limits | Runs exceed 12 h sessions | B5 and B6 side by side on the two T4s; Method 4 in its own session |
| Margin point clouds for pCR already published | Literature re-check | Reframe as the first within-subtype, multi-trial test. **Checked 30 Nov:** none among 609 records, so Method 4 is claimed as new |

---

## 13. Open questions

- What exactly did the professor's rejection say, and do they accept the informative-null outcome as a paper?
- Do the BreastDCEDL, MAMA-MIA and TCIA licences allow labels and derived tensors in a private Kaggle dataset? **Checked 2026-11-27: yes, if it stays private and non-commercial, names CC BY-NC 4.0 and the six sources, and nothing is done to re-identify patients (`DECISIONS.md`, licence check). The owner decides on the upload.**
- Answered 2026-11-26: 277 of our 296 Duke patients are MAMA-MIA cases; MAMA-MIA lists agents for all 980 I-SPY2 patients; MinCrop alignment no longer matters (MAMA-MIA's own images are used).

---

## 14. References

- Fridman et al. BreastDCEDL. arXiv:2506.12190.
- Garrucho et al. MAMA-MIA. Scientific Data 12, 453 (2025); data https://doi.org/10.7303/syn60868042.
- The MAMA-MIA Challenge (MICCAI 2025). arXiv:2603.01250.
- Zwanenburg et al. 2020, IBSI, Radiology; MIRP (IBSI-compliant radiomics in Python).
- Dosovitskiy et al. 2021, ViT; Wang et al. 2019, DGCNN; He et al. 2016, ResNet.
- Lorensen and Cline 1987, marching cubes; Taubin 1995; Cignoni et al. 2008, MeshLab; Zhou et al. 2018, Open3D.
- Koenderink and van Doorn 1992, shape index and curvedness; Koo and Li 2016, ICC.
- Perez et al. 2018, FiLM; Ilse et al. 2018, attention MIL; Bachlechner et al. 2021, ReZero.
- Collins et al. 2024, TRIPOD+AI; Tejani et al. 2024, CLAIM.
