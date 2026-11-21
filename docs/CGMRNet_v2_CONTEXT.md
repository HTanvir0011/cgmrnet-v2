# CGMRNet v2 — project context

Last updated: 2026-11-21. Start here. Authority runs `protocol/PROTOCOL.md` (the study protocol) > `protocol/DECISIONS.md` (why each choice was made) > this file > `protocol/supplemental_context_kaggle_workflow.md`. The shared plan doc for supervisors is [CGMRNet v2 Experiment Plan](https://claude.ai/artifact/9G4PJEdzByLW4FGscVU4gs).

---

## 1. Where the project stands

**Direction (fixed 2026-11-09):** one question — does pretreatment DCE-MRI rank pCR within a trial and receptor subtype better than the clinical model? — and one candidate claim: kinetics across the 3D tumour margin (Method 4) carry that signal. v1's segmentation, SimCLR, DINOv2, distillation, few-shot and explainability work is out of scope.

| State | Items |
|---|---|
| Done | Cohort (1,450) and folds; B1; geometry pipeline and its I-SPY1 pilot; extraction of every MinCrop archive; final direction, protocol draft, decision log, plan doc |
| Code written, tested (32 tests) and smoke-run on the I-SPY1 pilot | Method 1 frame, Method 2, Method 4; baselines B2, B3, B5, B6, B7; the B7 stability filter; radiomics; crops; gates; Kaggle bundle and notebook |
| Waiting | MAMA-MIA masks and clinical table (Synapse: the critical path); licence check before any Kaggle upload; the professor's rejection comments; protocol freeze (end of week 3); every real run |

Smoke runs use BreastDCEDL masks and are code tests only: nobody has read an accuracy number from an image model.

**Next steps:**

1. Register on Synapse; download MAMA-MIA masks and the clinical table (chemotherapy agents).
2. Check that MAMA-MIA masks line up with MinCrop; refit B1 with the chemotherapy classes.
3. B8 is decided: dropped on 2026-11-21 (no public challenge code can run here within two days; see `protocol/DECISIONS.md`).
4. End of week 3: freeze the protocol, hash it, commit it.
5. Week 4: baselines on the real data, then gate 1.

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
| Published BreastDCEDL ViT weights | backup `02_Original_Dataset_Archives\BreastDCEDL_models.tar.gz` | Hugging Face ViT-B/16, 224 × 224, 2 labels; may have seen our test patients, so used only to check the retrained B5 |
| v1 supervisor report | `CGMRNet_Supervisor_Report_2026-10-10.pdf` (Telegram downloads) | v1's nested results; summarised in section 5 |

---

## 3. Machines and software

- **Laptop:** Windows 11, i7-12700H, 16 GB RAM, RTX 3050 4 GB (driver 555.97). The project venv `.venv` runs Python 3.14.6 with numpy 2.5.4, scipy 1.18.1, pandas 3.1.1, scikit-learn 1.9.1, scikit-image 0.26.0, nibabel 5.4.2, Open3D 0.20.0, PyMeshLab 2025.7.post1, PyTorch 2.15.0 (CPU build), MIRP 2.7.0 and Transformers 5.22.2 (`requirements-geom.txt` is the full freeze).
- **Laptop jobs:** extraction, geometry, crops, radiomics, B1–B3, B7, Method 2, tests. Measured: geometry 10.6 s per patient; radiomics about 46 s per patient per worker (about 5 hours for 1,450 with 8 workers); crops 1 s per patient.
- **Kaggle (2 × T4, 16 GB each):** B5, B6 and Method 4 from the bundle (`cgmr.build_bundle`, `kaggle/cgmrnet_v2_gpu.ipynb`), on one account only (Kaggle forbids one person operating several).
- **Measured on Kaggle (2026-11-21, synthetic timing check, 1,450 patients, one T4 per job; Python 3.13, PyTorch 2.11):** about 30 s per epoch for B5, 5 s for B6 and 19 s for one Method 4 config. Projected with early stopping: B5 1.7–3.3 h, B6 0.6–1.1 h, Method 4 main grid 6–13 h, Method 4 ablations and LOTO/NACT-Pilot 34–68 h; about 50–100 single-T4 hours with reruns. A 2 × T4 session counts once against the quota (21 minutes cost 0.35 h), so that is about 25–50 quota hours, under two weeks of one account's 30 h/week. Risk: the Method 4 main grid runs in one process and could pass a 12 h session at the top of the range.
- **Not available here:** PyRadiomics (no Windows wheels, no C compiler), hence MIRP; CUDA PyTorch on the laptop (CPU build installed).
- **MeshLab desktop:** inspecting flagged meshes and rendering figures.

---

## 4. Data facts that matter

1,450 patients are eligible (pCR label and all three phases).

| Trial | Patients | pCR | Slice thickness, mm (median) | In-plane pixel, mm (median) | BreastDCEDL masks |
|---|---:|---:|---:|---:|---:|
| I-SPY2 | 982 | 316 | 2.0 | 0.7 | 982 |
| Duke | 296 | 63 | 2.0 | 0.7 | 0 |
| I-SPY1 | 172 | 49 | 2.3 | 0.8 | 172 |

- **Arrays** are `(Z, 256, 256)` with identity affines; spacing is `(slice_thick, xy_spacing, xy_spacing)` from the metadata. Checked on I-SPY1: voxel volume / `tum_vol` has median 1.000, 98% within 15%.
- **BreastDCEDL masks are spongy enhancement masks:** only 2 of 172 I-SPY1 masks are genus 0 (median Euler characteristic −185). They are used to build and test code only; the study uses MAMA-MIA masks (automatic for the pipeline, expert for checks).
- **Duke has no BreastDCEDL masks**, so every mask-based model waits for MAMA-MIA.
- **MinCrop also crops in z** and truncates some tumours; masks touching a crop face are flagged.
- **MAMA-MIA:** 1,506 cases (I-SPY1 171, I-SPY2 980, Duke 291, NACT-Pilot 64) with expert and automatic masks, chemotherapy agents and pCR; Synapse, CC-BY-NC.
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
- **B1 bar:** primary C_strat 0.533 [0.495–0.571], AUC 0.685; LOTO 0.550 [0.515–0.587] (held-out I-SPY2 0.549, I-SPY1 0.653, Duke 0.531). It will be refit once MAMA-MIA's chemotherapy classes arrive.
- **Models:** baselines B1–B7 (B4 dropped; B8 dropped in week 2); Method 1 = residual fusion `logit = g_clin + α · f_img`, α from 0, FiLM on HR/HER2, BCE + λ · within-stratum ranking loss; Method 2 = habitats + 3D shells (comparator); Method 4 = kinetic surface profiles (the claim). Method 3 and cross-attention are dropped.
- **Gates (inner CV only):** G1 end of week 4 (B3, B5, B6 or B7 beats B1 in ≥ 3 of 5 folds); G2 end of week 7 (Method 1 with Method 2 adds ≥ 0.02 in ≥ 3 of 5 folds); G3 start of week 12 (freeze, then LOTO and NACT-Pilot).
- **Target journal by outcome:** success with G2 → Medical Image Analysis (fallback CMIG); informative null → Radiology: Artificial Intelligence (fallback European Radiology).

---

## 7. 3D reconstruction module

### 7.1 What it adds, and what it does not

It gives spacing-correct meshes and millimetre distances, true 3D peritumoral shells, mesh QA, feature robustness (ICC), the candidate Method 4 representation, and figures. It is **not** novel to mesh masks, to use MeshLab or Open3D, or to compute standard shape features. Re-check PubMed, Google Scholar and arXiv for margin point-cloud models before claiming Method 4 is new.

### 7.2 Pipeline as built (`cgmr/geometry.py`, `cgmr/build_geometry.py`)

1. Keep the largest face-connected component (flag a second ≥ 10%); fill enclosed cavities (the outer margin is the surface of interest).
2. Pad by 2 voxels; scikit-image marching cubes at level 0.5 with the metadata spacing; coordinates in `(z, y, x)` mm.
3. PyMeshLab: repair non-manifold edges and vertices, close holes, isotropic remeshing to 1.0 mm, Taubin smoothing (λ 0.5, μ −0.53, 10 steps).
4. Curvature: own NumPy quadric fit over vertices within 5 mm. One-ring discrete estimators failed the sphere test at 1 mm edges, and MeshLab's scale-dependent quadric filter crashed on real meshes.
5. QA per protocol section 7 (sphere test, spacing, crop truncation, watertight and edge-manifold, volume agreement, topology, second component). Pre-declared contingency: if most MAMA-MIA automatic masks are not genus 0, B7 and Method 4 use a 2 mm closing.
6. Outputs per setting: `mesh_qa.csv`, `shape_features.csv` (20 features), `shells.csv`, `surface_profiles/<key>.npz`, `habitat_inputs/<key>.npz`, `meshes/<pid>.ply`.

### 7.3 Method 4 inputs and model

2,048 Poisson-disk points per tumour; 31 channels per point: wash-in, washout and SER at −4, −2, 0, +2, +4, +6, +8 mm along the normal (21), 2 inward-validity flags, shape index, curvedness, normal (3), centroid-relative position (3). DGCNN (k = 16; EdgeConv 64-64-128; first graph from positions, later ones dynamic; LayerNorm), FiLM, gated attention. Training: 1,024 points, random rotation or reflection applied to positions and normals together, 0.2 mm jitter; inference averages 8 fixed views.

### 7.4 Robustness and B7

200 patients, each trial in proportion to its size (135 I-SPY2, 41 Duke, 24 I-SPY1; seed 2026). Settings varied one at a time: expert vs automatic mask, mask edge ±1 voxel (`erode1`, `dilate1`), smoothing 0 or 30 (`smooth0`, `smooth30`), remesh 0.7 or 1.5 mm (`remesh07`, `remesh15`). A shape feature enters B7 only if ICC(3,1) ≥ 0.75 under every setting (size features on a log scale). On the spongy pilot masks, 8 of 20 features passed ±1 voxel; the real list comes from MAMA-MIA masks.

---

## 8. Code map

| Module | Does | Runs on |
|---|---|---|
| `common.py` | paths (laptop and Kaggle), seeding, run locking with code and protocol hashes | both |
| `metrics.py` | tie-aware AUC, AP, C_strat, stratified bootstrap | both |
| `data.py` | cohort, folds, split plans, robustness sample | both |
| `mincrop.py` | MinCrop reader and file index | laptop |
| `geometry.py`, `build_geometry.py` | meshes, QA, shape, kinetics, surface profiles, shells; settings incl. `erode1`, `dilate1` | laptop |
| `b1_clinical.py` | B1, and the clinical model reused by B2, B3, B7 and Method 1 | both |
| `baselines.py` | B2 (log size), B3 (LASSO on radiomics), B7 (stable shape) | laptop |
| `robustness.py` | ICC(3,1) and B7's stable feature list | laptop |
| `build_radiomics.py` | MIRP IBSI radiomics: 6 images × tumour and 0–5 mm shell, 1 mm isotropic | laptop |
| `build_crops.py` | B5 slices (3 × RGB 224²) and B6 cubes (64 mm at 1 mm) | laptop |
| `fusion.py` | Method 1 frame, shared training loop, nested CV, command line, ablation switches (`--variant`: A1–A5, H2–H6, S1–S7) | both |
| `method2.py`, `method4.py` | Methods 2 and 4 | laptop, Kaggle |
| `b5_vit.py`, `b6_resnet3d.py` | B5 (retrained BreastDCEDL ViT-B/16) and B6 (3D ResNet-10), image only | Kaggle |
| `gates.py` | gates 1 and 2 from inner-validation predictions | laptop |
| `build_bundle.py`, `kaggle/` | Kaggle input bundle (keys, derived tensors, code, protocol) and notebook | laptop → Kaggle |

Every run writes `config.json` (code and protocol hashes), `inner_predictions.csv` (with B1's paired prediction), `selection.json` and `predictions.csv`. Outer-fold predictions stay unsummarised until gate 3.

---

## 9. Plan (weeks start Monday 2026-11-09)

| Weeks | Dates | Work | State |
|---|---|---|---|
| 1–3 | 9–29 Nov | MAMA-MIA, mask alignment, B1 with chemotherapy, geometry and QA for all patients, robustness, radiomics, crops, protocol freeze | code ready; B8 decided (dropped); waiting on MAMA-MIA |
| 4 | 30 Nov–6 Dec | Baselines B2–B7 → gate 1 | code ready |
| 5–7 | 7–27 Dec | Method 1 with Method 2, A1–A5 → gate 2 | code ready (ablations via `--variant`) |
| 8–10 | 28 Dec–17 Jan | Methods 2 and 4 in full, H and S ablations, representation choice | Method 4 ready |
| 11 | 18–24 Jan | Robustness, trial-leakage test, figures | to build |
| 12 | 25–31 Jan | Gate 3 freeze; LOTO; NACT-Pilot once | — |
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
| H2–H6 | Method 2: habitats only, shells only, both, k = 2 and 4, expert masks | Which voxel regions carry signal |
| S1–S7 | Method 4: geometry only, d = 0 only, inner rim, outer band, full, three mesh settings, expert masks | Where on the margin the signal sits |

---

## 11. Rules for anyone working on this (human or AI)

1. The protocol decides. After the freeze, changes go only to its deviation log with date and reason.
2. Decisions use inner-CV results only. Outer-fold results stay sealed until gate 3; NACT-Pilot is opened once.
3. Never print or read accuracy numbers from pilot runs on BreastDCEDL masks; they are code tests.
4. Fit anything learned from data on the training part only (scalers, k-means, the clinical model, thresholds).
5. Spacing is `(slice_thick, xy_spacing, xy_spacing)` for `(Z, H, W)` arrays; all geometry is in millimetres.
6. Never use menopause or a missing-value flag.
7. Same folds, seeds and endpoint for every model; one change per experiment; report every pre-declared result.
8. Patient-level files stay on the laptop. Kaggle gets only derived tensors with pseudonymous keys, in a private dataset, after the licence check.
9. Treat the v1 Drive folder and the backup as read-only.
10. Commit and push only when the project owner asks.

---

## 12. Risks

| Risk | Early sign | Response |
|---|---|---|
| MAMA-MIA access is slow | No Synapse approval in week 1 | Every imaging step waits; the code is ready, so the delay moves the plan, not the design |
| Imaging adds nothing within subtype | Gate 1 or 2 fails | The informative null is pre-declared and publishable |
| Geometry or kinetics encode the trial | Trial predictable from features (AUC > 0.65) | Pre-declared 1 mm resampling and reference-normalised sensitivity analyses |
| MAMA-MIA masks do not align with MinCrop | Shift check fails | Use MAMA-MIA's own images |
| Spongy or fragmented automatic masks | Most not genus 0 | Pre-declared 2 mm closing for B7 and Method 4 |
| Kaggle GPU quota or session limits | Runs exceed 12 h sessions | B5 and B6 side by side on the two T4s; Method 4 in its own session |
| Margin point clouds for pCR already published | Literature re-check | Reframe as the first within-subtype, multi-trial test |

---

## 13. Open questions

- What exactly did the professor's rejection say, and do they accept the informative-null outcome as a paper?
- How many of our 296 Duke patients are among MAMA-MIA's 291 Duke cases?
- Do MAMA-MIA masks line up with MinCrop by a pure shift?
- Does MAMA-MIA's clinical table list chemotherapy agents for every I-SPY2 patient?
- Do the BreastDCEDL, MAMA-MIA and TCIA licences allow derived tensors in a private Kaggle dataset?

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
