# CGMRNet v2 — study protocol

**Status:** v1.1, frozen 2026-11-27. v1.0 was frozen earlier that day at the end of Phase 1, before any image model was trained (written 2026-11-08, direction fixed 2026-11-09); v1.1 adds B9 and E1 at the supervisor's request, also before any model result (section 12). Its SHA-256 (of the file with LF line endings, as committed) is in `protocol/PROTOCOL.sha256`, and every run stops if the file no longer matches it. Changes are made only as amendments listed in the deviation log (section 12), with date and reason, and each one is frozen again.

**Authority:** this file overrides `protocol/DECISIONS.md`, which overrides `docs/CGMRNet_v2_CONTEXT.md`, which overrides the supplemental Kaggle context file. The shared plan doc summarises this protocol for supervisors.

**Transparency:** while drafting, clinical-only logistic regression results were computed on all three trials to set the bar, and refit on 2026-11-26 with the chemotherapy classes on the 1,427-patient cohort (primary C_strat 0.600 [0.561–0.639], AUC 0.707; LOTO 0.550 [0.509–0.587]). No imaging-model result exists yet. Before freezing, the feature QA (section 7.3), B7's stable list (section 7.4) and the segmentation-quality table (section 7.6) were computed on 2026-11-27; none of them uses pCR labels.

**Direction (fixed 2026-11-09):** one question — does pretreatment DCE-MRI rank pCR within a trial and receptor subtype better than the clinical model? — and one candidate claim: kinetics across the 3D tumour margin (Method 4) carry that signal. Method 1 is the frame that keeps the comparison fair and Method 2 is the voxel-level comparator; neither is a claimed contribution. v1's segmentation, SimCLR, DINOv2, distillation, few-shot and explainability work is out of scope (`DECISIONS.md`).

---

## 1. Question and hypotheses

- **H1 (primary):** pretreatment DCE-MRI improves pCR discrimination over a clinical model among patients of the same trial and receptor subtype. The clinical model uses age, race, receptor status and chemotherapy regimen.
- **H2 (key secondary):** the gain carries over to an unseen trial (leave-one-trial-out, LOTO) and to an external cohort (NACT-Pilot).
- **H3 (secondary):** a 3D margin representation (Method 4) adds more than voxel habitats and shells (Method 2).
- **Exploratory:** tumour shape alone (B7).

**Why this question:** no image model has yet beaten the clinical one for pCR on these collections.

- **v1** (supervisor report, 2026-10-10; 980 I-SPY patients, 3 × 3 nested CV): clinical logistic regression mean fold AUC 0.689; MRI + clinical MIL 0.674; SimCLR-initialised fused MIL 0.578; MRI-only MIL 0.498.
- **MAMA-MIA challenge, Task 2** (arXiv 2603.01250): image-only models trained on these four collections reached AUC 0.46–0.57 (top three teams) at three unseen European centres. The organisers ran no clinical baseline and no subtype analysis.
- **B1 here:** on the 1,427 patients, pooled AUC 0.707 but C_strat 0.600 (0.533 before the chemotherapy classes were added). Most clinical signal is subtype and, in I-SPY2, treatment arm, so what imaging adds within a subtype is the open question.

---

## 2. Data

| Trial | Eligible | pCR | HR+/HER2− (pCR) | HER2+ (pCR) | Triple-negative (pCR) | Subtype unknown (pCR) |
|---|---:|---:|---:|---:|---:|---:|
| I-SPY2 | 980 | 316 | 381 (64) | 241 (111) | 358 (141) | 0 |
| Duke | 277 | 63 | 119 (14) | 78 (27) | 80 (22) | 0 |
| I-SPY1 | 170 | 49 | 67 (7) | 54 (25) | 44 (15) | 5 (2) |
| **Total** | **1,427** | **428** | | | | |

- **External cohort:** NACT-Pilot (64 patients, from MAMA-MIA). It is opened once, after gate 3.
- **Images:** MAMA-MIA's own NIfTI volumes (from 2026-11-26; `cgmr.mamamia.load_case`):
  - phases: pre-contrast = the first, early = the second (first post-contrast), late = the last;
  - the slice axis is the thickest voxel axis and comes first; each volume is cut to a 256 × 256 in-plane window centred on the tumour, as BreastDCEDL MinCrop;
  - voxel spacing comes from the NIfTI header and is checked against the BreastDCEDL metadata (section 7);
  - features are built in Kaggle CPU sessions from the attached copy (`kaggle/features_run.py`). Only integer keys, trials and MAMA-MIA case IDs are uploaded: no labels and no clinical values. NACT-Pilot keys are 10000 + case number.
- **Masks:**
  - MAMA-MIA expert masks drive the main pipeline: every image model, B2, B3 and B7 (decided 2026-11-26, before any image result; `DECISIONS.md`).
  - Automatic masks serve the mask-source robustness check (section 7.4), H6, S7 and the segmentation-quality table (section 7.6). They come from MAMA-MIA's own five nnU-Net fold models run out of fold on Kaggle: each case is segmented by the model that did not train on it (`kfold_splits.csv`), from the first post-contrast phase, without test-time mirroring (`kaggle/nnunet_run.py`). They are cut to the expert mask's window, so only the mask differs. MAMA-MIA's "preliminary automatic segmentations" are not used: they were reviewed by the same experts and agree with the expert masks too closely to stand for an automatic pipeline.
  - BreastDCEDL I-SPY masks are used only to build and test code.
  - Source (2026-11-26): the Kaggle copy `lethanhbinh2003/mama-mia-2025` of the MAMA-MIA release (unofficial; labelled MIT, but MAMA-MIA is CC BY-NC 4.0). Its clinical table agrees with ours for pCR, HR and HER2 in every one of about 1,424 matched patients. It holds the images and the expert masks, but no automatic masks. Check against Synapse before submission.
- **Clinical inputs (g_clin):** age; race (white, black); HR; HER2; HR × HER2; and five chemotherapy-class indicators mapped from MAMA-MIA agents:
  - anthracycline–taxane backbone;
  - anti-HER2;
  - platinum or PARP;
  - immunotherapy;
  - other targeted.

  A class with zero variance in a training set is dropped for that fit.
  MAMA-MIA records agents for I-SPY2 (all 980) and NACT-Pilot, only anti-HER2 therapy for Duke, and nothing for I-SPY1. Unrecorded classes are median-imputed per training part, so they are constant within Duke or I-SPY1 and cannot change C_strat there; within I-SPY2 the treatment arms add real signal.
- **Excluded inputs:**
  - menopause, missing for every I-SPY1 patient, so it reveals the trial;
  - missing-value indicators, which would also reveal the trial;
  - the metadata tumour volume, which comes from annotations.
- **Missing values:** HR and HER2 are imputed with the training-set mode. Patients with unknown subtype (5) form their own stratum.
- **Eligibility:** pCR label plus all three phases (1,450, from the v1 audit) and a MAMA-MIA case with an expert mask: **1,427**. The 23 without a MAMA-MIA case (19 Duke, 2 I-SPY1, 2 I-SPY2) are left out of every model (`data.load_tables`); all 23 happen to be non-pCR, so this is reported, though it follows mask availability, not outcome. Mask-QA exclusions (section 7) never depend on outcome.

---

## 3. Validation design

All analyses share one fold table, `tables/folds.csv` (`pid, trial, cv_fold`). `cv_fold` (0–4) is stratified by trial × subtype × pCR, with seed 2026.

| Analysis | Outer split | Inner runs per outer split | Purpose |
|---|---|---|---|
| Primary (internal) | 5 folds; test = `cv_fold` f | 4 runs, each validating on one other fold | H1, ablations, model selection |
| LOTO (generalisation) | 3 trials; test = one trial | 5 runs, validating on `cv_fold` r inside the training trials | H2, for the final pipeline and B1; run after gate 3 |
| External | train on all 1,427 | 5 runs, validating on `cv_fold` r | NACT-Pilot, once |

- **Inner runs:** each trains on its training part and early-stops on validation loss. The seed is the inner run's validation fold r (it also seeds batch sampling, k-means and point subsets). Test predictions are the mean over inner runs (an ensemble).
- **Selection:** true nested CV. For each outer split, the image models choose among their pre-declared grids using that split's pooled inner-validation C_strat only; the logistic models (B1, B2, B3, B7 and g_clin) choose C by pooled inner log loss (section 5.1). The external model is chosen from the external analysis's inner results.
- **Fit on training data only:** anything learned from data (scalers, habitat k-means, the clinical model, thresholds) is fit on the run's training part.
- **Why pooled CV is primary and LOTO secondary:** I-SPY2 holds 92% of the within-stratum pairs (65,315 of 71,024), but its LOTO training set is only 447 patients (I-SPY1 + Duke). A LOTO-only primary would mostly test a model trained on 447 patients. Pooled CV answers H1 at full power; LOTO answers H2.
- **Data exposure:** v1 trained and tested models on all 1,450 patients (classification splits 1,087 / 145 / 218) and opened its test exports. Internal CV and LOTO therefore re-use explored data for new models; NACT-Pilot is the only untouched cohort. The MAMA-MIA challenge's private test centres cannot serve as external data: they withhold subtype and clinical variables at test time, so C_strat cannot be computed there.

---

## 4. Endpoints and statistics

**Primary endpoint — pooled stratified concordance (C_strat):** the share of correctly ordered pCR / non-pCR pairs over all out-of-fold predictions, where pairs are formed only within the same trial and receptor subtype. Ties count 0.5.

```text
C_strat = Σ_t Σ_s Σ_{i∈P_ts} Σ_{j∈N_ts} [ 1(p_i > p_j) + 0.5·1(p_i = p_j) ]  /  Σ_t Σ_s |P_ts|·|N_ts|
```

Here t is the trial, s the subtype, and P_ts and N_ts the pCR and non-pCR patients in that cell. Neither trial calibration offsets nor subtype prevalence can inflate it.

**Primary test:** ΔC_strat = C_strat(final pipeline) − C_strat(B1). The 95% CI comes from 2,000 patient bootstrap resamples drawn within trial × subtype × pCR cells.

- **Success:** the lower CI bound is above 0.
- **Clinically meaningful:** a gain of at least 0.03.
- **Informative null:** if the upper CI bound is below 0.03, the conclusion is that this pipeline adds no clinically meaningful within-subtype discrimination. That is reported as a finding, not a failure.

**Key secondary:**

- LOTO ΔC_strat per held-out trial, with CI. Consistency means Δ > 0 in at least 2 of 3 trials.
- Trial-balanced C_strat (the mean of the per-trial values).
- NACT-Pilot Δ (descriptive).

**Other secondary:**

- overall AUC (DeLong test against B1) and PR-AUC;
- AUC per subtype;
- Brier score, and calibration slope and intercept per trial;
- decision-curve net benefit at 10–60% thresholds, in place of F1-tuned operating points (v1's labelled every patient positive);
- subgroups by age (under 50 vs 50 and over) and race.

**Multiplicity:** there is one primary test. Secondary comparisons are Holm-adjusted within each table; ablations are descriptive.

**Variability:** report the run-to-run SD of C_strat across inner runs.

---

## 5. Models

### 5.1 Baselines

| ID | Model | Inputs | Question |
|---|---|---|---|
| B1 | L2 logistic regression; C ∈ {0.01, 0.1, 1, 10} by inner log loss | Clinical inputs (section 2) | The bar |
| B2 | B1 + size | + log volume and log longest diameter from the mesh | Is imaging only measuring size? |
| B3 | LASSO logistic regression; C ∈ {0.01, 0.03, 0.1, 0.3, 1} by inner log loss | B1 inputs + IBSI-compliant radiomics from MIRP (pre, early, late, kinetic maps; tumour and 0–5 mm tissue shell; 1 mm trilinear resampling; 32 fixed bins for phases, bin sizes 0.1 / 0.05 / 0.1 from each map's range floor for wash-in / washout / SER; morphology once) | Standard non-deep comparator |
| B4 | Dropped | — | v1 was never published, so it is no fair comparator |
| B5 | BreastDCEDL ViT, retrained: Hugging Face ViT-B/16 at 224 × 224 (the published weights' architecture) from ImageNet-21k weights; lr 3e-5, ≤ 30 epochs, patience 5 | RGB of pre / early / late on the 3 largest tumour slices, one intensity scale per patient; patient score = mean slice logit; flips | Published method on the same data |
| B6 | 3D ResNet-10 from scratch (GroupNorm, 64–512 channels); lr 3e-4, ≤ 60 epochs, patience 10 | 64 mm cube at 1 mm around the tumour's centre of mass, 3 phases on one intensity scale per patient; flips on 3 axes, ±10% intensity | Why not plain 3D? |
| B7 | B1 + shape | + the 10 mesh shape features with ICC(3,1) ≥ 0.75 under every perturbation (section 7.4), from the closed geometry (section 7.2); size features on a log scale | Does shape alone add value? |
| B8 | Dropped on 2026-11-21 under the week-2 rule (decided before any result) | — | No public challenge pCR code can run in this study within two days: FME's licence bars cloud use and redistribution and its final configurations are unpublished; the other top teams' code is gone or unlicensed. The challenge's external results are cited instead (`DECISIONS.md`) |
| B9 | LASSO logistic regression as B3, same C grid (amendment v1.1) | B1 inputs + frozen MRI-CORE features: each phase of B5's 3 slices, min-max scaled to [0, 1], copied to 3 channels and resized to 1,024 × 1,024; the mean over the 64 × 64 token grid of the last transformer block (768 values), averaged over the 3 slices: 3 × 768 features | Does a general pretrained MRI representation already carry the signal? |

B2, B3, B7 and B9 run through B1's nested scheme with the extra columns. A patient without imaging features keeps B1's inputs, with the imaging columns median-imputed from the training part, so every baseline stays paired with B1 on all patients.

B5 and B6 train in the shared loop of section 5.2 (same batches, prevalence-weighted BCE and early stopping) but image only: no clinical offset and λ = 0, with float16 autocast on GPU. B1's paired predictions are still recorded. Their one intensity scale per patient (0.5th to 99.5th percentile over the three phases) keeps the enhancement between phases.

**B9 (amendment v1.1).** MRI-CORE (Dong et al., arXiv:2506.12186, 2025; code `mazurowski-lab/mri_foundation` at commit 0f4f452; weights from the authors' link, SHA-256 logged at download) is a SAM ViT-B trained with DINOv2 on 116,806 Duke MRI volumes from 2016–2020, breast included, released under Apache 2.0 (stated in its README). It is used frozen, as released, with its adapters off; the features come from the last transformer block, before SAM's convolutional neck. Embeddings are computed once on Kaggle from the crops, without labels. Its pretraining includes none of the public collections used here; Triad and 3DINO were rejected because theirs include Breast-MRI-NACT-Pilot. Whether it holds I-SPY2 exams from a Duke site is not stated; that could touch the internal CV only, and is reported. If its weights cannot be obtained or loaded, MedicalNet ResNet-50 (3DSeg-8 weights, MIT; Chen et al., arXiv:1904.00625) on B6's 64 mm cubes replaces it: each phase z-scored, global average pooling, 3 × 2,048 features. That rule depends on availability only.

### 5.2 Method 1 — residual subtype-conditioned fusion (the framework for every image representation)

```text
logit = g_clin(x) + α · f_img(bag | HR, HER2)
```

- **g_clin** is B1 fitted on the run's training part, then frozen. B1's reported predictions are the same per-run fits, so the comparison is exactly paired.
- **α** is a learnable scalar that starts at 0. It gets gradient (σ(logit) − y) · f_img from the first step, as in ReZero, so no warm-up stage is needed.
- **Loss** = BCE(logit, y) + λ · L_rank(f_img).
  - L_rank is the mean of log(1 + exp(−(f_i − f_j))) over same-trial, same-subtype pCR / non-pCR pairs in the batch. It trains f_img from step one.
  - λ ∈ {0, 0.5, 1}.
  - BCE terms are weighted back to each stratum's training prevalence, because batches are class-balanced.
- **FiLM:** each encoder block gets a scale and shift from a linear map of the four receptor combinations (HR±, HER2±).
- **Batches:** 16 bags from two trial × subtype strata, 4 pCR and 4 non-pCR from each. Strata are drawn without replacement with probability proportional to their training pCR × non-pCR pairs (C_strat's own weights). Strata lacking an outcome are not drawn, and a class with fewer than 4 patients is sampled with replacement.
- **Early stopping:** on the validation objective (unweighted BCE + λ · L_rank over all validation pairs); the best epoch's weights are kept.

### 5.3 Method 2 — habitat and shell descriptors (voxel-level comparator)

- **Locally, per patient:**
  - up to 4,096 random tumour voxels with wash-in, washout and SER;
  - 3D shells at 0–3, 3–6 and 6–10 mm from a distance transform at the header spacing (section 2), restricted to tissue voxels.
- **Per run:**
  - fit k-means (k ∈ {2, 3, 4}) on 512 voxels from each training patient, on maps standardised with those voxels' mean and SD; habitats are ordered by centroid wash-in;
  - each habitat or shell becomes an instance described by 16 values: fraction, plus mean, SD, p10, p50 and p90 of the three maps;
  - add a one-hot instance type; the scaler is fit on the training part.
- **Encoder:** per-instance MLP (the 16 values plus the one-hot instance type → 64 → 64), FiLM, gated attention pooling → f_img.

### 5.4 Method 4 — kinetic surface profiles (candidate novelty)

- **Points:** 2,048 Poisson-disk points on the cleaned mesh, with outward normals checked against the mask.
- **Kinetic maps:**
  - wash-in = (E − P)/P, washout = (L − E)/E, SER = (E − P)/(L − P), with v1's denominator floor (5% of the median pre-contrast tissue signal);
  - clipped to fixed ranges: wash-in [−0.5, 4], washout [−0.5, 1], SER [0, 3];
  - SER is set to 1 (plateau) where wash-in < 0.1.

  Fixed ranges, not per-patient percentiles, keep values comparable across trials. In the pilot they touched ≤ 0.1% of tumour voxels.
- **Profiles:** wash-in, washout and SER sampled at d ∈ {−4, −2, 0, +2, +4, +6, +8} mm along each normal (trilinear). An inward sample that leaves the mask takes the last interior value on its ray, and is flagged (v−4, v−2).
- **31 channels per point:**
  - 21 kinetic samples;
  - 2 validity flags;
  - shape index and curvedness;
  - the normal (3);
  - centroid-relative position in mm (3).

  Boundary jumps and decay slopes are linear combinations of stored samples. They are not stored, but are reported as interpretable summaries.
- **Encoder:** DGCNN (k = 16; EdgeConv 64-64-128; k-NN via `torch.cdist`), gated attention pooling giving per-point weights, and FiLM. Each pass uses 1,024 points. The first graph uses point positions and later ones learned features; LayerNorm replaces BatchNorm because each batch holds only 2 strata. Kinetic samples, shape index and curvedness are standardised, and positions divided by the RMS radius, with training-part statistics.
- **Rotation:** there is no anatomical frame (identity affines, and acquisition planes may differ by trial). So training applies a uniformly random 3D rotation, plus a random reflection, jointly to positions and normals. Inference averages 8 fixed views (a rotation or reflection plus a 1,024-point subset, the same for every model). Jitter (0.2 mm) applies to positions only.

### 5.5 Combination

- **Both:** concatenate the Method 2 and Method 4 patient embeddings. Core-to-margin cross-attention and Method 3 (conformal prediction) were dropped on 2026-11-09 to keep one claim.
- **E1, stacked ensemble (amendment v1.1; `cgmr.ensemble`):** the image models B3, B5, B6, B7, B9, Method 2 and Method 4, each at its own inner-CV choice, give every patient an image score z_k: logit(p_k) − logit(p_B1) for the models built on B1, and logit(p_k) for the image-only B5 and B6. In each outer split, logit = logit(p_B1) + γ_stratum + Σ_k w_k·z_k, with w_k ≥ 0, z standardised and an L2 penalty of 1 on w and γ, is fitted by maximum likelihood on the components' pooled inner-validation predictions and applied to their outer-test predictions. E1's own inner-validation predictions are cross-fitted: inner fold r is predicted by a stacker fitted on the other inner folds. A component that could not be run is left out and reported.
- **Final pipeline (amendment v1.1):** in each outer split, the representation with the best pooled inner-validation C_strat among Method 1 with Method 2, Method 4, Both, and E1. The primary test (section 4) uses these per-split choices' outer predictions; LOTO and the external analysis choose the same way from their own inner runs.

### 5.6 Training defaults (fixed at the freeze)

- AdamW with weight decay 1e-4; learning rate 1e-3 for Methods 2 and 4.
- Max epochs and patience: 100 / 15 for Method 2, 60 / 10 for Method 4.
- Dropout 0.2 (Method 2) and 0.3 (Method 4).
- Determinism: seed Python, NumPy and torch per run; `cudnn.deterministic = True`.

---

## 6. Ablations (primary CV; descriptive)

| ID | Change | Run on |
|---|---|---|
| A1 | Concatenation fusion instead of residual | Method 2, then the final representation |
| A2 | No FiLM | same |
| A3 | λ = 0 | same |
| A4 | Image only, no g_clin | same |
| A5 | g_clin trained jointly, not frozen | same |
| H2 | Habitats only | Method 2 |
| H3 | Shells only | Method 2 |
| H4 | Habitats + shells | Method 2 (full) |
| H5 | k = 2 and k = 4 | Method 2 |
| H6 | Automatic masks | Method 2 |
| S1 | Geometry only (normals, curvature, positions) | Method 4 |
| S2 | Kinetics at d = 0 only | Method 4 |
| S3 | Inner rim (d = −4 to 0) | Method 4 |
| S4 | Outer band (d = 0 to +8) | Method 4 |
| S5 | Full profiles + geometry | Method 4 (full) |
| S6 | S5 under three mesh settings | Method 4 |
| S7 | S5 on automatic masks | Method 4 |

H1 (v1 slices) is dropped together with B4.

**How each ablation runs** (`--variant <ID>`, outputs in `runs/<model>-<ID>`, plus the geometry name for H6, S6 and S7; H4 and S5 are the main runs, and H5 runs as `H5-k2` and `H5-k4`; same folds, nested CV and paired B1 as the main runs):

- **A1:** a classic fusion head (one hidden layer of 32 units) on the image embedding and the standardised clinical inputs, trained from scratch. With no separate image score, the ranking loss applies to the fused logit.
- **A2:** the receptor code is zeroed, so FiLM cannot condition on HR/HER2. **A3:** λ fixed at 0. **A4:** no clinical offset (the image score alone). **A5:** B1's linear model starts from its fitted coefficients and trains with the image part.
- **H2 / H3:** habitat or shell instances only. **H5:** k fixed at 2 or at 4. **H6 and S7:** geometry built from the automatic masks; a patient whose automatic mask is empty in the expert window (no tumour found) is left out of the ablation, and the comparison with the expert-mask model uses the same patients. **S6:** geometry rebuilt with 0.7 mm remeshing, 1.5 mm remeshing and 30 smoothing steps; no smoothing is left out, because 2–3 mm slices leave stair steps.
- **S1–S4** keep the geometry channels (shape index, curvedness, normal, position) plus, in turn: no kinetics; d = 0; d = −4 to 0 with the validity flags; d = 0 to +8. The other channels are zeroed after scaling, so the network is unchanged.
- Method 2 ablations keep the full grid. Method 4 ablations (except A3) reuse the main run's most often chosen λ over the 5 outer folds (a tie goes to the one chosen in the earliest fold), to save GPU time.

---

## 7. 3D geometry pipeline

1. **Mesh:**
   - Keep the largest face-connected component, the connectivity marching cubes uses (flag the case if the second is ≥ 10% of the first).
   - Fill enclosed cavities: the outer margin is the surface of interest.
   - Pad by 2 voxels, run marching cubes at level 0.5 with the header spacing, then undo the padding. Coordinates stay in `(z, y, x)` mm.
2. **Clean (PyMeshLab):** repair non-manifold edges and vertices, close holes, isotropic remeshing to 1.0 mm edges, Taubin smoothing (λ = 0.5, μ = −0.53, 10 steps).
   - **Curvature:** principal curvatures from a quadric fit over all vertices within 5 mm, in each vertex's tangent frame (own NumPy implementation). One-ring discrete estimators failed the sphere test at 1 mm edges, and MeshLab's scale-dependent quadric filter crashed the process on real meshes.
   - **Topology:** real enhancement-based masks are spongy (pilot Euler characteristics −30 to −1,250). Morphological closing would fix that only by adding 5–11% volume, so tunnels are flagged, not altered.
   - **Pre-declared contingency:** if more than half of the MAMA-MIA expert masks are not genus 0, B7 and Method 4 use the mask after a 3D closing with a 2 mm ball (after any robustness edge move, before the largest component is kept and cavities filled; `--close-mm 2`); B2 volumes stay unclosed. In the pilot, only 2 of 172 BreastDCEDL I-SPY1 masks were genus 0 (median Euler characteristic −185), which is why those masks are used for code tests only.
   - **Contingency outcome (2026-11-27): it applies.** 87.7% of the 1,427 expert masks are not genus 0 (72.7% after the closing, which cannot bridge gaps across 2–3 mm slices; such meshes are kept if watertight). B7, the ICCs and Method 4 with S6 and S7 use the closed geometry (`geometry/<source>_<setting>_close2`); B2, Method 2 and H6 use the unclosed one.
3. **QA rules (pre-declared):**

| Check | Pass rule | On failure |
|---|---|---|
| Synthetic sphere (r = 15 mm at spacing 2.0 × 0.7 × 0.7) | volume error < 3%, sphericity > 0.95, median mean curvature within 10% of 1/15 mm⁻¹ | fix the pipeline before patients |
| Spacing sanity (NIfTI header vs BreastDCEDL `xy_spacing`; `mesh_qa.csv`) | in-plane spacing within 2% in ≥ 95% of patients | wrong axis or resampled images: stop before any model. Slice spacing vs `slice_thick` and expert-mask volume vs `tum_vol` (other annotations, in mL) are reported per trial |
| Crop truncation | mask does not touch any crop face | flag; B7 and Method 4 reported with and without truncated cases |
| Watertight and edge-manifold after repair | both true (a mesh that is not vertex-manifold is also repaired once more) | repair once more (non-manifold edges and vertices, holes; no remeshing); then exclude from the shape analyses (B7, ICCs) and log. The surface and voxel inputs sample the image and are kept |
| Volume agreement | mesh volume within 10% of voxel volume | flag; inspect in MeshLab |
| Topology | Euler characteristic 2 | flag; keep if watertight |
| Second component | under 10% of the main one | flag as possibly multifocal; keep the main one |

   **QA outcome (2026-11-27, 1,427 study patients, no labels used):** 0 build errors in any geometry. Spacing sanity passes (1,391 of 1,427, 97.5%; the 36 outliers have non-square pixels, and the header is used). Slice spacing comes from the header: Duke's is half of BreastDCEDL's `slice_thick`, and mask volumes confirm the header. In the closed expert geometry 22 meshes needed the second repair and 1 is excluded from the shape analyses; 4 masks touch a crop face. Two automatic masks are empty (section 6, H6 and S7). Details: `DECISIONS.md`.

4. **Robustness (200 of the 1,427 patients; each trial in proportion to its size, 137 I-SPY2, 39 Duke, 24 I-SPY1; seed 2026):** vary one factor at a time — mask source (automatic instead of expert), mask edge (±1 voxel, 6-connected), smoothing (0 or 30 steps), remesh edge (0.7 or 1.5 mm). ICC(3,1) against the default, on the geometry B7 uses; a shape feature enters B7 only with ICC ≥ 0.75 under every factor. For S6, the inner-CV C_strat must stay within ±0.02 of the default.
   - **Result (2026-11-27), B7's fixed list:** 10 of 20 features pass: volume, surface area, surface-to-volume ratio, maximum diameter, major, minor and least axis lengths, and the shape index's mean, SD and 10th percentile (`robustness/mamamia-expert_default_close2/stable_features.json`). The automatic mask is the binding factor (ICC 0.77–0.87 for these); every curvedness feature fails it.
5. **Trial-leakage test:** predict the trial from the kept shape features and from Method 4 embeddings. If the AUC exceeds 0.65, run a pre-declared sensitivity analysis with isotropic 1 mm resampling before meshing. Kinetic maps get the same test, and a reference-normalised variant (non-tumour tissue median and IQR in the crop) is the pre-declared sensitivity analysis.
6. **Segmentation quality:** automatic vs expert masks as 3D Dice, HD95 and ASSD in mm, per trial. It is reported as a quality table, not a contribution.

---

## 8. Compute and data flow

- **Laptop** (Windows 11, i7-12700H, 16 GB RAM, RTX 3050 4 GB): B1, B2, B3, B7, Method 2, tests.
- **Kaggle CPU sessions** (from 2026-11-26): geometry, robustness settings, radiomics and B5/B6 crops, built from the attached MAMA-MIA copy (section 2) and returned as zip files.
- **Kaggle** (2 × T4, 16 GB each): Method 4, B5, B6, B9's embeddings (label-free), and repeat runs.
  - Input is a private dataset of derived tensors only: integer patient keys and no NIfTI volumes. `cgmr.build_bundle` packs the tables (IDs replaced by `k<key>`), the surface profiles, the B5/B6 crops, and the code and protocol, so Kaggle runs log the same hashes.
  - Check the licence terms of BreastDCEDL, MAMA-MIA and the TCIA sources before uploading.
- **Every run writes:** `config.json`, the code SHA-256 (and git commit if any), the protocol SHA-256, `predictions.csv` (pid, trial, subtype, y, p, analysis, outer, run) and `metrics.json`.

---

## 9. Gates (decisions use inner-CV results only)

- **G1 (end of week 4):** go if the best imaging baseline (B3, B5, B6, B7 or B9) has inner-CV ΔC_strat > 0 over B1 in at least 3 of 5 outer folds. Otherwise the paper is framed as a benchmark of incremental value; Methods 1–4 still run as declared.
- **G2 (end of week 7):** go if Method 1 with Method 2 bags has inner-CV ΔC_strat ≥ 0.02 in at least 3 of 5 folds (methods paper). Otherwise Method 1 is reported as an ablation.
- **G3 (start of week 12):** freeze code, settings and selection rules. Then run LOTO for the final pipeline, and NACT-Pilot once.
- **Sealed outer folds:** outer-fold test predictions are written during development but not summarised until G3. B1's outer results are the one disclosed exception (see Transparency).

---

## 10. Reporting

- **Checklists:** TRIPOD+AI and CLAIM 2024; IBSI-style definitions for shape features.
- **Figures:**
  - pipeline;
  - the 3D pipeline;
  - attention painted on meshes;
  - the ICC heatmap;
  - calibration and decision curves.
- **Tables:**
  - cohort;
  - baselines;
  - ablations;
  - LOTO;
  - NACT-Pilot;
  - segmentation quality.
- **Release:** code, configs, fold assignments and mesh settings. Patient-level data stays private.
- **Target journal, set by the outcome:**
  - primary success and G2 passed: methods paper for Medical Image Analysis (fallback: Computerized Medical Imaging and Graphics);
  - informative null: incremental-value study for Radiology: Artificial Intelligence (fallback: European Radiology);
  - inconclusive (the CI covers both 0 and 0.03): reported as measured, as a benchmark.

---

## 11. Timeline (weeks start Monday 2026-11-09)

| Weeks | Dates | Phase |
|---|---|---|
| 1 | 9–15 Nov | Repository, cohort, folds, B1, geometry self-test, I-SPY1 pilot, MAMA-MIA download |
| 1–3 | 9–29 Nov | Extraction, mask alignment, meshes, QA, profiles, voxel samples, shells; B8 decision (week 2: dropped); protocol freeze |
| 4 | 30 Nov–6 Dec | Baselines, with B9's embeddings from Kaggle → G1 |
| 5–7 | 7–27 Dec | Method 1 with Method 2 bags, A1–A5 → G2 |
| 8–10 | 28 Dec–17 Jan | Methods 2 and 4 in full (H, S ablations), E1, representation choice (final pipeline, section 5.5) |
| 11 | 18–24 Jan | Robustness, trial-leakage test, figures |
| 12 | 25–31 Jan | G3 freeze; LOTO; NACT-Pilot once |
| 13–14 | 1–14 Feb | Writing, checklists, release |

---

## 12. Deviation log

| Date | Section | Change | Reason |
|---|---|---|---|
| 2026-11-27 | Status, 5.1, 5.5, 8, 9, 11 | v1.1: added B9 (frozen foundation-model features, section 5.1) and E1 (stacked ensemble, section 5.5); defined the final pipeline as the per-split inner-CV choice among Method 2, Method 4, Both and E1; added B9 to G1 | The supervisor approved the plan on 2026-11-27 and asked for more strategies. Added before any model result; both stay secondary, and the primary test is unchanged |
