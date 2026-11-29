# CGMRNet v2 — decision log (2026-11-08)

Final decisions on the supplemental Kaggle context file (`supplemental_context_kaggle_workflow.md`, copied next to this file) and on the earlier plan (`CGMRNet_v2_CONTEXT.md`). `PROTOCOL.md` carries the result.

## Supplemental file

| Item | Decision | Reason |
|---|---|---|
| Laptop for geometry, Kaggle 2 × T4 for training | **Accepted** | Free GPUs; the laptop's RTX 3050 4 GB also stays in use. Licence terms must be checked before uploading derived data. (T4s have 16 GB each, 32 GB in total.) |
| Safeguard 1: α = 0 "cold-start trap", two-stage warm-up | **Modified** | At α = 0 the encoder gets no BCE gradient, but α itself does: (σ − y)·f_img ≠ 0, as in ReZero. Applying the ranking loss directly to f_img trains the encoder from step one, so no warm-up schedule is needed. The softplus constraint is dropped. |
| A6: batch-wise orthogonal projection | **Rejected** | With 16 bags per batch and about 10 clinical dimensions, the projection removes almost everything. The frozen g_clin and the within-stratum ranking loss already block subtype shortcuts. |
| Safeguard 2: inward validity flags | **Accepted** | Clamp to the last interior value on the ray, plus 2 flags. |
| Safeguard 3: joint transform of positions and normals | **Accepted, widened** | No anatomical frame exists (identity affines), and acquisition planes may differ by trial. ±15° about one axis assumes a shared frame, so full random 3D rotation + reflection is used in training, with 8-rotation averaging at inference. |
| Safeguard 4: normalise by the 6–10 mm shell | **Modified** | The shell is a studied region (Method 2), so normalising by it would erase the signal under test. Primary: scale-invariant relative kinetics. Sensitivity: normalise by non-tumour tissue in the crop. The anisotropy audit and the 0.65 trigger are kept. |
| Safeguard 5: chemotherapy classes | **Accepted** | 5 multi-hot classes; zero-variance classes dropped per fit. |
| Upgrade 1: 9 trans-boundary gradient channels | **Rejected as channels** | They are linear combinations of stored samples, which the network can learn. Kept as interpretable patient-level summaries. 31 channels instead of 40. |
| Upgrade 2: core-to-margin cross-attention | **Conditional; dropped 2026-11-09 (below)** | Runs only if both Method 2 and Method 4 beat B1 in inner CV and concatenation helps. Otherwise it adds overfitting risk on ~1,160 training patients. |
| Upgrade 3: pooled trial × subtype concordance | **Accepted as the primary endpoint** | Maximum power; immune to trial calibration offsets and subtype prevalence. |
| Data contract (`[2048, 40]`, < 1.5 GB) | **Modified** | `[2048, 31]`, plus crops for B5 and B6 and a radiomics table. Kaggle inputs allow larger bundles. |
| `inner_fold_s0..s4` | **Replaced** | One `cv_fold` column (0–4) serves every analysis: the primary CV, LOTO inner runs and the external fit. |
| Implementation directives (paths, seeding, dual-GPU launcher, tie-aware metrics, locking) | **Accepted** | The launcher is written when Kaggle training starts (Phase 2). |

## Earlier plan

| Item | Decision | Reason |
|---|---|---|
| LOTO as the primary design | **Changed: pooled 5-fold nested CV is primary; LOTO is the key secondary** | I-SPY2 holds 92% of within-stratum pairs, but its LOTO training set is only 468 patients. |
| Success = ≥ 0.05 in 2 of 3 trials | **Changed** | Lower CI bound of ΔC_strat > 0; ≥ 0.03 is called clinically meaningful; LOTO consistency is secondary. |
| B4 (v1 re-run) and H1 (v1 slices) | **Dropped** | v1 was never published, and dropping them saves building slice bags. |
| A1–A5 on v1 slice bags | **Moved to Method 2** | Method 2 trains in seconds, so the ablations are cheap. |
| LOTO for imaging models | **Run only after gate 3** | Keeps the generalisation test untouched during development. |

## Supervisor report and MAMA-MIA challenge (2026-11-09)

Sources: `CGMRNet_Supervisor_Report_2026-10-10.pdf` (v1's results through 10 October 2026) and the MAMA-MIA challenge paper (arXiv 2603.01250). `PROTOCOL.md` carries the result.

| Item | Decision | Reason |
|---|---|---|
| v1 segmentation study (Light U-Net, ResUNet, U-Net++, SimCLR, DINOv2), distillation, few-shot, explainability | **Out of scope** | Nested Dice differences were ≤ 0.004 with CIs spanning 0. Distillation is a known technique and cost 0.008 Dice. Training was on tumour-centred crops (detection given away) with no external test, and MAMA-MIA already ships expert and nnU-Net masks. None of it answers a pCR question. |
| v1 nested pCR results | **Used as motivation** (protocol section 1) | Clinical logistic regression (mean fold AUC 0.689) beat every MRI model, in line with B1 (0.685). |
| v1 segmentation networks as a mask source | **Rejected** | They were trained at 192 × 192 on the spongy BreastDCEDL masks. MAMA-MIA automatic masks are the deployable source. |
| Menopause (in v1's clinical model) | **Still excluded** | It is missing for every I-SPY1 patient, so it reveals the trial; age carries most of its information. |
| v1's "no millimetre claims" limitation | **Resolved** | Metadata spacing reproduces annotation volumes (I-SPY1: median ratio 1.000, 98% within 15%). |
| v1's F1-tuned thresholds (all patients positive) | **Not repeated** | The primary endpoint is threshold-free; clinical utility is judged by decision curves. |
| v1 data exposure | **Declared** (protocol section 3) | All 1,450 patients were explored; NACT-Pilot is the only untouched cohort. |
| MAMA-MIA challenge Task 2 | **Positioning** | Image-only models were near chance at unseen centres (top three AUC 0.46–0.57). There was no clinical baseline and no subtype analysis, which is the gap H1 tests. |
| Best public challenge method as B8 | **Conditional, results-blind; dropped 2026-11-21 (below)** | Retrained on our folds only if its code runs on our data within two days; decided in week 2. |
| Challenge test centres as external data | **Rejected** | Subtype and clinical variables are withheld at test time, so C_strat cannot be computed there. |
| Upgrade 2 (cross-attention) and Method 3 (conformal) | **Dropped** | One question, one claim. Each extra module is another result-dependent fork. |
| Informative null | **Added** (protocol section 4) | An upper CI bound of ΔC_strat below 0.03 is reported as "no clinically meaningful within-subtype gain", so either outcome is a result. |
| Target journal | **Set by outcome** (protocol section 10) | Success with G2: Medical Image Analysis, fallback CMIG. Informative null: Radiology: Artificial Intelligence, fallback European Radiology. |

## Baselines B2, B3, B7 and the gates (2026-11-09)

| Item | Decision | Reason |
|---|---|---|
| PyRadiomics for B3 | **Replaced by MIRP 2.7** | PyRadiomics 3.1.0 has no Windows wheels for any Python version and no compiler is available. MIRP is IBSI-compliant, maintained by the IBSI's lead author, and installs as wheels. |
| Radiomics settings | **Fixed** (protocol 5.1) | 1 mm trilinear resampling, masks thresholded at 0.5. Phases use 32 fixed bins (arbitrary MR units); kinetic maps use fixed bin sizes from their range floor (shared units across trials). Morphology is computed once. |
| Size features | **Log scale** | Volume spans about three orders of magnitude in the pilot (0.25 to 340 mL); B2, B7 and their ICCs all use the log. |
| Missing imaging features in B2, B3, B7 | **Median-imputed from the training part** | Keeps every baseline paired with B1 on all patients. Methods 2 and 4 instead stop if an input is missing, until the QA exclusion policy is set with the MAMA-MIA masks. |
| Robustness sample | **Proportional by trial, seed 2026** | 135 / 41 / 24 patients; the pooled model is mostly I-SPY2, so stability matters in the same proportion. |
| Gate with models still missing | **"incomplete", never "no-go"** | A no-go needs every gate-1 model (B3, B5, B6, B7) to have run; one passing model is enough for a go. |

## B5, B6 and the Kaggle bundle (2026-11-09)

| Item | Decision | Reason |
|---|---|---|
| B5 architecture | **Hugging Face ViT-B/16, 224 × 224, from `google/vit-base-patch16-224-in21k`** | The published weights (backup `BreastDCEDL_models.tar.gz`) hold 200 tensors and 85.8 M parameters and load strictly into this model once Transformers 5's renamed keys are mapped. They stay unused except for the planned consistency check. |
| B5 and B6 training | **The shared loop, image only** (no offset, λ = 0) | Same batches, weighting and early stopping as every model, so differences come from the representation. |
| Intensity scaling for B5 and B6 | **One scale per patient across the three phases** | Scaling each phase separately would erase the enhancement the phases encode; on the pilot, the tumour centre reads 0.49 / 0.83 / 0.89 (pre / early / late). |
| Mixed precision | **B5 and B6 only** (float16 autocast on GPU) | ViT-B/16 is about 3 times slower in float32 on a T4; Methods 2 and 4 keep float32. |
| B6 normalisation | **GroupNorm** | Every batch holds 2 strata, as for Method 4's LayerNorm. |
| Kaggle bundle | **Pseudonymous keys (`k<key>`), derived tensors, and the code and protocol** | Kaggle runs then log the same code and protocol hashes as the laptop. No NIfTI and no patient ID leave the laptop; upload only after the licence check. |
| Kaggle schedule | **B5 and B6 side by side on the two T4s; Method 4 in one process** | Method 4's model choice needs every config of an outer split in the same run. |

## B8 decided (2026-11-21, week 2, before any result)

B8 was to be the MAMA-MIA challenge Task 2 method with the best test balanced accuracy among those with public code, kept only if that code ran on our data within two days. **Decision: B8 is dropped**, and the paper cites the challenge's external results instead (image-only top three AUC 0.46–0.57 at three unseen centres).

| Candidate | Finding | Why it fails the rule |
|---|---|---|
| FME (2nd overall; best AUC and balanced accuracy of the top three), `FraunhoferMEVIS/MAMA-MIA-Challange-FME` | Full training code: Kinetics-400-pretrained TorchVision video models (Swin3D-T, MC3-18, R(2+1)D-18, R3D-18) on a lesion bounding-box crop of the first three time points, z-scored by the pre-contrast phase, 8-flip test-time augmentation; final model = an ensemble of 25 | (1) Its Fraunhofer licence allows non-commercial research use only on the licensee's own computers and forbids reproducing or distributing copies, modified or not: it cannot run on Kaggle or sit in our repository, bundle or code release. (2) The final ensemble's configurations are not public (the submission loads 25 ONNX models from folders outside the repository), so reproducing it means rerunning its 120-trial × 5-fold Ray Tune search inside every training set, about 3,000 trainings. (3) It needs the full MAMA-MIA series (first three time points), which we do not hold, and expert-mask crops for training. (4) Its model selection uses menopausal status, missing for every I-SPY1 patient. |
| pimed-lab (1st on the fairness-weighted score) | The repository listed in the challenge paper no longer exists | No code |
| AI Strollers (3rd) | Repository with no licence, vendoring a modified MONAI | No permission to use |
| PM (best balanced accuracy, rank 13) | No public code found | No code |

The comparator roles stay covered: B5 is the published method on these data (a pretrained ViT), and B6 is a 3D CNN on the tumour, the same family as FME's 3D video models on a lesion crop.

## Ablation switches and Kaggle accounts (2026-11-21)

| Item | Decision | Reason |
|---|---|---|
| How ablations run | **One `--variant` flag on the Method 2 / Method 4 command line** | Each ablation is a small switch inside the shared loop, so folds, nested CV and the paired B1 stay identical; outputs go to `runs/<model>-<ID>`. |
| A1 (concatenation) | **One hidden layer on [image embedding, standardised clinical inputs], from scratch; ranking loss on the fused logit** | The classic fusion design; it has no separate image score to rank. |
| A2 (no FiLM) | **Zeroed receptor code** | FiLM then has nothing to condition on, while the network stays the same size. |
| S1–S4 | **Zero the dropped channels after scaling** | Keeps the network unchanged; positions always stay, as the first graph needs them. |
| S6 settings | **0.7 mm and 1.5 mm remeshing, 30 smoothing steps** | The realistic alternatives; no smoothing leaves stair steps from 2–3 mm slices. |
| Method 4 ablation grid | **Reuse the main run's most often chosen λ** (except A3) | Cuts GPU time threefold; ablations are descriptive. |
| Kaggle accounts | **One: the project owner's own** | Kaggle's terms forbid one person having, controlling or operating more than one account; one account's weekly quota covers the estimated 70–105 GPU-hours over weeks 4–12. |

## MAMA-MIA arrives (2026-11-26)

| Item | Decision | Reason |
|---|---|---|
| Source | **Kaggle copy `lethanhbinh2003/mama-mia-2025`**, downloaded with the project owner's approval | Synapse access was still pending. The copy is unofficial and wrongly labelled MIT (MAMA-MIA is CC BY-NC 4.0), but its clinical table agrees with our labels for pCR (1,424 patients), HR (1,425) and HER2 (1,422) with zero disagreements. To check against the Synapse release before submission. |
| Study cohort | **1,427 patients with a MAMA-MIA case** (I-SPY2 980, Duke 277, I-SPY1 170) | The 23 without one (19 Duke, 2 I-SPY1, 2 I-SPY2) have no mask. All 23 happen to be non-pCR; the exclusion follows mask availability, and pCR totals per trial are unchanged. Folds keep their assignments. |
| Chemotherapy classes | **Filled from `nac_agent`** (I-SPY2, NACT-Pilot) and `anti_her2_neu_therapy` (Duke); I-SPY1 has none | Unrecorded classes are median-imputed per training part, so they are constant within Duke or I-SPY1 and cannot change C_strat there. |
| B1, refit | **Primary C_strat 0.600 [0.561–0.639], AUC 0.707; LOTO 0.550 [0.509–0.587]** (was 0.533 and 0.550) | I-SPY2's treatment arms add within-subtype signal (I-SPY2 0.602). Imaging now has to beat a stronger bar. |
| Automatic masks | **Pending; secondary only** (see the next section) | The copy holds expert masks only. Sources: the Synapse release's automatic masks, or MAMA-MIA's five nnU-Net fold models (in the copy), each case predicted by the fold that did not train on it (`kfold_splits.csv`). |

## Images, masks and Kaggle features (2026-11-26, before any image result)

| Item | Decision | Reason |
|---|---|---|
| Images | **MAMA-MIA's own NIfTI volumes** instead of BreastDCEDL MinCrop | MAMA-MIA holds all three trials and NACT-Pilot with masks and real header spacing; MinCrop has no Duke masks and identity affines. |
| Phases | **pre = first, early = second, late = last** | The phase files are in acquisition order. The first post-contrast phase is the usual early phase; the last gives the longest washout in every trial. |
| Window | **Slice axis (the thickest) first; 256 x 256 in-plane around the tumour** | Same layout as MinCrop, so the geometry and crop code and their tests stay as they were. At 0.6-0.9 mm, 256 voxels leave far more than the 64 mm cube around any tumour. |
| Main mask source | **Expert masks**; automatic masks for the mask-source robustness factor, H6, S7 and the segmentation-quality table | The question is whether 3D tumour geometry adds to clinical variables, so the main analysis should not carry segmentation error; expert masks exist for every eligible case today. Automatic masks (Synapse, or out-of-fold nnU-Net on Kaggle) then show whether the result survives a fully automatic pipeline. Protocol sections 2, 5, 6 and 7 updated; H6 and S7 now mean automatic masks. |
| Spacing check | **NIfTI header vs BreastDCEDL `xy_spacing`, in-plane within 2% in >= 95% of patients** | The old check (mask volume vs `tum_vol`) assumed BreastDCEDL's own masks; the header now carries spacing, and a header-to-metadata mismatch is the failure that matters. |
| Where features are built | **Kaggle CPU sessions on the attached copy** (`kaggle/features_run.py`, one zip per step) | Avoids downloading 74 GB to the laptop. Only integer keys, trials and MAMA-MIA case IDs are uploaded; no labels or clinical values. |
| NACT-Pilot | **Features built in the same run; keys 10000 + case number** | Image features carry no outcome, so building them does not open the external cohort; its labels stay unused until G3. |
| Robustness sample | **Drawn from the 1,427: 137 I-SPY2, 39 Duke, 24 I-SPY1** | The 135 / 41 / 24 split came from the 1,450 before the MAMA-MIA exclusion. |
| Kaggle account | **Still one account**, a new one from 2026-11-26 at the owner's request | The owner supplied two tokens. One account's 30 GPU-hours a week covers the measured budget, and Kaggle allows one account per person. |
| Topology contingency inputs | **Built in the same Kaggle run** (`geometry/<source>_<setting>_close2`, all patients and the robustness sample) | The smoke run on 7 cases found 7 of 7 expert masks not genus 0, so the pre-declared 2 mm closing will probably apply. The rule (more than half not genus 0) is still read from the default run's `mesh_qa.csv`; building both now saves a second run. |
| Automatic masks | **Out-of-fold nnU-Net on Kaggle** (MAMA-MIA's five fold models; first post-contrast phase; no test-time mirroring; 2 x T4) | Each case gets the model that never saw it, so the masks show how an automatic pipeline does on new patients. MAMA-MIA's "preliminary automatic segmentations" were rated by the same experts (Good / ... per expert) and agree with the expert masks at a median Dice of about 0.9, so they would flatter the automatic pipeline. Smoke run (10 Duke cases): outputs share the expert masks' grid and affine; DUKE_028 Dice 0.850 against MAMA-MIA's reported 0.852. Mirroring is off to keep the run near 6 GPU-hours. |

## Feature build, QA and B7's stable list (2026-11-27, before any model result)

Kaggle CPU runs on masudhasansakib, all 1,427 study patients and the 64 NACT-Pilot patients: radiomics (commit 2314f34; 1,491 patients, 0 errors, 1,657 features, no missing values, 30 constant), expert geometry with crops, robustness settings and 2 mm closed versions (d8b8e02; 0 errors in every folder), automatic-mask geometry and the segmentation-quality table (4815fee). Outputs are in `C:\BDCL\outputs`; crops stay on Kaggle for the GPU runs. Run records: `outputs/runs/kaggle/<job>/`.

| Item | Result or decision | Reason |
|---|---|---|
| Spacing sanity | **Passes:** header in-plane spacing within 2% of BreastDCEDL in 97.5% of patients (1,391 / 1,427; rule ≥ 95%) | The 36 outliers (26 I-SPY2, 10 Duke) have a header row spacing equal to BreastDCEDL's and a different column spacing (e.g. 1.1 vs 1.125 mm): non-square pixels that BreastDCEDL records as one value. The pipeline uses the header. |
| Slice spacing | **Header kept.** Duke's header slice spacing is half BreastDCEDL's `slice_thick` (median ratio 0.5); I-SPY ratios are 1.0 | Expert-mask volume vs `tum_vol` has median ratio 1.13 in Duke, 1.04 in I-SPY1 and 0.84 in I-SPY2 (I-SPY2's `tum_vol` is a different annotation); a slice spacing wrong by 2 would put Duke near 0.57 or 2.3. |
| Topology contingency | **Applies:** 1,251 / 1,427 expert masks (87.7%) are not genus 0. B7 and Method 4 use `geometry/mamamia-expert_default_close2`; B2 volumes stay unclosed | Pre-declared rule (more than half). After the 2 mm closing 72.7% are still not genus 0: a 2 mm ball does not bridge gaps across 2–3 mm slices. The rule is one step; a non-genus-0 mesh is kept if watertight (QA table), so nothing more is done. Automatic masks: 43% not genus 0, 37% after closing. |
| B7 stable list | **10 of 20 shape features** (ICC(3,1) ≥ 0.75 under all seven perturbations, closed geometry, 198–200 of the 200 sample patients after the second repair: shape-excluded meshes and the automatic mask's miss are left out): `area_mm2`, `least_axis_mm`, `major_axis_mm`, `max_diameter_mm`, `minor_axis_mm`, `shape_index_mean`, `shape_index_p10`, `shape_index_sd`, `surface_to_volume`, `volume_mm3` | The mask source is the binding factor for every feature (expert vs automatic ICC 0.77–0.87 for the kept ones); for them remeshing and smoothing give ICC ≥ 0.99 and the ±1 voxel edge ≥ 0.88. Curvedness fails under the automatic mask (0.28–0.32); flatness (0.749), solidity, sphericity, elongation and `shape_index_p90` fall just short. The unclosed geometry gives the same 10. `outputs/robustness/mamamia-expert_default_close2/`. |
| Second mesh repair | **Implemented now** (`geometry.repair_mesh`, commit 9d99ff5): a cleaned mesh that is not edge- or vertex-manifold is repaired once more (non-manifold edges and vertices, holes; no remeshing). Still not watertight and edge-manifold: no shape row (B7 imputes it, the ICCs leave it out); surface and voxel inputs kept; listed in `mesh_qa.csv` (`excluded_shape`) | The protocol already said "repair once more; then exclude and log", but the builder repaired only once. 22 of 1,427 closed expert meshes failed the manifold checks; a second repair on the saved meshes fixed 21. The surface profiles sample the image along the mesh and do not need it to be watertight; dropping those patients from Method 4 would change its cohort against B1. `pass_qa` also needs volume within 10%, which the protocol only flags, so exclusion reads the manifold check alone. |
| Patch run | **Only the 55 patients failing the manifold checks in any folder, plus 7 controls, are rebuilt** (`cgmrnet-v2-features-patch`, commit 9d99ff5) and merged with `cgmr.merge_geometry` | The builder only changes meshes that fail, so a patch gives the same result as a full 12-hour rerun. The merge checks that every patient that passed in a folder (the 7 controls and others) is reproduced, and keeps the replaced rows in `replaced/`. **Outcome (merged 2026-11-27):** 0 errors. Closed expert geometry (the study geometry): 22 replaced, 40 controls reproduced bit for bit; still failing: key 427, excluded from shape analyses (1 / 1,427). All 13 other folders but one reproduced their controls exactly (automatic: 1 and 7 replaced, key 1118 excluded after closing; robustness settings: 1–19 replaced, 0–3 excluded each). The exception: unclosed expert geometry, where 9 of 53 controls differ by 1–4 mesh vertices (B7-list features ≤ 0.18%, any shape feature ≤ 1.1%; shells and voxel inputs identical), so isotropic remeshing of the unclosed masks is not bit-reproducible between Kaggle machines. Merged with `--accept-gaps` (controls keep their first-run values; gaps in `patches.json`); 9 replaced, keys 269 and 333 excluded. After the merge B7's list is unchanged in both geometries; ICCs moved ≤ 0.004 (closed) and ≤ 0.015 (unclosed). Records: `<folder>/patches.json`. |
| Automatic masks with no tumour | **2 patients** (DUKE_156, key 324; ISPY2_139771, key 778): the out-of-fold mask is empty in the expert window. They are left out of H6 and S7, and the comparison with the expert-mask model uses the same 1,425 patients (`fusion.without_inputs`) | An automatic pipeline that finds nothing has no geometry to give; imputing expert inputs would flatter it. |
| Segmentation quality (protocol 7.6) | Automatic vs expert, study patients: median Dice 0.865 (IQR 0.745–0.916); I-SPY2 0.878, Duke 0.828, I-SPY1 0.828; HD95 median 4.7 / 7.8 / 5.5 mm; 133 patients (9.3%) below Dice 0.5; volume ratio median 0.96. NACT-Pilot: Dice 0.876 | Lower than MAMA-MIA's reported ~0.90 because each case gets the fold model that never saw it and there is no test-time mirroring. Reported as a quality table, not a contribution. `outputs/quality/mamamia-auto/`. |

## Protocol freeze preparation (2026-11-27, before any model result)

| Item | Decision | Reason |
|---|---|---|
| Pre-freeze outcomes | **Written into the protocol** (7.2 contingency applies, 7.3 QA outcome, 7.4 B7's 10 features) | The frozen text then names B7's inputs and the geometry each model uses. None of these outcomes used labels. |
| Stale numbers | **Updated to the 1,427 cohort:** external training set; I-SPY2 holds 65,315 of 71,024 within-stratum pairs and its LOTO training set is 447 (was 65,567 / 71,582 / 468); B1's motivating numbers (AUC 0.707, C_strat 0.600) | They came from the 1,450-patient table. |
| Code audit (66 protocol statements) | **About 60 match.** Wording fixed for the rest: the seed is the inner run's validation fold; logistic models (B1, B2, B3, B7, g_clin) choose C by log loss, image models by C_strat (5.1 already said so); spacing comes from the header; Method 2's MLP also takes the one-hot instance type; ablation names (H4 and S5 are the main runs, H5 runs as H5-k2 and H5-k4); a λ tie for Method 4 ablations goes to the earliest fold | The protocol must describe what the code does. No code changed. |
| Not yet implemented, each before its phase | Trial-leakage test (week 11; Method 4 runs must save patient embeddings for it), S6's ±0.02 check, the primary-test script (G3), Method 4 launchers for A1, A2, A4, A5, S6 and S7, and full-cohort closed geometry under remesh07, remesh15 and smooth30 for S6 | None changes a rule; each is needed only in its phase. |
| Protocol hash | **SHA-256 of the file with LF line endings** (`common.protocol_sha256`) | Git stores LF, but this Windows checkout writes CRLF. The stamp must match the file on GitHub, in the Kaggle bundle and in any fresh checkout. |
| Freeze | **Frozen as v1.0 on 2026-11-27** (stamp a666d86f8908f469b6b4da17bc55e37613075f136b05c6e5fa8bca91278c5e06, tag `protocol-v1.0`), before any model result | Phase 1 is complete and week 4's baselines need a fixed protocol. The professor's comments are still pending; any change they bring goes to the deviation log, dated and re-frozen. |

## Supervisor approval and amendment v1.1 (2026-11-27, before any model result)

| Item | Decision | Reason |
|---|---|---|
| Supervisor | **Approved the plan** on 2026-11-27 and asked for more strategies | Recorded as the owner reported it. |
| Strategies added | **B9 (frozen foundation-model features) and E1 (stacked ensemble)**, chosen by the owner from four proposals; ComBat harmonisation and trial-adversarial training were offered and not taken | B9 answers whether a general pretrained representation already carries the signal, which reviewers now expect; E1 tests whether the image models' signals add up. Both are cheap: B9 needs a few GPU hours for label-free embeddings, E1 minutes of CPU. Both stay secondary; the primary test is unchanged. |
| B9 encoder | **MRI-CORE** (SAM ViT-B trained with DINOv2 on 116,806 Duke MRI volumes, 2016-2020, breast included; Apache 2.0 per its README; arXiv:2506.12186); fallback MedicalNet ResNet-50 (3DSeg-8) if its weights cannot be obtained | Eleven candidates were checked on primary pages. Triad and 3DINO list Breast-MRI-NACT-Pilot, our external test, in their pretraining data. Pillar-0 is UCSF breast MRI from 2001-2025, the site and era of NACT-Pilot. RadImageNet and MedicalNet hold no breast MRI. DINOv3, 3DINO, Pillar-0 and Curia are gated or restrictively licensed. MRI-CORE is the only open MRI model with breast and no exposure of our collections. Its licence is a README sentence with no LICENSE file, so the download date and hash are logged. |
| B9 features | **Per phase: the slice min-max scaled to [0, 1], the last transformer block averaged over its tokens, then over the 3 slices** | This is the README's documented input. The block output is what the self-supervised pretraining shaped; SAM's neck is a separate projection. One grey phase per image matches the slices it was trained on, and the LASSO combines the phases. |
| E1 design | **Non-negative stacking over B1's logit, with trial x subtype intercepts and an L2 penalty of 1; inner predictions cross-fitted** (`cgmr.ensemble`) | Non-negative weights stop collinear components from cancelling each other; the stratum intercepts keep the weights about within-subtype ranking, the pairs C_strat counts; a fixed penalty avoids another tuning layer; cross-fitting lets E1 compete fairly in the inner-CV choice. |
| Final pipeline | **In each outer split, the best pooled inner-validation C_strat among Method 2, Method 4, Both and E1** | v1.0 only said "representation choice" (weeks 8-10). A per-split choice keeps the outer test untouched; one global choice would let each split's inner folds, which are other splits' test folds, steer it. |
| Kaggle account | **taksimulhasandip from 2026-11-27**, at the owner's request; still one account at a time, and its unrelated kernels are left alone | The v2 kernels and their private outputs stay on masudhasansakib, which the new account cannot read, so its jobs rebuild their inputs from the public MAMA-MIA copy (crops first, commit 3742adc). |

## Gate 1 (2026-11-27, inner-validation predictions only; outer folds sealed)

| Item | Result or decision | Reason |
|---|---|---|
| Runs | **B2, B3 and B7 on the laptop** under protocol v1.1 (frozen stamp checked by every run; commit d6f2fc1). B2 imputes 2 patients (keys 269 and 333, no unclosed shape row), B7 one (key 427) | Week 4 of the plan. B5, B6 and B9 follow on Kaggle. |
| G1 | **Go:** B7 beats B1 in 5 of 5 outer splits (mean inner dC_strat +0.059), B3 in 5 of 5 (+0.033) | The pre-declared rule needs one imaging baseline above B1 in at least 3 of 5 splits. |
| Size | **B2, size alone, gives +0.061 (5 of 5)**, as much as B7 | So far the within-subtype imaging signal is mostly tumour size. B2's row already asks "is imaging only measuring size?"; Methods 2 and 4 and E1 are read against B2 as well as B1, as the protocol's baseline table lays out. No rule changes: this is a result. |

## Gate 2 (2026-11-27, inner-validation predictions only)

| Item | Result or decision | Reason |
|---|---|---|
| Run | **Method 2 (Method 1 frame, habitat and shell bags) on the laptop**, unclosed geometry as 7.2 says; 9 configs x 20 runs in 14 minutes; protocol v1.1 stamp checked (commit 88d3b01) | Weeks 5-7 of the plan, started early because gate 1 was a go. |
| G2 | **Go, at the threshold:** dC_strat over B1 >= 0.02 in 3 of 5 outer splits (0.010, 0.029, 0.020 just below, 0.033, 0.040; mean +0.026). Chosen configs: lambda 0 in 3 splits, 0.5 in 2; k 2 or 4 | The pre-declared rule; the methods-paper route stays open. |
| Against size | **Method 2 is below B2 in every split** (by 0.024-0.045; B2 inner C_strat 0.647-0.666 vs Method 2's 0.610-0.638) | By design Method 2 sees no absolute size: its descriptors are fractions and map statistics, and attention pooling averages instances; Method 4 also scales positions by the RMS radius. Size is the strongest within-subtype signal so far, so the question that matters is whether these methods add to size. E1, pre-registered in v1.1 before any result, answers it: its components include B7, whose stable list holds volume and the diameters. No rule changes. |

## B9 and an interim E1 (2026-11-27, inner-validation predictions only)

| Item | Result or decision | Reason |
|---|---|---|
| B9 embeddings | **1,491 patients, 0 errors, 34.5 min on a Kaggle T4** (`taksimulhasandip/cgmrnet-v2-b9-mri-core`, commit 88d3b01). MRI-CORE commit 0f4f452; weights 435,830,190 bytes, SHA-256 0ca90aeba09568f2e10a2e9851d2f2e22b21796067f5dfc7d65548e1a3078276, downloaded 2026-11-26T21:44Z. Seed probe gap 0.0: every transformer block came from the checkpoint. Stored in `outputs/foundation/mri-core/` | The fallback rule did not apply. |
| B9 | **dC_strat over B1 > 0 in 4 of 5 splits, but small** (0.010, 0.003, 0.018, -0.003, 0.030; mean +0.012). G1 stays a go; B5 and B6 still missing | A general MRI representation, frozen, carries little within-subtype signal here: less than radiomics (+0.033) and far less than size (+0.061). |
| Interim E1 | **Run on the 4 components so far (B3, B7, B9, M2; B5, B6, M4 missing).** Cross-fitted inner C_strat 0.663 on average vs B2's 0.655: above B2 in 4 of 5 splits (-0.008, +0.010, +0.016, +0.014, +0.012). Weights lean on B7 (0.26-0.33), then Method 2 (0.08-0.31) | A first hint that something adds to size, about 0.01 and inner only, so a hint, not a result. `runs/E1/primary` is overwritten when the missing components exist. |

## Method 2 ablations (2026-11-27, inner-validation predictions only; descriptive)

| Item | Result or decision | Reason |
|---|---|---|
| Runs | **All ten Method 2 ablations of section 6 on the laptop** (A1-A5, H2, H3, H5-k2, H5-k4, H6; 1 h 50 min on CPU), full grid, same folds and paired B1; every run checked the v1.1 stamp and ran the main run's code (code hash 7270b278). H6 uses the automatic masks' unclosed geometry and leaves out keys 324 and 778 (no tumour found in the expert window), so it is compared on the same 1,425 patients. Summary: `python -m cgmr.ablations` writes `outputs/ablations/M2_primary_inner.csv` | Section 6. Refitting a config the main run also chose reproduced its inner C_strat to within 0.00002 (A3 and H5 in splits 0, 1 and 3): the runs are deterministic up to float noise. |
| Pattern | **Habitats alone (H2) beat the full model in 5 of 5 splits (+0.012), and so does dropping FiLM (A2, +0.007).** Without B1's offset the image score falls below B1 (A4). λ, k, the fusion form and a jointly trained g_clin change little on average (within ±0.002). Automatic masks match expert masks (H6, -0.001). Every variant stays below B2 (size alone, 0.655) | Descriptive and inner only: shells and FiLM add nothing here, and Method 2's signal sits in the habitats. |
| Decision | **No change: Method 2 stays the full model (H4) as frozen; H2 and A2 are not promoted** | The best of ten variants, picked after seeing them, has an inner score biased upward; the frozen pipeline (5.5) chooses only among Method 2, Method 4, Both and E1. Section 6 reports every ablation on the outer folds after G3, where H2 and A2 can be read without that bias. |

| Variant | Change | Inner C_strat | dC_strat over B1 (splits >= 0.02) | Against Method 2: mean (per split) |
|---|---|---|---|---|
| Method 2 (H4) | Full model | 0.620 | +0.026 (3) | — |
| A1 | Concatenation fusion | 0.621 | +0.027 (4) | +0.000 (+0.011, -0.005, +0.008, -0.013, +0.000) |
| A2 | No FiLM | 0.627 | +0.033 (4) | +0.007 (+0.009, +0.013, +0.008, +0.003, +0.002) |
| A3 | λ = 0 | 0.619 | +0.025 (3) | -0.001 (0.000, 0.000, -0.006, 0.000, 0.000) |
| A4 | Image only, no g_clin | 0.586 | -0.008 (0) | -0.034 (-0.034, -0.030, -0.039, -0.026, -0.043) |
| A5 | g_clin trained jointly | 0.622 | +0.028 (4) | +0.002 (+0.003, +0.004, +0.004, -0.007, +0.005) |
| H2 | Habitats only | 0.633 | +0.039 (5) | +0.012 (+0.020, +0.015, +0.018, +0.001, +0.008) |
| H3 | Shells only | 0.615 | +0.021 (2) | -0.005 (+0.011, -0.014, -0.009, -0.019, +0.004) |
| H5-k2 | k = 2 | 0.618 | +0.025 (3) | -0.002 (-0.001, 0.000, -0.006, 0.000, -0.002) |
| H5-k4 | k = 4 | 0.618 | +0.024 (4) | -0.002 (0.000, -0.008, +0.005, -0.008, 0.000) |
| H6 | Automatic masks (1,425 patients) | 0.620 | +0.025 (3) | -0.001 (-0.003, -0.009, +0.009, -0.004, +0.003) |

## Licence check (2026-11-27, before any upload with labels)

The bundle's labels (pCR, HR, HER2, age, race) come from BreastDCEDL's metadata and agree with MAMA-MIA's clinical table; the chemotherapy classes come from MAMA-MIA. Every term below was read on the primary page on 2026-11-27.

| Source | Terms | Reason or note |
|---|---|---|
| MAMA-MIA (images, masks, clinical table) | **CC BY-NC 4.0**: README badge, LICENSE file (the unmodified legal code) and the paper's Data Records, which set it at the level of the most restrictive source, Duke. No access requirement on the Synapse project (syn60868042, checked through the API) | Copying and adapting are allowed for non-commercial purposes; sharing needs attribution, the licence and a link. |
| BreastDCEDL (metadata) | **CC BY-NC 4.0** for the combined set (Zenodo 17274053, set by Duke's licence). The I-SPY2-only record (Zenodo 17578255) and the GitHub LICENSE say CC BY 4.0 | We take the stricter licence; our labels include Duke patients anyway. |
| I-SPY1, Breast-MRI-NACT-Pilot (TCIA) | **CC BY 3.0**, images and clinical data, open access | Any use, with attribution. |
| I-SPY2 (TCIA) | **CC BY 4.0**, images and clinical data, open access | Any use, with attribution. |
| Duke-Breast-Cancer-MRI (TCIA) | **CC BY-NC 4.0**, images and clinical data, open access | The only non-commercial source; it sets the terms of MAMA-MIA and BreastDCEDL. |
| TCIA data usage policy | No attempt to identify or contact participants; acknowledge and cite each collection in every presentation and publication; public mirrors and third-party access tools need TCIA's agreement | Applies to all four collections. |
| Kaggle (Terms of 22 Jun 2025, dataset docs, acceptable use policy) | Use must be personal and non-commercial. A private dataset is visible only to its owner, invited collaborators and Kaggle (under its privacy policy); for content only the owner can see, Kaggle's licence is to operate the service and make it accessible to the owner. Uploads must not violate others' IP or privacy rights. The HIPAA clause concerns covered entities handling protected health information, not public de-identified research data | A private dataset uses Kaggle as a host, not a distributor. |
| Reading (not legal advice) | **A private, non-commercial Kaggle dataset of the tables-only bundle fits every licence**, on four conditions: it stays private, with no collaborators outside the project; it is used only for this non-commercial research; its description names CC BY-NC 4.0 and the six sources with their DOIs; nothing is done to re-identify a patient. Anything published later (features, predictions) must stay CC BY-NC 4.0 and cite all six sources | CC BY-NC allows copying and adapting for non-commercial purposes, and a private dataset is not sharing with the public. The same terms already cover what is on Kaggle: the public MAMA-MIA copy we attach holds the clinical table with these pCR, HR and HER2 values, and the private kernels' outputs hold derived features. The open point is the wording of Kaggle's general licence (perpetual, irrevocable), which for private content is limited to running the service. |
| Upload | **Done 2026-11-27, at the owner's go-ahead:** private dataset `taksimulhasandip/cgmrnet-v2-tensors`, one `bundle.zip` (31 files, 90 KB: cohort and fold tables with pseudonymous keys only, the code with hash 79f7c0e1, protocol v1.1). Licence set to Other, with CC BY-NC 4.0 and the six sources and DOIs in the description; no collaborators. Checked before upload: no patient or MAMA-MIA ID in any table, and every label matches the laptop tables for all 1,427 patients | The owner asked for the check and made the call. The code carries three example IDs in one docstring (`mamamia.mama_mia_id`), which link no key to a patient. B5 and B6 run from it in `taksimulhasandip/cgmrnet-v2-gpu-b5-b6` (`kaggle/gpu_run.py`, commit 36dc320). |

## B5, B6 and a complete gate 1 (2026-11-27, inner-validation predictions only)

| Item | Result or decision | Reason |
|---|---|---|
| Runs | **B5 and B6 on Kaggle, side by side on 2 x T4 (271 min, both exit 0)** from the private bundle and the expert crops: `taksimulhasandip/cgmrnet-v2-gpu-b5-b6` version 1, kernel commit 36dc320. Both runs record code hash 79f7c0e1, the v1.1 stamp and all 1,427 patients; B5 starts from `google/vit-base-patch16-224-in21k`. Kaggle's originals stay in `outputs/runs/kaggle/gpu-b5-b6`; the copies used are `runs/B5` and `runs/B6` | Protocol 5.1. |
| Patient IDs | **Runs made on Kaggle carry the bundle's pseudonyms (`k<key>`); `python -m cgmr.build_bundle --restore <run>` puts the real IDs back in the laptop copies before any use.** It refuses a file whose pid is not `k<key>` of a cohort patient, so it cannot run twice. Rule: every run made on Kaggle from the bundle is restored this way, Method 4's included. After the restore, E1's own check found B1's paired prediction the same in the laptop and Kaggle runs (logit gap < 1e-4) | E1 pairs components by pid and refused to mix the two ID schemes. Restoring where Kaggle runs come back keeps all outputs on one ID scheme, so later pairings (E1, gate 3, the primary test) need no change. |
| Gate 1 | **Complete, still a go (B3, B7 and B9 had passed). B5: 0 of 5 splits (dC_strat -0.055 to -0.072). B6: 3 of 5 (-0.014, +0.019, +0.007, -0.018, +0.027; mean +0.004)** | Alone, a ViT on three 2D slices carries less within-subtype signal than the clinical model (inner C_strat 0.533 vs B1's 0.594), and a 3D ResNet trained from scratch is level with it (0.598). |
| Interim E1 | **Rerun with six components (B3, B5, B6, B7, B9, M2; M4 missing): cross-fitted inner C_strat 0.664 on average (B1 0.594, B2 0.655), above B2 in 4 of 5 splits (-0.004, +0.014, +0.016, +0.008, +0.011).** Weights: B7 0.19-0.27, M2 0.07-0.28, B6 0.11-0.20, B5 0.09-0.14, B9 0-0.14, B3 0-0.19 | B5 and B6 add almost nothing to the four-component E1 (0.663): the gain over size stays about 0.01, inner only. B5 gets weight although it is below B1 alone, because its image-only score is partly independent of B1's. `runs/E1/primary` is overwritten again when M4 exists. |
| Decision | **No change** | Descriptive: gate 1 was already a go, and the frozen pipeline (5.5) is unchanged. |

## Method 4 on Kaggle (2026-11-27)

| Item | Result or decision | Reason |
|---|---|---|
| Input | **The patched closed expert geometry from the laptop** (`geometry/mamamia-expert_default_close2`: 1,491 surface profiles, the 1,427 study patients and NACT-Pilot; key 427 kept, as the second-repair row says), **added to the private bundle as version 2 of `taksimulhasandip/cgmrnet-v2-tensors`** (one `bundle.zip`, 166 MB; code hash 4f63014e). Checked before upload: tables byte-identical to version 1, every geometry file named by its integer key and holding only the features array and mesh vertex indices. The dataset description now names the surface profiles | The patch merge ran on the laptop, so this geometry exists only there. Rebuilding it on the new account would take a 12-hour CPU rerun plus the patch, and run-to-run mesh noise could give Method 4 a slightly different geometry from the one B7 and the QA used. The licence reading already covers derived features held privately on Kaggle; the crops kernel's output there holds image crops. |
| Run | **`taksimulhasandip/cgmrnet-v2-gpu-m4` version 1 (commit bc6e231, Internet off): outer splits 0-2 on one T4 and 3-4 on the other (`--outers`), joined at the end by `cgmr.fusion.merge_parts`** (it refuses overlapping or missing splits and parts from different code). Full grid (λ 0, 0.5, 1), 60 / 10 epochs, as frozen | One process was projected at 6-13 h, past the 12 h session limit at the top of the range. Every inner run sets its own seeds, so running outer splits apart changes no result. |
| Embeddings | **Every fit saves its validation and test patients' pooled embeddings** (128 values, float16, averaged over the 8 inference views) to `embeddings.npz`, for the trial-leakage test (protocol 7.5) | Listed as needed before Method 4's runs. They are computed after each fit from the fixed views, so they draw no random numbers and change no prediction. |
| Import | **As for B5 and B6: copy the run from the download, then `python -m cgmr.build_bundle --restore` before any use** | One ID scheme on the laptop. |

## Method 4's main run, E1 complete, S6 geometry (2026-11-28, inner-validation predictions only)

| Item | Result or decision | Reason |
|---|---|---|
| Run | **Finished in 146.6 min on 2 x T4: both parts exit 0, joined with no error.** The joined run records code hash 4f63014e, the v1.1 stamp, frozen, all 1,427 patients and both parts. Kaggle's originals stay in `outputs/runs/kaggle/gpu-m4`; the copy used is `runs/M4/primary`, real IDs restored (no pseudonym left in 17,124 inner and 1,427 outer rows). Embeddings: 34,248 x 128 (every fit's validation and test patients under all three λ), all finite | Early stopping ended runs at 14-21 epochs, so the run took far less than the 6-13 h projected: a Method 4 ablation needs about 2.5 h on 2 x T4. |
| Method 4 | **Inner C_strat 0.660 on average (0.664, 0.647, 0.664, 0.649, 0.677): above B1 (0.594) in 5 of 5 splits (+0.055 to +0.079, mean +0.066) and about level with B2 (0.655), above it in 3 of 5 (+0.009, -0.000, +0.009, -0.001, +0.010; mean +0.005).** λ chosen: 0 in splits 0, 1 and 4; 0.5 in splits 2 and 3 | The surface-profile network carries about as much signal as tumour size and more than Method 2 (0.620), which sees no absolute size. Whether it adds anything beyond size is E1's question and, finally, gate 3's. |
| E1 | **Complete with seven components: cross-fitted inner C_strat 0.674 on average (0.665, 0.661, 0.689, 0.672, 0.682), above B2 in 5 of 5 splits (+0.009, +0.013, +0.035, +0.022, +0.016; mean +0.019).** Weights: M4 0.12-0.28 (largest in splits 0 and 2), M2 0-0.22, B6 0.11-0.18, B3 0-0.16, B7 0.05-0.15, B5 0.09-0.15, B9 0-0.13 | Up from 0.664 with six components: Method 4 adds about 0.01, and the gain over size doubles to about 0.02, still inner only. |
| S6 geometry | **Three private Kaggle CPU kernels, one per setting, side by side: `taksimulhasandip/cgmrnet-v2-features-s6-remesh07`, `-s6-remesh15` and `-s6-smooth30`** (commit 6f09ef8, steps `s6_<setting>` of `kaggle/features_run.py`): the closed geometry (2 mm closing, second repair in the builder) under each setting for all 1,491 cases of the case table, like the default closed geometry. Estimated 1.6-3.3 h each from the robustness sample's per-patient times | One kernel would take about 7 h; three take about 3.3 h, well inside the 12 h limit, and CPU sessions use no GPU quota. Their folders have the robustness sample's names (`geometry/mamamia-expert_<setting>_close2`), so the downloads go to `outputs/geometry_s6/`, apart from the 200-patient folders the ICCs use. |
| Decision | **No change** | Descriptive: the representation choice and gate 3 follow the frozen rules (5.5, section 9). |

## Method 4's ablations on Kaggle (2026-11-28)

| Item | Result or decision | Reason |
|---|---|---|
| Config | **Every ablation fits only λ = 0, the main run's most often chosen λ (0 in splits 0, 1 and 4; 0.5 in splits 2 and 3)**, passed as `--configs lam0` and recorded in each run's config.json. **A3 (λ fixed at 0) runs too** | Protocol section 6, to save GPU time. A3's inner results equal the main run's λ = 0 config, but the main run kept outer-fold predictions only at each split's chosen λ, so without A3 the ablation table would lack λ = 0 test predictions in splits 2 and 3. |
| Run | **`taksimulhasandip/cgmrnet-v2-gpu-m4-ablations` version 1 (commit 8620329, Internet off): A1-A5 and S1-S4 from bundle version 2; job i runs on GPU i mod 2, so one T4 runs five ablations in turn and the other four.** About 1.1 GPU-hours each (the main run's λ = 0 fits took 67 GPU-minutes), so about 6 h | `kaggle/gpu_run.py` now spreads any number of jobs over the GPUs, and a crashed job does not stop the next. One session holds all nine well inside 12 h and costs about 6 of the week's 30 GPU-hours. |
| Check | **All nine variants ran end to end on the 80-patient synthetic set (λ = 0, 1 epoch, outer split 0, CPU), with the bundle's code (hash 4f63014e, identical to the laptop's): exit 0, 4 fits each, validation and test predictions and embeddings written, all finite, switches and grid recorded** | A crash on Kaggle would waste its slot. The Kaggle run was pushed while this check ran; every Kaggle job trains for about 70 minutes before it saves anything, so a fault found here would still have been caught in time. |
| S6 and S7 | **After S6's geometry is back: bundle version 3 = version 2 plus `geometry_inputs/<folder>/` for S6's three geometries and the automatic-mask closed geometry (profiles named by key; mesh QA cut to key and error, which S6 and S7 read to leave out patients whose build failed), made by `kaggle/extend_bundle.py`; then `--jobs m4s67`, one kernel of four jobs (about 2.5 h)** Tested on the automatic-mask geometry: the bundle's code keeps hash 4f63014e and S7 leaves out keys 324 and 778, as H6 did (1,425 patients) | S7 needs the automatic-mask geometry, which bundle version 2 does not hold; one bundle update serves both. The script lives outside `cgmr/`, so the S6 and S7 runs use the main run's code. |

## Both: Method 2 and Method 4 together (2026-11-28, before any Both result)

| Item | Decision | Reason |
|---|---|---|
| Gap | **Both had not been built.** The frozen final pipeline (5.5) chooses among Method 2, Method 4, Both and E1, but the freeze's list of code still to write left Both out | Found while estimating the remaining work. Without it the final-pipeline choice would miss one of its four frozen candidates. |
| Model | **`cgmr.both`: Method 2's instance MLP and Method 4's DGCNN, unchanged, side by side in the Method 1 frame. Their pooled patient embeddings (64 + 128 values) are concatenated, each half keeping its own dropout (0.2 and 0.3), and one linear layer gives f_img. The two encoders train together from scratch** | 5.5 says "concatenate the Method 2 and Method 4 patient embeddings". Training them together keeps the frame, batches, early stopping and paired B1 of every other model. Concatenating the separate runs' saved embeddings would fit the new layer on embeddings of the patients those encoders were trained on, and Method 2's runs saved none. |
| Inputs | **Each half reads its own main run's inputs: Method 2's habitat inputs from the unclosed expert geometry (`--habitat-geometry`), Method 4's surface profiles from the closed geometry (`--geometry`)** | 7.2 applies the 2 mm closing to B7 and Method 4, and Method 2 ran on the unclosed geometry. Both is then exactly the two frozen representations together. |
| Grid and schedule | **Method 2's grid (k 2, 3, 4 × λ 0, 0.5, 1: 9 configs), chosen by pooled inner-validation C_strat in each outer split; Method 4's schedule (60 epochs, patience 10) and learning rate 1e-3** | Every candidate of the final pipeline is tuned by inner CV within each split. Fixing k from Method 2's choices across splits would let other splits' inner folds, which hold this split's test patients, steer it; Method 2 chose k = 4 in three splits and k = 2 in two. The DGCNN is the costly half and set Method 4's schedule; no Method 2 fit passed 40 epochs, so Method 2's 100-epoch ceiling never mattered. |
| Embeddings, ablations | **No embeddings saved; A1-A5 allowed (`--variant`)** | The trial-leakage test (7.5) reads the shape features and Method 4's embeddings, not Both's. Protocol 6 runs A1-A5 on the final representation, which may be Both. |
| Code | **Method 2's pooled embedding is split out of its forward pass (`InstanceMIL.embed`: the same operations in the same order, so Method 2's results do not change), and the shared command line takes `--habitat-geometry`, refused for any model but Both.** 74 tests pass (2 new: Both starts exactly at B1, joins the two embeddings and runs A1; a nested run of Both stays paired with B1 and covers every patient) | The code hash changes to 8abfe470, so later runs of every model record it, S6 and S7 included (next section). |
| Run | **From version 3 of the private dataset (next section): a new bundle from the current commit with the closed profiles (`cgmr.build_bundle`), plus `geometry_inputs/mamamia-expert_default/habitat_inputs` (`kaggle/extend_bundle.py --habitats`: 1,491 files, 31 MB, no patient ID). Then `--jobs both`: outer splits 0-2 on one T4 and 3-4 on the other, about 7 h (108 fits on the busier T4 at Method 4's median of 224 s per fit; about 9 h if every fit took Method 4's longest, 310 s)** | One session, inside the 12 h limit, about 7 of the week's 30 GPU-hours. |
| Check | **Two end-to-end runs (k = 2, λ = 0, 1 epoch, outer split 0, CPU), both exit 0 with 4 fits and all predictions finite: (1) on the laptop with the full cohort and the real input folders: 1,427 patients, 1,142 inner and 285 test rows, 229-311 s per fit; (2) from a test bundle version 4 exactly as the Kaggle job runs it (bundle as working folder, the relative `--habitat-geometry`, pseudonymised tables; I-SPY1 only): 135 inner and 35 test rows, pseudonyms kept. Both runs record code hash 8abfe470, the laptop's, and pass the protocol v1.1 stamp check** | A crash on Kaggle would waste a 7-hour slot. |

## Connection loss: S6's geometry stays on Kaggle, one bundle for S6, S7 and Both (2026-11-28, before any S6, S7 or Both result)

| Item | Decision | Reason |
|---|---|---|
| Connection | The laptop lost its connection at 09:35 UTC. It came back at 09:58 slow and unstable: TLS handshakes took 1-6 s, every large Kaggle download broke after about 1 MB, and a download that resumed after each break managed about 20 KB/s | Downloading S6's three geometries (zips of 491, 672 and 1,079 MB) and uploading them again in a 760 MB bundle would have taken many hours. |
| S6 geometry | **All three kernels exit 0 with code 4f63014e (commit 6f09ef8) in 92-176 min, 1,491 patients each. remesh07: 1 error, 21 meshes repaired twice, 12 excluded from shape analyses; remesh15: 0 errors, 22 repaired twice, 4 excluded; smooth30: 0, 22, 2** (the default closed geometry: 0, 22, 1) | From each kernel's run.json. The patient whose remesh07 build failed sits out that S6 run (`fusion.without_inputs`), and the comparison with the main run uses the same patients, as for S7's empty masks. |
| S6 inputs | **S6's geometry stays on Kaggle: the S6 and S7 kernel attaches the three S6 kernels' outputs, and `kaggle/gpu_run.py` takes a geometry folder missing from the bundle from an attached output, extracting only `surface_profiles/` and `mesh_qa.csv`** (commit 3a93870; one new test) | Nothing has to cross the laptop's connection, and S6 needs only those files. The laptop copies can follow when the connection allows; no analysis needs them. |
| One bundle | **Version 3 of the private dataset holds the current code (8abfe470), the closed profiles, S7's automatic-mask profiles (1,489) and Method 2's habitat inputs for Both: 379 MB, one upload (`cgmr.build_bundle`, then `kaggle/extend_bundle.py --geometry <automatic-mask geometry> --habitats <unclosed expert geometry>`).** It replaces the planned version 3 (S6 and S7 on the old code) and version 4 (Both) | One upload instead of three transfers. |
| Kernels | **S6 alone (`--jobs m4s6`, kernel `cgmrnet-v2-gpu-m4-s6`, commit 809d76f), pushed at 10:43 UTC while version 3 was still uploading: three jobs, its geometry attached, about 2.2 h. S7 with Both (`--jobs both`, kernel `cgmrnet-v2-gpu-both-s7`): S7 and then Both's outer splits 3-4 on one T4, Both's 0-2 on the other, about 7 h, from version 3 (uploaded and ready at 10:46 UTC; the connection had recovered to about 1.8 MB/s).** Kaggle allows two batch GPU sessions at a time, so with the ablations running and S6 queued, the S7 and Both kernel is pushed by a retry every 5 minutes once one of them ends | The upload crawled at first (15-50 KB/s), and S6 needs nothing from it. S7 alone would leave a T4 idle for a whole session. |
| Code for S6 and S7 | **S7 runs code 8abfe470, not the main run's 4f63014e, and so may S6, if its queued session mounts version 3 rather than version 2 (each run's config.json records its code hash). Between the two versions only Both's additions changed: `--habitat-geometry` in the shared command line, Method 2's forward pass split in two, and the new `cgmr/both.py`. Method 4 run under both versions on the 80-patient synthetic set (outer split 0, λ = 0, 1 epoch, CPU, one thread) gives bit-identical test and inner predictions, B1 pairings and embeddings** | The aim was identical code. Identical outputs from the same seeds show the new version runs Method 4 exactly as the main run did. A1-A5 and S1-S4 still run 4f63014e from version 2. |

## Method 4 ablations: results (2026-11-28, inner-validation predictions only; descriptive)

| Item | Result or decision | Reason |
|---|---|---|
| Runs | **All nine variants exit 0 in 407.9 min on 2 x T4, from bundle version 2: code hash 4f63014e (the main run's), the v1.1 stamp, frozen, all 1,427 patients, none left out, λ = 0 only.** Kaggle's originals stay in `outputs/runs/kaggle/gpu-m4-ablations` (the 45 run files match `runs.zip` byte for byte); the copies used are `runs/M4-<variant>/primary`, real IDs restored (no pseudonym left in 5,708 inner rows each). Summary: `python -m cgmr.ablations --model M4` writes `outputs/ablations/M4_primary_inner.csv` | Section 6. A3 reproduces the main run's λ = 0 inner C_strat exactly (to six decimals) in splits 0, 1 and 4, where the main run chose λ = 0: another Kaggle session gives the same fits. |
| Reference | **Every variant fits λ = 0 only, so A3 (the full model at λ = 0) is the like-for-like reference. Against the main run, splits 2 and 3 also carry its choice of λ = 0.5 there, which beat λ = 0 by 0.003 and 0.009** | The main run chose its λ on these same inner predictions, so it starts slightly ahead in those two splits. The table gives both references. |
| Pattern | **A few kinetic channels beat all of them: kinetics at the surface only (S2) +0.013 over A3 and above the main run in 5 of 5 splits, the outer band (S4) +0.012 (4 of 5), the inner rim (S3) +0.009 (3 of 5). Geometry alone (S1) equals the full model (-0.000 against A3).** Dropping FiLM (A2) +0.004; concatenation (A1) and a jointly trained g_clin (A5) within ±0.002. Without B1's offset (A4) the score falls by 0.027 but stays above B1 in 5 of 5 splits (+0.036) | Descriptive and inner only. Method 4's signal sits mostly in the surface geometry, which carries tumour size: the full set of kinetic channels adds nothing to it, while a few add about 0.01. Unlike Method 2's, Method 4's image score beats B1 on its own. |
| Decision | **No change: Method 4 stays the full model (S5) as frozen; S2, S3 and S4 are not promoted** | As for Method 2: the best of nine variants, picked after seeing them, has an inner score biased upward, and the frozen pipeline (5.5) chooses only among Method 2, Method 4, Both and E1. Section 6 reports every ablation on the outer folds after G3. |

| Variant | Change | Inner C_strat | dC_strat over B1 (splits >= 0.02) | Against Method 4: mean (per split) | Against A3 (λ = 0): mean |
|---|---|---|---|---|---|
| Method 4 (S5) | Full model, λ chosen per split | 0.660 | +0.066 (5) | — | +0.002 |
| A1 | Concatenation fusion | 0.658 | +0.064 (5) | -0.002 (+0.010, +0.000, -0.000, -0.013, -0.008) | +0.000 |
| A2 | No FiLM | 0.662 | +0.068 (5) | +0.002 (-0.000, +0.004, +0.006, +0.003, -0.004) | +0.004 |
| A3 | λ = 0 | 0.658 | +0.064 (5) | -0.002 (0.000, 0.000, -0.003, -0.009, 0.000) | — |
| A4 | Image only, no g_clin | 0.630 | +0.036 (5) | -0.030 (-0.041, -0.012, -0.017, -0.031, -0.049) | -0.027 |
| A5 | g_clin trained jointly | 0.659 | +0.065 (5) | -0.001 (-0.004, +0.000, -0.007, -0.006, +0.013) | +0.002 |
| S1 | Geometry only (normals, curvature, positions) | 0.658 | +0.064 (5) | -0.003 (+0.001, -0.000, -0.012, +0.004, -0.006) | -0.000 |
| S2 | Geometry + kinetics at d = 0 | 0.670 | +0.076 (5) | +0.010 (+0.000, +0.022, +0.008, +0.013, +0.007) | +0.013 |
| S3 | Geometry + inner rim (d = −4 to 0) | 0.667 | +0.073 (5) | +0.007 (-0.006, +0.012, -0.000, +0.022, +0.006) | +0.009 |
| S4 | Geometry + outer band (d = 0 to +8) | 0.669 | +0.075 (5) | +0.009 (-0.001, +0.012, +0.010, +0.009, +0.016) | +0.012 |

## S6's first run failed; S7 and Both running (2026-11-28, before any S6, S7 or Both result)

| Item | Result or decision | Reason |
|---|---|---|
| S7 and Both | **`cgmrnet-v2-gpu-both-s7` version 1 (commit 809d76f, bundle version 3) was pushed by the retry at 14:47 UTC, once the ablations had ended, and started at once** | Kaggle's two-session limit, as planned. |
| S6, version 1 | **Queued from 10:43 to about 17:30 UTC, then stopped after 11 s with no surface profiles found for any of the three settings; it had mounted bundle version 2, the version current at its push. The feature kernels also keep their small tables outside the step zip (`tables/geometry/<name>/mesh_qa.csv`, written by `kaggle/features_run.py`), and `gpu_run.attached_geometry`, which looked for `mesh_qa.csv`, took that folder** | The local test had no such copy. Kaggle gave no reason for keeping the kernel queued for 7 h while the S7 and Both kernel started at once. |
| Fix | **The lookup now finds the folder that holds `surface_profiles/` (commit 221d3a5). The test has the tables copy (it fails on the old lookup and passes on the new one) and also covers a zip that Kaggle unpacked; 75 tests pass** | A one-line change in the one function that reads attached geometry. |
| S6, version 2 | **Pushed at 17:41 UTC from commit 221d3a5. It mounts bundle version 3, so S6 runs code 8abfe470, as S7 does** | Method 4 gives bit-identical results under both versions (the code row of the previous section). |

## Both and S7: results; the final pipeline picks E1 in every split (2026-11-29, inner-validation predictions only)

| Item | Result or decision | Reason |
|---|---|---|
| Runs | **S7 and Both exit 0 in 332.3 min on 2 x T4 (`cgmrnet-v2-gpu-both-s7` version 1, commit 809d76f), from bundle version 3: code hash 8abfe470, the v1.1 stamp, frozen. Both: all 1,427 patients, Method 2's 9-config grid in every split (180 inner fits), its two parts (splits 0-2 and 3-4) merged with exit 0. S7: 1,425 patients (keys 324 and 778 left out, as planned), λ = 0 only.** Kaggle's originals stay in `outputs/runs/kaggle/gpu-both-s7` (the 17 run files match `runs.zip` byte for byte); the copies used are `runs/Both/primary` and `runs/M4-S7-mamamia-auto_default_close2/primary`, real IDs restored (no pseudonym left) | Each run's outer-test predictions hold every patient once (checked on the pid and outer columns only; they stay sealed until gate 3). |
| Both | **Inner C_strat 0.658 on average (0.656, 0.645, 0.665, 0.650, 0.674): +0.064 over B1 (>= 0.02 in 5 of 5), level with B2 (+0.003, above in 3 of 5) and with Method 4 (-0.002, above in 2 of 5), above Method 2 in 5 of 5 (+0.038) and below E1 in 5 of 5 (-0.016).** Configs chosen: k = 2, 3, 2, 3, 4, all with λ = 0 | Trained together, the two encoders give what Method 4 gives alone: Method 2's habitat half adds nothing once the surface profiles are there. Same patients and runs throughout; every model's paired B1 prediction agrees to < 1e-4. |
| S7 | **Automatic masks: inner C_strat 0.649 (0.633, 0.643, 0.665, 0.640, 0.666), +0.054 over its own B1 (>= 0.02 in 5 of 5); -0.009 against A3 (expert masks, λ = 0) on the same 1,425 patients (-0.034, -0.004, +0.004, -0.000, -0.011; above in 1 of 5) and -0.012 against the main run.** `python -m cgmr.ablations --model M4` now includes it (`outputs/ablations/M4_primary_inner.csv`; the other rows unchanged) | Method 4 keeps most of its signal on a fully automatic pipeline and loses about 0.01, most of it in split 0; Method 2 lost nothing (H6, -0.001). S7's B1 is refitted without the two left-out patients, so it differs slightly from A3's (by up to 0.013, in those patients' strata, ISPY2 TNBC and Duke HER2+, and only in the splits whose training holds them); each model is scored on its own predictions for the same rows. |
| Final pipeline | **All four candidates now exist, and the frozen rule (5.5: in each outer split, the best pooled inner-validation C_strat among Method 2, Method 4, Both and E1) picks E1 in all five splits. Margins over the runner-up: 0.0003 (Method 4), 0.013 (Method 4), 0.024 (Both), 0.022 (Both), 0.006 (Method 4)** | Read from inner predictions only. Split 0 is a near tie, which the rule settles as written. The primary test (section 4) will use E1's outer predictions in every split. |
| Consequences | **E1 needs its external analysis before NACT-Pilot (the shortcut noted in `cgmr/ensemble.py`). LOTO and the external analysis choose the same way from their own inner runs (5.5), so after G3 all four candidates, and E1's seven components, run under LOTO** | No rule changes; this sets the work after G3. |
| Decision | **No change** | Descriptive and inner only: Both and S7 are read as they come out, and the representation choice follows the frozen rule. |

## S6's ±0.02 check: how it is read (2026-11-29, fixed after S6 ended and before any of its predictions was opened)

| Item | Result or decision | Reason |
|---|---|---|
| Reading | **For each of S6's three mesh settings (remesh07, remesh15, smooth30): the mean over the five outer splits of the pooled inner-validation C_strat, minus A3's (the default closed geometry at S6's λ = 0) on the same patients, must lie within ±0.02. The per-split differences and the comparison with the main run are reported beside it** | Protocol 7.4 names one inner-CV C_strat per setting and says neither per split nor on average; every inner summary in this log is read on the five-split mean, and single splits move by about ±0.01 even between variants that change little (A1 and A5 against the main run). A3 is the like-for-like default because S6, like every Method 4 ablation, fits λ = 0 only. remesh07's failed patient sits out, so that setting is compared on the same 1,426 patients. |
| If a setting falls outside | **Method 4 is reported as sensitive to that mesh setting (section 7.4 and the paper); nothing else changes** | The protocol attaches no action to the check, and Method 4 is now one of E1's components rather than the final pipeline. |
| Code | **`python -m cgmr.ablations --model M4 --reference A3` compares every variant with A3 on its own patients (columns `c_strat_A3`, `d_A3`; writes `outputs/ablations/M4_primary_inner_vs_A3.csv`); without `--reference` the summary is unchanged. One new test; 76 pass. The code hash changes to 314c55d2 (analysis code only)** | Closes "S6's ±0.02 check" in the list of code still to write, and gives the comparisons with A3 (the ablation table's last column, S7, S6) from the repo. |

## S6: results (2026-11-29, inner-validation predictions only)

| Item | Result or decision | Reason |
|---|---|---|
| Runs | **`cgmrnet-v2-gpu-m4-s6` version 2 (commit 221d3a5) waited in Kaggle's queue from 17:41 to about 21:06 UTC; then all three jobs exit 0 in 154.0 min on 2 x T4, from bundle version 3 (code 8abfe470, the v1.1 stamp, frozen), each reading its geometry from the attached S6 kernel's output; λ = 0 only. remesh07: 1,426 patients (key 1061, whose remesh07 build failed, left out); remesh15 and smooth30: all 1,427.** Kaggle's originals stay in `outputs/runs/kaggle/gpu-m4-s6` (the 15 run files match `runs.zip` byte for byte); the copies used are `runs/M4-S6-mamamia-expert_<setting>_close2/primary`, real IDs restored (no pseudonym left) | Each run's outer-test predictions hold every patient once (checked on the pid and outer columns only). The fixed lookup worked on Kaggle. |
| Check (7.4) | **Passed for all three settings. Mean inner C_strat minus A3's on the same patients: remesh07 +0.004 (0.663; per split -0.004, +0.010, -0.015, +0.022, +0.008), remesh15 +0.001 (0.659; -0.005, +0.002, -0.010, +0.016, +0.005), smooth30 +0.004 (0.662; -0.000, -0.000, +0.004, +0.025, -0.006). Against the main run: +0.002, -0.001, +0.002. All three stay at least 0.02 above B1 in 5 of 5 splits** | Read as fixed in the previous section and pushed before these predictions were opened (`python -m cgmr.ablations --model M4 --reference A3`). Two single splits go past 0.02, both in split 3 and both above the default: a per-split reading would not have been met there. Split 3 is where A3 sits lowest against the main run (-0.009, which chose λ = 0.5 there). |
| Decision | **No change: by the protocol's check, Method 4's inner score does not depend on the mesh settings; section 7.4 reports it with the per-split values** | The pre-declared reading decides; the split-3 moves are reported beside it, as declared. |

## The primary-test script (2026-11-29, before gate 3; outer folds sealed)

| Item | Result or decision | Reason |
|---|---|---|
| Script | **`python -m cgmr.primary_test` makes the final-pipeline choice (5.5) from inner-validation predictions and checks the chosen outer files without reading their predictions; `--unseal` runs the primary test (section 4) and is kept for gate 3. Output in `outputs/primary_test/`** | Closes "the primary-test script (G3)" in the list of code still to write. The choice and the check can run now; only the test opens the outer folds. |
| Final pipeline | **Reproduced from the repo: E1 in all five splits, by 0.0003, 0.013, 0.024, 0.022 and 0.006 over the runner-up (E1's inner C_strat 0.665, 0.661, 0.689, 0.672, 0.682)** | The same choice and margins as the one-off script behind the previous sections, now from committed code (`outputs/primary_test/final_pipeline.json`). |
| Ties | **A tie goes to the first candidate in the protocol's order: Method 2, Method 4, Both, E1** | The protocol is silent. That order puts the single representations before the ensemble, and the runners already settle grid ties by order. Fixed before any outer prediction is read; no split is tied (smallest margin 0.0003). |
| Reference | **B1's own run (`runs/B1/primary`, whose C_strat of 0.600 is disclosed). The script stops unless the final pipeline's paired B1 prediction matches it within a logit gap of 1e-4; the largest gap is 2.3e-7** | Section 4 compares with B1, and 5.2 says the paired predictions are B1's own per-run fits. The check shows they are, so either column gives the same test. |
| Test | **`metrics.bootstrap_delta`: dC_strat over the 1,427 pooled outer predictions; 2,000 resamples within trial x subtype x pCR cells; 95% percentile CI; seed 0, as for B1's disclosed CI. Success: lower bound > 0; clinically meaningful: dC_strat >= 0.03; informative null: upper bound < 0.03; inconclusive: lower bound <= 0 and upper bound >= 0.03** | Section 4 as written. Success and an informative null can hold together (a gain above 0 whose CI stays below 0.03); then both are reported, as the protocol words them. |
| Sealed check | **Run on 2026-11-29: 1,427 patients, each once, in B1's outer split, with B1's labels and paired prediction. It reads the inner predictions and, from the outer files, only the ID, label, split and `p_b1` columns (B1's prediction, the disclosed exception), never `p`** | Every check the test depends on can fail now, while nothing is unsealed. A unit test confirms that the sealed run never needs `p`. |
| Code | **One module (`cgmr/primary_test.py`) and 6 tests; 82 pass. The code hash changes to 66542da6** | Analysis code only; no model output changes. |
| Not in it | **The secondary analyses (AUC with DeLong, PR-AUC, per-subtype AUC, calibration, decision curves, subgroups, Holm), the run-to-run SD, LOTO's test per held-out trial and NACT-Pilot's** | Each is its own analysis. |
| Decision | **No rule changes. Gate 3 waits for the rest of the analysis code (the trial-leakage test, the secondary analyses, LOTO's and NACT-Pilot's tests, E1's external analysis), so that all of it is frozen before any outer prediction is read. Then the code is committed and tagged, and `python -m cgmr.primary_test --unseal` runs once** | Section 9: gate 3 freezes code, settings and selection rules, then runs LOTO and NACT-Pilot, which need that code. |
