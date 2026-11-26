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
