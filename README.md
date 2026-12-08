# CGMRNet v2

Does pretreatment breast DCE-MRI predict pCR beyond receptor subtype and regimen? The study design, endpoints and every decision live in [protocol/PROTOCOL.md](protocol/PROTOCOL.md); why it differs from earlier plans is in [protocol/DECISIONS.md](protocol/DECISIONS.md). New to the project, or taking it over? Start with [docs/HANDOFF.md](docs/HANDOFF.md), then [docs/CGMRNet_v2_CONTEXT.md](docs/CGMRNet_v2_CONTEXT.md): status, data facts, code map and rules. The study's summary results (no patient-level rows) are in [results/](results/README.md), exported by `reports/export_results.py`.

## Layout

| Path | Contents |
|---|---|
| `cgmr/common.py` | paths (laptop and Kaggle), seeding, run locking (`config.json` with code and protocol hashes) |
| `cgmr/metrics.py` | tie-aware AUC and AP; pooled trial × subtype stratified concordance (primary endpoint); stratified bootstrap |
| `cgmr/data.py` | cohort table, fold table, split plans (`primary`, `loto`, `external`, whose test is NACT-Pilot) |
| `cgmr/b1_clinical.py` | B1 clinical logistic regression through the split plans |
| `cgmr/mamamia.py` | MAMA-MIA import (case IDs, chemotherapy classes, label check, NACT-Pilot's label-free inputs in `tables/external.csv`) and `load_case`: pre / early / last phase, slice axis first, 256² window, header spacing |
| `cgmr/sources.py` | the patients a builder processes (study cohort, or a Kaggle case table without labels) and where their images and masks are read |
| `cgmr/mincrop.py` | BreastDCEDL MinCrop reader: `(Z, 256, 256)` arrays, spacing from metadata (code tests) |
| `cgmr/geometry.py` | mask → mesh in mm, QA, shape features, curvature, kinetic maps, surface profiles, Method 2 voxel inputs |
| `cgmr/build_geometry.py` | runs the geometry pipeline over patients in parallel |
| `cgmr/baselines.py` | B2 (B1 + log size), B3 (LASSO on B1 + radiomics), B7 (B1 + ICC-stable shape) through B1's nested scheme |
| `cgmr/robustness.py` | ICC(3,1) of shape features between geometry settings; writes B7's `stable_features.json` |
| `cgmr/build_radiomics.py` | IBSI radiomics with MIRP: 3 phases + 3 kinetic maps × tumour and 0–5 mm shell, 1 mm isotropic |
| `cgmr/gates.py` | gates 1 and 2 from inner-validation predictions only |
| `cgmr/build_crops.py` | B5/B6 inputs: 3 largest tumour slices as RGB 224², and a 64 mm cube at 1 mm |
| `cgmr/b5_vit.py`, `cgmr/b6_resnet3d.py` | B5 (BreastDCEDL ViT-B/16, retrained) and B6 (3D ResNet-10), image only, in the shared loop |
| `cgmr/build_bundle.py`, `kaggle/` | Kaggle input bundle (keys, derived tensors, code, protocol), the GPU notebook, and the CPU feature kernel (`build_features_kernel.py`, `features_run.py`) |
| `cgmr/fusion.py` | Method 1 frame: residual fusion over frozen B1, FiLM, gated attention, ranking loss, stratum batches, nested CV |
| `cgmr/method2.py` | Method 2: fold-wise k-means habitats + 3D shells as MIL instances |
| `cgmr/method4.py` | Method 4: DGCNN on surface kinetic profiles, joint rotation/reflection augmentation, 8-view inference |
| `cgmr/both.py` | Both: Method 2's and Method 4's encoders trained together, their patient embeddings concatenated |
| `cgmr/trial_leakage.py` | trial-leakage test (protocol 7.5): the trial predicted from B7's shape features, the kinetic maps and Method 4's embeddings |
| `cgmr/build_reference.py` | the kinetic maps' quartiles over each crop's non-tumour tissue, for the reference-normalised sensitivity analysis (7.5) |
| `cgmr/secondary.py` | secondary analyses (protocol sections 1 and 4): every model against B1, H3, AUC (DeLong), calibration, decision curves, subgroups, run-to-run SD; outer predictions read only with `--unseal` at gate 3 |
| `cgmr/b5_published.py` | the B5 consistency check: the BreastDCEDL authors' released ViT predictions against B5's inner-validation predictions on the patients outside BreastDCEDL's training split |
| `cgmr/h2_test.py` | H2 (protocol section 4): LOTO's dC_strat per held-out trial and NACT-Pilot's descriptive dC_strat (`--analysis loto` or `external`); held-out predictions and NACT-Pilot's labels read only with `--unseal`, once, after the gate-3 runs |
| `docs/novelty_search.py` | the novelty search for Method 4's claim: fixed queries in PubMed, Europe PMC, arXiv and OpenAlex, with citation snowballing; records and screening in `docs/novelty_search.csv` (a rerun keeps the screening) |
| `reports/gate3_readings.py` | gate-3 readings written after the freeze (descriptive): ablations and trial-leakage variants on the outer folds, and the image models against B2 |
| `reports/paper_tables.py`, `reports/paper_figures.py` | the paper's six tables and four figures (protocol section 10) from the frozen outputs, into `outputs/paper/` |
| `reports/bcr_figures.py`, `reports/bcr_diagram_assets.py`, `reports/xai_method4.py`, `reports/bcr_evidence.py` | the Breast Cancer Research manuscript (written after the freeze, descriptive): its supplementary evidence (per trial and subtype, against tumour size, size-matched pairs, every model under LOTO; `outputs/paper/evidence/`), its data figures to the Springer artwork rules, the image elements of its two PowerPoint diagrams, and the explanation of Method 4 from one network retrained with the frozen code (attention, gradient x input, occlusion; outputs in `outputs/paper/xai/`). The manuscript itself is kept outside the repository, in `C:\BDCL\paper_BCR` |
| `reports/size_agreement.py` | post hoc, descriptive: how far the 3D tumour size (B2's mesh volume and diameter, and the closed mesh of B7 and Method 4) moves from the original expert mask, from BreastDCEDL's annotation and from the automatic masks (Bland-Altman on log ratios, ICC(A,1), CCC, bootstrap CIs), plus synthetic shapes of known size; outputs in `outputs/paper/size_agreement/` (Table S13, Fig. S4) |
| `tests/` | metric, fold, synthetic-shape and training-frame tests (B1 pairing, ranking loss, batches, rotations) |

## Run order (laptop)

```bash
.venv/Scripts/python.exe -m pytest -q -p no:warnings tests/
```

```bash
.venv/Scripts/python.exe -m cgmr.data
```

```bash
.venv/Scripts/python.exe -m cgmr.b1_clinical
```

Features (geometry, crops, robustness settings, radiomics) are built on Kaggle from MAMA-MIA's own images and expert masks; the kernel carries keys, trials and MAMA-MIA case IDs only:

```bash
.venv/Scripts/python.exe kaggle/build_features_kernel.py --username <kaggle user> --name main --steps geometry crops robustness --out <empty folder>
```

```bash
kaggle kernels push -p <that folder>
```

Unpack the zips from the kernel output into `C:/BDCL/outputs`. On the laptop the same builders run with `--mama-mia-root <folder>` (default `C:/BDCL/data/mama_mia`), or with `--mask-source breastdcedl --trials ispy1` for MinCrop code tests.

```bash
.venv/Scripts/python.exe -m cgmr.method2 --geometry C:/BDCL/outputs/geometry/<source>_default
```

Baselines, after geometry (default, plus the robustness settings) and radiomics:

```bash
.venv/Scripts/python.exe -m cgmr.robustness --default C:/BDCL/outputs/geometry/<source>_default --perturbed C:/BDCL/outputs/geometry/<source>_erode1 C:/BDCL/outputs/geometry/<source>_dilate1
```

```bash
.venv/Scripts/python.exe -m cgmr.baselines --model B7 --geometry C:/BDCL/outputs/geometry/<source>_default --stable C:/BDCL/outputs/robustness/<source>_default/stable_features.json
```

```bash
.venv/Scripts/python.exe -m cgmr.gates --gate 1
```

GPU models (B5, B6, Method 4) run on Kaggle from a bundle; build it after the crops, and upload it only after the licence check:

```bash
.venv/Scripts/python.exe -m cgmr.build_bundle --geometry C:/BDCL/outputs/geometry/<source>_default --crops C:/BDCL/outputs/crops/<source> --bundle C:/BDCL/kaggle_bundle
```

Then run `kaggle/cgmrnet_v2_gpu.ipynb` with the bundle attached as `cgmrnet-v2-tensors` and unpack its `runs.zip` into `C:/BDCL/outputs`.

To measure GPU speed without any patient data, build and push the synthetic timing check (random tensors with the real shapes, 1,450 synthetic patients, 2 epochs per run):

```bash
.venv/Scripts/python.exe kaggle/build_timing_kernel.py --username <kaggle user> --out <empty folder>
```

```bash
kaggle kernels push -p <that folder> --accelerator NvidiaTeslaT4
```

Ablations (protocol section 6) add `--variant <ID>` to a Method 2 or Method 4 command, for example `--variant A1`; each writes to `runs/<model>-<ID>`.

Method 4 runs the same way (`python -m cgmr.method4 --geometry …`) on Kaggle's GPUs, and so does Both (`python -m cgmr.both --geometry <closed geometry> --habitat-geometry <Method 2's geometry>`). Each writes `inner_predictions.csv` (every config and inner run, with B1's paired prediction), `selection.json` and `predictions.csv` (outer-fold test predictions).

Defaults: `--data-root C:/BDCL/data` (metadata, v1 audit, `mama_mia/`, `extracted/`), `--output-dir C:/BDCL/outputs`, `--mask-source mamamia-expert`. On Kaggle the defaults switch to `/kaggle/input/cgmrnet-v2-tensors` and `/kaggle/working`.

## Notes

- Mesh files (`.ply`) store coordinates in array order `(z, y, x)` mm, so axes look swapped in MeshLab; shapes are correct.
- Until MAMA-MIA masks arrive, geometry runs on BreastDCEDL I-SPY masks to build and test the code only. Those outputs are not study data.
- Training scripts print only epochs and timings. Outer-fold test predictions stayed sealed, unsummarised, until gate 3 (protocol section 9), which opened them once on 2026-11-30; the primary test and the secondary analyses are not rerun with `--unseal`.
- Patient-level files never leave the laptop. Only derived tensors with integer keys go to a private Kaggle dataset (protocol section 8).
