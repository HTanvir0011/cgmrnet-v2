# CGMRNet v2: handoff for the next agent (2026-12-02)

Read this first, then `protocol/PROTOCOL.md` > `protocol/DECISIONS.md` > `docs/CGMRNet_v2_CONTEXT.md` (that is the
order of authority; this file is only the entry point). Everything below was true on 2026-12-02.

## 1. The project in one paragraph

Does pretreatment breast DCE-MRI rank patients by pathologic complete response (pCR) better than a clinical model
**within the same trial and receptor subtype**? Pre-specified, protocol frozen 2026-11-27 (v1.1, SHA-256 stamped),
1,427 patients from three public neoadjuvant trials (I-SPY2 980, Duke 277, I-SPY1 170, via MAMA-MIA) plus NACT-Pilot
(64) as the untouched external cohort. Primary end point C_strat: concordance over pCR/non-pCR pairs that share trial
and subtype. The candidate method, Method 4 (M4), is a DGCNN point-cloud network that reads wash-in, washout and SER
sampled along normals of 2,048 tumour-surface points (-4 to +8 mm), added to the frozen clinical logit (residual
fusion, alpha from 0, FiLM on HR x HER2). Ten image models in one nested CV design; final pipeline chosen by a frozen
rule (it chose the stacked ensemble E1 in all five splits).

**Answer:** imaging helps within trials, but tumour size alone gives the same gain, the margin kinetics add nothing,
and the gain does not transfer to unseen trials. The study is finished; the paper is written.

## 2. Main results (all in `results/`, numbers unedited)

| Result | Value |
|---|---|
| Primary: final pipeline (E1) vs clinical B1 | C_strat 0.659 vs 0.600, +0.059 (95% CI +0.024 to +0.092), p = 0.003: pre-declared success |
| Tumour size (B2 = B1 + log volume + log diameter) | 0.658; final pipeline vs B2 +0.001 (-0.020 to +0.021); size adds within every subtype (HR+/HER2- +0.080, HER2+ +0.035, TN +0.056); no model beats B2 in any trial, subtype, or on size-matched pairs |
| M4 surface network | +0.057 over B1; +0.047 over Method 2 (H3 supported); without kinetic channels -0.002 (S1) |
| Ablations | no input or fusion ablation moves C_strat > 0.008 except removing the clinical model (A4: M4 -0.025, M2 -0.048) |
| Transfer (H2, leave-one-trial-out) | pooled +0.006 (-0.028 to +0.040), C_strat 0.556 vs 0.550; every image model loses in held-out I-SPY1; B7 (shape) transfers best (+0.032) |
| NACT-Pilot (external, opened once) | -0.101 (-0.304 to +0.080), 11 pCR: too imprecise to read |
| Pooled AUC | B1 0.707, final 0.726 (published MRI models 0.74-0.89) |
| BreastDCEDL check | the authors' released ViT predictions: AUC 0.52 (0.46-0.58) on 349 patients outside its training split |
| Trial leakage | the trial is predictable from kinetic maps and M4 embeddings (AUC 0.90); sensitivity analyses change C_strat < 0.011 |

## 3. Where everything is

| What | Where |
|---|---|
| Code, protocol, decisions, summary results | `C:\BDCL\cgmrnet_v2` = private GitHub `HTanvir0011/cgmrnet-v2` (branch `main`); venv `.venv` (Python 3.14, CPU PyTorch) |
| Manuscript (Breast Cancer Research) | `C:\BDCL\paper_BCR` = private GitHub `HTanvir0011/cgmrnet-v2-paper`; status and rebuild steps in `notes/REVISION_STATUS.md` |
| Submission files | `C:\BDCL\paper_BCR\submission\` (Manuscript PDF/review PDF/Word, Additional files 1-3, cover letter, LaTeX zip, figures) |
| Full outputs, patient-level | local `C:\BDCL\outputs` (about 5.6 GB); on Kaggle with pseudonymous keys: private datasets `taksimulhasandip/cgmrnet-v2-analysis` (631 files: runs, predictions, features, tests) and `taksimulhasandip/cgmrnet-v2-geometry` (25,473 files: meshes), both checked file by file |
| Summary results (no patient rows) | `cgmrnet_v2/results/` (exported by `reports/export_results.py`; `MANIFEST.csv` lists what was left out and why) |
| Data | `C:\BDCL\data` (MAMA-MIA clinical table, BreastDCEDL MinCrop for code tests, BreastDCEDL predictions/weights); images come from the Kaggle copy `lethanhbinh2003/mama-mia-2025` |
| Patient ID mapping (keys <-> real IDs) | `C:\BDCL\outputs\tables\cohort.csv`, `external.csv`: local only, never upload |
| v1 project and backup | Google Drive `G:\.shortcut-targets-by-id\...\CGMRNet` and `...CGMRNet_COMPLETE_BACKUP_20260923T122133Z`: **read-only** |
| Shared supervisor plan doc | https://claude.ai/artifact/9G4PJEdzByLW4FGscVU4gs (private until the owner shares it) |
| Kaggle CLI | `C:\Users\Asus\AppData\Local\Python\pythoncore-3.14-64\Scripts\kaggle.exe`, token at `~/.kaggle/access_token` (account taksimulhasandip) |
| LaTeX | MiKTeX at `%LOCALAPPDATA%\Programs\MiKTeX\miktex\bin\x64`; Word via COM; pandoc at `%LOCALAPPDATA%\Pandoc\pandoc.exe` |

## 4. Hard rules (the owner set these; do not relax them)

1. **Secrets:** never print, copy or commit the Kaggle tokens (`C:\BDCL\APi token.txt`, `~/.kaggle/access_token`) or any signed URL. The owner's e-mail is private.
2. **Kaggle accounts:** use only **taksimulhasandip** (ACC3). Do not touch its unrelated "KrishiNexus" items. **Never run `kaggle datasets list --mine` or `kaggle kernels list --mine`.** Do not use `asirintisarsami`; `amzadhossenrifat` was removed; leave the "E2 ..." kernels on `masudhasansakib` (ACC1, which holds the v2 feature-kernel outputs ACC3 cannot read) alone. Do not delete kernels or datasets without the owner's OK.
3. **Patients:** patient-level files are confidential. Nothing with a real patient ID (TCIA `ACRIN-6698-...`, `Breast_MRI_...`, MAMA-MIA `ISPY2_...`, `DUKE_...`, `NACT_...`) leaves the laptop: Kaggle gets `k<key>` pseudonyms (`cgmr/build_bundle.py`, `kaggle/pack_outputs.py`). Never try to re-identify anyone. Raw images and masks are not redistributed (CC BY-NC 4.0, public at MAMA-MIA/TCIA).
4. **Protocol:** frozen; changes only through its deviation log. Outer folds and NACT-Pilot have been opened once (gate 3, H2): **never rerun anything with `--unseal`**.
5. **Read-only:** the v1 Drive folder and the backup.
6. **Git:** commit and push when the owner asks (they asked for every step to be committed and pushed). **No AI co-author lines in commit messages** (the owner's paper guide). Manuscript files stay out of `cgmrnet-v2`, which may go public; they live in `cgmrnet-v2-paper`.
7. **Paper guide:** one `.tex` file, no `\input`; figures in PowerPoint for diagrams (white boxes, coloured borders, few boxes, little text, fill only on the smallest units, real network elements); Arial 8 pt, NPG colours, final pipeline red; captions with no title inside images.
8. **Downloads** need the owner's OK and go into a new, empty folder. Never enter passwords, create accounts or keys.
9. **Decisions:** the owner lets the agent make final project calls; record each in `protocol/DECISIONS.md` with its reason, then state it plainly.

## 5. The manuscript

- Breast Cancer Research (BMC, Springer Nature, Q1), Springer template `sn-jnl` two-column reading build, **15 full pages plus two references on a 16th** (owner kept 15 on 2026-12-01, then kept the 16th page on 2026-12-09 for the size-agreement text), plus a 5-page Additional file 1 (Tables S1-S13, Figs S1-S4; S13 and S4, the 3D size against the original segmentation, are post hoc: `reports/size_agreement.py`, branch `posthoc/size-agreement`).
- Title: "Tumour size explains the gain of pretreatment DCE-MRI over clinical factors in predicting pathologic complete response within breast cancer subtypes: a pre-specified multi-trial study".
- Revised 2026-12-01 for the supervisor: findings-led Results, ablation study (Table 4), comparison table of published models (Table 1, numbers from abstracts only), three-lessons Discussion, Conclusions with the real comparison.
- Rebuild everything: `powershell -File C:\BDCL\paper_BCR\build.ps1` (compiles, tests the zip in empty folders, makes the Word file with `notes/make_docx.py`). Data figures: `cgmrnet_v2/reports/bcr_figures.py --out C:\BDCL\paper_BCR\latex`; evidence: `reports/bcr_evidence.py`; supplement tables: `paper_BCR/notes/make_supp_tables.py` then `build_supplement.py` (never edit `supplement.tex` by hand).
- **Open before submission** ([TODO] in the files): author names, affiliations, e-mails, ORCIDs; ethics wording; funding; contributions; acknowledgements; the AI-use sentence; the public code URL; supervisor sign-off on the post hoc analyses and the framing; deviation-log entries (framing change, journal change, post-freeze scripts, retrained XAI network); check the MAMA-MIA challenge range 0.46-0.57 against its published version; compare the Kaggle MAMA-MIA copy with the Synapse release; rerun `docs/novelty_search.py` and repeat the query in Google Scholar by hand.

## 6. Loose ends

- Kaggle: six private test datasets from debugging (`cgmrnet-v2-upload-test`, `-test2` ... `-test6`); the owner has not yet said whether to delete them. The names `cgmrnet-v2-outputs` and `cgmrnet-v2-results` are dead (never created).
- GitHub: an empty private repo `HTanvir0011/cgmrnet-v2-data` waits for the owner to delete it (the CLI login lacks the `delete_repo` scope; granting it is the owner's call).
- The `~/.kaggle/access_token` file was once renamed to `access_token.taksimulhasandip.bak` outside the session; the owner approved restoring it. If Kaggle says "Authentication required", check that first and ask before changing it.

## 7. Pitfalls already hit (save yourself the time)

- **Shell:** PowerShell 5.1 by default. `Get-Content`/`Set-Content` round trips can mangle UTF-8; edit files with Python or the Edit tool. Bash heredocs break on LaTeX backslashes: write scripts to files.
- **Kaggle uploads:** Kaggle unpacks uploaded zips in place. If an archive's files collide with files beside it, the dataset is silently never created (`datasets status` keeps answering 403 and the page 404). `pack_outputs.py` now leaves out archives already unpacked beside them. A 403 on `datasets status` also means "not created yet".
- **Kaggle IDs:** runs made on Kaggle carry `k<key>`; put real IDs back on the laptop with `python -m cgmr.build_bundle --restore <run>` before any use.
- **LaTeX (sn-jnl):** the reference list is set with `\bibfont` footnotesize; `\scriptsize` makes it longer in this class. `@misc` dataset entries need `note` and `url` to print year and DOI. Install `cm-super` to avoid Type 3 fonts.
- **build.ps1** turns every `.docx` in `submission/` into PDF except `Manuscript.docx` (so the LaTeX `Manuscript.pdf` is not overwritten).
- **GitHub size:** binary meshes do not compress; keep large data on Kaggle, not GitHub.

## 8. If you are asked to continue

Typical next asks: finish the [TODO]s and submit; respond to reviewers (rerun nothing sealed; new analyses are post hoc and must be labelled so); make `cgmrnet-v2` public at release (check `results/` and the history hold no patient-level file first); clean up the Kaggle test datasets once the owner says so.
