# CGMRNet v2 — Supplemental Engineering, Mathematical & Kaggle Context

**Status:** Companion specification to `CGMRNet_v2_CONTEXT.md` (Last updated: 2026-11-08).  
**Instructions for AI Assistants (Claude):** Read `CGMRNet_v2_CONTEXT.md` first for the core study design, LOTO validation rules, and 14-week schedule. Treat this supplemental file as the authoritative specification for **compute execution (Local Laptop + Kaggle Cloud)**, **mathematical bug fixes**, **feature normalization**, and **high-impact architectural upgrades**. Whenever implementing Phase 1 through Phase 6 code, enforce the safeguards and tensor contracts defined below.

---

## 1. Hybrid Compute Architecture (Local 3D Geometry $\to$ Kaggle Dual-GPU Training)

To comply with **Rule 10 (Patient Confidentiality)**, bypass Kaggle's $20\text{ GB}$ working disk ceiling, and avoid headless OpenGL rendering crashes while maximizing training throughput, CGMRNet v2 uses a strict split-compute workflow:

### 1.1 Machine Roles
1. **Local Windows 11 Laptop (CPU + MeshLab Desktop):**
   - Holds the raw $23.5\text{ GB}$ BreastDCEDL NIfTI archives and MAMA-MIA masks.
   - Runs **Phase 1 (Steps 1.1–1.8)**: cross-correlation mask alignment, marching cubes, PyMeshLab topological repair, Taubin smoothing ($\lambda = 0.5$, $\mu = -0.53$, $10$ iterations), Open3D Poisson-disk sampling ($2,048$ points), $3\text{D}$ Euclidean distance transforms, and kinetic map sampling.
   - Exports a compact ($< 1.5\text{ GB}$), fully anonymized tensor bundle containing **zero raw NIfTI volumes or patient identifiers** beyond integer `pid`.
   - Performs **Phase 5** visual QA and final high-resolution MeshLab surface attention renders using weights exported from Kaggle.

2. **Kaggle Cloud (`NVIDIA T4 x2`, $30\text{ GB}$ combined VRAM, Linux):**
   - Mounts the anonymized pre-computed tensor bundle as a **Private Kaggle Dataset** (`/kaggle/input/cgmrnet-v2-tensors/`).
   - Runs **Phases 2, 3, 4, and 6** (Baselines B1–B7, Method 1 residual fusion, Method 2 habitat/shell MIL, Method 4 DGCNN surface profiles, and the one-shot NACT-Pilot test).
   - Uses pure PyTorch (`torch.cdist` for dynamic graph k-NN) so **no C++ 3D libraries (`open3d`, `pymeshlab`, `torch-geometric`) are required during GPU training sessions**.
   - Runs two independent seeds or outer LOTO folds in parallel across `cuda:0` and `cuda:1` via `torch.multiprocessing` or dual background subprocesses, cutting wall-clock training time by $50\%$.

### 1.2 Rule 5 Compliance Across the Local-to-Kaggle Boundary
- **No Global Scaling Before Split:** Local feature extraction scripts must **never** apply dataset-wide z-scoring, quantile scaling, or k-means clustering across all $1,450$ patients.
- **Method 2 (Kinetic Habitats + Shells):** Locally extract and save per-patient subsampled intratumoral voxel kinetic vectors (`[N_vox, 3]` in `float16`) and pre-aggregated $3\text{D}$ peritumoral shell statistics ($0\text{--}3\text{ mm}$, $3\text{--}6\text{ mm}$, $6\text{--}10\text{ mm}$). Inside the Kaggle training loop, fit `MiniBatchKMeans` and `StandardScaler` **strictly on the active inner/outer training fold** before transforming validation/test patients.
- **Headless QA Fallback:** If `open3d.visualization.rendering.OffscreenRenderer` fails on Windows or Linux headless environments, automatically fall back to a `matplotlib` $3$-plane orthogonal contour projection (`XY`, `YZ`, `XZ` center-of-mass slices with mesh intersection vertices overlaid).

---

## 2. Mandatory Mathematical & Architectural Safeguards

When writing training and preprocessing code in `src/`, Claude must implement the following five safeguards to prevent silent gradient starvation, `NaN` propagation, and trial-shortcut leakage.

### 2.1 Safeguard 1: Solving the $\alpha = 0$ Cold-Start Gradient Trap (Method 1)
In the residual formulation:
$$\text{logit}_i = g_{\text{clin}}(\mathbf{x}_i) + \alpha \cdot f_{\text{img}}(\text{bag}_i \mid \text{HR}_i, \text{HER2}_i)$$
initializing $\alpha = 0$ causes the gradient with respect to the imaging encoder parameters $\theta_{\text{img}}$ from the binary cross-entropy loss ($\mathcal{L}_{\text{BCE}}$) to vanish at epoch $0$:
$$\frac{\partial \mathcal{L}_{\text{BCE}}}{\partial \theta_{\text{img}}} = \frac{\partial \mathcal{L}_{\text{BCE}}}{\partial \text{logit}_i} \cdot \alpha \cdot \frac{\partial f_{\text{img}}}{\partial \theta_{\text{img}}} = 0$$

**Mandatory Implementation:**
1. **Two-Stage Warmup Schedule:**
   - **Stage A (Epochs $1$ to $5$):** Freeze $\alpha = 0$ in the BCE path and train $\theta_{\text{img}}$ exclusively using the within-subtype pairwise margin ranking loss $\mathcal{L}_{\text{rank}}$ computed directly on $f_{\text{img}}$ outputs:
     $$\mathcal{L}_{\text{rank}} = \frac{1}{|\mathcal{P}_{\text{sub}}|} \sum_{(i,j) \in \mathcal{P}_{\text{sub}}} \max\left(0, m - \left(f_{\text{img}}(i) - f_{\text{img}}(j)\right)\right)$$
     where $\mathcal{P}_{\text{sub}} = \{(i,j) : y_i = 1, y_j = 0, \text{subtype}_i = \text{subtype}_j\}$ and margin $m = 0.5$.
   - **Stage B (Epoch $6+$):** Unfreeze $\alpha$ (initialized to $\alpha_0 = 0.1$ or learned via a softplus-constrained scalar with learning rate $10^{-3}$) and optimize the joint objective:
     $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{BCE}}(\text{logit}, y) + \lambda \mathcal{L}_{\text{rank}}(f_{\text{img}}, y)$$
2. **Batch-Wise Orthogonal Projection (Optional Ablation A6):**
   - To guarantee $f_{\text{img}}$ does not re-learn clinical volume or subtype shortcuts, project the penultimate imaging embedding $\mathbf{z}_{\text{img}} \in \mathbb{R}^D$ orthogonal to the clinical feature subspace within each mini-batch before the final linear head.

### 2.2 Safeguard 2: Missing Inner-Rim Samples & Binary Validity Masking (Method 4)
Sampling along the inward normal at $d \in \{-4, -2\}\text{ mm}$ frequently exits the contralateral wall of thin, flat, or highly spiculated tumors, or crosses into non-tumor tissue.
- **Never** leave `NaN` values in the tensor and **never** use raw zero-imputation alone (which conflates thin geometry with non-enhancing necrotic tissue).
- **Mandatory Implementation:**
  1. For inward offsets ($d < 0$) where the query coordinate $\mathbf{x}(d) = \mathbf{p} + d \cdot \mathbf{n}$ falls outside the binary tumor mask ($M(\mathbf{x}(d)) = 0$), clamp the kinetic value to the nearest valid interior point along the normal ray (or $d = 0\text{ mm}$) **and** record a binary validity flag $v(d) \in \{0, 1\}$.
  2. Concatenate the $2$ inward validity flags ($v_{-4}, v_{-2}$) to the per-point feature vector so DGCNN explicitly distinguishes true intratumoral kinetics from thin boundary geometry.

### 2.3 Safeguard 3: Joint $\text{SO}(3)$ Rotation & Reflection of Coordinates and Normals
Each surface point in Method 4 contains both centroid-relative spatial coordinates $\mathbf{p}_i \in \mathbb{R}^3$ and an outward unit normal vector $\mathbf{n}_i \in \mathbb{R}^3$.
- **Mandatory Implementation:** During training augmentation ($\pm 15^\circ$ rotation around the longitudinal Z-axis and random left-right reflection), construct the orthogonal transformation matrix $\mathbf{T} = \mathbf{F} \mathbf{R}_z(\theta) \in \mathbb{R}^{3 \times 3}$ (where $\mathbf{F} = \text{diag}(1, 1, \pm 1)$ in $(z, y, x)$ coordinates) and apply $\mathbf{T}$ simultaneously to **both** positions and normals:
  $$\mathbf{p}_i' = \mathbf{T} \mathbf{p}_i + \boldsymbol{\epsilon}, \quad \mathbf{n}_i' = \frac{\mathbf{T} \mathbf{n}_i}{\|\mathbf{T} \mathbf{n}_i\|_2}$$
  where $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \sigma^2 \mathbf{I})$ with $\sigma = 0.2\text{ mm}$. Never add translational jitter $\boldsymbol{\epsilon}$ to the unit normal vector.

### 2.4 Safeguard 4: Inter-Trial Kinetic Timing & Anisotropy Normalization
Because I-SPY uses post-contrast phases $(0, 2, \min(\text{last}, 6))$ and Duke uses $(0, 1, \text{final})$, raw washout and SER values exhibit systematic covariate shift across trials. Additionally, slice thickness ($2.0\text{--}3.0\text{ mm}$) is roughly $2.8\times$ coarser than in-plane resolution ($0.7\text{--}0.8\text{ mm}$).
- **Mandatory Implementation:**
  1. **Parenchymal Reference Normalization:** Compute each patient's median and interquartile range (IQR) of wash-in and washout within their outer peritumoral shell ($+6\text{ to }+10\text{ mm}$, excluding non-tissue background voxels where pre-contrast intensity is near zero). Provide both raw clipped kinetic profiles and background-normalized kinetic profiles as a configurable switch in `configs/`.
  2. **Anisotropy Audit:** When running the trial-leakage test (Section 7.7 of main context), explicitly check whether the Z-component of the outward normal ($|n_z|$) correlates with kinetic profile smoothness. If trial predictability AUC exceeds $0.65$, enable isotropic $1.0 \times 1.0 \times 1.0\text{ mm}^3$ image and mask resampling prior to marching cubes.

### 2.5 Safeguard 5: Cross-Trial Chemotherapy Regimen Harmonization
I-SPY2 includes experimental targeted arms not present in I-SPY1 or Duke.
- **Mandatory Implementation:** Map raw drug strings from MAMA-MIA into binary multi-hot mechanistic indicators shared across cohorts before fitting B1 ($g_{\text{clin}}$):
  - `chemo_anthra_taxane` (standard backbone)
  - `chemo_anti_her2` (trastuzumab, pertuzumab, T-DM1, neratinib, etc.)
  - `chemo_platinum_parp` (carboplatin, veliparib, talazoparib, etc.)
  - `chemo_immunotherapy` (pembrolizumab, durvalumab, etc.)
  - `chemo_other_targeted` (AKT, HSP90, IGF1R inhibitors, etc.)
- Any drug class with zero variance in the training fold must be masked out automatically.

---

## 3. High-Impact Novelty & Quality Upgrades (Pre-Declared Extensions)

Include the following three methodological upgrades in the codebase and pre-declare them in `protocol/PROTOCOL.md` before Gate 1:

### 3.1 Upgrade 1: Trans-Boundary Kinetic Gradients (Method 4 Feature Engineering)
Rather than relying solely on raw kinetic samples at $d \in \{-4, -2, 0, +2, +4, +6, +8\}\text{ mm}$, explicitly compute directional finite differences across the $d = 0\text{ mm}$ tumor-stroma interface for each kinetic map $K \in \{\text{WashIn}, \text{Washout}, \text{SER}\}$:
1. **Trans-Boundary Jump (First Difference across $d = 0\text{ mm}$):**
   $$\Delta_{\text{bound}} K = K(+2\text{ mm}) - K(-2\text{ mm})$$
2. **Peritumoral Decay Slope:**
   $$\Delta_{\text{peri}} K = K(+6\text{ mm}) - K(+2\text{ mm})$$
3. **Boundary Curvature of Kinetics (Second Difference at $d = 0\text{ mm}$):**
   $$\Delta^2_{\text{bound}} K = K(+2\text{ mm}) - 2K(0\text{ mm}) + K(-2\text{ mm})$$

Adding these $9$ biophysical gradient features ($3\text{ maps} \times 3\text{ operators}$) plus the $2$ inward validity flags brings the Method 4 per-point feature vector from $29$ to **$40$ channels**:
- Channels $0\text{--}20$: Raw clipped kinetic values ($3\text{ maps} \times 7\text{ offsets}$)
- Channels $21\text{--}29$: Trans-boundary kinetic gradients ($3\text{ maps} \times 3\text{ finite differences}$)
- Channels $30\text{--}31$: Binary inward validity flags ($v_{-4}, v_{-2}$)
- Channels $32\text{--}33$: Shape index and curvedness ($2$)
- Channels $34\text{--}36$: Outward unit normal $(n_z, n_y, n_x)$ ($3$)
- Channels $37\text{--}39$: Centroid-relative coordinates $(p_z, p_y, p_x)$ in $\text{mm}$ ($3$)
*(Note: Ablations S1–S7 can slice subsets of these $40$ channels via a configuration mask without regenerating files).*

### 3.2 Upgrade 2: Core-to-Margin Cross-Attention (Experiment H4+S5 Fusion)
In Phase 4, when combining Method 2 (internal kinetic habitats) and Method 4 (surface boundary profiles), provide a **Core-to-Margin Cross-Attention** module alongside simple branch concatenation:
- Let $\mathbf{S} \in \mathbb{R}^{N_{\text{pts}} \times d_{\text{model}}}$ be the point-level DGCNN embeddings of the tumor margin ($N_{\text{pts}} = 1024$) and $\mathbf{H} \in \mathbb{R}^{K_{\text{hab}} \times d_{\text{model}}}$ be the regional embeddings of the $K_{\text{hab}}$ intratumoral kinetic habitats and $3$ peritumoral shells.
- Update each margin point embedding via multi-head cross-attention where surface points act as Queries and internal habitats act as Keys and Values:
  $$\tilde{\mathbf{S}} = \text{LayerNorm}\left(\mathbf{S} + \text{MHA}(Q = \mathbf{S}, K = \mathbf{H}, V = \mathbf{H})\right)$$
- Pool $\tilde{\mathbf{S}}$ via gated attention MIL to produce the patient-level imaging representation $f_{\text{img}}$. This models how internal core hypoxia/necrosis drives invasive vascular rim kinetics.

### 3.3 Upgrade 3: Pooled Trial- and Subtype-Stratified Concordance ($C_{\text{pool-strat}}$)
Because Duke ($n = 296$, $21\%$ pCR) and I-SPY1 ($n = 172$, $28\%$ pCR) have small per-subtype positive counts, individual trial bootstrap $95\%$ CIs can be wide. Pre-declare a **pooled trial-and-subtype-stratified AUC** across all $1,450$ out-of-fold LOTO predictions:
$$C_{\text{pool-strat}} = \frac{\sum_{t \in \mathcal{T}} \sum_{s \in \mathcal{S}} \sum_{i \in \mathcal{I}_{t,s}^+} \sum_{j \in \mathcal{I}_{t,s}^-} \left(\mathbb{I}(\hat{p}_i > \hat{p}_j) + 0.5 \cdot \mathbb{I}(\hat{p}_i = \hat{p}_j)\right)}{\sum_{t \in \mathcal{T}} \sum_{s \in \mathcal{S}} |\mathcal{I}_{t,s}^+| \cdot |\mathcal{I}_{t,s}^-|}$$
where $\mathcal{I}_{t,s}^+$ and $\mathcal{I}_{t,s}^-$ are the sets of pCR and non-pCR patients in trial $t$ and receptor subtype $s$. Because pairs are never formed across different trials or different subtypes, inter-trial calibration offsets and subtype prevalence differences cannot inflate this metric, while statistical power is maximized across all $1,450$ patients.

---

## 4. Exact Data Contracts & Tensor Schemas (Local $\to$ Kaggle Bundle)

Local Phase 1 scripts must export the following directory structure to be zipped and uploaded as a private Kaggle dataset named `cgmrnet-v2-tensors`:

```text
cgmrnet-v2-tensors/
├── protocol/
│   ├── PROTOCOL.md
│   └── PROTOCOL.sha256
├── tables/
│   ├── cohort.csv                 # pid, trial, age, race, HR, HER2, subtype, chemo_*, pcr, spacing_z, spacing_xy
│   ├── folds.csv                  # pid, outer_fold (ispy2|ispy1|duke), inner_fold_s0..s4
│   ├── mesh_qa.csv                # pid, mask_source, watertight, manifold, vol_err_pct, euler_char, second_comp_ratio, pass_qa
│   ├── seg_quality.csv            # pid, trial, dice_3d, hd95_mm, assd_mm
│   └── shape_features_b7.csv      # pid, mask_source, setting_id, [18 IBSI + curvature features]
├── surface_profiles/              # ~450 MB total compressed
│   ├── auto_default/              # <pid>.npz -> {'features': float16[2048, 40], 'vertex_ids': int32[2048]}
│   ├── auto_remesh07/             # For S6 robustness check
│   ├── auto_remesh15/             # For S6 robustness check
│   ├── auto_smooth30/             # For S6 robustness check
│   └── expert_default/            # For S7 ablation
├── habitat_inputs/                # ~600 MB total compressed
│   ├── auto_shells_summary.parquet # Pre-aggregated 3D shell stats (0-3, 3-6, 6-10 mm) per pid
│   └── auto_tumor_voxels/         # <pid>.npz -> {'kinetics': float16[N_sub, 3]} (up to 4096 random tumor voxels for fold-wise k-means)
└── slice_bags_v1/                 # Optional: pre-extracted 10-slice bags for B4 and Phase 3 quick tests
```

---

## 5. Implementation Directives for Claude

When generating Python scripts or Jupyter notebooks for this project, adhere to these engineering standards:

1. **Path Agnosticism:** Every script must accept `--data-root` and `--output-dir` CLI arguments (or inspect `os.environ.get("KAGGLE_KERNEL_RUN_TYPE")`) so the exact same code runs locally on `C:\BDCL\` and on Kaggle under `/kaggle/input/cgmrnet-v2-tensors/` and `/kaggle/working/`.
2. **Deterministic Seeding:** Seed `random`, `numpy`, `torch`, and `torch.cuda` at the start of every fold and seed run; enable `torch.backends.cudnn.deterministic = True`.
3. **Dual-GPU Kaggle Launcher:** Provide a lightweight `run_kaggle_parallel.py` wrapper that assigns jobs from a queue (e.g., outer folds $\times$ $5$ seeds) across `CUDA_VISIBLE_DEVICES=0` and `CUDA_VISIBLE_DEVICES=1` so both T4 GPUs stay at $>90\%$ utilization.
4. **Tie-Aware Metrics & Bootstrap CIs:** Always import tie-aware AUC and Average Precision from `src/metrics.py` and compute $2,000$-iteration patient-level stratified bootstrap $95\%$ confidence intervals on paired differences ($\Delta \text{AUC}_{\text{strat}} = \text{AUC}_{\text{model}} - \text{AUC}_{\text{B1}}$).
5. **Artifact Locking:** Before evaluating any model on an outer LOTO test fold, verify that `PROTOCOL.sha256` matches `protocol/PROTOCOL.md` and write `config.json`, git commit hash, checkpoint SHA-256, `predictions.csv`, and `metrics.json` to the run directory.