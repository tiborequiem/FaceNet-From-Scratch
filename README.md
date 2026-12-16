# FaceNet from Scratch: Eigenfaces to Neural Nets

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Pure NumPy](https://img.shields.io/badge/Core-Pure%20NumPy-013243?logo=numpy&logoColor=white)](core/ml_engine.py)
[![Dataset: Olivetti Faces](https://img.shields.io/badge/Dataset-AT%26T%20Olivetti%20Faces-ff6b2b)](#dataset--leakage-free-split)
[![Web UI: Optical Darkroom](https://img.shields.io/badge/GUI-Optical%20Darkroom%20Workbench-14171d)](#interactive-gui-optical-darkroom-workbench)

An end-to-end facial recognition and representation learning project built purely in **NumPy** on the **AT&T Olivetti Faces** dataset—combining **Principal Component Analysis (Eigenfaces via SVD)**, a **2-Layer Neural Network** with analytical backpropagation and inverted dropout, systematic **3-seed optimizer & regularization experiments**, and an interactive **Optical Darkroom Workbench** web GUI.

> **Course Context:** Mathematical Foundations for AI (AAST - CCIT) — Option III, Track 1 (PCA, SVD, and Neural Networks)

---

## Table of Contents

- [Project Idea & Pipeline](#project-idea--pipeline)
- [Dataset & Leakage-Free Split](#dataset--leakage-free-split)
- [Mathematical Formulations](#mathematical-formulations)
- [Verified Experimental Results](#verified-experimental-results)
- [Quickstart & Usage](#quickstart--usage)
- [Interactive GUI (Optical Darkroom Workbench)](#interactive-gui-optical-darkroom-workbench)
- [Repository Structure & Documentation](#repository-structure--documentation)

---

## Project Idea & Pipeline

Raw `64 × 64` grayscale face images live in a `4096`-dimensional pixel space, yet only `400` images exist across `40` subjects (`10` images per subject). Training a classifier directly on `4096` pixels is prone to overfitting and slow computation.

This project solves that in three stages:
1. **Unsupervised Compression (`PCAFromScratch`):** Uses thin Singular Value Decomposition (SVD) on the mean-centered training split to extract orthonormal **Eigenfaces** and compress each `4096`-D image into a compact $k$-D representation ($k_{95} = 95$ components preserves `95.03%` of training variance—a `43.1×` reduction).
2. **From-Scratch Classifier (`TwoLayerNet`):** Trains a 2-layer MLP (`Linear → ReLU → Inverted Dropout → Linear → Softmax`) on the $k$-D PCA features, with every forward/backward equation verified via centered finite-difference gradient checking (`< 10⁻⁶` relative error).
3. **Interactive Optical Darkroom GUI (`app.py`):** Replaces static notebook cells with a live workbench to scrub $k$, inspect residual error maps, morph faces in eigen-space, train custom networks in `< 1s`, inspect test-set softmax probabilities, and run multi-seed optimizer/dropout benchmarks.

---

## Dataset & Leakage-Free Split

- **Dataset:** AT&T Olivetti Faces (`N = 400`, `64 × 64` grayscale pixels in `[0, 1]`, `d = 4096`, `C = 40` classes).
  - Bundled locally at [`data/olivetti_faces.npz`](data/olivetti_faces.npz) (`3.5 MB`) for fully offline execution, with `sklearn.datasets.fetch_olivetti_faces()` as an automatic fallback. See [`data/README.md`](data/README.md).
- **Stratified 60 / 20 / 20 Split (`GLOBAL_SEED = 42`):**
  - **Train:** `240` images (`6` per subject) — PCA is fit **strictly** on this split.
  - **Validation:** `80` images (`2` per subject).
  - **Test:** `80` images (`2` per subject).

---

## Mathematical Formulations

### 1. PCA via Thin SVD & Equivalence to Covariance Eigenvectors

Let $X_{\text{train}} \in \mathbb{R}^{n \times d}$ ($n = 240$, $d = 4096$).

**Mean-centering (fit on training split only):**

$$\mu = \frac{1}{n} \sum_{i=1}^{n} x_i \in \mathbb{R}^{d}, \qquad X_c = X_{\text{train}} - \mathbf{1}_n \mu^T \in \mathbb{R}^{n \times d}$$

**Sample covariance matrix:**

$$\Sigma = \frac{1}{n - 1} X_c^T X_c \in \mathbb{R}^{d \times d}$$

Computing $\Sigma$ explicitly costs $\mathcal{O}(d^2)$ memory ($4096 \times 4096$) and $\mathcal{O}(d^3)$ eigendecomposition time. Instead, we compute the **thin SVD** of $X_c$:

$$X_c = U S V^T, \qquad U \in \mathbb{R}^{n \times r},\quad S = \operatorname{diag}(s_1, \dots, s_r),\quad V \in \mathbb{R}^{d \times r}$$

where $r = \min(n, d) = 240$, $U^T U = I_r$, $V^T V = I_r$, and $s_1 \ge s_2 \ge \dots \ge s_r \ge 0$ (because $X_c$ is mean-centered, the $240$-th singular value is $0$, leaving at most $239$ non-zero principal directions).

Substituting $X_c = U S V^T$ into the covariance matrix shows why the right singular vectors equal the eigenvectors of $\Sigma$:

$$\Sigma = \frac{1}{n - 1} (U S V^T)^T (U S V^T) = \frac{1}{n - 1} V S \underbrace{(U^T U)}_{I_r} S V^T = V \left(\frac{S^2}{n - 1}\right) V^T$$

- **Eigenfaces:** Columns of $V$ (rows of $V^T$) are orthonormal eigenvectors of $\Sigma$.
- **Eigenvalues & Explained Variance Ratio:**

$$\lambda_i = \frac{s_i^2}{n - 1}, \qquad \text{EVR}_i = \frac{\lambda_i}{\sum_{j=1}^{r} \lambda_j} = \frac{s_i^2}{\sum_{j=1}^{r} s_j^2}$$

**Projection & Reconstruction ($k$ components, $W_k = V_{:, 1:k} \in \mathbb{R}^{d \times k}$):**

$$Z = (X - \mathbf{1}_m \mu^T) W_k \in \mathbb{R}^{m \times k}, \qquad \hat{X} = \mathbf{1}_m \mu^T + Z W_k^T \in \mathbb{R}^{m \times d}$$

**Reconstruction Quality Metrics:**

$$\text{MSE}(x, \hat{x}) = \frac{1}{d} \sum_{j=1}^{d} (x_j - \hat{x}_j)^2, \qquad \text{PSNR} = 10 \log_{10}\!\left(\frac{1}{\text{MSE}}\right)\text{ dB}$$

---

### 2. 2-Layer Neural Network (`TwoLayerNet`)

Given input dimension $d_{\text{in}} = k$, hidden width $h$, and $C = 40$ classes:

#### He Initialization (for ReLU)

$$W_1 \sim \mathcal{N}\!\left(0,\, \frac{2}{d_{\text{in}}}\right) \in \mathbb{R}^{d_{\text{in}} \times h}, \quad b_1 = \mathbf{0}_h, \qquad W_2 \sim \mathcal{N}\!\left(0,\, \frac{2}{h}\right) \in \mathbb{R}^{h \times C}, \quad b_2 = \mathbf{0}_C$$

#### Forward Pass (Mini-batch $X \in \mathbb{R}^{m \times d_{\text{in}}}$, one-hot targets $Y \in \{0, 1\}^{m \times C}$)

$$Z^{[1]} = X W_1 + \mathbf{1}_m b_1^T \in \mathbb{R}^{m \times h}$$

$$A^{[1]} = \operatorname{ReLU}(Z^{[1]}) = \max(0, Z^{[1]}) \in \mathbb{R}^{m \times h}$$

**Inverted Dropout** (drop probability $p \in [0, 1)$):

$$\tilde{A}^{[1]} = \begin{cases} \dfrac{A^{[1]} \odot M}{1 - p}, & M_{ij} \sim \operatorname{Bernoulli}(1 - p) \quad \text{(training, } p > 0\text{)} \\[8pt] A^{[1]}, & \text{(evaluation / test time, or } p = 0\text{)} \end{cases}$$

> Scaling kept activations by $\frac{1}{1 - p}$ during training ensures $\mathbb{E}[\tilde{A}^{[1]}] = A^{[1]}$, so inference runs unmodified.

**Logits, Numerically Stable Softmax & Cross-Entropy Loss** ($s_i = \max_c Z^{[2]}_{ic}$):

$$Z^{[2]} = \tilde{A}^{[1]} W_2 + \mathbf{1}_m b_2^T \in \mathbb{R}^{m \times C}$$

$$\hat{Y}_{ic} = \frac{\exp(Z^{[2]}_{ic} - s_i)}{\sum_{j=1}^{C} \exp(Z^{[2]}_{ij} - s_i)}$$

$$\mathcal{L}(X, Y) = -\frac{1}{m} \sum_{i=1}^{m} \sum_{c=1}^{C} Y_{ic} \log(\hat{Y}_{ic} + \varepsilon), \qquad \varepsilon = 10^{-12}$$

#### Backward Pass (Analytical Backpropagation)

$$\frac{\partial \mathcal{L}}{\partial Z^{[2]}} = \frac{1}{m}(\hat{Y} - Y)$$

$$\nabla_{W_2} \mathcal{L} = (\tilde{A}^{[1]})^T \frac{\partial \mathcal{L}}{\partial Z^{[2]}}, \qquad \nabla_{b_2} \mathcal{L} = \sum_{i=1}^{m} \left(\frac{\partial \mathcal{L}}{\partial Z^{[2]}}\right)_{i,:}$$

$$\frac{\partial \mathcal{L}}{\partial \tilde{A}^{[1]}} = \frac{\partial \mathcal{L}}{\partial Z^{[2]}} W_2^T$$

$$\frac{\partial \mathcal{L}}{\partial A^{[1]}} = \begin{cases} \dfrac{\partial \mathcal{L}}{\partial \tilde{A}^{[1]}} \odot \dfrac{M}{1 - p}, & p > 0 \text{ (training)} \\[8pt] \dfrac{\partial \mathcal{L}}{\partial \tilde{A}^{[1]}}, & p = 0 \end{cases}$$

$$\frac{\partial \mathcal{L}}{\partial Z^{[1]}} = \frac{\partial \mathcal{L}}{\partial A^{[1]}} \odot \mathbb{I}(Z^{[1]} > 0)$$

$$\nabla_{W_1} \mathcal{L} = X^T \frac{\partial \mathcal{L}}{\partial Z^{[1]}}, \qquad \nabla_{b_1} \mathcal{L} = \sum_{i=1}^{m} \left(\frac{\partial \mathcal{L}}{\partial Z^{[1]}}\right)_{i,:}$$

#### Finite-Difference Gradient Verification

Analytical gradients are verified against central finite differences ($\varepsilon = 10^{-7}$, fixed dropout mask) for both $p = 0.0$ and $p = 0.3$:

$$\frac{\partial \mathcal{L}}{\partial \theta_j} \approx \frac{\mathcal{L}(\theta_j + \varepsilon) - \mathcal{L}(\theta_j - \varepsilon)}{2\varepsilon}, \qquad \text{RelErr} = \frac{\|\nabla_{\text{ana}} - \nabla_{\text{num}}\|_2}{\max(10^{-12},\; \|\nabla_{\text{ana}}\|_2 + \|\nabla_{\text{num}}\|_2)} < 10^{-6}$$

---

### 3. Optimization & Regularization Updates

Mini-batch SGD with classical momentum ($\beta \in [0, 1)$, learning rate $\eta$):

$$v^{(t)} = \beta v^{(t-1)} + \nabla_{\theta} \mathcal{L}(\mathcal{B}_t), \qquad \theta^{(t)} = \theta^{(t-1)} - \eta v^{(t)}$$

- **Batch GD:** $|\mathcal{B}_t| = 240,\; \beta = 0$ (zero gradient variance, 1 update/epoch).
- **Pure SGD:** $|\mathcal{B}_t| = 1,\; \beta = 0$ (high step variance since $\operatorname{Var}(\hat{g}) \propto \frac{1}{|\mathcal{B}|}$).
- **Mini-Batch SGD:** $|\mathcal{B}_t| = 32,\; \beta = 0$.
- **Mini-Batch Momentum:** $|\mathcal{B}_t| = 32,\; \beta = 0.9$.

---

## Verified Experimental Results

### Block 1 — PCA via SVD & `sklearn` Equivalence (`eigenfaces_nn.ipynb`)

- **Exact `sklearn.decomposition.PCA(svd_solver="full")` agreement:**
  - Max `|EVR diff|`: `0.000e+00`
  - Max `|Singular value diff|`: `0.000e+00`
  - Max `|Val reconstruction diff (k=50)|`: `8.105e-15`
- **Reconstruction & Variance Trade-off:**

| Components ($k$) | Cumulative Train Variance | Val Reconstruction MSE | Compression Ratio |
| :---: | :---: | :---: | :---: |
| `10` | `65.88%` | `0.007076` | `409.6×` |
| `50` | `88.92%` | `0.003623` | `81.9×` |
| **`95` ($k_{95}$)** | **`95.03%`** | — | **`43.1×`** |
| `100` | `95.46%` | `0.002777` | `41.0×` |

### Block 2 — Finite-Difference Gradient Check & Baseline (`eigenfaces_nn.ipynb`)

- **Gradient Check (Threshold `< 1e-6`):**
  - `dropout_p = 0.0` → `W1: 8.01e-09`, `b1: 3.06e-09`, `W2: 2.53e-09`, `b2: 1.45e-09` (**PASSED**)
  - `dropout_p = 0.3` → `W1: 5.98e-09`, `b1: 3.76e-09`, `W2: 2.45e-09`, `b2: 1.20e-09` (**PASSED**)
- **Baseline Mini-Batch SGD (`1.50s`):** Train Acc `100.0%` | Val Acc `91.2%` | Test Acc `95.0%` (Test Loss `0.2742`)

### Block 3 — Multi-Seed Experiments (`eigenfaces_nn.ipynb`, 3 Seeds Each)

#### Experiment 1: Optimizer Dynamics

| Optimizer | Final Train Loss | Val Acc (%) | Test Acc (%) | Step Bumpiness ($\operatorname{SD}$ of $\Delta \mathcal{L}$) |
| :--- | :---: | :---: | :---: | :---: |
| **Batch GD (`bs=240`)** | `1.4957 ± 0.0807` | `64.6 ± 4.6` | `60.8 ± 4.2` | `0.0113` |
| **Pure SGD (`bs=1`)** | `0.0011 ± 0.0000` | `94.2 ± 0.6` | `92.5 ± 0.0` | `2.1742` |
| **Mini-Batch SGD (`bs=32`)** | `0.0731 ± 0.0026` | `92.1 ± 0.6` | `90.8 ± 1.6` | `0.2507` |
| **Momentum (`bs=32, β=0.9`)** | `0.0039 ± 0.0001` | `93.3 ± 1.2` | `92.5 ± 0.0` | `0.1194` |

#### Experiment 2: Inverted Dropout Regularization

| Dropout $p$ | Train Acc (%) | Final Val Acc (%) | Best Val Acc (%) | Gen Gap (%) | Final Val Loss | Test Acc (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`p = 0.0`** | `100.0 ± 0.0` | `94.2 ± 0.6` | `94.2 ± 0.6` | `5.8 ± 0.6` | `0.2766 ± 0.0311` | `93.3 ± 0.6` |
| **`p = 0.2`** | `100.0 ± 0.0` | `95.0 ± 1.8` | `95.4 ± 1.2` | `5.0 ± 1.8` | `0.2469 ± 0.0255` | `94.2 ± 1.6` |
| **`p = 0.5`** | `100.0 ± 0.0` | `94.6 ± 1.2` | `96.2 ± 1.0` | `5.4 ± 1.2` | `0.1957 ± 0.0352` | `93.3 ± 1.6` |

> See [`figures/README.md`](figures/README.md) for the full visual gallery from all three blocks.

| Top Eigenfaces | Optimizer Dynamics | Inverted Dropout |
| :---: | :---: | :---: |
| ![Eigenfaces](figures/block1_eigenfaces.png) | ![Optimizers](figures/block3_optimizers.png) | ![Dropout](figures/block3_dropout.png) |

---

## Quickstart & Usage

### 1. Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Launch the Interactive Optical Darkroom GUI

```bash
python3 app.py
```

Then open **http://127.0.0.1:8765** in your browser (optional flags: `--host 127.0.0.1`, `--port 8765`, `--no-browser`).

### 3. Run the Notebook

Open [`eigenfaces_nn.ipynb`](eigenfaces_nn.ipynb) in Jupyter to walk through all three blocks end-to-end (PCA via SVD, 2-Layer NN + gradient checking, and 3-seed optimizer/dropout experiments).

---

## Interactive GUI (Optical Darkroom Workbench)

The local server ([`app.py`](app.py)) exposes a zero-framework vanilla web interface with four live views:

1. **PCA & Eigenfaces:** Contact sheet across `Train`/`Val`/`Test` splits, `sklearn.decomposition.PCA` verification readout, interactive `k` slider (`1..239`) with Original vs. Reconstruction vs. 5× Residual Error Heatmap, 24 clickable Eigenfaces (Polarity Cyan/Amber or Silver Gelatin), and interactive Cumulative Variance / Log Spectrum Decay charts.
2. **Latent & Morph:** Real-time 12-component Eigen-Slider face synthesizer ($\hat{x} = \mu + \sum_{i=1}^{12} z_i u_i$), two-subject linear interpolation ($A \leftrightarrow B$), and a 400-face 2D PCA Latent Projection scatter plot with hover previews and click-to-load.
3. **Neural Net Lab:** Tune $k$, hidden width $h$, dropout $p$, $\eta$, $\beta$, batch size, and epochs; run the live finite-difference gradient check; inspect Loss/Accuracy curves and an 80-face Test Set Inspector with Top-5 Softmax probabilities.
4. **Experiments Arena:** Run the 3-seed Optimizer Dynamics suite and Inverted Dropout Regularization suite ($p \in \{0.0, 0.2, 0.5\}$) with `± 1 SD` bands and summary tables.

---

## Repository Structure & Documentation

```text
.
├── README.md                  # Project overview, math derivations & verified results
├── requirements.txt           # Python dependencies (numpy, scikit-learn, matplotlib, jupyter)
├── .gitignore                 # Excludes bytecode, checkpoints, venvs & local caches
├── app.py                     # ThreadingHTTPServer entrypoint & REST JSON API
├── data/
│   ├── README.md              # Dataset schema & provenance
│   └── olivetti_faces.npz     # Bundled AT&T Olivetti Faces archive (400 × 64 × 64)
├── core/
│   ├── README.md              # Core ML engine & LabEngine API documentation
│   └── ml_engine.py           # PCAFromScratch, TwoLayerNet, grad check, LabEngine
├── web/
│   ├── README.md              # Optical Darkroom Workbench frontend architecture
│   ├── index.html             # Four-tab workbench layout
│   ├── styles.css             # Darkroom slate + safelight amber styling
│   └── app.js                 # 64x64 canvas renderers, SVG charts, morph & API wiring
├── eigenfaces_nn.ipynb        # Unified notebook covering Blocks 1–3
└── figures/
    ├── README.md              # Gallery & description of all notebook figures
    └── *.png                  # Saved matplotlib figures from Blocks 1–3
```

### Sub-Directory READMEs
- **[`data/README.md`](data/README.md)** — Bundled `olivetti_faces.npz` schema, shapes, and provenance.
- **[`core/README.md`](core/README.md)** — Detailed API & math reference for `PCAFromScratch`, `TwoLayerNet`, `finite_difference_grad_check`, and `LabEngine`.
- **[`web/README.md`](web/README.md)** — Frontend architecture, views, canvas pixel renderers, and backend endpoints.
- **[`figures/README.md`](figures/README.md)** — Visual catalog and summary of generated experimental figures.
