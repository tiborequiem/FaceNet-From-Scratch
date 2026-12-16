# Core ML Engine (`core/ml_engine.py`)

Pure-NumPy implementation of **PCA via thin SVD (Eigenfaces)**, a **2-Layer Neural Network** with analytical backpropagation and inverted dropout, centered **finite-difference gradient verification**, and the **`LabEngine`** state controller that powers the Optical Darkroom Workbench API.

> Back to the [root README](../README.md)

---

## Module Contents

### 1. `PCAFromScratch`
Unsupervised linear dimensionality reduction implemented with `np.linalg.svd(X_c, full_matrices=False)`:

- **`fit(X)`**: Computes the training mean $\mu$, mean-centers $X_c = X - \mu$, extracts singular values $S$ and right singular vectors $V^T$, and computes eigenvalues $\lambda_i = \frac{s_i^2}{n - 1}$ and explained variance ratios.
- **`transform(X, k=None)`**: Projects mean-centered images onto the top $k$ orthonormal principal axes ($Z = (X - \mu) W_k$).
- **`inverse_transform(Z, k=None)`**: Reconstructs pixel-space images from $k$-D latent coordinates ($\hat{X} = \mu + Z W_k^T$).

### 2. `TwoLayerNet`
Multi-layer perceptron (`Linear -> ReLU -> [Inverted Dropout] -> Linear -> Softmax`) with He initialization:

- **`__init__(input_dim, hidden_dim, num_classes, dropout_p=0.0, seed=42)`**: Initializes $W_1 \sim \mathcal{N}(0, 2/d_{\text{in}})$, $b_1 = 0$, $W_2 \sim \mathcal{N}(0, 2/h)$, $b_2 = 0$.
- **`forward(X, training=True, fixed_mask=None)`**: Runs affine + ReLU + optional inverted dropout (scaling active units by $\frac{1}{1 - p}$ during training) + numerically stable shifted softmax.
- **`compute_loss(probs, y)`**: Mean cross-entropy loss with $\varepsilon = 10^{-12}$ stability guard.
- **`backward(y, cache)`**: Analytical gradients `W1`, `b1`, `W2`, `b2`, reusing the exact forward dropout mask.
- **`evaluate(X, y)`**: Inference-mode (`training=False`) loss and classification accuracy.

### 3. Training & Verification Utilities
- **`one_hot(y, num_classes)`**: Integer label vector to $(m, C)$ one-hot matrix.
- **`finite_difference_grad_check(dropout_p=0.0, eps=1e-7, seed=123)`**: Checks analytical gradients against centered finite differences on synthetic data with a fixed dropout mask and ReLU-kink distance guard (`min(|Z1|) > 1e-4`), verifying relative error $< 10^{-6}$.
- **`train_network(...)`**: Mini-batch SGD loop with configurable `batch_size`, learning rate `lr`, and classical momentum $\beta \in [0, 1)$, tracking per-epoch train/val loss & accuracy plus per-step batch loss.

### 4. `LabEngine`
Stateful backend singleton used by [`app.py`](../app.py):

- Loads AT&T Olivetti Faces (`400 × 4096`, `40` subjects) via `load_olivetti_dataset()` from [`data/olivetti_faces.npz`](../data/olivetti_faces.npz) (falling back to `fetch_olivetti_faces()` if absent) and constructs the leakage-free stratified `60 / 20 / 20` split (`240` train / `80` val / `80` test, `GLOBAL_SEED = 42`).
- Fits `PCAFromScratch` strictly on the training split and computes $k_{90}$, $k_{95} = 95$, and numerical agreement checks against `sklearn.decomposition.PCA(svd_solver="full")`.
- Exposes methods consumed by the REST server:
  - `get_bootstrap()` — dataset metadata, variance curves, mean face, top 24 eigenfaces, 400-face 6D latent points, and compact uint8 base64 split images.
  - `reconstruct(split, idx, k)` — single-face reconstruction at rank $k$, top-16 latent weights, sample MSE, global validation MSE, PSNR (dB), and compression ratio.
  - `run_grad_check()` — executes `finite_difference_grad_check` for $p \in \{0.0, 0.3\}$.
  - `run_training(cfg)` — trains `TwoLayerNet` on $k$-D PCA features and returns learning curves, ReLU sparsity telemetry, and per-face Top-5 Softmax predictions across the 80 test images.
  - `run_optimizer_experiment(cfg)` — 3-seed comparison across Batch GD (`bs=240`), Pure SGD (`bs=1`), Mini-Batch SGD (`bs=32`), and Momentum (`bs=32, β=0.9`).
  - `run_dropout_experiment(cfg)` — 3-seed comparison across inverted dropout rates $p \in \{0.0, 0.2, 0.5\}$.
