# Notebook Figures (`figures/`)

Saved Matplotlib figures generated during the three experimental blocks (`block1_pca.ipynb`, `block2_nn.ipynb`, `block3_experiments.ipynb`, and `eigenfaces_nn.ipynb`).

> Back to the [root README](../README.md)

---

## Gallery

| File | Block | Description |
| :--- | :--- | :--- |
| `block1_eigenfaces.png` | Block 1 | Mean training face $\mu$ alongside the top principal components (Eigenfaces) extracted via thin SVD |
| `block1_reconstruction.png` | Block 1 | Qualitative & MSE comparison of held-out validation face reconstructions at $k \in \{10, 50, 100\}$ |
| `block1_explained_variance.png` | Block 1 | Scree / cumulative explained variance curve highlighting $k_{90}$ and $k_{95} = 95$ (`95.03%` variance, `43.1×` compression) |
| `block2_baseline_sgd.png` | Block 2 | Train & validation loss/accuracy trajectories for baseline Mini-Batch SGD (`Train: 100.0%`, `Val: 91.2%`, `Test: 95.0%`) |
| `block3_optimizers.png` | Block 3 | 3-seed comparison of Batch GD (`bs=240`), Pure SGD (`bs=1`), Mini-Batch SGD (`bs=32`), and Momentum (`bs=32, β=0.9`) |
| `block3_dropout.png` | Block 3 | 3-seed inverted dropout study ($p \in \{0.0, 0.2, 0.5\}$) showing validation loss, generalization gap, and test accuracy |

---

### Preview

| Eigenfaces | Reconstruction ($k \in \{10, 50, 100\}$) | Explained Variance |
| :---: | :---: | :---: |
| ![Top Eigenfaces](block1_eigenfaces.png) | ![PCA Reconstruction](block1_reconstruction.png) | ![Explained Variance](block1_explained_variance.png) |

| Baseline Mini-Batch SGD | Optimizer Dynamics (3 Seeds) | Inverted Dropout (3 Seeds) |
| :---: | :---: | :---: |
| ![Baseline SGD](block2_baseline_sgd.png) | ![Optimizer Comparison](block3_optimizers.png) | ![Dropout Regularization](block3_dropout.png) |
