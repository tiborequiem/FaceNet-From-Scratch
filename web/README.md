# Optical Darkroom Workbench (`web/`)

Zero-dependency vanilla HTML, CSS, and JavaScript frontend for exploring **Eigenfaces (PCA via SVD)**, **Latent Space Morphing**, **2-Layer Neural Network Training**, and **Multi-Seed Experiments** served by [`app.py`](../app.py).

> Back to the [root README](../README.md)

---

## Files

| File | Purpose |
| :--- | :--- |
| [`index.html`](index.html) | Four-tab workbench shell (`PCA & Eigenfaces`, `Latent & Morph`, `Neural Net Lab`, `Experiments Arena`) with accessible ARIA tabs, controls, and canvas/SVG mount points |
| [`styles.css`](styles.css) | Darkroom slate & safelight amber design system (`--bg-void: #0d0f12`, `--amber: #ff6b2b`, `--cyan: #38bdf8`, `--emerald: #34d399`, `--crimson: #f87171`), responsive split panels, and crisp pixel-grid styling |
| [`app.js`](app.js) | Client state store (`STATE`), base64 uint8 face decoder, `64 × 64` canvas renderers, interactive SVG chart engine, latent synthesizer/morpher, and REST API client |

---

## Workbench Views

1. **PCA & Eigenfaces (`#view-pca`)**
   - Browse all `400` Olivetti faces across `Train` (`240`), `Val` (`80`), and `Test` (`80`) splits.
   - Scrub $k \in [1, 239]$ to compare **Original**, **$k$-Component Reconstruction**, and a **5× Residual Error Heatmap** with live MSE, Val MSE, PSNR (dB), and compression ratio telemetry.
   - Inspect the top `24` Eigenfaces in either **Polarity (Cyan / Amber)** or **Silver Gelatin** rendering modes, plus interactive **Cumulative Explained Variance** and **Log Singular Spectrum** SVG charts.
2. **Latent & Morph (`#view-morph`)**
   - **12-Component Eigen-Slider Synthesizer**: Adjust weights $z_1 \dots z_{12}$ to synthesize faces via $\hat{x} = \mu + \sum_{i=1}^{12} z_i u_i$ directly in the browser.
   - **Subject Linear Interpolation**: Blend smoothly between any two faces $A \leftrightarrow B$ in eigen-space.
   - **2D PCA Latent Projection**: Interactive scatter plot across all `400` faces with hover previews and click-to-load.
3. **Neural Net Lab (`#view-nn`)**
   - Configure $k$, hidden width $h$, inverted dropout $p$, learning rate $\eta$, momentum $\beta$, batch size, and epochs, then train `TwoLayerNet` live via `POST /api/train`.
   - Trigger **Finite-Difference Gradient Verification** (`GET /api/grad-check`) for $p = 0.0$ and $p = 0.3$.
   - Inspect Loss/Accuracy curves, dead-ReLU sparsity, and an **80-face Test Set Inspector** with Top-5 Softmax probability bars.
4. **Experiments Arena (`#view-experiments`)**
   - Run the 3-seed **Optimizer Dynamics** suite (`POST /api/experiments/optimizers`) comparing Batch GD, Pure SGD, Mini-Batch SGD, and Momentum with `± 1 SD` bands and step bumpiness metrics.
   - Run the 3-seed **Inverted Dropout** suite (`POST /api/experiments/dropout`) comparing $p \in \{0.0, 0.2, 0.5\}$ across generalization gap, validation loss, and test accuracy.

---

## Backend Endpoints Consumed

- `GET /api/bootstrap` — Initial dataset images, PCA curves, eigenfaces, and latent projections
- `GET /api/reconstruct?split=<split>&idx=<idx>&k=<k>` — On-demand $k$-rank reconstruction
- `GET /api/grad-check` — Finite-difference gradient check readout
- `POST /api/train` — Train custom `TwoLayerNet` configuration
- `POST /api/experiments/optimizers` — Run 3-seed optimizer benchmark
- `POST /api/experiments/dropout` — Run 3-seed dropout benchmark
