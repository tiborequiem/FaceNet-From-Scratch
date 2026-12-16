# Dataset (`data/`)

Bundled offline copy of the **AT&T Olivetti Faces** dataset so both [`eigenfaces_nn.ipynb`](../eigenfaces_nn.ipynb) and [`core/ml_engine.py`](../core/ml_engine.py) run without requiring network access.

> Back to the [root README](../README.md)

---

## Archive Contents (`olivetti_faces.npz`)

| Key | Shape | Dtype | Description |
| :--- | :--- | :--- | :--- |
| `data` | `(400, 4096)` | `float32` | Flattened `64 × 64` grayscale face vectors normalized to `[0.0, 1.0]` |
| `images` | `(400, 64, 64)` | `float32` | Unflattened `64 × 64` grayscale face images in `[0.0, 1.0]` |
| `target` | `(400,)` | `int64` | Subject identity labels `0..39` (`10` images per subject) |

---

## Provenance & Loading

- **Source:** AT&T Laboratories Cambridge (Olivetti Research Laboratory), collected between April 1992 and April 1994 (`40` distinct subjects × `10` variations in lighting, facial expressions, and facial details).
- **Offline Loading:** [`load_olivetti_dataset`](../core/ml_engine.py) and [`eigenfaces_nn.ipynb`](../eigenfaces_nn.ipynb) read `data/olivetti_faces.npz` directly when present, falling back to `sklearn.datasets.fetch_olivetti_faces()` only if the local archive is removed.
