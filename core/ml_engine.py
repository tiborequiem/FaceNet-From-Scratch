"""Pure-NumPy Eigenfaces (PCA via SVD) and 2-Layer Neural Network engine.

Mirrors the mathematical implementations in eigenfaces_nn.ipynb:
- Stratified 60/20/20 Olivetti Faces split (240 train / 80 val / 80 test)
- PCAFromScratch via thin SVD on mean-centered training faces
- TwoLayerNet (Linear -> ReLU -> Inverted Dropout -> Linear -> Softmax)
- Finite-difference gradient checker and configurable mini-batch momentum SGD
"""

from __future__ import annotations

import base64
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.datasets import fetch_olivetti_faces
from sklearn.decomposition import PCA as SklearnPCA
from sklearn.model_selection import train_test_split

GLOBAL_SEED = 42
IMG_H = 64
IMG_W = 64
NUM_CLASSES = 40
DEFAULT_DATASET_PATH = Path(__file__).resolve().parent.parent / "data" / "olivetti_faces.npz"


def load_olivetti_dataset(dataset_path: Path = DEFAULT_DATASET_PATH) -> tuple[np.ndarray, np.ndarray]:
    """Load Olivetti Faces from bundled NPZ archive, falling back to sklearn fetch."""
    if dataset_path.is_file():
        with np.load(dataset_path) as archive:
            return archive["data"].astype(np.float64), archive["target"].astype(np.int64)
    olivetti = fetch_olivetti_faces()
    return olivetti.data.astype(np.float64), olivetti.target.astype(np.int64)


def one_hot(y: np.ndarray, num_classes: int) -> np.ndarray:
    """Convert integer class labels (m,) to one-hot matrix (m, C)."""
    Y = np.zeros((len(y), num_classes), dtype=np.float64)
    Y[np.arange(len(y)), y] = 1.0
    return Y


class PCAFromScratch:
    """Principal Component Analysis implemented via thin SVD on mean-centered data."""

    def __init__(self, n_components: int | None = None) -> None:
        self.n_components = n_components
        self.mean_: np.ndarray | None = None
        self.components_: np.ndarray | None = None
        self.all_components_: np.ndarray | None = None
        self.singular_values_: np.ndarray | None = None
        self.explained_variance_: np.ndarray | None = None
        self.explained_variance_ratio_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "PCAFromScratch":
        X = np.asarray(X, dtype=np.float64)
        n = X.shape[0]
        self.mean_ = np.mean(X, axis=0)
        X_c = X - self.mean_

        _, S, Vt = np.linalg.svd(X_c, full_matrices=False)
        self.singular_values_ = S
        self.all_components_ = Vt

        eigvals = (S**2) / (n - 1)
        total_var = np.sum(eigvals)
        self.explained_variance_ = eigvals
        self.explained_variance_ratio_ = eigvals / total_var

        k = len(S) if self.n_components is None else self.n_components
        self.components_ = Vt[:k]
        return self

    def transform(self, X: np.ndarray, k: int | None = None) -> np.ndarray:
        assert self.mean_ is not None and self.all_components_ is not None
        X = np.asarray(X, dtype=np.float64)
        W_k = self.components_ if k is None else self.all_components_[:k]
        return (X - self.mean_) @ W_k.T

    def inverse_transform(self, Z: np.ndarray, k: int | None = None) -> np.ndarray:
        assert self.mean_ is not None and self.all_components_ is not None
        Z = np.asarray(Z, dtype=np.float64)
        W_k = self.components_ if k is None else self.all_components_[:k]
        return self.mean_ + Z @ W_k


class TwoLayerNet:
    """2-layer MLP (Linear -> ReLU -> [Inverted Dropout] -> Linear -> Softmax) from scratch."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_classes: int,
        dropout_p: float = 0.0,
        seed: int = 42,
    ) -> None:
        if not (0.0 <= dropout_p < 1.0):
            raise ValueError("dropout_p must be in [0.0, 1.0).")
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.dropout_p = float(dropout_p)
        self.rng = np.random.default_rng(seed)

        self.params = {
            "W1": self.rng.normal(0.0, np.sqrt(2.0 / input_dim), size=(input_dim, hidden_dim)),
            "b1": np.zeros(hidden_dim, dtype=np.float64),
            "W2": self.rng.normal(0.0, np.sqrt(2.0 / hidden_dim), size=(hidden_dim, num_classes)),
            "b2": np.zeros(num_classes, dtype=np.float64),
        }

    def forward(
        self,
        X: np.ndarray,
        training: bool = True,
        fixed_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        W1, b1 = self.params["W1"], self.params["b1"]
        W2, b2 = self.params["W2"], self.params["b2"]

        Z1 = X @ W1 + b1
        A1 = np.maximum(0.0, Z1)

        if training and self.dropout_p > 0.0:
            if fixed_mask is None:
                mask = (self.rng.random(A1.shape) >= self.dropout_p).astype(np.float64)
            else:
                mask = fixed_mask
            A1_tilde = (A1 * mask) / (1.0 - self.dropout_p)
        else:
            mask = None
            A1_tilde = A1

        Z2 = A1_tilde @ W2 + b2
        Z2_shifted = Z2 - np.max(Z2, axis=1, keepdims=True)
        exp_Z2 = np.exp(Z2_shifted)
        probs = exp_Z2 / np.sum(exp_Z2, axis=1, keepdims=True)

        cache = {"X": X, "Z1": Z1, "A1": A1, "mask": mask, "A1_tilde": A1_tilde, "probs": probs}
        return probs, cache

    def compute_loss(self, probs: np.ndarray, y: np.ndarray) -> float:
        m = len(y)
        eps = 1e-12
        return float(-np.mean(np.log(probs[np.arange(m), y] + eps)))

    def backward(self, y: np.ndarray, cache: dict[str, Any]) -> dict[str, np.ndarray]:
        X = cache["X"]
        Z1 = cache["Z1"]
        mask = cache["mask"]
        A1_tilde = cache["A1_tilde"]
        probs = cache["probs"]
        m = X.shape[0]
        Y = one_hot(y, self.num_classes)

        dZ2 = (probs - Y) / m
        dW2 = A1_tilde.T @ dZ2
        db2 = np.sum(dZ2, axis=0)

        dA1_tilde = dZ2 @ self.params["W2"].T
        if mask is not None:
            dA1 = (dA1_tilde * mask) / (1.0 - self.dropout_p)
        else:
            dA1 = dA1_tilde

        dZ1 = dA1 * (Z1 > 0.0)
        dW1 = X.T @ dZ1
        db1 = np.sum(dZ1, axis=0)

        return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> tuple[float, float]:
        probs, _ = self.forward(X, training=False)
        loss = self.compute_loss(probs, y)
        acc = float(np.mean(np.argmax(probs, axis=1) == y))
        return loss, acc


def finite_difference_grad_check(
    dropout_p: float = 0.0,
    eps: float = 1e-7,
    seed: int = 123,
) -> dict[str, float]:
    """Verify analytical backpropagation against centered finite differences."""
    rng = np.random.default_rng(seed)
    m, d_in, h, c = 16, 50, 12, 5
    X_syn = rng.normal(0.0, 1.0, size=(m, d_in))
    y_syn = rng.integers(0, c, size=m)

    net = TwoLayerNet(input_dim=d_in, hidden_dim=h, num_classes=c, dropout_p=dropout_p, seed=seed)
    fixed_mask = (rng.random((m, h)) >= dropout_p).astype(np.float64) if dropout_p > 0 else None

    probs, cache = net.forward(X_syn, training=True, fixed_mask=fixed_mask)
    min_preact = float(np.min(np.abs(cache["Z1"])))
    if min_preact <= 1e-4:
        raise RuntimeError(f"Pre-activation too close to ReLU kink: {min_preact}")
    grads = net.backward(y_syn, cache)

    rel_errors: dict[str, float] = {}
    for name, param in net.params.items():
        num_grad = np.zeros_like(param)
        it = np.nditer(param, flags=["multi_index"], op_flags=["readwrite"])
        while not it.finished:
            idx = it.multi_index
            orig = param[idx]

            param[idx] = orig + eps
            p_plus, _ = net.forward(X_syn, training=True, fixed_mask=fixed_mask)
            L_plus = net.compute_loss(p_plus, y_syn)

            param[idx] = orig - eps
            p_minus, _ = net.forward(X_syn, training=True, fixed_mask=fixed_mask)
            L_minus = net.compute_loss(p_minus, y_syn)

            param[idx] = orig
            num_grad[idx] = (L_plus - L_minus) / (2.0 * eps)
            it.iternext()

        ana_grad = grads[name]
        denom = max(1e-12, float(np.linalg.norm(ana_grad) + np.linalg.norm(num_grad)))
        rel_errors[name] = float(np.linalg.norm(ana_grad - num_grad) / denom)

    return rel_errors


def train_network(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    hidden_dim: int = 128,
    dropout_p: float = 0.0,
    lr: float = 0.05,
    batch_size: int = 32,
    beta: float = 0.0,
    epochs: int = 150,
    seed: int = 42,
) -> tuple[TwoLayerNet, dict[str, Any]]:
    """Train TwoLayerNet with configurable batch size and classical momentum beta."""
    net = TwoLayerNet(
        input_dim=X_tr.shape[1],
        hidden_dim=hidden_dim,
        num_classes=NUM_CLASSES,
        dropout_p=dropout_p,
        seed=seed,
    )
    rng = np.random.default_rng(seed)
    velocities = {k: np.zeros_like(v) for k, v in net.params.items()}

    history: dict[str, Any] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "step_loss": [],
    }

    n = X_tr.shape[0]
    t0 = time.perf_counter()
    for _ in range(epochs):
        perm = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            Xb, yb = X_tr[idx], y_tr[idx]

            probs, cache = net.forward(Xb, training=True)
            batch_loss = net.compute_loss(probs, yb)
            history["step_loss"].append(batch_loss)

            grads = net.backward(yb, cache)
            for name in net.params:
                velocities[name] = beta * velocities[name] + grads[name]
                net.params[name] -= lr * velocities[name]

        tr_loss, tr_acc = net.evaluate(X_tr, y_tr)
        va_loss, va_acc = net.evaluate(X_va, y_va)
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)

    history["elapsed_sec"] = time.perf_counter() - t0
    for key in ["train_loss", "val_loss", "train_acc", "val_acc", "step_loss"]:
        history[key] = np.array(history[key], dtype=np.float64)
    return net, history


def _encode_uint8_b64(arr_01: np.ndarray) -> str:
    """Quantize [0, 1] array to uint8 base64 for compact transport."""
    clipped = np.clip(np.rint(arr_01 * 255.0), 0, 255).astype(np.uint8)
    return base64.b64encode(clipped.tobytes()).decode("ascii")


class LabEngine:
    """Singleton state holding Olivetti splits, fitted PCAFromScratch, and API operations."""

    def __init__(self) -> None:
        self.X_raw, self.y_raw = load_olivetti_dataset()

        X_trainval, X_test, y_trainval, y_test = train_test_split(
            self.X_raw, self.y_raw, test_size=0.20, stratify=self.y_raw, random_state=GLOBAL_SEED
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_trainval, y_trainval, test_size=0.25, stratify=y_trainval, random_state=GLOBAL_SEED
        )

        self.splits: dict[str, tuple[np.ndarray, np.ndarray]] = {
            "train": (X_train, y_train),
            "val": (X_val, y_val),
            "test": (X_test, y_test),
        }

        self.pca = PCAFromScratch().fit(X_train)
        cum_var = np.cumsum(self.pca.explained_variance_ratio_)
        self.cum_var_ratio = cum_var
        self.k_90 = int(np.searchsorted(cum_var, 0.90) + 1)
        self.k_95 = int(np.searchsorted(cum_var, 0.95) + 1)

        # Verify against sklearn PCA(svd_solver="full")
        pca_sk = SklearnPCA(n_components=min(X_train.shape), svd_solver="full").fit(X_train)
        evr_diff = float(np.max(np.abs(self.pca.explained_variance_ratio_ - pca_sk.explained_variance_ratio_)))
        sv_diff = float(np.max(np.abs(self.pca.singular_values_ - pca_sk.singular_values_)))

        pca_sk_50 = SklearnPCA(n_components=50, svd_solver="full").fit(X_train)
        rec_scratch = self.pca.inverse_transform(self.pca.transform(X_val, k=50), k=50)
        rec_sk = pca_sk_50.inverse_transform(pca_sk_50.transform(X_val))
        rec_diff = float(np.max(np.abs(rec_scratch - rec_sk)))

        self.sklearn_check = {
            "evr_diff": evr_diff,
            "sv_diff": sv_diff,
            "rec_diff_k50": rec_diff,
        }

        # Precompute latent coordinates for top 6 PCs across all splits for Latent Lab
        self.latent_coords: dict[str, np.ndarray] = {}
        for name, (X_s, _) in self.splits.items():
            self.latent_coords[name] = self.pca.transform(X_s, k=16)

        # Cache latest trained network for interactive face testing
        self.latest_net: TwoLayerNet | None = None
        self.latest_k: int = self.k_95

    def get_bootstrap(self) -> dict[str, Any]:
        """Return dataset telemetry, variance curves, mean face, and top 24 eigenfaces."""
        assert self.pca.mean_ is not None
        assert self.pca.all_components_ is not None
        assert self.pca.explained_variance_ratio_ is not None

        # Top 24 eigenfaces normalized both raw (for signed polarity rendering) and [0,1]
        top_n = 24
        eigen_raw = self.pca.all_components_[:top_n]
        eigen_list = [np.round(comp, 5).tolist() for comp in eigen_raw]

        # Build latent points across all 3 splits (PC 1..6) for instant 2D projection plots
        latent_points = []
        for split_name, (_, y_s) in self.splits.items():
            coords = self.latent_coords[split_name]
            for i in range(len(y_s)):
                latent_points.append({
                    "split": split_name,
                    "idx": i,
                    "subject": int(y_s[i]),
                    "pc": np.round(coords[i, :6], 4).tolist(),
                })

        # Also encode all 400 faces compactly as uint8 base64 per split (only ~1.6 MB total)
        faces_b64 = {}
        labels = {}
        for split_name, (X_s, y_s) in self.splits.items():
            faces_b64[split_name] = _encode_uint8_b64(X_s)
            labels[split_name] = y_s.tolist()

        return {
            "dataset": {
                "name": "AT&T Olivetti Faces",
                "total": int(self.X_raw.shape[0]),
                "img_h": IMG_H,
                "img_w": IMG_W,
                "pixels": IMG_H * IMG_W,
                "num_classes": NUM_CLASSES,
                "splits": {k: int(v[0].shape[0]) for k, v in self.splits.items()},
                "featured_val_indices": [0, 18, 42, 65],
            },
            "pca": {
                "max_k": int(len(self.pca.singular_values_) - 1),
                "k_90": self.k_90,
                "k_95": self.k_95,
                "cum_var_ratio": np.round(self.cum_var_ratio, 6).tolist(),
                "evr": np.round(self.pca.explained_variance_ratio_, 8).tolist(),
                "singular_values": np.round(self.pca.singular_values_, 4).tolist(),
                "sklearn_check": self.sklearn_check,
                "mean_face": np.round(self.pca.mean_, 5).tolist(),
                "top_eigenfaces": eigen_list,
            },
            "latent_points": latent_points,
            "faces_b64": faces_b64,
            "labels": labels,
        }

    def reconstruct(self, split: str, idx: int, k: int) -> dict[str, Any]:
        """Reconstruct a single face at k components and compute exact metrics."""
        if split not in self.splits:
            raise ValueError(f"Unknown split: {split}")
        X_s, y_s = self.splits[split]
        idx = int(np.clip(idx, 0, len(X_s) - 1))
        max_k = len(self.pca.singular_values_) - 1
        k = int(np.clip(k, 1, max_k))

        x_orig = X_s[idx : idx + 1]
        z_full = self.pca.transform(x_orig, k=max_k)[0]
        z_k = z_full[:k].reshape(1, -1)
        x_rec = self.pca.inverse_transform(z_k, k=k)[0]
        x_rec_clipped = np.clip(x_rec, 0.0, 1.0)

        mse = float(np.mean((x_orig[0] - x_rec) ** 2))
        mse_clipped = float(np.mean((x_orig[0] - x_rec_clipped) ** 2))
        psnr = float(10.0 * np.log10(1.0 / max(mse_clipped, 1e-12)))
        cum_var = float(self.cum_var_ratio[k - 1] * 100.0)

        # Also compute global validation MSE at k
        Z_val_k = self.pca.transform(self.splits["val"][0], k=k)
        X_val_rec_k = self.pca.inverse_transform(Z_val_k, k=k)
        val_mse = float(np.mean((self.splits["val"][0] - X_val_rec_k) ** 2))

        return {
            "split": split,
            "idx": idx,
            "subject": int(y_s[idx]),
            "k": k,
            "recon": np.round(x_rec, 4).tolist(),
            "z_top16": np.round(z_full[:16], 4).tolist(),
            "mse": mse,
            "val_mse": val_mse,
            "psnr_db": psnr,
            "cum_var_pct": cum_var,
            "compression_ratio": float(4096.0 / k),
        }

    def run_grad_check(self) -> dict[str, Any]:
        """Run finite-difference gradient check for dropout p=0.0 and p=0.3."""
        results = {}
        for p in [0.0, 0.3]:
            errs = finite_difference_grad_check(dropout_p=p)
            results[f"{p:.1f}"] = {
                "dropout_p": p,
                "errors": errs,
                "passed": all(v < 1e-6 for v in errs.values()),
            }
        return {"checks": results, "threshold": 1e-6}

    def run_training(self, cfg: dict[str, Any]) -> dict[str, Any]:
        """Train TwoLayerNet on PCA features and return curves + test inspection."""
        max_k = len(self.pca.singular_values_) - 1
        k = int(np.clip(cfg.get("k", self.k_95), 5, max_k))
        hidden_dim = int(np.clip(cfg.get("hidden_dim", 128), 8, 512))
        dropout_p = float(np.clip(cfg.get("dropout_p", 0.0), 0.0, 0.8))
        lr = float(np.clip(cfg.get("lr", 0.05), 1e-4, 1.0))
        batch_size = int(np.clip(cfg.get("batch_size", 32), 1, 240))
        beta = float(np.clip(cfg.get("beta", 0.0), 0.0, 0.99))
        epochs = int(np.clip(cfg.get("epochs", 150), 10, 300))
        seed = int(cfg.get("seed", 42))

        X_tr, y_tr = self.splits["train"]
        X_va, y_va = self.splits["val"]
        X_te, y_te = self.splits["test"]

        X_tr_p = self.pca.transform(X_tr, k=k)
        X_va_p = self.pca.transform(X_va, k=k)
        X_te_p = self.pca.transform(X_te, k=k)

        net, hist = train_network(
            X_tr_p, y_tr, X_va_p, y_va,
            hidden_dim=hidden_dim,
            dropout_p=dropout_p,
            lr=lr,
            batch_size=batch_size,
            beta=beta,
            epochs=epochs,
            seed=seed,
        )
        self.latest_net = net
        self.latest_k = k

        test_probs, test_cache = net.forward(X_te_p, training=False)
        test_loss = net.compute_loss(test_probs, y_te)
        test_preds = np.argmax(test_probs, axis=1)
        test_acc = float(np.mean(test_preds == y_te))

        # Hidden activation sparsity on test set
        a1 = test_cache["A1"]
        dead_relu_frac = float(np.mean(np.all(a1 == 0.0, axis=0)))
        active_frac = float(np.mean(a1 > 0.0))

        # Build per-test-face diagnostic entries
        test_items = []
        for i in range(len(y_te)):
            probs_i = test_probs[i]
            top5_idx = np.argsort(probs_i)[::-1][:5]
            test_items.append({
                "idx": i,
                "true_subject": int(y_te[i]),
                "pred_subject": int(test_preds[i]),
                "correct": bool(test_preds[i] == y_te[i]),
                "confidence": float(probs_i[test_preds[i]]),
                "true_prob": float(probs_i[y_te[i]]),
                "top5": [
                    {"subject": int(c), "prob": float(probs_i[c])}
                    for c in top5_idx
                ],
            })

        param_count = (
            net.params["W1"].size
            + net.params["b1"].size
            + net.params["W2"].size
            + net.params["b2"].size
        )

        # Downsample step_loss if huge (e.g. bs=1 -> 36000 steps) while keeping first 200 exact
        step_loss = hist["step_loss"]
        step_preview = np.round(step_loss[: min(300, len(step_loss))], 4).tolist()

        return {
            "config": {
                "k": k,
                "hidden_dim": hidden_dim,
                "dropout_p": dropout_p,
                "lr": lr,
                "batch_size": batch_size,
                "beta": beta,
                "epochs": epochs,
                "seed": seed,
                "param_count": int(param_count),
            },
            "metrics": {
                "elapsed_sec": round(float(hist["elapsed_sec"]), 3),
                "train_loss_final": float(hist["train_loss"][-1]),
                "val_loss_final": float(hist["val_loss"][-1]),
                "test_loss": test_loss,
                "train_acc_final": float(hist["train_acc"][-1]),
                "val_acc_final": float(hist["val_acc"][-1]),
                "val_acc_best": float(np.max(hist["val_acc"])),
                "test_acc": test_acc,
                "dead_relu_frac": dead_relu_frac,
                "active_frac": active_frac,
            },
            "history": {
                "train_loss": np.round(hist["train_loss"], 5).tolist(),
                "val_loss": np.round(hist["val_loss"], 5).tolist(),
                "train_acc": np.round(hist["train_acc"], 5).tolist(),
                "val_acc": np.round(hist["val_acc"], 5).tolist(),
                "step_loss_head": step_preview,
            },
            "test_items": test_items,
        }

    def run_optimizer_experiment(self, cfg: dict[str, Any]) -> dict[str, Any]:
        """Run Block 3 Experiment 1: 4 optimizers across 3 seeds."""
        lr = float(np.clip(cfg.get("lr", 0.02), 1e-4, 0.5))
        epochs = int(np.clip(cfg.get("epochs", 120), 20, 200))
        hidden_dim = int(np.clip(cfg.get("hidden_dim", 128), 16, 512))
        seeds = [0, 1, 2]

        X_tr, y_tr = self.splits["train"]
        X_va, y_va = self.splits["val"]
        X_te, y_te = self.splits["test"]

        X_tr_p = self.pca.transform(X_tr, k=self.k_95)
        X_va_p = self.pca.transform(X_va, k=self.k_95)
        X_te_p = self.pca.transform(X_te, k=self.k_95)

        opt_configs = [
            {"id": "batch_gd", "label": "Batch GD (bs=240)", "batch_size": 240, "beta": 0.0, "color": "#38BDF8"},
            {"id": "pure_sgd", "label": "Pure SGD (bs=1)", "batch_size": 1, "beta": 0.0, "color": "#F87171"},
            {"id": "minibatch", "label": "Mini-Batch SGD (bs=32)", "batch_size": 32, "beta": 0.0, "color": "#FF6B2B"},
            {"id": "momentum", "label": "Momentum (bs=32, β=0.9)", "batch_size": 32, "beta": 0.9, "color": "#34D399"},
        ]

        series = []
        for ocfg in opt_configs:
            runs = []
            test_accs = []
            for s in seeds:
                net, hist = train_network(
                    X_tr_p, y_tr, X_va_p, y_va,
                    hidden_dim=hidden_dim, dropout_p=0.0,
                    lr=lr, batch_size=ocfg["batch_size"], beta=ocfg["beta"],
                    epochs=epochs, seed=s,
                )
                _, te_acc = net.evaluate(X_te_p, y_te)
                runs.append(hist)
                test_accs.append(te_acc)

            tr_loss_mat = np.array([r["train_loss"] for r in runs])
            va_acc_mat = np.array([r["val_acc"] * 100.0 for r in runs])
            te_acc_arr = np.array(test_accs) * 100.0
            bump = float(np.mean([np.std(np.diff(r["step_loss"][:200])) for r in runs]))

            series.append({
                "id": ocfg["id"],
                "label": ocfg["label"],
                "color": ocfg["color"],
                "batch_size": ocfg["batch_size"],
                "beta": ocfg["beta"],
                "tr_loss_mean": np.round(tr_loss_mat.mean(axis=0), 5).tolist(),
                "tr_loss_std": np.round(tr_loss_mat.std(axis=0), 5).tolist(),
                "va_acc_mean": np.round(va_acc_mat.mean(axis=0), 3).tolist(),
                "va_acc_std": np.round(va_acc_mat.std(axis=0), 3).tolist(),
                "step_loss_120": np.round(runs[0]["step_loss"][:120], 4).tolist(),
                "summary": {
                    "final_tr_loss_mean": float(tr_loss_mat[:, -1].mean()),
                    "final_tr_loss_std": float(tr_loss_mat[:, -1].std()),
                    "val_acc_mean": float(va_acc_mat[:, -1].mean()),
                    "val_acc_std": float(va_acc_mat[:, -1].std()),
                    "test_acc_mean": float(te_acc_arr.mean()),
                    "test_acc_std": float(te_acc_arr.std()),
                    "bumpiness": bump,
                },
            })

        return {"lr": lr, "epochs": epochs, "hidden_dim": hidden_dim, "k": self.k_95, "series": series}

    def run_dropout_experiment(self, cfg: dict[str, Any]) -> dict[str, Any]:
        """Run Block 3 Experiment 2: Inverted Dropout p in {0.0, 0.2, 0.5} across 3 seeds."""
        lr = float(np.clip(cfg.get("lr", 0.03), 1e-4, 0.5))
        epochs = int(np.clip(cfg.get("epochs", 150), 20, 220))
        hidden_dim = int(np.clip(cfg.get("hidden_dim", 256), 32, 512))
        seeds = [0, 1, 2]

        X_tr, y_tr = self.splits["train"]
        X_va, y_va = self.splits["val"]
        X_te, y_te = self.splits["test"]

        X_tr_p = self.pca.transform(X_tr, k=self.k_95)
        X_va_p = self.pca.transform(X_va, k=self.k_95)
        X_te_p = self.pca.transform(X_te, k=self.k_95)

        drop_configs = [
            {"p": 0.0, "label": "p = 0.0 (No Dropout)", "color": "#F87171"},
            {"p": 0.2, "label": "p = 0.2 (Mild)", "color": "#38BDF8"},
            {"p": 0.5, "label": "p = 0.5 (Strong)", "color": "#34D399"},
        ]

        series = []
        for dcfg in drop_configs:
            runs = []
            test_accs = []
            for s in seeds:
                net, hist = train_network(
                    X_tr_p, y_tr, X_va_p, y_va,
                    hidden_dim=hidden_dim, dropout_p=dcfg["p"],
                    lr=lr, batch_size=32, beta=0.9,
                    epochs=epochs, seed=s,
                )
                _, te_acc = net.evaluate(X_te_p, y_te)
                runs.append(hist)
                test_accs.append(te_acc)

            tr_mat = np.array([r["train_acc"] * 100.0 for r in runs])
            va_mat = np.array([r["val_acc"] * 100.0 for r in runs])
            gap_mat = tr_mat - va_mat
            vl_mat = np.array([r["val_loss"] for r in runs])
            te_arr = np.array(test_accs) * 100.0
            va_best = np.array([np.max(r["val_acc"]) * 100.0 for r in runs])

            series.append({
                "p": dcfg["p"],
                "label": dcfg["label"],
                "color": dcfg["color"],
                "tr_acc_mean": np.round(tr_mat.mean(axis=0), 3).tolist(),
                "va_acc_mean": np.round(va_mat.mean(axis=0), 3).tolist(),
                "gap_mean": np.round(gap_mat.mean(axis=0), 3).tolist(),
                "gap_std": np.round(gap_mat.std(axis=0), 3).tolist(),
                "val_loss_mean": np.round(vl_mat.mean(axis=0), 5).tolist(),
                "val_loss_std": np.round(vl_mat.std(axis=0), 5).tolist(),
                "summary": {
                    "train_acc_mean": float(tr_mat[:, -1].mean()),
                    "train_acc_std": float(tr_mat[:, -1].std()),
                    "val_acc_mean": float(va_mat[:, -1].mean()),
                    "val_acc_std": float(va_mat[:, -1].std()),
                    "val_best_mean": float(va_best.mean()),
                    "val_best_std": float(va_best.std()),
                    "gap_mean": float(gap_mat[:, -1].mean()),
                    "gap_std": float(gap_mat[:, -1].std()),
                    "val_loss_mean": float(vl_mat[:, -1].mean()),
                    "val_loss_std": float(vl_mat[:, -1].std()),
                    "test_acc_mean": float(te_arr.mean()),
                    "test_acc_std": float(te_arr.std()),
                },
            })

        return {"lr": lr, "epochs": epochs, "hidden_dim": hidden_dim, "k": self.k_95, "series": series}
