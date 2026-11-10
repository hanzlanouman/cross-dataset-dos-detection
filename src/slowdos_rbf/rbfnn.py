from __future__ import annotations

import numpy as np
from sklearn.cluster import MiniBatchKMeans


class RBFNNClassifier:
    def __init__(
        self,
        n_centers: int = 2000,
        sigma: float = 1.5,
        regularization: float = 1e-8,
        random_state: int = 42,
        kmeans_batch_size: int = 2048,
        rbf_batch_size: int = 4096,
    ) -> None:
        self.n_centers = int(n_centers)
        self.sigma = float(sigma)
        self.regularization = float(regularization)
        self.random_state = int(random_state)
        self.kmeans_batch_size = int(kmeans_batch_size)
        self.rbf_batch_size = int(rbf_batch_size)
        self.kmeans_: MiniBatchKMeans | None = None
        self.centers_: np.ndarray | None = None
        self.weights_: np.ndarray | None = None
        self.classes_: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> "RBFNNClassifier":
        x = np.asarray(x, dtype=np.float32)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        centers = min(self.n_centers, len(x))
        self.kmeans_ = MiniBatchKMeans(
            n_clusters=centers,
            batch_size=min(self.kmeans_batch_size, len(x)),
            random_state=self.random_state,
            n_init="auto",
        )
        self.kmeans_.fit(x)
        self.centers_ = self.kmeans_.cluster_centers_.astype(np.float32)
        phi = self.transform(x)
        y_one_hot = np.zeros((len(y), len(self.classes_)), dtype=np.float64)
        class_to_col = {label: idx for idx, label in enumerate(self.classes_)}
        for row, label in enumerate(y):
            y_one_hot[row, class_to_col[label]] = 1.0
        xtx = phi.T @ phi
        xtx += self.regularization * np.eye(xtx.shape[0], dtype=np.float64)
        xty = phi.T @ y_one_hot
        self.weights_ = np.linalg.solve(xtx, xty)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.centers_ is None:
            raise RuntimeError("RBFNNClassifier must be fitted before transform.")
        x = np.asarray(x, dtype=np.float32)
        chunks = []
        denom = 2.0 * self.sigma * self.sigma
        center_norms = np.sum(self.centers_ * self.centers_, axis=1, dtype=np.float32)
        for start in range(0, len(x), self.rbf_batch_size):
            batch = x[start : start + self.rbf_batch_size]
            batch_norms = np.sum(batch * batch, axis=1, keepdims=True, dtype=np.float32)
            dist2 = np.maximum(batch_norms + center_norms[None, :] - 2.0 * batch @ self.centers_.T, 0.0)
            chunks.append(np.exp(-dist2 / denom).astype(np.float64))
        return np.vstack(chunks)

    def decision_function(self, x: np.ndarray) -> np.ndarray:
        if self.weights_ is None:
            raise RuntimeError("RBFNNClassifier must be fitted before prediction.")
        return self.transform(x) @ self.weights_

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.classes_ is None:
            raise RuntimeError("RBFNNClassifier must be fitted before prediction.")
        scores = self.decision_function(x)
        return self.classes_[np.argmax(scores, axis=1)]

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        scores = self.decision_function(x)
        scores = scores - scores.max(axis=1, keepdims=True)
        exp_scores = np.exp(scores)
        return exp_scores / exp_scores.sum(axis=1, keepdims=True)
