from __future__ import annotations

import numpy as np
import pytest

from slowdos_rbf.rbfnn import RBFNNClassifier


def test_rbfnn_trains_and_predicts_small_dataset() -> None:
    rng = np.random.default_rng(42)
    x0 = rng.normal(loc=-1.0, scale=0.1, size=(20, 2))
    x1 = rng.normal(loc=1.0, scale=0.1, size=(20, 2))
    x = np.vstack([x0, x1]).astype("float32")
    y = np.array([0] * 20 + [1] * 20)

    model = RBFNNClassifier(n_centers=8, sigma=1.0, regularization=1e-6, random_state=42)
    model.fit(x, y)

    pred = model.predict(x)
    assert pred.shape == y.shape
    assert (pred == y).mean() > 0.9


def test_autoencoder_forward_shape() -> None:
    torch = pytest.importorskip("torch")
    from slowdos_rbf.autoencoder import TabularAutoencoder

    model = TabularAutoencoder(input_dim=77, hidden_dims=[64, 32], latent_dim=10)
    x = torch.rand(4, 77)
    reconstructed, latent = model(x)
    assert reconstructed.shape == (4, 77)
    assert latent.shape == (4, 10)
