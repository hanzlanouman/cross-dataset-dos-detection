from __future__ import annotations

import time
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from slowdos_rbf.config import Config
from slowdos_rbf.data import load_arrays
from slowdos_rbf.io import ensure_dir, write_json
from slowdos_rbf.plots import plot_autoencoder_architecture, plot_loss


class TabularAutoencoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: list[int], latent_dim: int) -> None:
        super().__init__()
        encoder_layers: list[nn.Module] = []
        previous = input_dim
        for hidden in hidden_dims:
            encoder_layers.extend([nn.Linear(previous, hidden), nn.ReLU()])
            previous = hidden
        encoder_layers.append(nn.Linear(previous, latent_dim))
        self.encoder = nn.Sequential(*encoder_layers)

        decoder_layers: list[nn.Module] = []
        previous = latent_dim
        for hidden in reversed(hidden_dims):
            decoder_layers.extend([nn.Linear(previous, hidden), nn.ReLU()])
            previous = hidden
        decoder_layers.extend([nn.Linear(previous, input_dim), nn.Sigmoid()])
        self.decoder = nn.Sequential(*decoder_layers)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        latent = self.encoder(x)
        reconstructed = self.decoder(latent)
        return reconstructed, latent


def train_autoencoder(
    config: Config,
    latent_dim: int | None = None,
    output_name: str = "autoencoder",
) -> dict[str, Any]:
    arrays = load_arrays(config)
    x_train = arrays["x_train"].astype("float32")
    y_train = arrays["y_train"]
    input_dim = x_train.shape[1]
    latent = latent_dim or config.autoencoder.latent_dim
    output_dir = ensure_dir(config.paths.models_dir / output_name)
    started = time.perf_counter()

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)

    train_x, val_x = train_test_split(
        x_train,
        test_size=config.autoencoder.validation_size,
        stratify=y_train,
        random_state=config.seed,
    )
    device = resolve_device(config.autoencoder.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = False
    pin_memory = bool(config.autoencoder.pin_memory and device.type == "cuda")
    model = TabularAutoencoder(input_dim, config.autoencoder.hidden_dims, latent).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.autoencoder.learning_rate)
    criterion = nn.MSELoss()
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(train_x)),
        batch_size=config.autoencoder.batch_size,
        shuffle=True,
        num_workers=config.autoencoder.num_workers,
        pin_memory=pin_memory,
        persistent_workers=config.autoencoder.num_workers > 0,
    )
    val_tensor = torch.from_numpy(val_x).to(device)
    history: list[dict[str, float]] = []
    best_state = None
    best_val = float("inf")
    stale = 0

    for epoch in range(1, config.autoencoder.epochs + 1):
        model.train()
        train_losses = []
        for (batch,) in train_loader:
            batch = batch.to(device, non_blocking=pin_memory)
            optimizer.zero_grad(set_to_none=True)
            reconstructed, _ = model(batch)
            loss = criterion(reconstructed, batch)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))
        model.eval()
        with torch.no_grad():
            reconstructed, _ = model(val_tensor)
            val_loss = float(criterion(reconstructed, val_tensor).detach().cpu())
        train_loss = float(np.mean(train_losses))
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        if val_loss < best_val - 1e-8:
            best_val = val_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if stale >= config.autoencoder.early_stopping_patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "input_dim": input_dim,
            "hidden_dims": config.autoencoder.hidden_dims,
            "latent_dim": latent,
        },
        output_dir / "model.pt",
    )
    pd.DataFrame(history).to_csv(output_dir / "history.csv", index=False)
    plot_loss(history, config.paths.figures_dir / f"{output_name}_loss.svg")
    if output_name == "autoencoder":
        plot_autoencoder_architecture(
            input_dim,
            config.autoencoder.hidden_dims,
            latent,
            config.paths.figures_dir / "autoencoder_architecture.svg",
        )
    encoded = encode_with_model(
        model,
        arrays,
        device,
        batch_size=config.autoencoder.encode_batch_size,
        pin_memory=pin_memory,
    )
    for key, value in encoded.items():
        np.save(output_dir / f"{key}.npy", value)
    summary = {
        "input_dim": int(input_dim),
        "hidden_dims": config.autoencoder.hidden_dims,
        "latent_dim": int(latent),
        "epochs_ran": len(history),
        "best_val_loss": float(best_val),
        "final_train_loss": float(history[-1]["train_loss"]),
        "final_val_loss": float(history[-1]["val_loss"]),
        "elapsed_seconds": time.perf_counter() - started,
        "device": str(device),
        "seed": config.seed,
        "model_path": str(output_dir / "model.pt"),
    }
    write_json(output_dir / "summary.json", summary)
    if output_name == "autoencoder":
        write_json(config.paths.data_dir / "autoencoder_summary.json", summary)
    return summary


def load_autoencoder(model_path: Path) -> TabularAutoencoder:
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    model = TabularAutoencoder(
        int(checkpoint["input_dim"]),
        list(checkpoint["hidden_dims"]),
        int(checkpoint["latent_dim"]),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def encode_main(config: Config) -> dict[str, np.ndarray]:
    model_path = config.paths.models_dir / "autoencoder" / "model.pt"
    if not model_path.exists():
        raise FileNotFoundError(f"Autoencoder checkpoint missing: {model_path}")
    arrays = load_arrays(config)
    model = load_autoencoder(model_path)
    return encode_with_model(model, arrays, torch.device("cpu"))


def _encode_array(
    model: TabularAutoencoder,
    array: np.ndarray,
    device: torch.device,
    batch_size: int,
    pin_memory: bool,
) -> np.ndarray:
    loader = DataLoader(
        TensorDataset(torch.from_numpy(array)),
        batch_size=batch_size,
        shuffle=False,
        pin_memory=pin_memory,
    )
    chunks = []
    model.eval()
    with torch.no_grad():
        for (batch,) in loader:
            _, latent = model(batch.to(device, non_blocking=pin_memory))
            chunks.append(latent.detach().cpu().numpy().astype("float32"))
    return np.concatenate(chunks, axis=0)


def encode_with_model(
    model: TabularAutoencoder,
    arrays: dict[str, np.ndarray],
    device: torch.device,
    batch_size: int | None = None,
    pin_memory: bool | None = None,
) -> dict[str, np.ndarray]:
    model = model.to(device)
    use_pin_memory = bool(pin_memory if pin_memory is not None else device.type == "cuda")
    encode_batch_size = int(batch_size or 8192)
    output = {}
    for key in ("x", "x_train", "x_test"):
        output[f"latent_{key[2:] if key.startswith('x_') else 'full'}"] = _encode_array(
            model,
            arrays[key].astype("float32"),
            device,
            batch_size=encode_batch_size,
            pin_memory=use_pin_memory,
        )
    return output


def resolve_device(setting: str) -> torch.device:
    if setting == "cuda":
        return torch.device("cuda")
    if setting == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
