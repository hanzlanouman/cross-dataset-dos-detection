from __future__ import annotations

import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
import psutil
import torch

from slowdos_rbf.autoencoder import load_autoencoder, resolve_device
from slowdos_rbf.classifiers import MODEL_ORDER, load_main_latents
from slowdos_rbf.config import Config
from slowdos_rbf.data import load_arrays
from slowdos_rbf.io import file_size_mb, write_json


def benchmark_runtime(config: Config) -> dict[str, Any]:
    if config.experiments.benchmark_n_jobs < 1:
        raise ValueError("experiments.benchmark_n_jobs must be at least 1.")
    arrays = load_arrays(config)
    latent = load_main_latents(config)
    x_test = arrays["x_test"].astype("float32")
    latent_test = latent["test"].astype("float32")
    batch_size = min(config.experiments.benchmark_batch_size, len(x_test))
    x_batch = x_test[:batch_size]
    latent_batch = latent_test[:batch_size]
    encoder = load_autoencoder(config.paths.models_dir / "autoencoder" / "model.pt")
    device = resolve_device(config.autoencoder.device)
    pin_memory = bool(config.autoencoder.pin_memory and device.type == "cuda")
    encoder = encoder.to(device)
    encoder.eval()
    rows = []
    for model_name in MODEL_ORDER:
        model_path = config.paths.models_dir / model_name / "model.joblib"
        if not model_path.exists():
            continue
        classifier = joblib.load(model_path)
        if hasattr(classifier, "get_params") and "n_jobs" in classifier.get_params():
            classifier.set_params(n_jobs=config.experiments.benchmark_n_jobs)
        end_to_end = []
        classifier_only = []
        process = psutil.Process()
        before_mem = process.memory_info().rss
        for _ in range(config.experiments.benchmark_repeats):
            started = time.perf_counter()
            with torch.no_grad():
                input_tensor = torch.from_numpy(x_batch).pin_memory() if pin_memory else torch.from_numpy(x_batch)
                _, encoded = encoder(input_tensor.to(device, non_blocking=pin_memory))
            classifier.predict(encoded.detach().cpu().numpy())
            end_to_end.append(time.perf_counter() - started)

            started = time.perf_counter()
            classifier.predict(latent_batch)
            classifier_only.append(time.perf_counter() - started)
        after_mem = process.memory_info().rss
        rows.append(
            {
                "model": model_name,
                "batch_size": batch_size,
                "classifier_n_jobs": config.experiments.benchmark_n_jobs,
                "end_to_end_seconds_per_1000_mean": float(np.mean(end_to_end) / batch_size * 1000),
                "end_to_end_seconds_per_1000_sd": float(np.std(end_to_end) / batch_size * 1000),
                "classifier_seconds_per_1000_mean": float(np.mean(classifier_only) / batch_size * 1000),
                "classifier_seconds_per_1000_sd": float(np.std(classifier_only) / batch_size * 1000),
                "rss_delta_mb": float((after_mem - before_mem) / (1024 * 1024)),
                "model_size_mb": file_size_mb(model_path),
            }
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(config.paths.tables_dir / "runtime_costs.csv", index=False)
    payload = {"rows": rows}
    write_json(config.paths.data_dir / "runtime_costs.json", payload)
    return payload
