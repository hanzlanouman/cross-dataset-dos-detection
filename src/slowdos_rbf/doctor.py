from __future__ import annotations

import importlib
import platform
import sys
from pathlib import Path
from typing import Any

from slowdos_rbf.config import Config, load_config


def _source_files(config: Config) -> list[Path]:
    if config.dataset.kind == "combined_domains":
        return [
            source
            for member in config.dataset.member_configs
            for source in _source_files(load_config(config.project_root / member))
        ]
    if config.dataset.kind == "multi_csv_days":
        import glob

        pattern = str(config.project_root / (config.dataset.source_glob or ""))
        return [Path(path) for path in sorted(glob.glob(pattern))]
    return [config.paths.source_csv]


def doctor_report(config: Config) -> dict[str, Any]:
    modules = [
        "joblib",
        "lightgbm",
        "matplotlib",
        "numpy",
        "pandas",
        "psutil",
        "pyarrow",
        "sklearn",
        "seaborn",
        "scipy",
        "torch",
        "yaml",
    ]
    errors: list[str] = []
    dependencies: dict[str, bool] = {}
    versions: dict[str, str] = {}
    for name in modules:
        try:
            module = importlib.import_module(name)
            dependencies[name] = True
            versions[name] = str(getattr(module, "__version__", "unknown"))
        except Exception as exc:
            dependencies[name] = False
            errors.append(f"{name}: {exc}")
    if sys.version_info[:2] != (3, 11):
        errors.append("Python 3.11 is required by pyproject.toml.")
    try:
        sources = _source_files(config)
        if not sources or not all(path.is_file() for path in sources):
            errors.append("Dataset source files are missing.")
    except Exception as exc:
        sources = []
        errors.append(f"Dataset configuration: {exc}")
    report: dict[str, Any] = {
        "python": platform.python_version(),
        "executable": sys.executable,
        "platform": platform.platform(),
        "source_csv": str(config.paths.source_csv),
        "source_csv_exists": config.paths.source_csv.exists(),
        "run_dir": str(config.paths.run_dir),
        "dataset_kind": config.dataset.kind,
        "source_files": [str(path) for path in sources],
        "dependencies": dependencies,
        "versions": versions,
    }
    try:
        import torch

        report["torch"] = {
            "version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        }
        if torch.cuda.is_available():
            # Availability alone does not establish that the installed CUDA build works.
            x = torch.ones((4, 4), device="cuda")
            assert float((x @ x).sum().cpu()) == 64.0
            report["torch"]["cuda_compute_ok"] = True
    except Exception as exc:  # pragma: no cover - environment diagnostic
        report["torch_error"] = str(exc)
        errors.append(f"PyTorch compute: {exc}")
    try:
        import numpy as np
        from sklearn.cluster import MiniBatchKMeans
        from threadpoolctl import threadpool_info

        assert np.allclose(np.linalg.solve(np.eye(2), np.ones(2)), np.ones(2))
        MiniBatchKMeans(n_clusters=2, n_init=1, random_state=42).fit(
            np.random.default_rng(42).normal(size=(20, 3))
        )
        report["numerics_ok"] = True
        report["native_threadpools"] = threadpool_info()
    except Exception as exc:
        report["numerics_ok"] = False
        errors.append(f"Numerics: {exc}")
    report["healthy"] = not errors
    report["errors"] = errors
    return report
