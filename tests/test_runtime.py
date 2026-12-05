from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import yaml

from slowdos_rbf import cli
from slowdos_rbf.config import PathConfig, load_config


@pytest.mark.skipif(sys.platform != "win32", reason="Windows PowerShell entry point")
def test_powershell_forwards_cross_evaluate_output_option(tmp_path):
    root = Path(__file__).resolve().parents[1]
    if not any((root / ".venv" / path).is_file() for path in ("python.exe", "Scripts/python.exe")):
        pytest.skip("The PowerShell wrapper requires the project-local environment")
    result = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
         str(root / "scripts/run.ps1"), "cross-evaluate", "--out", str(tmp_path / "cross eval"),
         "--help"],
        cwd=tmp_path, capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "--config-a" in result.stdout


def test_config_root_does_not_depend_on_working_directory(tmp_path, monkeypatch):
    path = Path("configs/jcp_rbf.yaml").resolve()
    expected = path.parent.parent
    monkeypatch.chdir(tmp_path)
    config = load_config(path)
    assert config.project_root == expected
    assert config.paths.source_csv.is_relative_to(expected)


@pytest.mark.parametrize("healthy,code", [(True, 0), (False, 1)])
def test_doctor_is_read_only_and_returns_health_status(tmp_path, monkeypatch, healthy, code):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({
        "project_root": str(tmp_path),
        "paths": {"source_csv": "missing.csv", "run_dir": "untouched"},
        "data": {"target_labels": ["BENIGN"]},
    }), encoding="utf-8")
    monkeypatch.setattr(cli, "doctor_report", lambda config: {"healthy": healthy})
    assert cli.main(["doctor", "--config", str(path)]) == code
    assert not (tmp_path / "untouched").exists()


@pytest.mark.parametrize("command", [
    "train-autoencoder", "train-classifiers", "run-cross-validation", "run-sensitivity",
    "benchmark-runtime", "build-report", "train-edge", "benchmark-edge",
])
def test_individual_stages_accept_smoke(command):
    assert cli.build_parser().parse_args([command, "--smoke"]).smoke


def test_autoencoder_repeats_cpu_training_with_same_seed(tmp_path):
    pytest.importorskip("torch")
    from slowdos_rbf.autoencoder import train_autoencoder

    config = load_config("configs/jcp_rbf.yaml")
    config.paths = PathConfig(source_csv=tmp_path / "unused.csv", run_dir=tmp_path)
    config.autoencoder.device = "cpu"
    config.autoencoder.num_workers = 0
    config.autoencoder.epochs = 2
    config.autoencoder.validation_size = 0.2
    config.paths.data_dir.mkdir()
    config.paths.figures_dir.mkdir()
    rng = np.random.default_rng(7)
    x = rng.random((125, 77), dtype=np.float32)
    y = np.tile(np.arange(5), 25)
    np.savez(config.paths.arrays_npz, x=x, y=y, x_train=x[:100],
             y_train=y[:100], x_test=x[100:], y_test=y[100:])
    train_autoencoder(config, output_name="first")
    train_autoencoder(config, output_name="second")
    first = np.load(config.paths.models_dir / "first/latent_test.npy")
    second = np.load(config.paths.models_dir / "second/latent_test.npy")
    np.testing.assert_array_equal(first, second)


def test_all_classifiers_train_and_reload(tmp_path):
    import joblib
    from slowdos_rbf.classifiers import MODEL_ORDER, train_classifiers

    config = load_config("configs/jcp_rbf.yaml")
    config.paths = PathConfig(source_csv=tmp_path / "unused.csv", run_dir=tmp_path)
    config.paths.data_dir.mkdir()
    latent_dir = config.paths.models_dir / "autoencoder"
    latent_dir.mkdir(parents=True)
    rng = np.random.default_rng(42)
    y = np.tile(np.arange(5), 40)
    latent = (rng.normal(0, 0.2, (200, 10)) + y[:, None]).astype("float32")
    np.savez(config.paths.arrays_npz, y_train=y[:150], y_test=y[150:])
    joblib.dump({"class_names": sorted(config.data.target_labels)}, config.paths.preprocess_joblib)
    for key, array in [("full", latent), ("train", latent[:150]), ("test", latent[150:])]:
        np.save(latent_dir / f"latent_{key}.npy", array)
    config.rbfnn.centers = 8
    config.random_forest.n_estimators = [5]
    config.random_forest.max_depth = [5]
    config.random_forest.min_samples_split = [2]
    config.random_forest.cv_folds = 2
    config.random_forest.n_jobs = 1
    config.lightgbm.num_leaves = [7]
    config.lightgbm.learning_rate = [0.1]
    config.lightgbm.reg_alpha = [0.0]
    config.lightgbm.reg_lambda = [0.0]
    config.lightgbm.cv_folds = 2
    config.lightgbm.n_jobs = 1
    results = train_classifiers(config)
    assert set(results) == set(MODEL_ORDER)
    for name in MODEL_ORDER:
        model = joblib.load(config.paths.models_dir / name / "model.joblib")
        assert np.mean(model.predict(latent[150:]) == y[150:]) > 0.8

    # Exercise repeated cost measurements with an explicit thread budget, rather
    # than creating a new parallel prediction pool for every timed call.
    import torch
    from slowdos_rbf.autoencoder import TabularAutoencoder
    from slowdos_rbf.benchmark import benchmark_runtime
    from slowdos_rbf.edge import benchmark_edge

    encoder = TabularAutoencoder(77, [8], 10)
    torch.save({"state_dict": encoder.state_dict(), "input_dim": 77,
                "hidden_dims": [8], "latent_dim": 10}, latent_dir / "model.pt")
    np.savez(config.paths.arrays_npz, y_train=y[:150], y_test=y[150:],
             x_test=rng.random((50, 77), dtype=np.float32))
    config.autoencoder.device = "cpu"
    config.experiments.benchmark_repeats = 2
    config.experiments.benchmark_batch_size = 25
    runtime = benchmark_runtime(config)
    assert len(runtime["rows"]) == 3
    assert {row["classifier_n_jobs"] for row in runtime["rows"]} == {1}
    edge = benchmark_edge(config, devices=["cpu"])
    assert {row["stage"] for row in edge["rows"]} == {"edge", "cloud"}
    assert {row["classifier_n_jobs"] for row in edge["rows"]} == {1}
