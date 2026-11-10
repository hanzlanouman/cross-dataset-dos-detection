from __future__ import annotations

from pathlib import Path

from slowdos_rbf.config import apply_smoke_overrides, load_config


def test_config_loads_main_profile() -> None:
    config = load_config(Path("configs/jcp_rbf.yaml"))
    assert config.paths.source_csv.name == "Wednesday-workingHours.pcap_ISCX.csv"
    assert config.data.expected_feature_count == 77
    assert config.autoencoder.latent_dim == 10
    assert config.rbfnn.centers == 2000


def test_smoke_overrides_are_small() -> None:
    config = load_config(Path("configs/jcp_rbf.yaml"))
    apply_smoke_overrides(config)
    assert config.autoencoder.epochs <= 3
    assert config.rbfnn.centers <= 40
    assert config.experiments.cv_folds == 3
