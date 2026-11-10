from __future__ import annotations

from collections import Counter
from pathlib import Path

import pandas as pd
import pytest


def test_local_wednesday_cicids2017_counts_match_expected_release() -> None:
    path = Path("data/CICIDS2017/MachineLearningCVE/Wednesday-workingHours.pcap_ISCX.csv")
    if not path.exists():
        pytest.skip("Local CICIDS2017 Wednesday CSV is not present.")

    counts: Counter[str] = Counter()
    for chunk in pd.read_csv(path, usecols=lambda column: column.strip() == "Label", chunksize=250_000):
        label_column = next(column for column in chunk.columns if column.strip() == "Label")
        labels = chunk[label_column].astype(str).str.strip()
        counts.update(labels.value_counts().to_dict())

    assert counts["BENIGN"] == 440031
    assert counts["DoS slowloris"] == 5796
    assert counts["DoS Slowhttptest"] == 5499
    assert counts["DoS Hulk"] == 231073
    assert counts["DoS GoldenEye"] == 10293
    assert counts["Heartbleed"] == 11
