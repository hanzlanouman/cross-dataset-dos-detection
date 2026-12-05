"""Regression checks for a four-label target evaluated with a five-output classifier."""

import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from supervisor_external import FAMILY, matrix, metrics  # noqa: E402


def test_absent_goldeneye_predictions_remain_errors():
    y = np.array([0, 0, 2, 2, 3, 4, 4])
    pred = np.array([1, 0, 1, 2, 3, 0, 4])
    routed = np.bincount(y[pred != 0], minlength=5)
    result = metrics(matrix(y, pred), routed, "Early gate")
    assert np.isclose(
        result["macro_f1"], f1_score(y, pred, labels=sorted(FAMILY.values()), average="macro")
    )
    assert np.isclose(result["binary_recall"], 4 / 5)
    assert result["benign_fpr"] == 0.5
    assert np.isclose(result["payload_bytes"], 40 * 5 / 7)
