"""Regression checks for tied scores and subtype protection in the revision."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "review_fit", Path(__file__).resolve().parents[1] / "scripts/review_fit.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_subtype_calibration_protects_underrepresented_low_scores():
    y = np.array([0] * 300 + [1] * 990 + [2] * 10)
    s = np.array([0.1] * 300 + [0.9] * 990 + [0.2] * 10)
    classes = [0, 1, 2]
    aggregate = module.routing_threshold(s, y, classes, "aggregate")
    protected = module.routing_threshold(s, y, classes, "per_subtype")
    assert (aggregate, protected) == (0.9, 0.2)
    assert np.mean(s[y != 0] >= aggregate) == 0.99
    assert np.mean(s[y == 2] >= aggregate) == 0
    assert np.all(s[y == 2] >= protected)
    with pytest.raises(ValueError, match="Missing calibration class"):
        module.routing_threshold(s, y, [*classes, 3], "per_subtype")


def test_binary_and_subtype_recall_distinguish_cloud_errors():
    y = np.array([0, 1, 2, 4])
    result = module.scores(y, np.array([0, 2, 2, 0]), np.array([0, 1, 2, 4]))
    assert result["binary_recall"] == pytest.approx(2 / 3)
    assert result["recall_1"] == 0
    assert result["accuracy"] == 0.5
