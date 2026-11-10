from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str]) -> dict[str, Any]:
    labels = np.arange(len(class_names))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
        ),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "per_class_accuracy": per_class_accuracy(cm, class_names),
        "specificity": per_class_specificity(cm, class_names),
    }


def per_class_accuracy(cm: np.ndarray, class_names: list[str]) -> dict[str, float]:
    values: dict[str, float] = {}
    for idx, name in enumerate(class_names):
        support = cm[idx].sum()
        values[name] = float(cm[idx, idx] / support) if support else 0.0
    return values


def per_class_specificity(cm: np.ndarray, class_names: list[str]) -> dict[str, float]:
    total = cm.sum()
    values: dict[str, float] = {}
    for idx, name in enumerate(class_names):
        tp = cm[idx, idx]
        fp = cm[:, idx].sum() - tp
        fn = cm[idx, :].sum() - tp
        tn = total - tp - fp - fn
        values[name] = float(tn / (tn + fp)) if (tn + fp) else 0.0
    return values


def report_to_frame(metrics: dict[str, Any], class_names: list[str]) -> pd.DataFrame:
    rows = []
    report = metrics["classification_report"]
    for name in class_names:
        item = report[name]
        rows.append(
            {
                "class": name,
                "precision": item["precision"],
                "recall": item["recall"],
                "f1_score": item["f1-score"],
                "specificity": metrics["specificity"][name],
                "class_accuracy": metrics["per_class_accuracy"][name],
                "support": item["support"],
            }
        )
    for key in ("macro avg", "weighted avg"):
        item = report[key]
        rows.append(
            {
                "class": key,
                "precision": item["precision"],
                "recall": item["recall"],
                "f1_score": item["f1-score"],
                "specificity": np.nan,
                "class_accuracy": np.nan,
                "support": item["support"],
            }
        )
    return pd.DataFrame(rows)
