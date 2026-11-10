from __future__ import annotations

import functools
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.manifold import TSNE

from slowdos_rbf.io import ensure_dir


PALETTE = ["#2f5d7c", "#d58936", "#5b8f59", "#a53f2b", "#6a5a9e"]

_FIGURES_ENABLED = True


def set_figures_enabled(enabled: bool) -> None:
    """Globally enable/disable figure rendering.

    Disable to run the numeric pipeline headlessly — useful for CI or where a host's
    native matplotlib rendering stack is broken. Numeric artifacts (CSV/JSON/NPZ) are
    unaffected; only SVG figures are skipped.
    """
    global _FIGURES_ENABLED
    _FIGURES_ENABLED = bool(enabled)


def figures_enabled() -> bool:
    return _FIGURES_ENABLED


def _guarded(func: Callable) -> Callable:
    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any):
        if not _FIGURES_ENABLED:
            return None
        return func(*args, **kwargs)

    return wrapper


@_guarded
def plot_distributions(raw_counts: dict[str, int], balanced_counts: dict[str, int], path: Path) -> None:
    ensure_dir(path.parent)
    classes = sorted(set(raw_counts) | set(balanced_counts))
    data = pd.DataFrame(
        {
            "class": classes,
            "before": [raw_counts.get(item, 0) for item in classes],
            "after": [balanced_counts.get(item, 0) for item in classes],
        }
    ).melt(id_vars="class", var_name="stage", value_name="count")
    plt.figure(figsize=(11, 5))
    sns.barplot(data=data, x="class", y="count", hue="stage", palette=["#6c7a89", "#d58936"])
    plt.xticks(rotation=25, ha="right")
    plt.title("CICIDS2017 DoS Class Distribution Before and After Balancing")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


@_guarded
def plot_autoencoder_architecture(input_dim: int, hidden_dims: list[int], latent_dim: int, path: Path) -> None:
    ensure_dir(path.parent)
    layers = [input_dim, *hidden_dims, latent_dim, *reversed(hidden_dims), input_dim]
    colors = ["#2f5d7c"] * (len(hidden_dims) + 1) + ["#d58936"] + ["#5b8f59"] * (len(hidden_dims) + 1)
    plt.figure(figsize=(12, 3.5))
    ax = plt.gca()
    ax.axis("off")
    xs = np.linspace(0.04, 0.96, len(layers))
    for idx, (x, size) in enumerate(zip(xs, layers)):
        width = 0.095
        rect = plt.Rectangle((x - width / 2, 0.35), width, 0.3, color=colors[idx], alpha=0.9)
        ax.add_patch(rect)
        label = "latent" if idx == len(hidden_dims) + 1 else "layer"
        ax.text(x, 0.5, f"{label}\n{size}", ha="center", va="center", color="white", fontsize=9)
        if idx < len(layers) - 1:
            ax.annotate("", xy=(xs[idx + 1] - width / 2, 0.5), xytext=(x + width / 2, 0.5), arrowprops={"arrowstyle": "->"})
    ax.text(0.5, 0.85, "Symmetric fully connected autoencoder", ha="center", fontsize=13)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


@_guarded
def plot_loss(history: list[dict[str, float]], path: Path) -> None:
    ensure_dir(path.parent)
    df = pd.DataFrame(history)
    plt.figure(figsize=(8, 4.5))
    plt.plot(df["epoch"], df["train_loss"], label="train")
    plt.plot(df["epoch"], df["val_loss"], label="validation")
    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.title("Autoencoder Reconstruction Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


@_guarded
def plot_confusion_matrix(cm: list[list[int]], class_names: list[str], title: str, path: Path) -> None:
    ensure_dir(path.parent)
    plt.figure(figsize=(7.5, 6))
    sns.heatmap(
        np.asarray(cm),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=False,
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(title)
    plt.xticks(rotation=25, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


@_guarded
def plot_per_class_accuracy(metrics_by_model: dict[str, dict[str, Any]], class_names: list[str], path: Path) -> None:
    ensure_dir(path.parent)
    rows = []
    for model, metrics in metrics_by_model.items():
        for name in class_names:
            rows.append(
                {
                    "model": model,
                    "class": name,
                    "accuracy": metrics["per_class_accuracy"][name],
                }
            )
    df = pd.DataFrame(rows)
    plt.figure(figsize=(11, 5))
    sns.barplot(data=df, x="class", y="accuracy", hue="model", palette=PALETTE[: len(metrics_by_model)])
    plt.ylim(0.85, 1.01)
    plt.xticks(rotation=25, ha="right")
    plt.title("Per-Class Accuracy")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


@_guarded
def plot_cv(cv_frame: pd.DataFrame, path: Path) -> None:
    ensure_dir(path.parent)
    plt.figure(figsize=(9, 4.8))
    sns.barplot(data=cv_frame, x="fold", y="accuracy", hue="model", palette=PALETTE)
    plt.ylim(0.85, 1.01)
    plt.title("Five-Fold Cross-Validation Accuracy")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


@_guarded
def plot_sensitivity(frame: pd.DataFrame, x: str, y: str, title: str, path: Path) -> None:
    ensure_dir(path.parent)
    plt.figure(figsize=(8, 4.5))
    sns.lineplot(data=frame, x=x, y=y, marker="o")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


@_guarded
def plot_edge_cascade(frame: pd.DataFrame, path: Path) -> None:
    """Accuracy, escalation rate, and edge attack-recall vs the edge decision threshold."""
    ensure_dir(path.parent)
    fig, ax1 = plt.subplots(figsize=(8.5, 4.8))
    ax1.plot(frame["threshold"], frame["cascade_accuracy"], color=PALETTE[0], marker="o", label="cascade accuracy")
    ax1.plot(frame["threshold"], frame["edge_attack_recall"], color=PALETTE[3], marker="s", label="edge attack recall")
    ax1.set_xlabel("Edge decision threshold (P[attack])")
    ax1.set_ylabel("Accuracy / Recall")
    ax1.set_ylim(0.0, 1.02)
    ax2 = ax1.twinx()
    ax2.plot(frame["threshold"], frame["escalation_rate"], color=PALETTE[1], marker="^", linestyle="--", label="escalation rate")
    ax2.set_ylabel("Escalation rate")
    ax2.set_ylim(0.0, 1.02)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower center", fontsize=8)
    plt.title("Edge->Cloud Cascade: Accuracy / Recall / Escalation vs Threshold")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


@_guarded
def plot_tsne(latent: np.ndarray, y: np.ndarray, class_names: list[str], sample_size: int, seed: int, path: Path) -> None:
    ensure_dir(path.parent)
    rng = np.random.default_rng(seed)
    indices = np.arange(len(y))
    if len(indices) > sample_size:
        indices = rng.choice(indices, size=sample_size, replace=False)
    projected = TSNE(n_components=2, init="pca", learning_rate="auto", perplexity=30, random_state=seed).fit_transform(
        latent[indices]
    )
    df = pd.DataFrame({"x": projected[:, 0], "y": projected[:, 1], "class": [class_names[i] for i in y[indices]]})
    plt.figure(figsize=(8, 6))
    sns.scatterplot(data=df, x="x", y="y", hue="class", s=12, linewidth=0, palette=PALETTE)
    plt.title("t-SNE Projection of Autoencoder Latent Features")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
