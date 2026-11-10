"""Combined-domain robustness experiment (RQ3).

The cross-dataset matrix (``crosseval.py``) measures *raw transfer*: a fully independent
single-domain pipeline applied to the other domain. This module answers the complementary
question — **does training the classifier on both domains improve worst-domain robustness?** —
with a controlled ablation in which everything except the classifier's training-set composition
is held fixed.

Design (valid + comparable by construction):
  * One autoencoder + one scaler, trained on the combined 2017+2018 data (shared infrastructure).
  * Three classifier training setups on the *same* latent features:
        - ``2017_only``  : classifier trained on combined-train rows from the 2017 domain only
        - ``2018_only``  : classifier trained on combined-train rows from the 2018 domain only
        - ``combined``   : classifier trained on all combined-train rows
  * Every setup is scored on the *same* held-out combined test split, sliced per domain.

Because the latent space, scaler, and held-out test rows are identical across setups, the only
variable is which domains the classifier learned from — so a worst-domain macro-F1 gain is
attributable to combined-domain training, not to preprocessing differences.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from slowdos_rbf.classifiers import MODEL_ORDER, load_main_latents, train_fixed_classifier
from slowdos_rbf.config import Config, load_config
from slowdos_rbf.data import load_arrays, load_preprocess
from slowdos_rbf.io import ensure_dir, write_json, write_markdown
from slowdos_rbf.metrics import evaluate_predictions


def evaluate_combined(config: Config, models: list[str] | None = None) -> dict[str, Any]:
    """Run the classifier-training-set ablation and emit the robustness tables/report."""
    started = time.perf_counter()
    models = models or MODEL_ORDER
    preprocess = load_preprocess(config)
    class_names = list(preprocess["class_names"])
    arrays = load_arrays(config)
    if "domain_train" not in arrays or "domain_test" not in arrays:
        raise ValueError(
            "Prepared arrays carry no domain tags. evaluate-combined requires a combined_domains "
            "run (dataset.kind: combined_domains). Run-all on the combined config first."
        )
    latent = load_main_latents(config)
    latent_train, latent_test = latent["train"], latent["test"]
    y_train, y_test = arrays["y_train"], arrays["y_test"]
    domain_train = arrays["domain_train"].astype(str)
    domain_test = arrays["domain_test"].astype(str)
    domains = sorted(set(domain_train) | set(domain_test))

    # Training setups: each single domain, plus the combined set.
    setups: dict[str, np.ndarray] = {f"{d}_only": (domain_train == d) for d in domains}
    setups["combined"] = np.ones(len(domain_train), dtype=bool)

    rows: list[dict[str, Any]] = []
    per_class_payload: list[dict[str, Any]] = []
    for model_name in models:
        for setup_name, train_mask in setups.items():
            clf = train_fixed_classifier(
                model_name, config, latent_train[train_mask], y_train[train_mask]
            )
            macro_f1_by_domain: dict[str, float] = {}
            for test_domain in domains:
                test_mask = domain_test == test_domain
                if not test_mask.any():
                    continue
                metrics = evaluate_predictions(
                    y_test[test_mask], clf.predict(latent_test[test_mask]), class_names
                )
                macro_f1_by_domain[test_domain] = float(metrics["macro_f1"])
                rows.append(
                    {
                        "model": model_name,
                        "train_setup": setup_name,
                        "test_domain": test_domain,
                        "n_train": int(train_mask.sum()),
                        "n_test": int(test_mask.sum()),
                        "accuracy": float(metrics["accuracy"]),
                        "macro_f1": float(metrics["macro_f1"]),
                        "weighted_f1": float(metrics["weighted_f1"]),
                    }
                )
                per_class_payload.append(
                    {
                        "model": model_name,
                        "train_setup": setup_name,
                        "test_domain": test_domain,
                        "per_class_recall": metrics["per_class_accuracy"],
                        "confusion_matrix": metrics["confusion_matrix"],
                    }
                )

    frame = pd.DataFrame(rows)
    ensure_dir(config.paths.tables_dir)
    detail_path = config.paths.tables_dir / "combined_domain_results.csv"
    frame.to_csv(detail_path, index=False)

    # Worst-domain macro-F1 per (model, training setup): the headline robustness metric.
    worst_rows = []
    for (model_name, setup_name), grp in frame.groupby(["model", "train_setup"], sort=False):
        worst_rows.append(
            {
                "model": model_name,
                "train_setup": setup_name,
                "mean_macro_f1": float(grp["macro_f1"].mean()),
                "worst_domain_macro_f1": float(grp["macro_f1"].min()),
                "worst_domain": grp.loc[grp["macro_f1"].idxmin(), "test_domain"],
            }
        )
    worst = pd.DataFrame(worst_rows)
    worst_path = config.paths.tables_dir / "combined_domain_worst_case.csv"
    worst.to_csv(worst_path, index=False)

    json_payload = {
        "domains": domains,
        "class_names": class_names,
        "setups": list(setups.keys()),
        "scaler_fit": config.data.scaler_fit,
        "balance_mode": config.data.balance_mode,
        "results": rows,
        "worst_case": worst_rows,
        "per_class": per_class_payload,
        "elapsed_seconds": time.perf_counter() - started,
    }
    write_json(config.paths.data_dir / "combined_domain_results.json", json_payload)
    _write_report(config, frame, worst, domains)
    return {
        "detail_csv": str(detail_path),
        "worst_case_csv": str(worst_path),
        "results_json": str(config.paths.data_dir / "combined_domain_results.json"),
        "report": str(config.paths.reports_dir / "combined_domain_report.md"),
        "worst_case": worst_rows,
    }


def _write_report(
    config: Config, frame: pd.DataFrame, worst: pd.DataFrame, domains: list[str]
) -> None:
    lines = [
        "# Combined-Domain Robustness (RQ3)",
        "",
        "Controlled ablation: one shared autoencoder + scaler trained on the combined "
        f"{' + '.join(domains)} data; only the classifier's training-set composition varies. "
        f"Scaler-fit policy: **{config.data.scaler_fit}**; balance mode: **{config.data.balance_mode}**. "
        "Every setup is scored on the same held-out combined test split, sliced per domain, so a "
        "worst-domain macro-F1 gain is attributable to combined training rather than preprocessing.",
        "",
        "## Per-domain macro-F1 by training setup",
        "",
    ]
    pivot = frame.pivot_table(
        index=["model", "train_setup"], columns="test_domain", values="macro_f1"
    ).reset_index()
    lines.append(_md_table(_round_frame(pivot)))
    lines.extend(
        [
            "",
            "## Headline: worst-domain macro-F1 (higher is more robust)",
            "",
            _md_table(_round_frame(worst)),
            "",
            "## Reading the result",
            "",
            "- For each model, compare the `combined` setup against the single-domain setups.",
            "- The strongest robustness claim is a higher **worst_domain_macro_f1** for `combined`",
            "  than for either single-domain setup — i.e. training on both domains lifts the weakest",
            "  domain, not just the average.",
            "- A single-domain setup typically scores high on its own domain and collapses on the",
            "  other; that collapse is what combined training is expected to repair.",
            "- Per-class recall and confusion matrices for every cell are in",
            "  `data/combined_domain_results.json`.",
            "",
        ]
    )
    write_markdown(config.paths.reports_dir / "combined_domain_report.md", "\n".join(lines))


def _round_frame(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for column in out.columns:
        if pd.api.types.is_float_dtype(out[column]):
            out[column] = out[column].map(lambda v: f"{v:.4f}" if pd.notna(v) else "")
    return out


def _md_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return ""
    headers = [str(c) for c in frame.columns]
    rows = [[str(v) for v in row] for row in frame.to_numpy()]
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    out.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(out)


def run_combined_evaluation(config_path: str | Path, make_figures: bool = True) -> dict[str, Any]:
    from slowdos_rbf.plots import set_figures_enabled

    set_figures_enabled(make_figures)
    config = load_config(Path(config_path))
    ensure_dir(config.paths.reports_dir)
    return evaluate_combined(config)
