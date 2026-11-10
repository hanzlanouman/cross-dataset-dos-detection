"""Verify installed dependencies, frozen models, and isolated end-to-end workflows."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def fingerprints() -> dict[str, str]:
    return {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (ROOT / "artifacts/runs").rglob("*") if path.is_file()
    }


def check_saved_models() -> list[dict]:
    import joblib
    import numpy as np
    import torch
    from sklearn.metrics import accuracy_score

    from slowdos_rbf.autoencoder import load_autoencoder
    from slowdos_rbf.classifiers import MODEL_ORDER

    results = []
    for name in ("jcp-rbf-main", "cicids2018-main", "cicids2017-2018-combined"):
        run = ROOT / "artifacts/runs" / name
        metrics = json.loads((run / "data/classifier_metrics.json").read_text())
        latent = np.load(run / "models/autoencoder/latent_test.npy")
        with np.load(run / "data/prepared_arrays.npz") as arrays:
            y = arrays["y_test"]
            x = arrays["x_test"].astype("float32")
        encoder = load_autoencoder(run / "models/autoencoder/model.pt")
        with torch.no_grad():
            encoded = encoder.encoder(torch.from_numpy(x)).numpy()
        assert np.isfinite(encoded).all(), f"Non-finite encoder output: {name}"
        for model_name in MODEL_ORDER:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                model = joblib.load(run / "models" / model_name / "model.joblib")
                if model_name == "RandomForest":
                    model.set_params(n_jobs=2)
                accuracy = float(accuracy_score(y, model.predict(latent)))
                from_encoder = float(accuracy_score(y, model.predict(encoded)))
            expected = metrics[model_name]["metrics"]["accuracy"]
            assert abs(accuracy - expected) < 1e-12, f"Stored score differs: {name}/{model_name}"
            assert abs(from_encoder - expected) <= 0.01, f"Encoder incompatibility: {name}/{model_name}"
            results.append({
                "run": name, "model": model_name, "n_test": len(y),
                "accuracy": accuracy, "matches_saved": True,
                "accuracy_from_loaded_encoder": from_encoder,
                "latent_max_abs_difference": float(np.max(np.abs(latent - encoded))),
                "warnings": sorted({str(w.message) for w in caught}),
            })
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-pipeline", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    started = time.perf_counter()
    validation_root = ROOT / "artifacts/validation"
    output = (args.output or validation_root / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")).resolve()
    if not output.is_relative_to(validation_root.resolve()) or output == validation_root.resolve():
        parser.error("--output must be a subdirectory of artifacts/validation")
    output.mkdir(parents=True, exist_ok=True)
    logs = output / "logs"
    logs.mkdir(exist_ok=True)
    before = fingerprints()
    summary = {"status": "running", "python": sys.executable, "steps": [], "output": str(output)}

    def command(label: str, arguments: list[str]) -> None:
        print(f"Checking {label} ...", flush=True)
        log = logs / f"{label}.log"
        step_start = time.perf_counter()
        with log.open("w", encoding="utf-8") as stream:
            result = subprocess.run([sys.executable, *arguments], cwd=ROOT, stdout=stream,
                                    stderr=subprocess.STDOUT, check=False)
        summary["steps"].append({"name": label, "returncode": result.returncode,
                                 "seconds": time.perf_counter() - step_start, "log": str(log)})
        if result.returncode:
            tail = "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-35:])
            raise RuntimeError(f"{label} failed. See {log}\n{tail}")

    try:
        command("dependencies", ["-m", "pip", "check"])
        command("lint", ["-m", "ruff", "check", "src", "tests", "scripts/verify_base.py"])
        for label, config in [("2017", "jcp_rbf"), ("2018", "cicids2018_rbf"),
                              ("combined", "cicids2017_2018_combined")]:
            command(f"doctor-{label}", ["-m", "slowdos_rbf.cli", "doctor", "--config", f"configs/{config}.yaml"])
        command("tests", ["-m", "pytest", "-q", "-rA", "--basetemp", str(output / "pytest")])
        print("Checking all nine frozen classifiers and their encoders ...", flush=True)
        summary["saved_models"] = check_saved_models()
        if not args.skip_pipeline:
            import yaml

            configs = output / "configs"
            configs.mkdir(exist_ok=True)
            effective = {}
            base = {}
            for label, filename in [("2017", "jcp_rbf"), ("2018", "cicids2018_rbf"),
                                    ("combined", "cicids2017_2018_combined")]:
                raw = yaml.safe_load((ROOT / "configs" / f"{filename}.yaml").read_text(encoding="utf-8"))
                raw["project_root"] = str(ROOT)
                raw["paths"]["run_dir"] = str(output / "runs" / label)
                if label == "2018":
                    raw["harmonize"]["canonical_feature_order_from"] = str(output / "runs/2017-smoke/tables/feature_list.csv")
                if label == "combined":
                    raw["dataset"]["member_configs"] = [str(base["2017"]), str(base["2018"])]
                path = configs / f"{label}.yaml"
                path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
                base[label] = path
                command(f"pipeline-{label}", ["-m", "slowdos_rbf.cli", "run-all", "--config", str(path), "--smoke"])
                run = output / "runs" / f"{label}-smoke"
                snapshot = json.loads((run / "config_snapshot.json").read_text())
                effective[label] = configs / f"{label}-effective.yaml"
                effective[label].write_text(yaml.safe_dump(snapshot, sort_keys=False), encoding="utf-8")
                for artifact in ["reports/reproduction_report.md", "models/autoencoder/model.pt",
                                 "models/LightGBM/model.joblib", "data/sensitivity_results.json"]:
                    assert (run / artifact).is_file(), f"Missing {label} artifact: {artifact}"
                assert list((run / "figures").glob("*.svg")), f"No figures generated: {label}"
            command("cross-evaluate", ["-m", "slowdos_rbf.cli", "cross-evaluate", "--config-a",
                                      str(effective["2017"]), "--config-b", str(effective["2018"]),
                                      "--out", str(output / "cross-eval")])
            command("evaluate-combined", ["-m", "slowdos_rbf.cli", "evaluate-combined", "--config", str(effective["combined"])])
            import pandas as pd
            import torch

            assert len(pd.read_csv(output / "cross-eval/cross_dataset_matrix.csv")) == 12
            combined_tables = output / "runs/combined-smoke/tables"
            assert len(pd.read_csv(combined_tables / "combined_domain_results.csv")) == 18
            assert len(pd.read_csv(combined_tables / "combined_domain_worst_case.csv")) == 9
            for label, path in effective.items():
                command(f"edge-{label}", ["-m", "slowdos_rbf.cli", "train-edge", "--config", str(path)])
                command(f"benchmark-edge-{label}", ["-m", "slowdos_rbf.cli", "benchmark-edge", "--config", str(path),
                                                    "--devices", "cpu,cuda"])
                tables = output / "runs" / f"{label}-smoke/tables"
                assert len(pd.read_csv(tables / "edge_cascade_metrics.csv")) == 19
                costs = pd.read_csv(tables / "edge_vs_cloud_costs.csv")
                assert set(costs["stage"]) == {"edge", "cloud"}
                assert set(costs["device"]) == ({"cpu", "cuda"} if torch.cuda.is_available() else {"cpu"})
        summary["status"] = "passed"
    except Exception as exc:
        summary["status"] = "failed"
        summary["error"] = str(exc)
        print(str(exc), file=sys.stderr, flush=True)
    finally:
        summary["historical_artifacts_unchanged"] = before == fingerprints()
        if not summary["historical_artifacts_unchanged"]:
            summary["status"] = "failed"
            summary["error"] = "Historical artifacts changed during verification."
        summary["elapsed_seconds"] = time.perf_counter() - started
        (output / "validation_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        lines = ["# Base readiness validation", "", f"Status: **{summary['status']}**", "",
                 f"Python: `{sys.executable}`", "",
                 f"Historical artifacts unchanged: **{summary['historical_artifacts_unchanged']}**", "",
                 "## Commands", "", "| Check | Exit code | Seconds |", "|---|---:|---:|"]
        lines.extend(f"| {s['name']} | {s['returncode']} | {s['seconds']:.1f} |" for s in summary["steps"])
        lines += ["", "## Frozen-model compatibility", "", "| Run | Model | Accuracy | Matches stored score |", "|---|---|---:|---|"]
        lines.extend(f"| {r['run']} | {r['model']} | {r['accuracy']:.6f} | {r['matches_saved']} |" for r in summary.get("saved_models", []))
        lines += ["", "Fresh pipelines use the smoke profile on the real local CSVs; these are operational",
                  "checks, not replacements for full research results. Full command logs are in `logs/`.",
                  "Compatibility warnings and encoder comparisons are recorded in `validation_summary.json`."]
        if "error" in summary:
            lines += ["", "## Failure", "", summary["error"]]
        (output / "validation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Validation {summary['status']}: {output / 'validation_report.md'}", flush=True)
    return 0 if summary["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
