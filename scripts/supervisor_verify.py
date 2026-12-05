"""Verify extracted supervisor-package checksums and reconstruct confusion-based results."""

import argparse
import csv
from hashlib import sha256
import json
from math import isclose
from pathlib import Path


def verify_hashes(root):
    paths = json.loads((root / "SHA256.json").read_text())
    for relative, expected in paths.items():
        file = root / relative
        with file.open("rb") as stream:
            h = sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(chunk)
        if h.hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {relative}")
    return len(paths)


def verify_scores(run, external):
    blocks = [
        (run / "classification.csv", 1600),
        (run / "routing.csv", 960),
        (run / "corrected_results.csv", 60),
        (run / "exploratory.csv", 20),
        (external / "external_scores.csv", 10),
        (external / "external_seed_panel.csv", 50),
    ]
    count = 0
    for file, expected in blocks:
        with file.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != expected:
            raise ValueError(f"Wrong number of evaluations in {file}")
        for row in rows:
            cm = json.loads(row["confusion"])
            support = [sum(line) for line in cm]
            pred = list(map(sum, zip(*cm)))
            classes = [i for i, n in enumerate(support) if n]
            n = sum(support)
            accuracy = sum(cm[i][i] for i in classes) / n
            macro = sum(2 * cm[i][i] / (support[i] + pred[i]) for i in classes) / len(classes)
            checks = {
                "accuracy": accuracy,
                "macro_f1": macro,
                "binary_recall": 1 - sum(line[0] for line in cm[1:]) / sum(support[1:]),
            }
            if "forwarded" in row:
                checks["escalation"] = sum(json.loads(row["forwarded"])) / n
                checks["benign_fpr"] = 1 - cm[0][0] / support[0]
            if "n" in row:
                checks["n"] = n
            for k, value in checks.items():
                if not isclose(float(row[k]), value, abs_tol=1e-10):
                    raise ValueError(f"{file.name}, record {count}, {k}")
            count += 1
    return count


def verify(root):
    files = verify_hashes(root)
    study = root / "Study/artifacts/validation"
    count = verify_scores(study / "conference-revision-v1", study / "supervisor-review")
    print(f"Verified {files} files and reconstructed {count} evaluations.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", nargs="?", type=Path, default=Path.cwd())
    parser.add_argument("--evidence", type=Path, help="Verify the repository evidence directory")
    args = parser.parse_args()
    if args.evidence:
        files = verify_hashes(args.evidence)
        count = verify_scores(args.evidence / "cic", args.evidence / "usb")
        print(f"Verified {files} files and reconstructed {count} evaluations.")
    else:
        verify(args.package)
