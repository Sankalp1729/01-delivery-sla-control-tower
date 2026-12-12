"""Retrospective comparison of checkout models at identical review capacity."""

import argparse
import hashlib
import importlib.metadata as metadata
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from .risk import INPUT_COLUMNS, eligible_deliveries, risk_candidates, temporal_split

ROOT = Path(__file__).resolve().parents[1]
SPEC = "protocols/stage-b6.json"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def queue(actual, scores, fraction):
    capacity = int(len(actual) * fraction)
    reviewed = np.argsort(-scores, kind="stable")[:capacity]
    captured = int(actual[reviewed].sum())
    return {"requested_share": fraction, "reviews": capacity, "captured_late": captured,
            "precision": captured / capacity if capacity else 0.,
            "recall": captured / int(actual.sum()) if actual.sum() else 0.}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mart", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    def git(*parts):
        return subprocess.check_output(["git", *parts], cwd=ROOT)
    freeze = git("log", "-1", "--format=%H", "--", SPEC).decode().strip()
    protocol = (ROOT / SPEC).read_bytes().replace(b"\r\n", b"\n")
    if git("status", "--porcelain") or protocol != git("show", f"{freeze}:{SPEC}"):
        raise ValueError("Use a clean checkout with frozen review quotas.")
    settings = json.loads(protocol)
    development, validation, holdout, dates = temporal_split(eligible_deliveries(pd.read_parquet(args.mart)))
    prior = json.loads((ROOT / "reports/olist-benchmark.json").read_bytes())
    if len(holdout) != prior["risk"]["holdout_orders"] or int(holdout.late.sum()) != prior["risk"]["holdout_late_orders"]:
        raise ValueError("The reconstructed Olist holdout differs from the earlier benchmark.")
    actual = holdout.late.to_numpy()
    models = {}
    with threadpool_limits(limits=3):
        for name, classifier in risk_candidates().items():
            classifier.fit(development[INPUT_COLUMNS], development.late)
            valid = classifier.predict_proba(validation[INPUT_COLUMNS])[:, 1]
            scores = classifier.predict_proba(holdout[INPUT_COLUMNS])[:, 1]
            models[name] = {"validation_ap": float(average_precision_score(validation.late, valid)),
                            "holdout_ap": float(average_precision_score(actual, scores)),
                            "equal_review": [queue(actual, scores, q) for q in settings["review_shares"]]}
    report = {"basis": "Retrospective historical Olist delivered orders with simulated receipt times",
              "split": dates, "holdout_orders": len(actual), "holdout_late_orders": int(actual.sum()),
              "validation_selected": max(models, key=lambda name: models[name]["validation_ap"]), "models": models,
              "source_mart_sha256": digest(args.mart),
              "provenance": {"command": [Path(sys.executable).name, *sys.orig_argv[1:]], "python": sys.version,
                             "os": platform.platform(), "source_commit": git("rev-parse", "HEAD").decode().strip(),
                             "protocol_commit": freeze, "protocol_sha256": hashlib.sha256(protocol).hexdigest(),
                             "seed": settings["seed"], "packages": {name: metadata.version(name) for name in
                             ("numpy", "pandas", "scikit-learn", "pyarrow")}}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as receipt:
        json.dump(report, receipt, indent=2, allow_nan=False)
        receipt.write("\n")
    print(json.dumps({name: row["equal_review"] for name, row in models.items()}))


if __name__ == "__main__":
    main()
