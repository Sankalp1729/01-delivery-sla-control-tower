from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from contextlib import closing
from pathlib import Path
from uuid import uuid4

import joblib
import pandas as pd

from .events import demo_batches, event, olist_batches, order_key
from .model_artifact import write_manifest
from .risk import eligible_deliveries, fit_risk
from .warehouse import audit_rows, ingest, snapshot, warehouse


def incident_probe():
    """Exercise a controlled delayed event, duplicate, schema failure, and conflict."""
    import sqlite3
    from .warehouse import SCHEMA

    token = order_key("replay-probe")
    placed = event(token, "placed", "2024-01-02T10:00:00", {
        "promised_at": "2024-01-10T00:00:00", "state": "SP", "item_count": 1,
        "seller_count": 1, "subtotal": 100.0, "freight": 10.0,
    })
    delivered = event(token, "delivered", "2024-01-13T10:00:00")
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("PRAGMA foreign_keys=ON")
        db.executescript(SCHEMA)
        ingest(db, "jan", "2024-01-31T23:59:59", [placed])
        records = [placed, delivered, {**delivered, "at": "2024-01-14T10:00:00"},
                   {**delivered, "schema_version": 99}]
        replay_at = "2024-02-03T00:00:00"
        result = ingest(db, "late-arrivals", replay_at, records)
        replay = ingest(db, "late-arrivals", replay_at, records)
        before = snapshot(db, received="2024-01-31T23:59:59")
        after = snapshot(db, occurred="2024-01-31T23:59:59", received=replay_at)
        metrics = {
            "late_arrivals_accepted": result["accepted"], "duplicate_events_ignored": result["duplicates"],
            "events_quarantined": result["quarantined"], "same_batch_replay_was_noop": replay["replayed"],
            "known_deliveries_before_backfill": int(before.delivered_at.notna().sum()),
            "known_deliveries_after_backfill": int(after.delivered_at.notna().sum()),
            "stored_events_after_replay": db.execute("SELECT COUNT(*) FROM events").fetchone()[0],
        }
    expected = (1, 1, 2, True, 0, 1, 2)
    if tuple(metrics.values()) != expected:
        raise AssertionError("Controlled pipeline reliability checks failed.")
    return metrics


def monthly_summary(orders):
    monthly = (orders.assign(month=orders.purchased_at.dt.strftime("%Y-%m"))
               .groupby("month", as_index=False).agg(deliveries=("late", "size"), late=("late", "sum")))
    monthly["late_rate"] = (monthly.late / monthly.deliveries).round(5)
    return monthly.to_dict(orient="records")


def run(source, raw, output):
    output.mkdir(parents=True, exist_ok=True)
    batches = demo_batches() if source == "synthetic" else olist_batches(raw)
    with closing(warehouse(output / "events.sqlite")) as db:
        for month, records in batches.items():
            arrival = (pd.Period(month, freq="M") + 1).start_time.isoformat(timespec="seconds")
            original = ingest(db, f"{source}:{month}", arrival, records)
        same_batch = ingest(db, f"{source}:{month}", arrival, records)
        if not same_batch["replayed"] or same_batch["accepted"] != original["accepted"]:
            raise AssertionError("Identical batch replay changed acceptance counts.")
        frame = snapshot(db)
        records = audit_rows(db)

    orders = eligible_deliveries(frame)
    risk, model, predictions = fit_risk(orders)
    quality = {
        "orders_seen": len(frame), "known_deliveries": int(frame.delivered_at.notna().sum()),
        "eligible_deliveries": len(orders), "excluded_known_deliveries": int(frame.delivered_at.notna().sum()) - len(orders),
        "late_deliveries": int(orders.late.sum()), "batches": len(records),
        "unique_events": sum(row["accepted"] for row in records),
        "duplicates": sum(row["duplicates"] for row in records),
        "quarantined": sum(row["quarantined"] for row in records), "repeat_batch_was_noop": True,
    }
    manifest = {"dataset": source, "quality": quality, "risk": risk, "diagnostic_probe": incident_probe(),
                "monthly": monthly_summary(orders), "batch_manifest": records}
    run_id = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:18]
    destination = output / "runs" / run_id
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        with tempfile.TemporaryDirectory(prefix=".build-", dir=destination.parent.resolve()) as staging:
            bundle = Path(staging) / "bundle"
            bundle.mkdir()
            frame.to_parquet(bundle / "order_mart.parquet", index=False)
            predictions.to_parquet(bundle / "test_predictions.parquet", index=False)
            joblib.dump(model, bundle / "model.joblib")
            write_manifest(bundle / "model.joblib")
            (bundle / "report.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            try:
                bundle.rename(destination.resolve())
            except OSError:
                if not (destination / "report.json").is_file():
                    raise
    next_pointer = output / f".{uuid4().hex}.tmp"
    next_pointer.write_text(run_id + "\n", encoding="utf-8")
    next_pointer.replace(output / "CURRENT")
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Build the delivery warehouse, evaluation, and dashboard inputs.")
    parser.add_argument("--source", choices=("synthetic", "olist"), default="synthetic")
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    output = args.output or Path("runtime") / args.source
    report = run(args.source, args.raw, output)
    print(json.dumps({key: report[key] for key in ("dataset", "quality", "risk", "diagnostic_probe")}, indent=2))


if __name__ == "__main__":
    main()
