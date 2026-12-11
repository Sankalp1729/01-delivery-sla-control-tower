import sqlite3

import pandas as pd
import pytest

from tower.events import event, order_key
from tower.pipeline import incident_probe
from tower.risk import eligible_deliveries, temporal_split
from tower.warehouse import ingest, snapshot, warehouse


def event_fixture():
    token = order_key("fixture")
    return event(token, "placed", "2024-01-01T09:00:00", {
        "state": "SP", "item_count": 2, "seller_count": 1, "subtotal": 70.0,
        "freight": 10.0, "promised_at": "2024-01-08T00:00:00",
    })


def test_payload_idempotency_and_conflicting_reuse(tmp_path):
    with warehouse(tmp_path / "run.db") as db:
        row = event_fixture()
    arrival = "2024-01-31T23:59:59"
    assert ingest(db, "a", arrival, [row])["accepted"] == 1
    assert ingest(db, "a", arrival, [row])["replayed"]
    with pytest.raises(ValueError, match="different contents"):
        ingest(db, "a", arrival, [{**row, "at": "2024-01-01T10:00:00"}])
    assert db.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 1
    db.close()


def test_conflicting_and_duplicate_rows_preserve_first_event(tmp_path):
    db = warehouse(tmp_path / "run.db")
    row = event_fixture()
    arrival = "2024-01-31T23:59:59"
    report = ingest(db, "a", arrival, [row, row, {**row, "at": "2024-01-01T10:00:00"},
                                       {**row, "schema_version": 4}])
    assert report == {"accepted": 1, "duplicates": 1, "quarantined": 2, "replayed": False}
    assert snapshot(db).iloc[0].purchased_at == pd.Timestamp("2024-01-01T09:00:00")
    reasons = db.execute("SELECT reason FROM quarantine ORDER BY row_number").fetchall()
    assert reasons == [("conflicting event identity",), ("unsupported schema",)]
    db.close()


def test_incomplete_batch_rolls_back(tmp_path):
    db = warehouse(tmp_path / "run.db")
    db.execute("CREATE TRIGGER simulate_failure BEFORE INSERT ON events BEGIN SELECT RAISE(ABORT,'simulated write failure'); END")
    with pytest.raises(sqlite3.IntegrityError, match="simulated write failure"):
        ingest(db, "a", "2024-01-31T23:59:59", [event_fixture()])
    assert db.execute("SELECT COUNT(*) FROM batches").fetchone()[0] == 0
    db.close()


def test_asof_replay_has_separate_event_and_arrival_time():
    proof = incident_probe()
    assert proof["known_deliveries_before_backfill"] == 0
    assert proof["known_deliveries_after_backfill"] == 1
    assert proof["stored_events_after_replay"] == 2


def test_event_cannot_arrive_before_it_happens(tmp_path):
    db = warehouse(tmp_path / "run.db")
    report = ingest(db, "a", "2023-12-31T23:59:59", [event_fixture()])
    assert report["quarantined"] == 1
    assert snapshot(db).empty
    db.close()


def test_promised_calendar_date_is_inclusive(tmp_path):
    db = warehouse(tmp_path / "run.db")
    placed = event_fixture()
    delivered = event(placed["order_id"], "delivered", "2024-01-08T20:00:00")
    ingest(db, "a", "2024-01-31T23:59:59", [delivered, placed])
    result = eligible_deliveries(snapshot(db))
    assert result.iloc[0].late == 0
    db.close()


def test_labels_mature_before_each_cutoff():
    purchase = pd.date_range("2024-01-01", periods=80, freq="D")
    frame = pd.DataFrame({"purchased_at": purchase, "delivered_at": purchase + pd.Timedelta(days=5),
                          "late": [i % 2 for i in range(80)]})
    train, validation, holdout, meta = temporal_split(frame)
    assert train.delivered_at.max() < pd.Timestamp(meta["validation_start"])
    assert validation.delivered_at.max() < pd.Timestamp(meta["holdout_start"])
    assert holdout.purchased_at.min() >= pd.Timestamp(meta["holdout_start"])
    assert meta["training_unmatured_excluded"] == 5
