from __future__ import annotations

import hashlib
import re
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd

from .events import EVENT_COLUMNS, FEATURES, canonical

SCHEMA = """
CREATE TABLE IF NOT EXISTS batches (
    id TEXT PRIMARY KEY, digest TEXT NOT NULL, received_at TEXT NOT NULL,
    accepted INTEGER NOT NULL, duplicates INTEGER NOT NULL, quarantined INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
    event_id TEXT PRIMARY KEY, order_id TEXT NOT NULL, kind TEXT NOT NULL,
    occurred_at TEXT NOT NULL, received_at TEXT NOT NULL, details TEXT NOT NULL,
    digest TEXT NOT NULL, batch_id TEXT NOT NULL REFERENCES batches(id)
);
CREATE INDEX IF NOT EXISTS order_events ON events(order_id, occurred_at);
CREATE INDEX IF NOT EXISTS received_events ON events(received_at);
CREATE TABLE IF NOT EXISTS quarantine (
    batch_id TEXT NOT NULL REFERENCES batches(id), row_number INTEGER NOT NULL,
    event_fingerprint TEXT NOT NULL, reason TEXT NOT NULL,
    PRIMARY KEY(batch_id, row_number)
);
"""


def warehouse(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=30)
    connection.execute("PRAGMA foreign_keys=ON")
    connection.executescript(SCHEMA)
    return connection


def timestamp(value):
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is not None or value != parsed.isoformat(timespec="seconds"):
        raise ValueError("expected canonical local timestamp")
    return value


def validate(raw):
    if not isinstance(raw, dict) or type(raw.get("schema_version")) is not int or raw["schema_version"] != 1:
        raise ValueError("unsupported schema")
    order_id, kind = raw.get("order_id"), raw.get("kind")
    if not isinstance(order_id, str) or not re.fullmatch(r"[a-f0-9]{24}", order_id):
        raise ValueError("invalid order token")
    if kind not in EVENT_COLUMNS or raw.get("event_id") != f"{order_id}:{kind}":
        raise ValueError("invalid event identity")
    if set(raw) != {"schema_version", "event_id", "order_id", "kind", "at", "details"}:
        raise ValueError("unexpected event fields")
    at = timestamp(raw.get("at"))
    details = raw.get("details")
    if not isinstance(details, dict):
        raise ValueError("invalid details")
    if kind != "placed":
        if details:
            raise ValueError("only placed events carry features")
        return at, details
    if set(details) != set(FEATURES):
        raise ValueError("incomplete order features")
    if details["promised_at"] is not None:
        timestamp(details["promised_at"])
    if not isinstance(details["state"], str) or not re.fullmatch(r"[A-Z]{2}", details["state"]):
        raise ValueError("invalid state")
    for name in ("item_count", "seller_count"):
        if type(details[name]) is not int or details[name] < 0:
            raise ValueError("invalid order counts")
    for name in ("subtotal", "freight"):
        if type(details[name]) not in (int, float) or details[name] < 0:
            raise ValueError("invalid money value")
    if details["seller_count"] > details["item_count"]:
        raise ValueError("seller count exceeds item count")
    return at, details


def fingerprint(row):
    return hashlib.sha256(canonical(row).encode()).hexdigest()


def ingest(connection, batch_id, received_at, records):
    """Commit a manifested batch, its deduplication counters, and quarantines together."""
    timestamp(received_at)
    hashes = [fingerprint(row) for row in records]
    digest = fingerprint([received_at, hashes])
    accepted = duplicates = rejected = 0
    with connection:
        connection.execute("BEGIN IMMEDIATE")
        saved = connection.execute(
            "SELECT digest, accepted, duplicates, quarantined FROM batches WHERE id=?", (batch_id,)
        ).fetchone()
        if saved:
            if saved[0] != digest:
                raise ValueError("batch id was previously used for different contents")
            return dict(zip(("accepted", "duplicates", "quarantined", "replayed"), (*saved[1:], True)))
        connection.execute("INSERT INTO batches VALUES (?, ?, ?, 0, 0, 0)", (batch_id, digest, received_at))
        for number, (row, sha) in enumerate(zip(records, hashes), 1):
            try:
                at, details = validate(row)
                if at > received_at:
                    raise ValueError("event occurs after its arrival")
                already = connection.execute("SELECT digest FROM events WHERE event_id=?", (row["event_id"],)).fetchone()
                if already:
                    if already[0] != sha:
                        raise ValueError("conflicting event identity")
                    duplicates += 1
                    continue
                connection.execute("INSERT INTO events VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                                   (row["event_id"], row["order_id"], row["kind"], at, received_at,
                                    canonical(details), sha, batch_id))
                accepted += 1
            except (ValueError, TypeError) as exc:
                reason = str(exc) if isinstance(exc, ValueError) else "invalid event field type"
                connection.execute("INSERT INTO quarantine VALUES (?, ?, ?, ?)", (batch_id, number, sha, reason))
                rejected += 1
        connection.execute("UPDATE batches SET accepted=?, duplicates=?, quarantined=? WHERE id=?",
                           (accepted, duplicates, rejected, batch_id))
    return {"accepted": accepted, "duplicates": duplicates, "quarantined": rejected, "replayed": False}


SNAPSHOT_SQL = """
WITH as_of AS (
  SELECT * FROM events WHERE occurred_at <= :occurred AND received_at <= :received
)
SELECT order_id,
  MAX(CASE WHEN kind='placed' THEN occurred_at END) AS purchased_at,
  MAX(CASE WHEN kind='approved' THEN occurred_at END) AS approved_at,
  MAX(CASE WHEN kind='shipped' THEN occurred_at END) AS shipped_at,
  MAX(CASE WHEN kind='delivered' THEN occurred_at END) AS delivered_at,
  MAX(CASE WHEN kind='placed' THEN json_extract(details, '$.promised_at') END) AS promised_at,
  MAX(CASE WHEN kind='placed' THEN json_extract(details, '$.item_count') END) AS item_count,
  MAX(CASE WHEN kind='placed' THEN json_extract(details, '$.seller_count') END) AS seller_count,
  MAX(CASE WHEN kind='placed' THEN json_extract(details, '$.subtotal') END) AS subtotal,
  MAX(CASE WHEN kind='placed' THEN json_extract(details, '$.freight') END) AS freight,
  MAX(CASE WHEN kind='placed' THEN json_extract(details, '$.state') END) AS state
FROM as_of
GROUP BY order_id
ORDER BY order_id
"""


def snapshot(connection, occurred="9999-12-31T23:59:59", received="9999-12-31T23:59:59"):
    return pd.read_sql_query(SNAPSHOT_SQL, connection,
                             params={"occurred": timestamp(occurred), "received": timestamp(received)},
                             parse_dates=["purchased_at", "approved_at", "shipped_at", "delivered_at", "promised_at"])


def audit_rows(connection):
    rows = connection.execute("SELECT id, accepted, duplicates, quarantined FROM batches ORDER BY id").fetchall()
    return [dict(zip(("batch", "accepted", "duplicates", "quarantined"), row)) for row in rows]
