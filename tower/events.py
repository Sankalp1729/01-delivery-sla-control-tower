from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

EVENT_COLUMNS = {
    "placed": "order_purchase_timestamp",
    "approved": "order_approved_at",
    "shipped": "order_delivered_carrier_date",
    "delivered": "order_delivered_customer_date",
}
FEATURES = ("item_count", "seller_count", "subtotal", "freight", "state", "promised_at")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def order_key(source_id):
    return hashlib.sha256(f"delivery-source:{source_id}".encode()).hexdigest()[:24]


def event(order_id, kind, timestamp, details=None):
    return {"schema_version": 1, "event_id": f"{order_id}:{kind}", "order_id": order_id,
            "kind": kind, "at": pd.Timestamp(timestamp).isoformat(timespec="seconds"),
            "details": details or {}}


def csv_table(directory: Path, name: str, columns: list[str]):
    filename = f"olist_{name}_dataset.csv"
    compressed = directory / (filename + ".gz")
    return pd.read_csv(compressed if compressed.is_file() else directory / filename, usecols=columns)


def olist_batches(directory: Path):
    order_columns = ["order_id", "customer_id", "order_estimated_delivery_date", *EVENT_COLUMNS.values()]
    orders = csv_table(directory, "orders", order_columns)
    items = csv_table(directory, "order_items", ["order_id", "seller_id", "price", "freight_value"])
    customers = csv_table(directory, "customers", ["customer_id", "customer_state"])
    totals = items.groupby("order_id", as_index=False).agg(
        item_count=("seller_id", "size"), seller_count=("seller_id", "nunique"),
        subtotal=("price", "sum"), freight=("freight_value", "sum"),
    )
    rows = orders.merge(totals, on="order_id", how="left", validate="one_to_one")
    rows = rows.merge(customers, on="customer_id", how="left", validate="many_to_one")
    batches = defaultdict(list)
    for row in rows.itertuples(index=False):
        token = order_key(row.order_id)
        for kind, column in EVENT_COLUMNS.items():
            at = getattr(row, column)
            if pd.isna(at):
                continue
            details = {}
            if kind == "placed":
                details = {
                    "item_count": int(row.item_count) if pd.notna(row.item_count) else 0,
                    "seller_count": int(row.seller_count) if pd.notna(row.seller_count) else 0,
                    "subtotal": round(float(row.subtotal), 2) if pd.notna(row.subtotal) else 0.0,
                    "freight": round(float(row.freight), 2) if pd.notna(row.freight) else 0.0,
                    "state": str(row.customer_state) if pd.notna(row.customer_state) else "NA",
                    "promised_at": pd.Timestamp(row.order_estimated_delivery_date).isoformat(timespec="seconds")
                    if pd.notna(row.order_estimated_delivery_date) else None,
                }
            batches[at[:7]].append(event(token, kind, at, details))
    return dict(sorted(batches.items()))


def demo_batches(size=1200, seed=42):
    """Generate an offline fixture with known timing and label relationships."""
    rng = np.random.default_rng(seed)
    batches = defaultdict(list)
    for i in range(size):
        token = order_key(f"fixture-{i}")
        purchased = pd.Timestamp("2024-01-01") + pd.Timedelta(hours=int(i * 9 + rng.integers(0, 8)))
        state = str(rng.choice(["SP", "RJ", "MG", "BA"]))
        items = int(rng.integers(1, 6))
        promise = int(rng.integers(5, 15))
        delivery = max(2, int(rng.gamma(3, 2) + (state == "BA") * 4 + .65 * items))
        details = {"item_count": items, "seller_count": min(items, 2),
                   "subtotal": round(float(rng.uniform(20, 200) * items), 2),
                   "freight": round(float(rng.uniform(6, 20) * items), 2),
                   "state": state, "promised_at": (purchased + pd.Timedelta(days=promise)).isoformat(timespec="seconds")}
        for kind, at in (
            ("placed", purchased), ("approved", purchased + pd.Timedelta(hours=4)),
            ("shipped", purchased + pd.Timedelta(days=2)),
            ("delivered", purchased + pd.Timedelta(days=delivery, hours=5)),
        ):
            batches[at.strftime("%Y-%m")].append(event(token, kind, at, details if kind == "placed" else None))
    return dict(sorted(batches.items()))
