# Delivery SLA Control Tower

Reconstruct delivery history from order events, measure promised-date misses and rank orders for manual review at checkout. The local dashboard shows warehouse health, monthly SLA, model scores and evidence-backed questions about the current run.

## Run the offline demo

Use Python 3.11 from this directory. The default dataset is a deterministic synthetic fixture.

```powershell
python -m pip install -r requirements.txt
python -m tower.pipeline --source synthetic
python -m uvicorn tower.api:app --host 127.0.0.1 --port 8100
```

Open [the dashboard](http://127.0.0.1:8100/) or [the API tester](http://127.0.0.1:8100/docs). Start with **Score a sample order** or ask **What happened during the replay?**.

## Reproduce the real-data benchmark

```powershell
python fetch_olist.py
python -m tower.pipeline --source olist
$env:TOWER_DATA_DIR = "runtime/olist"
python -m uvicorn tower.api:app --host 127.0.0.1 --port 8100
```

The [Olist dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) supplies historical purchase, approval, shipping and delivery timestamps. The [pinned data mirror](https://github.com/infobarbosa/dataset-olist/tree/6e7f3d9b614655007f94dda9063ac3d5fb14fed9) carries attribution and points to the dataset's non-commercial share-alike terms. Downloads are checksum-verified. The repository includes source code and aggregate results. Order records, SQLite, Parquet and fitted binaries stay local.

## How the pipeline works

1. Python joins order metadata to item-level totals and state. Lifecycle rows become timestamped events with deterministic IDs and a schema version. The public source uses local wall-clock timestamps. The historical replay assigns a simulated receipt time to each month’s batch.
2. SQLite commits the ledger, batch fingerprint, deduplication counts and quarantine reasons in one transaction. An identical replay adds no rows. A conflicting event ID keeps the first accepted payload and enters quarantine. The SQL mart uses separate **occurred** and **received** date filters for as-of reporting.
3. The pipeline writes the mart and test predictions to Parquet. A staged run is promoted by updating the local `CURRENT` pointer after the report, data and model are ready.
4. Logistic regression and histogram gradient boosting compete on temporal validation. Features are available from checkout-time fields in this historical snapshot. Training and validation exclude labels that had not matured at the respective split cutoffs. The final holdout contains eligible delivered orders. The target is delivery after the promised local calendar day. The cutoff targets 10% review capacity on validation.
5. FastAPI serves the selected model, quality receipts and a dashboard. TF-IDF retrieves the relevant evidence card. Optionally run `ollama pull qwen2.5:0.5b` and set `TOWER_OLLAMA_MODEL=qwen2.5:0.5b` before starting the API. The [local model](https://ollama.com/library/qwen2.5:0.5b) selects one of the approved explanations for that card. The API validates the choice and displays the source facts directly from the saved run.

The [saved Olist benchmark](reports/olist-benchmark.json) records outcome prevalence, holdout AP, threshold behaviour and pipeline checks. The controlled replay probe is separately synthetic and demonstrates duplicates, quarantines and a late arrival. The dataset has no real ingestion log or subsequent fulfilment interventions, so the demo estimates historical risk and simulated replay behaviour.

## Verification and deployment recipe

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
docker build -t delivery-sla .
docker run --rm -p 127.0.0.1:8100:8100 delivery-sla
```

The Docker recipe builds the synthetic demo. The CI definition exercises batch rollback, repeat delivery, schema rejection, arrival-time backfill, same-day SLA labels, temporal label safety and the API. Local runs are recorded in the handoff. A production installation would need authentication, managed storage, job scheduling and an evaluation over live outcomes.

Development, tests and documentation were prepared with Codex assistance. Benchmark numbers come from the saved local execution, with the synthetic scenario labelled separately.
