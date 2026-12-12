# Delivery SLA Control Tower

## Problem

Reconstruct delivery history from order events, measure promised-date misses and rank orders for manual review at checkout. The local dashboard shows warehouse health, monthly SLA, model scores and evidence-backed questions about the current run.

## Decision

Queue orders for manual review at checkout. Validation selects by average precision and sets the cutoff at 10% review capacity. Holdout review share reached 12.73% for logistic and 19.90% for gradient boosting. The equal-capacity results below compare the same number of orders.

## Equal-capacity review

This project is the predecessor of the Delivery Reliability Platform. The flagship's frozen study is authoritative for receipt-time and feature leakage claims. This repository documents the earlier checkout benchmark with its own eligible orders and feature definitions.

The retrospective predecessor holdout contains 19,363 delivered orders with simulated receipt timing. Validation selected logistic regression. At the same holdout capacity, histogram gradient boosting captured more late orders at each tested quota. At the 10% quota it caught 237 against logistic regression's 136. The quota comparison is a ranking diagnostic.

| Reviews | Logistic precision / recall | Gradient boosting precision / recall |
|---|---:|---:|
| 968 (5%) | 9.09% / 13.06% | 12.60% / 18.10% |
| 1,936 (10%) | 7.02% / 20.18% | 12.24% / 35.16% |
| 2,904 (15%) | 5.72% / 24.63% | 10.33% / 44.51% |
| 3,872 (20%) | 5.68% / 32.64% | 9.01% / 51.78% |

Predecessor holdout AP was 0.0745 for logistic and 0.0927 for boosting. The flagship's separately specified strict monthly-receipt arm had AP 0.0719. The two studies use different features and evaluation protocols. [Equal-capacity receipt](reports/stage-b6-2026-12-12.json) · [Frozen quotas](protocols/stage-b6.json) · [Stage B6 learning notes](docs/LEARN/stage-b6.md)

## What did not work

The 10% review target did not transfer to the same holdout workload. Gradient boosting had higher holdout AP alongside a larger reviewed share. Validation selected logistic regression.

## Limitations

Olist receipt timing is simulated. The study observes historical delivered orders and provides point estimates for one holdout. Effects of real interventions require outcome data.

## Reproduce in three commands

Use Python 3.11 from this directory. The default dataset is a deterministic synthetic fixture.

```powershell
python -m pip install --require-hashes -r requirements-lock.txt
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
python -m pip install --require-hashes -r requirements-lock.txt
python -m pytest -q
docker build -t delivery-sla .
docker run --rm -p 127.0.0.1:8100:8100 delivery-sla
```

The Docker recipe builds the synthetic demo. The CI definition exercises batch rollback, repeat delivery, schema rejection, arrival-time backfill, same-day SLA labels, temporal label safety and the API. Local runs are recorded in the handoff. A production installation would need authentication, managed storage, job scheduling and an evaluation over live outcomes.

## Data licences

Olist publisher metadata labels its dataset “CC BY-NC-SA 4.0”. Covered uses require attribution, non-commercial use and share-alike distribution of adaptations. MIT applies to the project code. [Olist publisher metadata](https://www.kaggle.com/api/v1/datasets/view/olistbr/brazilian-ecommerce) · [Licence text](https://creativecommons.org/licenses/by-nc-sa/4.0/)

## Model artifact integrity

Joblib deserializes pickle. Use artifacts and manifests from a trusted local training run. For a known older artifact, `python -m tower.model_artifact path/to/model.joblib` creates its adjacent SHA-256 manifest. The digest verifies the bytes read from disk before the API deserializes them.

## AI assistance

Development, tests and documentation were prepared with Codex assistance. Benchmark numbers come from the saved local execution, with the synthetic scenario labelled separately.

## Results

| Historical Olist replay with simulated receipt times | Logistic | Gradient boosting |
| --- | ---: | ---: |
| Holdout AP | 0.0745 | 0.0927 |
| Holdout review share | 12.73% | 19.90% |
| Holdout review recall | 22.40% | 51.63% |

The saved report provides point estimates. [Benchmark](reports/olist-benchmark.json)

## Evidence index

[Historical evaluation and published inputs](reports) · [Stage A smoke protocol](docs/STAGE-A-SMOKE.md).

[Stage A smoke protocol](docs/STAGE-A-SMOKE.md) · [Learning notes](docs/LEARN/stage-a.md).
