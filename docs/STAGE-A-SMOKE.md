# Stage A smoke protocol

This fixture covers 1200 generated delivery orders. Reuse the existing 42 seed and the synthetic warehouse entry point. Exercise lifecycle receipts, duplicate replay, warehouse creation, training, publication and model integrity. Review thresholds and dataset claims stay on the historical Olist report.

The run checks the production-shaped entry points on fixture inputs. Historical benchmark JSON stays archived and available for comparison. This smoke command uses no external training dataset.

```sh
python -m tower.pipeline --source synthetic --output runtime/stage-a-smoke
```
