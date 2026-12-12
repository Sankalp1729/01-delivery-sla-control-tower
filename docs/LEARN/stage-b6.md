# Stage B6 learning notes

The predecessor now compares both existing estimators at identical queue sizes. The held-out ranking analysis preserves the original validation selection and lifecycle replay assumptions.

## Interview questions

1. Why use equal quotas? A larger queue can capture more late orders without a better early ranking.
2. How are ties handled? Stable chronological purchase order and order ID determine tie breaks without using labels.
3. Why keep the earlier selector? Validation chose it before seeing holdout performance. A later release can preregister a new decision rule.

## Break-it exercises

Tie all the scores in the queue fixture. Compare the earlier thresholds to the fixed quota. Find where the flagship uses a different feature policy.

## Whiteboard sketch

```text
Events → as-of snapshot → eligible deliveries
Cutoffs → mature development and validation labels
Fit both rankers → retain earlier validation selection
Holdout → equal deterministic queues → missed deliveries caught
Predecessor evidence → compare scope with flagship study
```
