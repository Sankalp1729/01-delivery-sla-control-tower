from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

NUMERIC = ["item_count", "seller_count", "subtotal", "freight", "promise_days", "order_hour", "order_weekday"]
INPUT_COLUMNS = NUMERIC + ["state"]


def eligible_deliveries(frame):
    orders = frame.dropna(subset=["purchased_at", "promised_at", "delivered_at", "state"]).copy()
    orders = orders[
        (orders.purchased_at <= orders.delivered_at)
        & (orders.promised_at.dt.normalize() >= orders.purchased_at.dt.normalize())
        & (orders.shipped_at.isna() | (orders.shipped_at <= orders.delivered_at))
        & (orders.item_count > 0)
    ].copy()
    orders["late"] = (orders.delivered_at.dt.normalize() > orders.promised_at.dt.normalize()).astype(int)
    orders["promise_days"] = (orders.promised_at.dt.normalize() - orders.purchased_at.dt.normalize()).dt.days
    orders["order_hour"] = orders.purchased_at.dt.hour
    orders["order_weekday"] = orders.purchased_at.dt.weekday
    return orders.sort_values(["purchased_at", "order_id"], kind="stable")


def temporal_split(orders):
    validation_start, test_start = [
        orders.purchased_at.iloc[int(len(orders) * fraction)].normalize() for fraction in (.60, .80)
    ]
    first = orders.purchased_at < validation_start
    middle = orders.purchased_at.between(validation_start, test_start, inclusive="left")
    training = orders[first & (orders.delivered_at < validation_start)]
    validation = orders[middle & (orders.delivered_at < test_start)]
    holdout = orders[orders.purchased_at >= test_start]
    if any(part.late.nunique() != 2 for part in (training, validation, holdout)):
        raise ValueError("Each temporal partition needs both classes.")
    return training, validation, holdout, {
        "validation_start": str(validation_start.date()), "holdout_start": str(test_start.date()),
        "training_unmatured_excluded": int(first.sum()) - len(training),
        "validation_unmatured_excluded": int(middle.sum()) - len(validation),
    }


def model(classifier):
    transform = ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC),
        ("state", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["state"]),
    ])
    return make_pipeline(transform, classifier)


def evaluate(labels, probability, threshold):
    flagged = probability >= threshold
    return {
        "average_precision": float(average_precision_score(labels, probability)),
        "roc_auc": float(roc_auc_score(labels, probability)),
        "review_share": float(flagged.mean()),
        "review_precision": float(precision_score(labels, flagged, zero_division=0)),
        "review_recall": float(recall_score(labels, flagged, zero_division=0)),
        "reviews": int(flagged.sum()),
    }


def risk_candidates():
    return {
        "logistic": model(LogisticRegression(max_iter=400)),
        "histogram_gradient_boosting": model(HistGradientBoostingClassifier(
            max_iter=100, max_leaf_nodes=24, learning_rate=.085, random_state=17, early_stopping=False)),
    }


def fit_risk(orders):
    training, validation, test, splits = temporal_split(orders)
    candidates = risk_candidates()
    validation_scores = {}
    holdout_results = {}
    thresholds = {}
    predictions = {}
    with threadpool_limits(limits=3):
        for name, estimator in candidates.items():
            estimator.fit(training[INPUT_COLUMNS], training.late)
            validate = estimator.predict_proba(validation[INPUT_COLUMNS])[:, 1]
            validation_scores[name] = float(average_precision_score(validation.late, validate))
            thresholds[name] = float(np.quantile(validate, .90, method="higher"))
            predictions[name] = estimator.predict_proba(test[INPUT_COLUMNS])[:, 1]
            holdout_results[name] = evaluate(test.late, predictions[name], thresholds[name])
    selected = max(validation_scores, key=validation_scores.get)
    details = {
        **splits, "training_orders": len(training), "validation_orders": len(validation),
        "holdout_orders": len(test), "holdout_late_orders": int(test.late.sum()),
        "no_skill_average_precision": float(test.late.mean()), "validation_average_precision": validation_scores,
        "validation_target_review_share": .10, "selected_model": selected,
        "threshold": thresholds[selected], "holdout": holdout_results,
    }
    test_rows = test[["order_id", "purchased_at", "late"]].assign(risk=predictions[selected])
    bundle = {"model": candidates[selected], "threshold": thresholds[selected], "name": selected}
    return details, bundle, test_rows
