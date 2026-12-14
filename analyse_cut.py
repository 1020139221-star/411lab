"""Evaluate candidate models on the Production Cut teaching extract."""
from pathlib import Path
import argparse
import hashlib
import json
import platform

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Keep the same partitions and permutations across report runs.
SEED = 411


def counter_columns(columns):
    """Identify the four usage fields by station and keep the grouping field last."""
    names = []
    for station in ("TFT-A", "TFT-B", "CF2-A", "CF2-B"):
        matches = [
            key for key in columns
            if station in key.upper() and "TIMES" in key.upper()
            and ("DISK" in key.upper() or "DISC" in key.upper())
        ]
        if len(matches) != 1:
            raise ValueError(f"Expected a single usage counter for {station}. Check the CSV headers.")
        names.append(matches[0])
    return names


def evaluate(estimator, train_x, train_y, test_x, test_y, folds):
    """Choose the threshold with development predictions and score the untouched test set."""
    # Each training record receives a score from a model fitted without it.
    development_scores = cross_val_predict(
        estimator, train_x, train_y, cv=folds, method="predict_proba"
    )[:, 1]
    precision, recall, thresholds = precision_recall_curve(train_y, development_scores)
    # The last precision/recall pair has no threshold. F2 weights recall more heavily.
    numerator = 5 * precision[:-1] * recall[:-1]
    denominator = 4 * precision[:-1] + recall[:-1]
    f2 = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
    threshold = float(thresholds[f2.argmax()])
    # Lock the alert threshold before predicting on the held-out records.
    fitted = clone(estimator).fit(train_x, train_y)
    scores = fitted.predict_proba(test_x)[:, 1]
    predictions = scores >= threshold
    # Average the five separate fold scores for the model comparison in Table II.
    cv_ap = cross_val_score(estimator, train_x, train_y, cv=folds, scoring="average_precision")
    return fitted, {
        "cv_ap_mean": cv_ap.mean(), "cv_ap_sd": cv_ap.std(ddof=1),
        "test_ap": average_precision_score(test_y, scores),
        "test_auc": roc_auc_score(test_y, scores),
        "threshold": threshold,
        "recall": recall_score(test_y, predictions),
        "precision": precision_score(test_y, predictions, zero_division=0),
        "f1": f1_score(test_y, predictions, zero_division=0),
        "cm": confusion_matrix(test_y, predictions, labels=[0, 1]).tolist(),
    }


def read_data(csv_path):
    """Audit the input and remove exact repeats before constructing any folds."""
    raw = pd.read_csv(csv_path)
    if "Y" not in raw or set(raw.Y) != {0, 1}:
        raise ValueError("The extract must have a binary Y column with labels 0 and 1.")
    if raw.isna().any().any() or not np.isfinite(raw.to_numpy(dtype=float)).all():
        raise ValueError("The extract must contain only finite numeric values.")
    # Keep one copy per row so repeats cannot fall on opposite sides of the split.
    data = raw.drop_duplicates()
    x = data.drop(columns="Y")
    if x.duplicated().any():
        raise ValueError("Some identical predictor vectors have conflicting labels.")
    y = data.Y
    # The IQR fences describe unusual readings. They never filter training or test rows.
    quartiles = x.quantile([0.25, 0.75])
    q1, q3 = quartiles.iloc[0], quartiles.iloc[1]
    iqr = q3 - q1
    iqr_flags = x.lt(q1 - 1.5 * iqr) | x.gt(q3 + 1.5 * iqr)
    return raw, data, x, y, iqr_flags


def main(csv_path, output):
    """Run the report analysis with a local input and an aggregate JSON output."""
    if csv_path.resolve() == output.resolve() or output.suffix.lower() != ".json":
        raise ValueError("Provide a separate .json file for the analysis output.")
    raw, data, x, y, iqr_flags = read_data(csv_path)
    counters = counter_columns(x.columns)
    # Stratification keeps both partitions close to the observed class balance.
    train_x, test_x, train_y, test_y = train_test_split(
        x, y, test_size=0.2, stratify=y, random_state=SEED
    )
    # Learn the constant-column mask only on development records.
    constant = train_x.columns[train_x.nunique() <= 1]
    train_x = train_x.drop(columns=constant)
    test_x = test_x[train_x.columns]
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    # The pipeline fits a new scaler within each logistic regression training fold.
    estimators = {
        "No-skill": DummyClassifier(strategy="prior"),
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "Random forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, random_state=SEED, n_jobs=3
        ),
    }
    empirical = {}
    fitted_models = {}
    for label, model in estimators.items():
        fitted_models[label], empirical[label] = evaluate(model, train_x, train_y, test_x, test_y, folds)
    # Choose the model by development AP. Holdout AP is reserved for reporting.
    winner = max(empirical, key=lambda k: empirical[k]["cv_ap_mean"])
    # Remove all four counters together and refit on exactly the same training rows.
    ablated_train = train_x.drop(columns=counters)
    _, ablated = evaluate(
        estimators[winner], ablated_train, train_y, test_x[ablated_train.columns], test_y, folds
    )
    # Positive importance means that shuffling the field reduced average precision.
    importance = permutation_importance(
        fitted_models[winner], test_x, test_y,
        scoring="average_precision", n_repeats=20, random_state=SEED, n_jobs=1,
    )
    ranked = sorted(
        zip(test_x.columns, importance.importances_mean, importance.importances_std),
        key=lambda item: -item[1]
    )
    # The bootstrap is descriptive within the held-out sample.
    rng = np.random.default_rng(SEED)
    scores = fitted_models[winner].predict_proba(test_x)[:, 1]
    y_values = test_y.to_numpy()
    by_class = [np.flatnonzero(y_values == val) for val in (0, 1)]
    samples = [
        np.concatenate([rng.choice(idx, len(idx), replace=True) for idx in by_class])
        for _ in range(1000)
    ]
    ci = np.quantile(
        [average_precision_score(y_values[idx], scores[idx]) for idx in samples],
        [0.025, 0.975],
    )
    usage_range = pd.qcut(x[counters[-1]], q=8, labels=False)
    # Group by use-count band to test transfer to withheld operating ranges.
    stress_x = x[train_x.columns]
    group_folds = list(GroupKFold(n_splits=5).split(stress_x, y, usage_range))
    grouped_scores = cross_val_predict(
        estimators[winner], stress_x, y, cv=group_folds, method="predict_proba",
    )[:, 1]
    # Pool predictions across the five disjoint tests. Also retain each fold for diagnosis.
    grouped_ap = average_precision_score(y, grouped_scores)
    stress_folds = []
    for _, indices in group_folds:
        labels = y.iloc[indices]
        stress_folds.append({
            "records": len(indices),
            "positives": int(labels.sum()),
            "ap": average_precision_score(labels, grouped_scores[indices])
            if labels.nunique() > 1 else None,
        })
    # Record software versions and a local checksum so runs can be compared privately.
    details = {
        "hash": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        "versions": {
            "python": platform.python_version(), "pandas": pd.__version__,
            "numpy": np.__version__, "sklearn": sklearn.__version__,
        },
        "seed": SEED, "n_raw": len(raw), "n_distinct": len(data),
        "raw_positive": int(raw.Y.sum()), "distinct_positive": int(y.sum()),
        "inputs": x.shape[1], "model_inputs": train_x.shape[1],
        "constants": constant.tolist(),
        "integer_inputs": int(x.select_dtypes(include="integer").shape[1]),
        "float_inputs": int(x.select_dtypes(include="floating").shape[1]),
        "columns_with_iqr_flags": int(iqr_flags.any().sum()),
        "n_train": len(train_y), "train_positive": int(train_y.sum()),
        "n_test": len(test_y), "test_positive": int(test_y.sum()),
        "winner": winner, "results": empirical, "ablated": ablated,
        "ranked": ranked, "winner_ci": ci.tolist(), "grouped_range_ap": grouped_ap,
        "grouped_folds": stress_folds,
    }
    output.write_text(json.dumps(details, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Local path to the authorised CSV")
    parser.add_argument("output", type=Path, help="Destination JSON in approved storage")
    args = parser.parse_args()
    # Report common input errors directly at the command line.
    try:
        main(args.csv, args.output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
