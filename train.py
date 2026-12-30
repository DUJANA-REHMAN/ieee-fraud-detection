"""Chronological evaluation on the raw IEEE transaction table."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

KEY = "TransactionID"
TIME = "TransactionDT"
TARGET = "isFraud"
CATS = ["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain", "M4"]
NUM = (["TransactionAmt", "dist1", "dist2"] +
       [f"C{i}" for i in range(1, 15)] + [f"D{i}" for i in range(1, 16)])
FEATURES = NUM + CATS
REQUIRED = [KEY, TIME, TARGET] + FEATURES
BUDGET = 1362 / 118108


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def load(path):
    """Scan all columns in chunks, retaining only the fixed feature set and keys."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        header = next(csv.reader(f))
    require(len(set(header)) == len(header) == 394 and set(REQUIRED) <= set(header),
            "Expected the raw IEEE transaction training file with 394 named columns")
    chunks, missing = [], 0
    for chunk in pd.read_csv(path, chunksize=10000, dtype={c: str for c in CATS}):
        missing += int(chunk.isna().sum().sum())
        chunks.append(chunk[REQUIRED].copy())
    return pd.concat(chunks, ignore_index=True), missing


def split(frame, official=True):
    require(frame.columns.is_unique and set(REQUIRED) <= set(frame), "Invalid columns")
    require(not frame[KEY].isna().any() and frame[KEY].is_unique, "Missing or repeated ID")
    require(frame[TARGET].isin([0, 1]).all(), "Invalid target")
    require(np.isfinite(frame[TIME]).all(), "Invalid time")
    require(not np.isinf(frame[NUM].to_numpy(dtype=float)).any(), "Infinite value")
    d = frame.set_index(KEY).sort_values(TIME, kind="stable")
    boundary = len(d) * 4 // 5
    require(d[TIME].iloc[boundary-1] < d[TIME].iloc[boundary], "Test boundary splits ties")
    cutoff = d[TIME].iloc[int(boundary * .85)]
    middle = int(d[TIME].searchsorted(cutoff))
    train, valid, test = d.iloc[:middle], d.iloc[middle:boundary], d.iloc[boundary:]
    require(all(s[TARGET].nunique() == 2 for s in (train, valid, test)), "Single class")
    if official:
        require((len(d), boundary, len(test), int(d[TARGET].sum()), int(test[TARGET].sum()))
                == (590540, 472432, 118108, 20663, 4064), "Unexpected cohort or split")
    return train, valid, test


def xy(d):
    x, y = d[FEATURES], d[TARGET].astype(int)
    require(x.index.equals(y.index) and x.index.is_unique, "Misaligned labels")
    require(not set(x).intersection([KEY, TIME, TARGET]), "Forbidden predictor")
    return x, y


def pipeline(model):
    numeric = make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                            StandardScaler())
    categories = make_pipeline(
        SimpleImputer(strategy="constant", fill_value="missing"),
        OneHotEncoder(max_categories=14, handle_unknown="infrequent_if_exist",
                      sparse_output=False, dtype=np.float32))
    transform = ColumnTransformer([("values", numeric, NUM), ("groups", categories, CATS)])
    return make_pipeline(transform, model)


def ranked(y, scores, count):
    actual = np.asarray(y, dtype=int)
    require(len(actual) == len(scores) and np.isfinite(scores).all(), "Invalid scores")
    require(0 < count <= len(actual) and 0 < actual.sum() < len(actual), "Invalid budget or labels")
    top = np.argsort(-np.asarray(scores), kind="stable")[:count]
    tp = int(actual[top].sum())
    return dict(alerts=count, caught=tp, false_alerts=count-tp,
                missed=int(actual.sum())-tp, precision=tp/count, recall=tp/int(actual.sum()),
                average_precision=float(average_precision_score(actual, scores)),
                roc_auc=float(roc_auc_score(actual, scores)))


def diagnostics(part, earlier=None):
    x, y = xy(part)
    result = dict(rows=len(part), positives=int(y.sum()), missing=int(x.isna().sum().sum()),
                  repeated_feature_rows=int(x.duplicated().sum()))
    if earlier is not None:
        hashes = pd.util.hash_pandas_object(x, index=False)
        known = pd.util.hash_pandas_object(earlier[FEATURES], index=False)
        result["seen_feature_rows"] = int(hashes.isin(known).sum())
    return result


def evaluate(parts, use_xgb=True):
    train, valid, test = parts
    dev = pd.concat([train, valid])
    models = {"logistic": LogisticRegression(max_iter=800),
              "histogram": HistGradientBoostingClassifier(
                  max_iter=120, max_leaf_nodes=31, early_stopping=False, random_state=42)}
    if use_xgb:
        try:
            from xgboost import XGBClassifier
        except ModuleNotFoundError as exc:
            if exc.name != "xgboost":
                raise
        else:
            models["xgboost"] = XGBClassifier(n_estimators=300, tree_method="hist",
                                              max_depth=5, learning_rate=.07,
                                              random_state=42, n_jobs=4)
    result = {"checks": {"fit": diagnostics(train), "validation": diagnostics(valid, train),
                          "test": diagnostics(test, dev)}, "validation": {}, "test": {}}
    for stage, fit, held in [("validation", train, valid), ("test", dev, test)]:
        x, y = xy(fit)
        q, truth = xy(held)
        limit = max(1, round(len(q) * BUDGET))
        for name, estimator in models.items():
            fitted = pipeline(clone(estimator)).fit(x, y)
            probs = fitted.predict_proba(q)[:, 1]
            result[stage][name] = ranked(truth, probs, limit)
            del fitted
        if stage == "validation":
            result["selected_by_validation_ap"] = max(
                models, key=lambda k: result[stage][k]["average_precision"])
        else:
            result["random_review_expectation"] = {
                "alerts": limit, "expected_caught": float(limit * truth.mean()),
                "precision": float(truth.mean()), "recall": limit / len(q)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--no-xgb", action="store_true")
    args = parser.parse_args()
    data, missing = load(args.csv)
    pieces = split(data)
    with threadpool_limits(limits=4):
        report = evaluate(pieces, not args.no_xgb)
    report["raw_missing_cells"] = missing
    report["predictor_count_before_transform"] = len(FEATURES)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
