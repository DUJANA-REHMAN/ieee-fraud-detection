"""Build the browser model. Only fitted parameters and aggregate test metrics leave Python."""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent


def serialize(fitted, kind, numeric, groups):
    prep, model = fitted
    imputer, scaler = prep.transformers_[0][1]
    encoder = prep.transformers_[1][1][-1]
    offset = len(scaler.mean_)
    choices = {}
    for name, values, rare in zip(groups, encoder.categories_, encoder.infrequent_categories_):
        common = [str(s) for s in values if rare is None or s not in rare]
        indices = {key: offset+i for i, key in enumerate(common)}
        offset += len(common)
        if rare is not None:
            indices["Other"] = offset
            offset += 1
        choices[name] = indices
    assert offset == model.n_features_in_
    bundle = dict(kind=kind, numeric=numeric, choices=choices, width=offset,
                  medians=imputer.statistics_.tolist(), flags=imputer.indicator_.features_.tolist(),
                  center=scaler.mean_.tolist(), scale=scaler.scale_.tolist(), trees=[])
    if kind == "forest":
        for estimator in model.estimators_:
            t = estimator.tree_
            bundle["trees"].append([
                [float(t.value[i, 0, 1])] if left == -1 else
                [int(t.feature[i]), float(t.threshold[i]), int(left), int(t.children_right[i])]
                for i, left in enumerate(t.children_left)])
    else:
        bundle["base"] = model._baseline_prediction.item()
        for step in model._predictors:
            bundle["trees"].append([
                [float(n["value"])] if n["is_leaf"] else
                [int(n["feature_idx"]), float(n["num_threshold"]), int(n["left"]), int(n["right"])]
                for n in step[0].nodes])
    return bundle


def publish(fitted, kind, numeric, groups, check, predicted, metrics):
    bundle = serialize(fitted, kind, numeric, groups)
    bundle["metrics"] = metrics
    payload = json.dumps(bundle, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    # Feed private test inputs through a pipe. Never write them into the site.
    sample = check.iloc[np.linspace(0, len(check)-1, min(1200, len(check)), dtype=int)]
    rows = json.loads(sample.to_json(orient="records", double_precision=15))
    for row in rows:
        for key, mapping in bundle["choices"].items():
            cat = row[key] if row[key] is not None else "missing"
            if cat not in mapping and "Other" in mapping:
                row[key] = "Other"
    js = """const {score} = require('./predict.js');
const {m, rows} = JSON.parse(require('fs').readFileSync(0,'utf8'));
process.stdout.write(JSON.stringify(rows.map(row => score(m,row))));"""
    output = subprocess.run(["node", "-e", js], input='{"m":'+payload+',"rows":'+json.dumps(rows)+'}',
                            cwd=HERE, text=True, capture_output=True)
    if output.returncode:
        raise RuntimeError(output.stderr[:400])
    got = np.array(json.loads(output.stdout))
    expected = predicted[check.index.get_indexer(sample.index)]
    error = np.max(np.abs(got - expected))
    print("Rows checked", len(rows), "maximum error", error)
    np.testing.assert_allclose(got, expected, rtol=1e-9, atol=1e-9)
    print("Scores", metrics, "categories", {k:list(v) for k,v in bundle["choices"].items()})
    (HERE / "model.js").write_text("const model=" + payload + ";\n", encoding="utf8")


def build(path):
    import train as t
    from sklearn.ensemble import HistGradientBoostingClassifier

    data, nulls = t.load(path)
    fit, valid, test = t.split(data)
    x, y = t.xy(pd.concat([fit, valid]))
    q, truth = t.xy(test)
    estimator = HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=31,
                                                early_stopping=False, random_state=42)
    fitted = t.pipeline(estimator).fit(x, y)
    scores = fitted.predict_proba(q)[:, 1]
    report = t.ranked(truth, scores, 1362)
    saved = json.loads((HERE / "results.json").read_text())
    assert nulls == saved["raw_missing_cells"]
    for key, value in saved["test"]["histogram"].items():
        np.testing.assert_allclose(report[key], value, rtol=1e-6)
    publish(fitted, "boost", t.NUM, t.CATS, q, scores, report)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    with threadpool_limits(limits=4):
        build(parser.parse_args().csv)
