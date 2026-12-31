# IEEE fraud detection

[**Try the live demo**](https://dujana-rehman.github.io/ieee-fraud-detection/)

Pick a fictional payment and change the amount or card type. A higher score means the model would put it closer to the front of the review queue. Open **Extra signals** to see what else changes between examples.

The demo uses the 38-input gradient boosting model from the new benchmark. Its 0-100 score is for ranking. It cannot confirm fraud or decide whether a real payment should go through. The historical XGBoost comparison is separate.

**How many fraud cases can a team catch with 1,362 reviews?**

On the latest 118,108 transactions, histogram gradient boosting caught **1,096 of 4,064 fraud cases**. That is **442 more** than logistic regression at the same workload. Four in five alerts were correct. The review limit still left 2,968 frauds undetected.

## New benchmark on 590,540 transactions

| Test model | Caught | False alerts | Precision | Recall | Average precision | ROC AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic regression | 654 | 708 | 48.02% | 16.09% | 0.2667 | 0.8172 |
| **Histogram gradient boosting** | **1,096** | **266** | **80.47%** | **26.97%** | **0.4550** | **0.8869** |

Randomly reviewing the same number would catch about 47 frauds in expectation. Precision measures how many alerts were correct. Recall measures how much of the fraud population the team found.

**Model selection.** The first 401,567 transactions were used for fitting. On the next 70,865 transactions, boosting won by average precision (0.5353 vs 0.3538). It caught 698 frauds with 119 false alerts versus 544 with 273 false alerts for logistic regression. Both models were then refit on the first 472,432 rows. Boosting lost 8.0 percentage points of average precision from validation to test. Its later performance deserves monitoring.

**Data checks.** All transaction keys were unique. Across 394 columns, 95,566,686 cells were missing. Only 38 raw predictors were used. Before imputation, 13,279 test rows matched earlier predictor combinations. These transactions had distinct IDs and were retained. The [aggregate run report](results.json) includes counts by split and all measured metrics.

## Historical comparison

The following experiment used a different 359-feature matrix and a different validation procedure. I checked its saved counts and metrics against the original notebook. The matrix was unavailable for an exact rerun. XGBoost was unavailable in the new training environment.

![Historical comparison at 1,362 alerts per model](historical.svg)

| Saved test result | Logistic regression | XGBoost |
|---|---:|---:|
| Frauds found | 1,006 | 1,151 |
| Legitimate transactions flagged | 356 | 211 |
| Precision (fraud share of alerts) | 73.9% | 84.5% |
| Recall (share of frauds found) | 24.8% | 28.3% |
| Average precision across thresholds | 0.3871 | 0.5295 |
| Frauds missed | 3,058 | 2,913 |

Source: saved test outputs from the original fraud notebook, `hhjj.ipynb`, cells 2, 3, 5 and 6 (zero-based). The aggregate comparison sheet corroborates the counts. Average precision comes directly from the saved metric output. It cannot be recalculated from a single cutoff.

The comparison used 118,108 transactions with 4,064 frauds. The logistic cutoff of 0.50 produced 1,362 alerts. XGBoost was then evaluated on its top 1,362 scores. This was a retrospective comparison. A future deployment would need a workload agreed in advance and monitored on later transactions. At this fraud rate, flagging nothing gives 96.6% accuracy and catches zero frauds.

## Run a new benchmark

Obtain the [IEEE-CIS Fraud Detection training transactions](https://www.kaggle.com/competitions/ieee-fraud-detection/data) under the dataset terms. Keep the original train_transaction.csv outside the repository. Only the transaction table is used. The official competition test file has no public labels. Here “test” means the last fifth of the labelled training file.

Use Python 3.12 in a fresh virtual environment. From this folder run the following commands after activation. Replace the example input with your private file location.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python train.py ../private/train_transaction.csv --no-xgb
```

To include XGBoost, install it with `python -m pip install xgboost==3.4.1` and run the benchmark without `--no-xgb`. This optional branch requires a compatible XGBoost installation. Use `--no-xgb` to force the two standard models. The program prints aggregate JSON. Redirect it to a new private file if needed.

## How the benchmark works

1. [train.py](train.py) checks the 394-column header, counts missing cells in chunks and keeps a fixed set of 38 predictors. It excludes the ID, raw time and label. The ID is the row key. Duplicate or missing keys halt the run.
2. A stable time sort reserves the last 118,108 rows. The split must give 472,432 earlier transactions, 20,663 total frauds and 4,064 test frauds. It rejects ties across the test boundary. A different 385-feature export with 4,133 test frauds is incompatible.
3. The latest 15% of earlier transactions, adjusted for time ties, serve as validation. Each model fits its own median imputation, missing flags, scaling and bounded one-hot encoding on the earlier fit period. Repeated predictor rows and matches with earlier rows are counted. Distinct transactions can have identical inputs.
4. Compare logistic regression, histogram gradient boosting and optional XGBoost. Pick the highest validation average precision before testing. Refit all fixed candidates on the full earlier period and display their test performance side by side. Do not reselect on test results.
5. All models get the same review fraction, rounded to a whole number of alerts. Tied scores retain time order. The report includes false alerts, misses, precision, recall, average precision, ROC AUC and the expected yield of random reviews.

## Limits and checks

The historical validation split was random within training. The new benchmark uses time order. Its score can differ even with the same test count. A matching count alone cannot prove identical rows. Anonymous features require an availability audit before live use. Repeated customers, time drift and delayed labels may affect future results. No money saved is inferred from alert counts.

[test_train.py](test_train.py) checks the time boundaries, label alignment after shuffling, invalid inputs, unknown categories, ranking and saved arithmetic. [historical.py](historical.py) regenerates the SVG on standard output with no dataset. No transaction rows, model binaries or individual predictions are included.

## Run the demo locally

Open [index.html](index.html) in a browser with [model.js](model.js) and [predict.js](predict.js) in the same folder. The model runs on the device. Form values stay there. The site includes fitted trees and preprocessing parameters. It has no database or prediction service.

To rebuild the demo, follow the data and Python setup above and install Node.js (tested with version 24). In a working copy, run the following command.

```sh
python build_demo.py ../private/train_transaction.csv
```

[build_demo.py](build_demo.py) refits the selected model and checks the JavaScript output against Python on 1,200 evenly spaced test payments before replacing `model.js`. The exported model passed this check. Keep the input data outside version control.

This is a learning project. AI tools helped with implementation, testing and deployment.
