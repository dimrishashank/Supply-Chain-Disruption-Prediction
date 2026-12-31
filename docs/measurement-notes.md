# Model and data checks

The forecasting project began as a three-person mentoring project with Pheme Software. This repository describes the version built on public data. The Git history records contributions to this copy.

## Reproduce the comparison

Run `python tools/measure_pipeline.py` from the project root. The tool reads the labelled panel and evaluation CSV. It checks duplicates, missing values, dates, binary labels, weekly coverage and the reported model differences. It does not retrain models.

- The published panel has 327 weeks for each of four resources, or 1,308 observations. The reference split uses the first 261 weeks and the final 66. The 18 model inputs include three shifted disruption features.
- XGBoost ROC-AUC is 0.8526, an absolute difference of 0.2261 over FT-Transformer and 0.0158 over LightGBM. The relative change against FT-Transformer is about 36.1%.
- At threshold 0.55, reported precision and recall are consistent with 41 correct alerts out of 43 and 41 detected positives out of 90. This implies 49 missed positives. Check prediction-level output before interpreting these as independently reproduced counts.
- A date-ordered split establishes ordering only. A four-week forecast can draw future labels from the next period. Review the target construction and omit any training row whose label depends on information unavailable at the cutoff before comparing a new split. This diagnostic never changes the saved scores.

## New measurements

Use `python tools/measure_pipeline.py --sql 100` for an isolated SQLite experiment. Two in-memory databases contain the same observations. Each query joins 32 evenly spaced lookup keys to observations. The program fixes join order, disables automatic indexes, prints plans, warms both connections, alternates order and compares every result. The timed work includes fetching rows. Index creation is excluded. This is a deliberately selective lookup, so avoid generalizing to all JOINs.

Use `python tools/measure_pipeline.py --quality-only PATH.csv` on two compatible, matched snapshots to compare error rates. Keep raw IDs, row counts and rows removed. Count each invalid row once. The relative reduction is (old error rate − new error rate) ÷ old error rate, defined only when the baseline is positive. Neither experiment establishes an undocumented internship percentage.

## Check the classifier from its predictions

Run `pytest -q tests/test_reported_scores.py` in the project environment. This uses the existing model loader and chronological test data. It derives the alert counts at 0.55 and calculates ROC-AUC by evaluating every positive/negative pair, giving ties half credit. The test fails if results contradict the published table. Only a passing run on the intended revision confirms that comparison. A passing test cannot rule out leakage during training.

The reported ratio 41/43 equals 95.3488%. Round once to 95.35% at two decimal places or 95.3% at one decimal place.

## Source checks

Reviewed [revision 493ef09749](https://github.com/dimrishashank/Supply-Chain-Disruption-Prediction/commit/493ef0974964a00819d9aa1efc33af6a9fa1f53f) on 2026-12-31 14:33 UTC.

The panel contains 1,308 distinct, complete resource/week rows under the checks in the accompanying tool. The first date in the 264-row reference holdout is 2023-04-03. There are 90 positive labels. The evaluation CSV agrees with the model comparisons above. The prediction-level test is separate from this CSV check.

### Separate SQLite experiment

New local in-memory measurement on the public panel, with ten warm-up pairs followed by 100 alternating pairs. These results cover only this 32-key query on the machine that produced this report. They do not establish historical internship performance. Reproduce using `python tools/measure_pipeline.py --sql 100`.

```text
Scan ['SCAN k', 'SCAN r']
Indexed ['SCAN k', 'SEARCH r USING INDEX item_week (item=? AND week=?)']
SQLite 3.43.1, 100 paired runs, scan 2.207600 ms, indexed 0.035400 ms, median reduction 98.40%. Local microbenchmark only.
```
