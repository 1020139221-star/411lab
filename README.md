# MFE411TC Case 2

Can a model rank records for a second inspection, and how well does that ranking hold up when a whole range of operating conditions is missing from training?

`analyse_cut.py` compares a constant-score baseline, standardised logistic regression and a random forest. The analysis treats a binary label of 1 as the positive class. Confirm the label definition and when each measurement becomes available before considering any operational use.

## Run locally

Use Python 3.12 and the original, authorised copy of `Cut.csv`. Keep the input and output in approved storage outside this repository. The course provides the data separately. The program runs locally and does not fetch any data.

From the repository root, create an isolated environment.

```shell
python -m venv .venv
```

Activate it with `.venv\Scripts\activate.bat` in Windows Command Prompt or `source .venv/bin/activate` on macOS or Linux. Replace both example paths in the last command with your local paths.

```shell
python -m pip install -r requirements.txt
python analyse_cut.py "../private/Cut.csv" "../private/results.json"
```

The output directory must exist. The script writes one JSON file and replaces any existing file at the output path. Keep that file private. It contains field names, a file digest and aggregate statistics.

## Check the report against the JSON

| Report item | Output fields | Interpretation |
| --- | --- | --- |
| Table I | `n_raw`, `n_distinct`, `n_train`, `n_test` and corresponding positive counts | Subtract positives from each total to recover negatives. |
| Table II | `results` for each model | Compare `cv_ap_mean`, `test_ap`, `precision` and `recall`. AP means average precision. |
| Figure 1 | `results` → model → `cm` | Rows give actual classes and columns give predictions, both in the order 0, 1. The top right entry counts false alerts and the bottom left counts misses. |
| Figure 2 | `ranked` | Each entry gives a field, the mean loss in AP over 20 shuffles and its standard deviation. |
| Sensitivity checks | `ablated`, `grouped_range_ap`, `grouped_folds` | Compare the refit without the four usage counters with a separate check withholding entire usage bands. |
| Reproducibility | `hash`, `versions`, `seed`, `winner_ci` | Check the SHA-256 and environment locally. The interval resamples each holdout class 1,000 times with the model fixed. |

## Evaluation choices

1. Drop exact duplicates before splitting. Reserve a stratified 20% holdout. Use seed 411 for the split, development folds, forest, shuffles and bootstrap.
2. On the development partition, remove constant inputs and use five stratified folds. Select the model by mean fold AP. For each model choose the threshold maximising F2 on its out-of-fold predictions.
3. Fit each model on the full development partition. Evaluate the fixed thresholds on the common holdout. The permutation analysis uses the selected model. The ablation refits that model family without the four counters.
4. For the separate range check, form eight quantile bands on the grouping counter and hold out complete bands in five group folds. Compute AP from pooled predictions across the full distinct sample. This tests transfer across ranges. A future-lot test would require dated lot identifiers.

## Troubleshooting

- If imports fail, run `python -m pip check` in the activated environment and confirm that `python --version` reports 3.12.
- If validation fails, check the original CSV headers, numeric fields and binary `Y` labels. Avoid re-saving the file in a spreadsheet, which can change values or row order.
- If results differ, compare the input digest, package versions and seed locally before comparing rounded metrics. Never post the CSV, case pack, file paths or output in a public issue.

OpenAI Codex assisted with the Python implementation and documentation. The report includes the AI use declaration.
