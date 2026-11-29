# MissingValuesProject
Benchmarking Methods for Handling Artificially Missing Data Across Multiple Columns

## Material
MCAR, MAR, MNAR simulation: https://rianneschouten.github.io/pyampute/build/html/index.html

## What the benchmark does
- Dataset: scikit-learn breast cancer (569 rows, 30 features, no missing values).
- Missingness is simulated with pyampute in the first `--n-cols` features
  (default 3) at 5%, 10%, 20%, 30% and 50%, under MCAR, MAR and MNAR.
  Requested and actual missing rates differ slightly (pyampute's `prop` is a
  fraction of rows); the actual rate is saved in the results.
- Imputers: Mean, Median, KNN (k=5), Iterative (BayesianRidge), Random forest (iterative).
- Downstream classifiers: Logistic Regression and Decision Tree, plus a
  0%-missing baseline.
- Every condition is repeated over `--seeds` seeds (default 10); the seed changes
  both the train/test split and the simulated missing cells. Results are reported
  as mean ± standard deviation.
- Metrics: accuracy, weighted F1, log loss, reconstruction error on the masked
  test cells (MAE/RMSE in original units, NMAE/NRMSE in standardized units), and
  imputation runtime (imputer fit + transform only).

## Run
```
pip install -r requirements.txt
python main.py --seeds 10 --n-cols 3 --out results/results_3cols
python main.py --seeds 10 --n-cols 10 --out results/results_10cols
```
Default output folder is `results/` next to `main.py` (change with `--out`).

## Outputs
| File | Contents |
|---|---|
| `imputation_raw.csv`, `classification_raw.csv` | one row per seed / condition |
| `imputation_summary.csv`, `classification_summary.csv` | mean and std across seeds |
| `accuracy_plot.png` | accuracy by imputer, classifier and mechanism, with no-missing baseline |
| `reconstruction_error_plot.png` | MAE (original units) |
| `nmae_plot.png`, `nrmse_plot.png` | normalized reconstruction error |
| `runtime_plot.png` | imputation runtime (log scale) |
