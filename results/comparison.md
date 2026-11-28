# Results: 3 cols vs. 10 cols masked

Breast cancer dataset, 10 seeds. Missingness is simulated in the first N features
(N = 3 or 10) at 5%, 10%, 20%, 30% and 50% under MCAR, MAR and MNAR.
All values are averaged over every missing rate, mechanism and seed. Best (lowest) value per column is **bold**.

## Reconstruction error and runtime

NMAE / NRMSE are measured on the masked test cells in standardized (per-feature std) units.
Time covers imputer fit + transform only.

| Imputer | NMAE, 3 cols | NMAE, 10 cols | NRMSE, 3 cols | NRMSE, 10 cols | Time (s), 3 cols | Time (s), 10 cols |
|---|---:|---:|---:|---:|---:|---:|
| Mean | 1.07 | 1.09 | 1.38 | 1.44 | **0.002** | **0.002** |
| Median | 1.11 | 1.14 | 1.44 | 1.53 | **0.002** | **0.002** |
| KNN | 0.46 | **0.53** | 0.63 | **0.76** | 0.011 | 0.016 |
| Iterative | 0.23 | 0.78 | **0.31** | 1.05 | 0.915 | 0.853 |
| Random forest | **0.17** | 0.64 | **0.31** | 0.95 | 2.8 | 14.2 |

## Reconstruction error (NRMSE) by missingness mechanism

| Imputer | MCAR, 3 cols | MAR, 3 cols | MNAR, 3 cols | MCAR, 10 cols | MAR, 10 cols | MNAR, 10 cols |
|---|---:|---:|---:|---:|---:|---:|
| Mean | 0.99 | 1.48 | 1.66 | 1.01 | 1.63 | 1.70 |
| Median | 0.99 | 1.57 | 1.75 | 1.02 | 1.75 | 1.82 |
| KNN | 0.49 | 0.66 | 0.73 | **0.55** | **0.84** | **0.89** |
| Iterative | 0.22 | 0.39 | **0.32** | 0.68 | 1.20 | 1.26 |
| Random forest | **0.21** | **0.33** | 0.38 | 0.66 | 1.07 | 1.12 |

## Classification accuracy

"Change" is the mean paired difference from the no-missing baseline of the same seed, in percentage points.
The baseline row shows mean ± std across seeds.

### Logistic Regression

| Imputer | Accuracy %, 3 cols | Change (pts), 3 cols | Accuracy %, 10 cols | Change (pts), 10 cols |
|---|---:|---:|---:|---:|
| *No missing data (baseline)* | 98.16 ± 1.05 | – | 98.16 ± 1.05 | – |
| Mean | 98.37 | +0.21 | 98.12 | -0.04 |
| Median | 98.34 | +0.18 | 98.08 | -0.08 |
| KNN | 98.30 | +0.14 | 98.02 | -0.13 |
| Iterative | 98.29 | +0.13 | 98.25 | +0.09 |
| Random forest | 98.20 | +0.05 | 98.14 | -0.02 |

### Decision Tree

| Imputer | Accuracy %, 3 cols | Change (pts), 3 cols | Accuracy %, 10 cols | Change (pts), 10 cols |
|---|---:|---:|---:|---:|
| *No missing data (baseline)* | 93.33 ± 2.93 | – | 93.33 ± 2.93 | – |
| Mean | 93.47 | +0.14 | 93.08 | -0.25 |
| Median | 93.52 | +0.19 | 93.12 | -0.22 |
| KNN | 93.56 | +0.22 | 93.55 | +0.22 |
| Iterative | 93.46 | +0.12 | 93.50 | +0.16 |
| Random forest | 93.53 | +0.20 | 93.49 | +0.15 |
