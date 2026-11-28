import argparse #import libraries for command-line argument parsing
import warnings #import library to silence repeated convergence warnings
from pathlib import Path #import library for handling file paths
from pyampute.ampute import MultivariateAmputation #import missing data simulation library
from sklearn.datasets import load_breast_cancer #import data
#import libraries for data manipulation and visualization
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time
#import libraries for imputation and classification
from sklearn.experimental import enable_iterative_imputer  # Required to enable
from sklearn.impute import IterativeImputer
from sklearn.ensemble import RandomForestRegressor # imputer for iterative imputer
from sklearn.impute import KNNImputer # imputer for KNN
from sklearn.impute import SimpleImputer # imputer for mean and median
from sklearn.linear_model import LogisticRegression # downstream classifier
#accuracy metrics and train/test split
from sklearn.metrics import accuracy_score, f1_score, log_loss, mean_absolute_error, mean_squared_error # metrics for evaluation
from sklearn.model_selection import train_test_split # train/test split function
from sklearn.preprocessing import StandardScaler # standard scaler for feature scaling
from sklearn.tree import DecisionTreeClassifier #downstream classifier
from sklearn.exceptions import ConvergenceWarning

#IterativeImputer warns when it stops at max_iter; this is expected here and floods the console
warnings.filterwarnings("ignore", category=ConvergenceWarning)

#constants for missing rates and mechanisms
MISSING_RATES = (0.05, 0.10, 0.20, 0.30, 0.50)
MECHANISMS = ("MCAR", "MAR", "MNAR")
IMPUTERS = {
    "Mean": lambda seed: SimpleImputer(strategy="mean"),
    "Median": lambda seed: SimpleImputer(strategy="median"),
    "KNN": lambda seed: KNNImputer(n_neighbors=5),
    "Iterative": lambda seed: IterativeImputer(max_iter=10, random_state=seed),
    "Random forest": lambda seed: IterativeImputer(
        estimator=RandomForestRegressor(n_estimators=30, random_state=seed, n_jobs=-1),
        max_iter=10,
        random_state=seed,
        skip_complete=True, #skip complete cases to speed up imputation by 100x (200s -> 2s)
    ),
}
CLASSIFIERS = {
    "Logistic Regression": lambda seed: LogisticRegression(max_iter=1000, random_state=seed),
    "Decision Tree": lambda seed: DecisionTreeClassifier(random_state=seed),
}

#function to simulate missingness in the dataset using pyampute
def simulate_missingness(
    X: np.ndarray,
    mechanism: str,
    missing_rate: float = 0.2,
    columns: tuple[int, ...] = (0, 1, 2),
    seed: int = 0,
) -> np.ndarray:
    mechanism = mechanism.upper()
    if mechanism not in MECHANISMS:
        raise ValueError("mechanism must be 'MCAR', 'MAR', or 'MNAR'.")
    if not 0 <= missing_rate < 1:
        raise ValueError("missing_rate must be at least 0 and less than 1.")
    if not columns or any(column < 0 or column >= X.shape[1] for column in columns):
        raise ValueError("columns must contain valid feature indices.")

    pattern = {"incomplete_vars": list(columns), "mechanism": mechanism}
    if mechanism == "MNAR":
        pattern["weights"] = {c: 1 for c in columns}
    return MultivariateAmputation(prop=missing_rate, patterns=[pattern], seed=seed).fit_transform(X)

#function to score the classifier on the test set and return accuracy, F1 score, and log loss
def score(clf, X_tr, y_tr, X_te, y_te):
    clf.fit(X_tr, y_tr)
    pred = clf.predict(X_te)
    return {
        "accuracy": accuracy_score(y_te, pred),
        "f1": f1_score(y_te, pred, average="weighted"),
        "log_loss": log_loss(y_te, np.clip(clf.predict_proba(X_te), 1e-15, 1), labels=[0, 1]),
    }

#function to run the benchmark for the specified seeds and number of columns to mask
def run(seeds, n_cols):
    #load the breast cancer dataset
    X, y = load_breast_cancer(return_X_y=True)

    #define the columns to mask based on the number of columns specified
    if n_cols < 1 or n_cols > X.shape[1]:
        raise ValueError(f"n_cols must be between 1 and {X.shape[1]}.")
    columns = tuple(range(n_cols))

    #initialize lists to store the results of imputation and classification
    imp_rows, clf_rows = [], []

    #warm-up so first-call overhead (joblib, imports) is not billed to one imputer
    warm = np.random.default_rng(0).normal(size=(60, 5))
    warm[::4, 0] = np.nan
    for make in IMPUTERS.values():
        make(0).fit_transform(warm)

    #run the benchmark for each seed, missing rate, and mechanism
    for seed in seeds:
        print(f"seed {seed}", flush=True)
        x_tr, x_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)

        #baseline: complete data, no imputation
        sc = StandardScaler().fit(x_tr)
        for cname, make_clf in CLASSIFIERS.items():
            clf_rows.append({"seed": seed, "mechanism": "Baseline", "imputer": "None",
                             "classifier": cname, "missing_rate": 0.0,
                             **score(make_clf(seed), sc.transform(x_tr), y_tr, sc.transform(x_te), y_te)})

        for rate in MISSING_RATES:
            for mech in MECHANISMS:
                #simulate missingness in the training and testing sets
                x_tr_m = simulate_missingness(x_tr, mech, rate, columns, seed)
                x_te_m = simulate_missingness(x_te, mech, rate, columns, seed + 1000)
                actual = np.isnan(np.vstack([x_tr_m[:, columns], x_te_m[:, columns]])).mean()

                sc = StandardScaler().fit(x_tr_m)          # NaN-aware
                s_tr, s_te = sc.transform(x_tr_m), sc.transform(x_te_m)
                s_te_true = sc.transform(x_te)             # ground truth in the same standardized units
                mask = np.isnan(x_te_m)

                #impute once, then evaluate every classifier on the same imputed data
                for iname, make_imp in IMPUTERS.items():
                    imputer = make_imp(seed)
                    start_time = time.perf_counter()
                    i_tr = imputer.fit_transform(s_tr)
                    i_te = imputer.transform(s_te)
                    runtime_s = time.perf_counter() - start_time #imputation only (no classifier)

                    #reconstruction error on the masked test cells:
                    #  mae/rmse   = original units (dominated by large-scale features)
                    #  nmae/nrmse = standardized units (comparable across features)
                    if np.any(mask):
                        reconstructed = sc.inverse_transform(i_te)
                        mae = mean_absolute_error(x_te[mask], reconstructed[mask])
                        rmse = mean_squared_error(x_te[mask], reconstructed[mask]) ** 0.5
                        nmae = mean_absolute_error(s_te_true[mask], i_te[mask])
                        nrmse = mean_squared_error(s_te_true[mask], i_te[mask]) ** 0.5
                    else:
                        mae = rmse = nmae = nrmse = np.nan

                    imp_rows.append({"seed": seed, "mechanism": mech, "imputer": iname,
                                     "missing_rate": rate, "actual_missing_rate": actual,
                                     "mae": mae, "rmse": rmse, "nmae": nmae, "nrmse": nrmse,
                                     "runtime_s": runtime_s})

                    for cname, make_clf in CLASSIFIERS.items():
                        clf_rows.append({"seed": seed, "mechanism": mech, "imputer": iname,
                                         "classifier": cname, "missing_rate": rate,
                                         **score(make_clf(seed), i_tr, y_tr, i_te, y_te)})
    return pd.DataFrame(imp_rows), pd.DataFrame(clf_rows)

#plot mean +/- std of `col` vs missing rate for every imputer on one axis
def line_panel(ax, df, col, imputers, title, ylabel=None, logy=False):
    for k, name in enumerate(imputers):
        g = df[df.imputer == name].groupby("missing_rate")[col].agg(["mean", "std"])
        std = g["std"].fillna(0)
        if logy: #keep error bars from dropping below zero on a log axis
            yerr = [np.minimum(std, g["mean"] * 0.9), std]
        else:
            yerr = std
        offset = (k - (len(imputers) - 1) / 2) * 0.5 #small x-offset so error bars don't overlap
        ax.errorbar(g.index * 100 + offset, g["mean"], yerr=yerr,
                    label=name, marker="o", capsize=3)
    ax.set_title(title)
    ax.set_xlabel("Missing rate (%)")
    ax.set_xticks([5, 10, 20, 30, 50])
    if ylabel:
        ax.set_ylabel(ylabel)
    if logy:
        ax.set_yscale("log")
    ax.grid(alpha=0.3)

#one row of panels (one per mechanism) for an imputation metric
def save_imputation_plot(imp_df, col, ylabel, title, filename, out, logy=False):
    fig, axes = plt.subplots(1, len(MECHANISMS), figsize=(16, 5), sharey=True)
    for ax, mech in zip(axes, MECHANISMS):
        line_panel(ax, imp_df[imp_df.mechanism == mech], col, list(IMPUTERS), mech, logy=logy)
    axes[0].set_ylabel(ylabel)
    axes[0].legend(title="Imputer", fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out / filename, dpi=200)
    plt.close(fig)

def make_plots(imp_df, clf_df, out):
    imputers = list(IMPUTERS)

    #accuracy: rows = classifier, columns = mechanism, dashed line = no-missing baseline
    fig, axes = plt.subplots(len(CLASSIFIERS), len(MECHANISMS), figsize=(16, 8), sharey="row")
    for r, cname in enumerate(CLASSIFIERS):
        baseline = clf_df[(clf_df.mechanism == "Baseline") & (clf_df.classifier == cname)].accuracy.mean()
        for c, mech in enumerate(MECHANISMS):
            ax = axes[r, c]
            panel = clf_df[(clf_df.mechanism == mech) & (clf_df.classifier == cname)]
            line_panel(ax, panel, "accuracy", imputers, f"{cname} - {mech}",
                       ylabel="Accuracy (mean ± std)" if c == 0 else None)
            ax.axhline(baseline, color="black", linestyle="--", linewidth=1, label="No-missing baseline")
    axes[0, 0].legend(title="Imputer", fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(out / "accuracy_plot.png", dpi=200)
    plt.close(fig)

    save_imputation_plot(imp_df, "mae", "MAE (original units)",
                         "Reconstruction error (MAE)", "reconstruction_error_plot.png", out)
    save_imputation_plot(imp_df, "nmae", "NMAE (std units)",
                         "Reconstruction error (normalized MAE)", "nmae_plot.png", out)
    save_imputation_plot(imp_df, "nrmse", "NRMSE (std units)",
                         "Reconstruction error (normalized RMSE)", "nrmse_plot.png", out)
    save_imputation_plot(imp_df, "runtime_s", "Imputation runtime (s, log scale)",
                         "Imputation runtime (fit + transform only)", "runtime_plot.png", out, logy=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--n-cols", type=int, default=3, help="mask the first N features")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "results"),
                    help="output folder (default: <folder of main.py>/results)")
    a = ap.parse_args()
    if a.seeds < 1:
        ap.error("--seeds must be at least 1")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    imp_df, clf_df = run(range(a.seeds), a.n_cols)
    imp_df.to_csv(out / "imputation_raw.csv", index=False)
    clf_df.to_csv(out / "classification_raw.csv", index=False)

    keys = ["mechanism", "imputer", "missing_rate"]
    summary = (imp_df.groupby(keys)[["actual_missing_rate", "mae", "rmse", "nmae", "nrmse", "runtime_s"]]
               .agg(["mean", "std"]))
    summary.columns = ["_".join(c) for c in summary.columns]
    clf_sum = (clf_df.groupby(keys + ["classifier"])[["accuracy", "f1", "log_loss"]]
               .agg(["mean", "std"]))
    clf_sum.columns = ["_".join(c) for c in clf_sum.columns]
    summary.round(4).to_csv(out / "imputation_summary.csv")
    clf_sum.round(4).to_csv(out / "classification_summary.csv")

    make_plots(imp_df, clf_df, out)
    print(f"Done. Files written to {out.resolve()}")

#run
if __name__ == "__main__":
    main()
