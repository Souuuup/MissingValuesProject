import argparse #import libraries for command-line argument parsing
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

#function to score the classifier on the test set and return accuracy, F1 score, log loss, MAE, and RMSE
def score(clf, X_tr, y_tr, X_te, y_te):
    clf.fit(X_tr, y_tr)
    pred = clf.predict(X_te)
    return {
        "accuracy": accuracy_score(y_te, pred),
        "f1": f1_score(y_te, pred, average="weighted"),
        "log_loss": log_loss(y_te, np.clip(clf.predict_proba(X_te), 1e-15, 1), labels=[0, 1]),
        "mae": mean_absolute_error(y_te, pred),
        "rmse": mean_squared_error(y_te, pred) ** 0.5,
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

    #run each imputer on the warm-up data to avoid first-call overhead affecting the benchmark results
    for make in IMPUTERS.values():
        make(0).fit_transform(warm)

    #run the benchmark for each seed, missing rate, and mechanism
    for seed in seeds:
        print(f"seed {seed}", flush=True)
        x_tr, x_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)

        #baseline: complete data, no imputation
        sc = StandardScaler().fit(x_tr)

        #run each classifier on the complete data and store the results
        for cname, make_clf in CLASSIFIERS.items():
            clf_rows.append({"seed": seed, "mechanism": "Baseline", "imputer": "None",
                             "classifier": cname, "missing_rate": 0.0,
                             **score(make_clf(seed), sc.transform(x_tr), y_tr, sc.transform(x_te), y_te)})

        #run the benchmark for each missing rate and mechanism
        for rate in MISSING_RATES:
            for mech in MECHANISMS:
                #simulate missingness in the training and testing sets
                x_tr_m = simulate_missingness(x_tr, mech, rate, columns, seed)
                x_te_m = simulate_missingness(x_te, mech, rate, columns, seed + 1000)
                actual = np.isnan(np.vstack([x_tr_m[:, columns], x_te_m[:, columns]])).mean()

                sc = StandardScaler().fit(x_tr_m)          # NaN-aware
                s_tr, s_te = sc.transform(x_tr_m), sc.transform(x_te_m)

                #impute once, then evaluate every classifier on the same imputed data
                for iname, make_imp in IMPUTERS.items():
                    imputer = make_imp(seed)
                    start_time = time.perf_counter()
                    i_tr = imputer.fit_transform(s_tr)
                    i_te = imputer.transform(s_te)
                    runtime_s = time.perf_counter() - start_time

                    reconstructed = sc.inverse_transform(i_te)
                    mask = np.isnan(x_te_m)
                    if np.any(mask):
                        mae = mean_absolute_error(x_te[mask], reconstructed[mask])
                        rmse = mean_squared_error(x_te[mask], reconstructed[mask]) ** 0.5
                    else:
                        mae = rmse = 0.0

                    imp_rows.append({"seed": seed, "mechanism": mech, "imputer": iname,
                                     "missing_rate": rate, "actual_missing_rate": actual,
                                     "mae": mae, "rmse": rmse, "runtime_s": runtime_s})

                    for cname, make_clf in CLASSIFIERS.items():
                        clf_rows.append({
                            "seed": seed,
                            "mechanism": mech,
                            "imputer": iname,
                            "classifier": cname,
                            "missing_rate": rate,
                            **score(make_clf(seed), i_tr, y_tr, i_te, y_te),
                        })
    return pd.DataFrame(imp_rows), pd.DataFrame(clf_rows)

def line_panel(ax, df, col, imputers, title, logy=False):
    for k, name in enumerate(imputers):
        g = df[df.imputer == name].groupby("missing_rate")[col].agg(["mean", "std"])
        ax.errorbar(
            g.index,
            g["mean"],
            yerr=g["std"],
            label=name,
            marker="o",
            capsize=3,
        )
    ax.set_title(title)
    ax.set_xlabel("Missing rate")
    if logy:
        ax.set_yscale("log")

def make_plots(imp_df, clf_df, out):
    imputers = list(IMPUTERS)
    mechanisms = list(MECHANISMS)
    classifiers = list(CLASSIFIERS)

    fig, axes = plt.subplots(
        len(classifiers),
        len(mechanisms),
        figsize=(16, 8),
        sharey="row",
    )

    for row, classifier_name in enumerate(classifiers):
        for column, mech in enumerate(mechanisms):
            ax = axes[row, column]
            panel = clf_df[
                (clf_df.mechanism == mech)
                & (clf_df.classifier == classifier_name)
            ]

            for name in imputers:
                group = panel[panel.imputer == name].groupby("missing_rate")["accuracy"].agg(
                    ["mean", "std"]
                )
                ax.errorbar(
                    group.index * 100,
                    group["mean"],
                    yerr=group["std"].fillna(0),
                    label=name,
                    marker="o",
                    capsize=3,
                )

            baseline = clf_df[
                (clf_df.mechanism == "Baseline")
                & (clf_df.classifier == classifier_name)
            ]["accuracy"].mean()
            ax.axhline(
                baseline,
                color="black",
                linestyle="--",
                linewidth=1,
                label="No-missing baseline",
            )

            ax.set_title(f"{classifier_name} - {mech}")
            ax.set_xlabel("Missing rate (%)")
            ax.set_xticks([10, 20, 30, 40, 50])
            ax.set_xlim(2.5, 52.5)
            ax.set_ylabel("Accuracy (mean ± std)")
            if classifier_name == "Logistic Regression":
                ax.set_ylim(0.965, 0.997)
            else:
                ax.set_ylim(0.895, 0.972)
            ax.grid(alpha=0.3)
            ax.legend(title="Imputer", fontsize=8)

    plt.tight_layout()
    plt.savefig(out / "accuracy_plot.png", dpi=200)
    plt.close(fig)

    # Create a figure with subplots for each mechanism
    fig, axes = plt.subplots(1, len(mechanisms), figsize=(16, 5), sharey=True)

    # Plot reconstruction error (MAE) for each mechanism
    for ax, mech in zip(axes, mechanisms):
        line_panel(ax, imp_df[imp_df.mechanism == mech], "mae", imputers, f"Reconstruction Error (MAE) ({mech})")
        ax.set_ylabel("MAE")
        ax.grid(alpha=0.3)
        ax.legend(title="Imputer")

    plt.tight_layout()
    plt.savefig(out / "reconstruction_error_plot.png", dpi=200)
    plt.close(fig)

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
    summary = (imp_df.groupby(keys)[["actual_missing_rate", "mae", "rmse", "runtime_s"]]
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