from pyampute.ampute import MultivariateAmputation #import missing data simulation library
from sklearn.datasets import load_breast_cancer #import data
#import libraries for data manipulation and visualization
import numpy as np
import matplotlib.pyplot as plt
import time
import csv
#import libraries for imputation and classification
from sklearn.experimental import enable_iterative_imputer  # Required to enable
from sklearn.impute import IterativeImputer
from sklearn.ensemble import RandomForestRegressor # imputer for iterative imputer
from sklearn.impute import KNNImputer # imputer for KNN
from sklearn.impute import SimpleImputer # imputer for mean and median
from sklearn.linear_model import LogisticRegression # downstream classifier
#accuracy metrics and train/test split
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline 
from sklearn.preprocessing import StandardScaler

#function to simulate missingness in the dataset using pyampute
def simulate_missingness(
    X: np.ndarray,
    mechanism: str,
    missing_rate: float = 0.2,
    target_columns: tuple[int, ...] = (0, 1, 2),
    random_state: int = 42,
) -> np.ndarray:

    #Use pyampute to mask selected features under MCAR, MAR, or MNAR.
    mechanism = mechanism.upper()
    if mechanism not in {"MCAR", "MAR", "MNAR"}:
        raise ValueError("mechanism must be 'MCAR', 'MAR', or 'MNAR'.")
    if not 0 <= missing_rate < 1: #missing rate must be between 0 and 1
        raise ValueError("missing_rate must be at least 0 and less than 1.")
    if not target_columns or any(
        column < 0 or column >= X.shape[1] for column in target_columns
    ):
        raise ValueError("target_columns must contain valid feature indices.")

    pattern = {
        "incomplete_vars": list(target_columns),
        "mechanism": mechanism,
    }
    if mechanism == "MNAR":
        pattern["weights"] = {column: 1 for column in target_columns}

    return MultivariateAmputation(
        prop=missing_rate,
        patterns=[pattern],
        seed=random_state,
    ).fit_transform(X)

# Load the breast cancer dataset and split it into training and testing sets
breast_cancer = load_breast_cancer()
X = breast_cancer.data
y = breast_cancer.target
target_names = breast_cancer.target_names

# Define the features to mask and missing rates to test
target_columns = (0, 1, 2) #how many features to mask (0, 1, 2) corresponds to the first three features in the dataset
missing_rates = (0.05, 0.10, 0.20, 0.30, 0.50)
plot_rates = (0, *missing_rates) # rates for plotting
mechanisms = ("MCAR", "MAR", "MNAR")
imputer_factories = {
    "Mean": lambda: SimpleImputer(strategy="mean"),
    "Median": lambda: SimpleImputer(strategy="median"),
    "KNN": lambda: KNNImputer(n_neighbors=5),
    "Random forest": lambda: IterativeImputer(
        estimator=RandomForestRegressor(
            n_estimators=30, random_state=42, n_jobs=-1
        ),
        max_iter=10,
        random_state=42,
        skip_complete=True, #skip complete cases to speed up imputation by 100x (200s -> 2s)
    ),
}

# Initialize dictionaries to store accuracy, runtime, F1 score, MAE, and RMSE results for each mechanism and imputer.
accuracy_results = {
    mechanism: {name: [] for name in imputer_factories}
    for mechanism in mechanisms
}
runtime_results = {
    mechanism: {name: [] for name in imputer_factories}
    for mechanism in mechanisms
}
f1_results = {
    mechanism: {name: [] for name in imputer_factories}
    for mechanism in mechanisms
}
mae_results = {
    mechanism: {name: [] for name in imputer_factories}
    for mechanism in mechanisms
}
rmse_results = {
    mechanism: {name: [] for name in imputer_factories}
    for mechanism in mechanisms
}

# Split the dataset into training and testing sets
x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Run baseline model with no missing data to establish a reference point for accuracy and runtime.
baseline_accuracies = {}
baseline_f1_scores = {}
baseline_runtimes = {}
benchmark_rows = []
for imputer_name, make_imputer in imputer_factories.items():
    baseline_model = make_pipeline(
        make_imputer(),
        StandardScaler(),
        LogisticRegression(random_state=42),
    )

    #counter for run time
    start_time = time.perf_counter()

    #baseline at 0%
    baseline_model.fit(x_train, y_train)
    baseline_predictions = baseline_model.predict(x_test)
    baseline_runtime = time.perf_counter() - start_time
    baseline_accuracy = accuracy_score(y_test, baseline_predictions)
    baseline_f1 = f1_score(y_test, baseline_predictions, average="weighted")
    baseline_accuracies[imputer_name] = baseline_accuracy
    baseline_f1_scores[imputer_name] = baseline_f1
    baseline_runtimes[imputer_name] = baseline_runtime
    print(
        f"Baseline (0% missing) | {imputer_name} | "
        f"accuracy: {baseline_accuracy:.4f} | f1: {baseline_f1:.4f} | "
        f"runtime: {baseline_runtime:.4f}s"
    )

    #benchmarking metrics
    benchmark_rows.append({
        "mechanism": "Baseline",
        "imputer": imputer_name,
        "missing_rate": 0,
        "actual_missing_rate": 0,
        "accuracy": baseline_accuracy,
        "f1": baseline_f1,
        "mae": 0.0,
        "rmse": 0.0,
        "runtime_seconds": baseline_runtime,
    })

# Compare imputation methods for each missing rate and mechanism.
for missing_rate in missing_rates:
    for mechanism in mechanisms:
        x_train_missing = simulate_missingness(
            x_train,
            mechanism,
            missing_rate=missing_rate,
            target_columns=target_columns,
            random_state=42,
        )
        x_test_missing = simulate_missingness(
            x_test,
            mechanism,
            missing_rate=missing_rate,
            target_columns=target_columns,
            random_state=43,
        )
        # Calculate the actual missing rate across the selected features in both training and testing sets.
        actual_missing_rate = np.isnan(
            np.concatenate(
                (
                    x_train_missing[:, target_columns],
                    x_test_missing[:, target_columns],
                )
            )
        ).mean()

        # Run each imputer and evaluate the model's performance.
        for imputer_name, make_imputer in imputer_factories.items():
            model = make_pipeline(
                make_imputer(),
                StandardScaler(),
                LogisticRegression(random_state=42),
            )

            #identify the start time for the model fitting and prediction process
            start_time = time.perf_counter()

            #model fitting and prediction
            model.fit(x_train_missing, y_train)
            y_pred = model.predict(x_test_missing)
            runtime = time.perf_counter() - start_time
            accuracy = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred, average="weighted")
            accuracy_results[mechanism][imputer_name].append(accuracy)
            f1_results[mechanism][imputer_name].append(f1)
            runtime_results[mechanism][imputer_name].append(runtime)

            # Calculate MAE and RMSE for the imputed values compared to the original values in the test set.
            imputer = make_imputer()
            imputer.fit(x_train_missing)
            imputed_test = imputer.transform(x_test_missing)
            mask = np.isnan(x_test_missing)
            original_values = x_test[mask]
            imputed_values = imputed_test[mask]
            mae = mean_absolute_error(original_values, imputed_values)
            rmse = mean_squared_error(original_values, imputed_values) ** 0.5
            mae_results[mechanism][imputer_name].append(mae)
            rmse_results[mechanism][imputer_name].append(rmse)

            # Print the results for each combination of mechanism, imputer, and missing rate.
            print(
                f"{mechanism} | {imputer_name} | requested: {missing_rate:.0%} | "
                f"actual: {actual_missing_rate:.1%} across selected features | "
                f"accuracy: {accuracy:.4f} | f1: {f1:.4f} | "
                f"MAE: {mae:.4f} | RMSE: {rmse:.4f} | runtime: {runtime:.4f}s"
            )
            benchmark_rows.append({
                "mechanism": mechanism,
                "imputer": imputer_name,
                "missing_rate": missing_rate,
                "actual_missing_rate": actual_missing_rate,
                "accuracy": accuracy,
                "f1": f1,
                "mae": mae,
                "rmse": rmse,
                "runtime_seconds": runtime,
            })

for mechanism in mechanisms:
    for imputer_name in imputer_factories:
        accuracy_results[mechanism][imputer_name].insert(
            0, baseline_accuracies[imputer_name]
        )
        f1_results[mechanism][imputer_name].insert(
            0, baseline_f1_scores[imputer_name]
        )
        runtime_results[mechanism][imputer_name].insert(
            0, baseline_runtimes[imputer_name]
        )
        mae_results[mechanism][imputer_name].insert(0, 0.0)
        rmse_results[mechanism][imputer_name].insert(0, 0.0)

# Save benchmark results to a CSV file for further analysis or reporting.
with open("benchmark_results.csv", "w", newline="", encoding="utf-8") as output_file:
    fieldnames = [
        "mechanism", "imputer", "missing_rate", "actual_missing_rate",
        "accuracy", "f1", "mae", "rmse", "runtime_seconds",
    ]
    writer = csv.DictWriter(output_file, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(benchmark_rows)

#plots
fig, axes = plt.subplots(1, len(mechanisms), figsize=(16, 5), sharey=True)
positions = np.arange(len(plot_rates))
bar_width = 0.8 / len(imputer_factories)

#accuracy plot
for ax, mechanism in zip(axes, mechanisms):
    for index, (imputer_name, accuracies) in enumerate(
        accuracy_results[mechanism].items()
    ):
        ax.bar(
            positions + (index - (len(imputer_factories) - 1) / 2) * bar_width,
            accuracies,
            bar_width,
            label=imputer_name,
        )
    ax.set_title(mechanism)
    ax.set_xlabel("Missing rate (%)")
    ax.set_xticks(positions, [f"{rate:.0%}" for rate in plot_rates])
    ax.grid(axis="y", alpha=0.3)
    ax.legend(title="Imputer")

axes[0].set_ylabel("Accuracy")
fig.suptitle("Classification accuracy by imputation method")
fig.tight_layout()
plt.ylim(0.9, 1.0) # Set y-axis limits 90% to 100% for better visualization of accuracy differences
plt.show()

#runtime plot
runtime_fig, runtime_axes = plt.subplots(
    1, len(mechanisms), figsize=(18, 5)
)
rate_labels = [f"{rate:.0%}" for rate in plot_rates]
for ax, mechanism in zip(runtime_axes, mechanisms):
    row_labels = list(runtime_results[mechanism])
    cell_values = [
        [f"{runtime:.4f}" for runtime in runtime_results[mechanism][imputer_name]]
        for imputer_name in row_labels
    ]
    ax.set_title(mechanism)
    ax.axis("off")
    table = ax.table(
        cellText=cell_values,
        rowLabels=row_labels,
        colLabels=rate_labels,
        cellLoc="center",
        rowLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.8)

runtime_fig.suptitle("Fit-and-predict runtime (seconds) by missingness mechanism")
runtime_fig.text(
    0.5,
    0.04,
    "Elapsed wall-clock time for model fitting and prediction; "
    "missingness simulation is excluded.",
    ha="center",
)
runtime_fig.tight_layout(rect=(0, 0.1, 1, 0.9))
plt.show()
