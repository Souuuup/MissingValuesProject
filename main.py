from pyampute.ampute import MultivariateAmputation #import missing data simulation library
from sklearn.datasets import load_breast_cancer #import data
#import libraries for data manipulation and visualization
import numpy as np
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
from sklearn.metrics import accuracy_score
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
target_columns = (0, 1, 2)
missing_rates = (0.05, 0.10, 0.20, 0.30, 0.50)
plot_rates = (0, *missing_rates)
mechanisms = ("MCAR", "MAR", "MNAR")
imputer_factories = {
    "Mean": lambda: SimpleImputer(strategy="mean"),
    "Median": lambda: SimpleImputer(strategy="median"),
    "KNN": lambda: KNNImputer(n_neighbors=5),
    "Random forest": lambda: IterativeImputer(
        estimator=RandomForestRegressor(
            n_estimators=50, random_state=42, n_jobs=-1
        ),
        max_iter=10,
        random_state=42,
    ),
}
accuracy_results = {
    mechanism: {name: [] for name in imputer_factories}
    for mechanism in mechanisms
}
runtime_results = {
    mechanism: {name: [] for name in imputer_factories}
    for mechanism in mechanisms
}
x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

baseline_accuracies = {}
baseline_runtimes = {}
for imputer_name, make_imputer in imputer_factories.items():
    baseline_model = make_pipeline(
        StandardScaler(),
        make_imputer(),
        LogisticRegression(random_state=42),
    )
    start_time = time.perf_counter()
    baseline_model.fit(x_train, y_train)
    baseline_predictions = baseline_model.predict(x_test)
    baseline_runtime = time.perf_counter() - start_time
    baseline_accuracy = accuracy_score(y_test, baseline_predictions)
    baseline_accuracies[imputer_name] = baseline_accuracy
    baseline_runtimes[imputer_name] = baseline_runtime
    print(
        f"Baseline (0% missing) | {imputer_name} | "
        f"accuracy: {baseline_accuracy:.2f} | runtime: {baseline_runtime:.4f}s"
    )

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
        actual_missing_rate = np.isnan(
            np.concatenate(
                (
                    x_train_missing[:, target_columns],
                    x_test_missing[:, target_columns],
                )
            )
        ).mean()

        for imputer_name, make_imputer in imputer_factories.items():
            model = make_pipeline(
                StandardScaler(),
                make_imputer(),
                LogisticRegression(random_state=42),
            )
            start_time = time.perf_counter()
            model.fit(x_train_missing, y_train)
            y_pred = model.predict(x_test_missing)
            runtime = time.perf_counter() - start_time
            accuracy = accuracy_score(y_test, y_pred)
            accuracy_results[mechanism][imputer_name].append(accuracy)
            runtime_results[mechanism][imputer_name].append(runtime)

            print(
                f"{mechanism} | {imputer_name} | requested: {missing_rate:.0%} | "
                f"actual: {actual_missing_rate:.1%} across selected features | "
                f"accuracy: {accuracy:.2f} | runtime: {runtime:.4f}s"
            )

for mechanism in mechanisms:
    for imputer_name in imputer_factories:
        accuracy_results[mechanism][imputer_name].insert(
            0, baseline_accuracies[imputer_name]
        )
        runtime_results[mechanism][imputer_name].insert(
            0, baseline_runtimes[imputer_name]
        )

fig, axes = plt.subplots(1, len(mechanisms), figsize=(16, 5), sharey=True)
positions = np.arange(len(plot_rates))
bar_width = 0.8 / len(imputer_factories)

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
plt.ylim(0.9, 1.0)
plt.show()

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
