from pyampute.ampute import MultivariateAmputation #import missing data simulation library
from sklearn.datasets import load_breast_cancer #import data
#import libraries for data manipulation and visualization
import numpy as np
import matplotlib.pyplot as plt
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
    target_column: int = 0,
    random_state: int = 42,
) -> np.ndarray:
    #Use pyampute to mask one feature under MCAR, MAR, or MNAR.
    mechanism = mechanism.upper()
    if mechanism not in {"MCAR", "MAR", "MNAR"}:
        raise ValueError("mechanism must be 'MCAR', 'MAR', or 'MNAR'.")
    if not 0 <= missing_rate < 1: #missing rate must be between 0 and 1
        raise ValueError("missing_rate must be at least 0 and less than 1.")

    pattern = {
        "incomplete_vars": [target_column],
        "mechanism": mechanism,
    }
    if mechanism == "MNAR":
        pattern["weights"] = {target_column: 1}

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

# Define the target column and missing rates to test
target_column = 0
missing_rates = (0.05, 0.10, 0.20, 0.30, 0.50)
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
x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Compare imputation methods for each missing rate and mechanism.
for missing_rate in missing_rates:
    for mechanism in mechanisms:
        x_train_missing = simulate_missingness(
            x_train,
            mechanism,
            missing_rate=missing_rate,
            target_column=target_column,
            random_state=42,
        )
        x_test_missing = simulate_missingness(
            x_test,
            mechanism,
            missing_rate=missing_rate,
            target_column=target_column,
            random_state=43,
        )
        actual_missing_rate = np.isnan(
            np.concatenate(
                (x_train_missing[:, target_column], x_test_missing[:, target_column])
            )
        ).mean()

        for imputer_name, make_imputer in imputer_factories.items():
            model = make_pipeline(
                StandardScaler(),
                make_imputer(),
                LogisticRegression(random_state=42),
            )
            model.fit(x_train_missing, y_train)
            y_pred = model.predict(x_test_missing)
            accuracy = accuracy_score(y_test, y_pred)
            accuracy_results[mechanism][imputer_name].append(accuracy)

            print(
                f"{mechanism} | {imputer_name} | requested: {missing_rate:.0%} | "
                f"actual: {actual_missing_rate:.1%} | accuracy: {accuracy:.2f}"
            )

fig, axes = plt.subplots(1, len(mechanisms), figsize=(16, 5), sharey=True)
positions = np.arange(len(missing_rates))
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
    ax.set_xticks(positions, [f"{rate:.0%}" for rate in missing_rates])
    ax.grid(axis="y", alpha=0.3)
    ax.legend(title="Imputer")

axes[0].set_ylabel("Accuracy")
fig.suptitle("Classification accuracy by imputation method")
fig.tight_layout()
plt.show()
