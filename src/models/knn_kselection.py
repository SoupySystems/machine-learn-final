from math import ceil
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TARGET = "Churn"
FEATURE_COLUMNS = [
    "Payment Delay",
    "Support Calls",
    "Total Spend",
    # "Last Interaction",
    # "Last Payment Date",
    # "Gender",
    # "Contract Length"
]


def main() -> None:
    train_df = pd.read_csv(PROJECT_ROOT / "data/processed/train_clean.csv")
    required_columns = FEATURE_COLUMNS + [TARGET]
    missing_columns = [column for column in required_columns if column not in train_df]
    if missing_columns:
        raise ValueError(f"Training data is missing required columns: {missing_columns}")
    if train_df[TARGET].isna().any():
        raise ValueError(f"Training data contains missing values in {TARGET!r}.")
    if train_df[TARGET].value_counts().min() < 2:
        raise ValueError("Each target class needs at least two rows for a train/test split.")

    X = train_df[FEATURE_COLUMNS]
    y = train_df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    if y_train.value_counts().min() < cv.n_splits:
        raise ValueError("Each target class needs at least five training rows for 5-fold CV.")

    max_k = min(30, len(X_train) - ceil(len(X_train) / cv.n_splits))
    # binary_cols = ['Gender']
    # ordinal_cols = ['Contract Length']
    # satisfaction_order = [['Monthly', 'Quarterly', 'Annual']] # Must be a list of lists
    # preprocessor = ColumnTransformer(
    #     transformers=[
    #         ('bin', OneHotEncoder(drop='if_binary'), binary_cols),
    #         ('ord', OrdinalEncoder(categories=satisfaction_order), ordinal_cols)
    #     ],
    #     remainder='passthrough' # Keeps any existing numerical columns untouched
    # )
    pipeline = Pipeline(
        [
            # ('preprocessor', preprocessor),
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier(algorithm="kd_tree", n_jobs=-1)),
        ]
    )
    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid={"knn__n_neighbors": range(1, max_k + 1)},
        cv=cv,
        scoring="accuracy",
        n_jobs=1,
    )
    grid_search.fit(X_train, y_train)

    print(f"Best k-value: {grid_search.best_params_['knn__n_neighbors']}")
    print(f"Best cross-validation accuracy: {grid_search.best_score_:.4f}")
    print(f"Test set accuracy: {grid_search.score(X_test, y_test):.4f}")


if __name__ == "__main__":
    main()
