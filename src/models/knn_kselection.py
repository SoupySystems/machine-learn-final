from math import ceil
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder

from src.data.load_data import load_dataset 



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
    train_df = load_dataset("data/processed/train_clean.csv")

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

    max_k = 30
    print(f"Max k-value for KNN: {max_k} (based on training set size and cross-validation splits)")

    pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier(algorithm="kd_tree", n_jobs=-1)),
        ]
    )
    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid={"knn__n_neighbors": range(1, 31)},# makes sure the k-values are odd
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
