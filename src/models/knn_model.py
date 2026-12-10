import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer


def train_knn_model(X_train: pd.DataFrame, y_train: pd.Series) -> KNeighborsClassifier:
    """Train and return a 29-NN classifier."""
    FEATURE_COLUMNS = [
        "Payment Delay",
        "Support Calls",
        "Total Spend",
    ]
    X_train = X_train[FEATURE_COLUMNS]
    pipeline = Pipeline(
            [
                ("select", ColumnTransformer([
                    ("keep", "passthrough", FEATURE_COLUMNS)
                ], remainder="drop")),
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("knn", KNeighborsClassifier(n_neighbors=29)),
            ]
        )
    pipeline.fit(X_train, y_train)
    return pipeline
