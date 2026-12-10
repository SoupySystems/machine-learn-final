import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.tree import DecisionTreeClassifier

from sklearn import metrics
from sklearn.tree import DecisionTreeClassifier, plot_tree
import matplotlib.pyplot as plt


def train_decision_tree_model(X_train: pd.DataFrame, y_train: pd.Series) -> DecisionTreeClassifier:

    # 2. Define column groups and ordinal order
    # binary_cols = ['Gender', 'Customer Status']
    binary_cols = ['Gender']
    ordinal_cols = ['Subscription Type', 'Contract Length']
    satisfaction_order = [['Basic', 'Standard', 'Premium'],['Monthly', 'Quarterly', 'Annual']] # Must be a list of lists

    # 3. Build the preprocessor
    preprocessor = ColumnTransformer(
        transformers=[
            ('bin', OneHotEncoder(drop='if_binary'), binary_cols),
            ('ord', OrdinalEncoder(categories=satisfaction_order), ordinal_cols)
        ],
        remainder='passthrough' # Keeps any existing numerical columns untouched
    )

    # 4. Combine preprocessing and the Decision Tree into a Pipeline
    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', DecisionTreeClassifier( max_depth=8))
    ])

    # 5. Fit and predict just like a normal model
    features = X_train.columns

    model.fit(X_train[features], y_train)
    return model
