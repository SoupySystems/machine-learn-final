"""Utility helpers for model training and evaluation."""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib.pyplot as plt


def plot_roc_curve():
    """Plot a ROC curve and return the AUC."""
    plt.figure()
    # plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")


def plot_roc_line(y_true, y_score, label: str):
    auc = roc_auc_score(y_true, y_score)
    fpr, tpr, _ = roc_curve(y_true, y_score)
    plt.plot(fpr, tpr, label=f"{label} (AUC={auc:.3f})")
    return auc



if __name__ == "__main__":
    from src.data.load_data import load_dataset
    from src.data.split_data import split_data

    from src.models.dumb_model import train_dumb_model
    from src.models.knn_model import train_knn_model
    from src.models.decisionTree_model import train_decision_tree_model


    data = load_dataset("data/processed/train_clean.csv")
    X_train, X_val, y_train, y_val = split_data(data)
    print("Train size:", X_train.shape)
    print("Validation/test size:", X_val.shape)

    dumb=train_dumb_model(X_train, y_train)
    knn=train_knn_model(X_train, y_train)
    decision_tree=train_decision_tree_model(X_train, y_train)

    # dumb_score = dumb.score(X_val, y_val)
    # knn_score = knn.score(X_val, y_val)
    # decision_tree_score = decision_tree.score(X_val, y_val)

    dumb_auc = plot_roc_curve(y_val, dumb.predict_proba(X_val)[:, 1], "Dumb Model")
    knn_auc = plot_roc_curve(y_val, knn.predict_proba(X_val)[:, 1], "KNN Model")
    decision_tree_auc = plot_roc_curve(y_val, decision_tree.predict_proba(X_val)[:, 1], "Decision Tree Model")
    print(f"Dumb Model AUC: {dumb_auc:.3f}")
    print(f"KNN Model AUC: {knn_auc:.3f}")
    print(f"Decision Tree Model AUC: {decision_tree_auc:.3f}")


