
from src.data.load_data import load_dataset
from src.data.preprocess import clean_dataset
from src.data.split_data import split_data
from src.visualization.eda import plot_eda
from src.models.train_model import plot_roc_curve, plot_roc_line
from src.models.knn_model import train_knn_model
from src.models.dumb_model import train_dumb_model
from src.models.decisionTree_model import train_decision_tree_model
# from src.visualization.performance import (
#     plot_confusion_matrices,
#     plot_performance_comparison,
# )
from src.models.evaluate_model import evaluate_model
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns


def main() -> None:
    raw_df = load_dataset("data/raw/train.csv")

    # Print shape of the raw dataset
    print(f"Raw dataset shape: {raw_df.shape}")

    clean_df = clean_dataset(raw_df)


    print(f"Cleaned dataset shape: {clean_df.shape}")

    plot_eda(clean_df)

    X_train, X_test, y_train, y_test = split_data(clean_df)

    print("---Training models...")
    dumb_model = train_dumb_model(X_train, y_train)
    knn_model = train_knn_model(X_train, y_train)
    decision_tree_model = train_decision_tree_model(X_train, y_train)
    

    print("---Evaluating on validation set...")
    y_test_pred_knn = knn_model.predict(X_test)
    y_test_pred_dumb = dumb_model.predict(X_test)
    y_test_pred_decision_tree = decision_tree_model.predict(X_test)

    test_prob_knn = knn_model.predict_proba(X_test)[:, 1]
    test_prob_dumb = dumb_model.predict_proba(X_test)[:, 1]
    test_prob_decision_tree = decision_tree_model.predict_proba(X_test)[:, 1]

    evaluate_model(y_test, y_test_pred_dumb, "Dumb Model")
    evaluate_model(y_test, y_test_pred_knn, "k-NN Model")
    evaluate_model(y_test, y_test_pred_decision_tree, "Decision Tree Model")

    plot_roc_curve()
    auc_dumb = plot_roc_line(y_test, test_prob_dumb, "Never Fraud")
    auc_knn = plot_roc_line(y_test, test_prob_knn, "3-NN")
    auc_decision_tree = plot_roc_line(y_test, test_prob_decision_tree, "Decision Tree")
    plt.legend()
    plt.tight_layout()
    plt.show()

    best_model = knn_model if auc_knn >= auc_dumb else dumb_model
    best_label = "3-NN" if best_model is knn_model else "Never Fraud"

    print(f"---Testing best model ({best_label})...")
    y_test_pred = best_model.predict(X_test)
    test_prob = best_model.predict_proba(X_test)[:, 1]
    plot_roc_curve(y_test, test_prob, f"Test {best_label}")

    cm = confusion_matrix(y_test, y_test_pred)
    plt.figure()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Best Model Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.show()

    print("Done.")


if __name__ == "__main__":
    main()
