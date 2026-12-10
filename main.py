
from src.data.load_data import load_dataset
from src.data.preprocess import clean_dataset
from src.data.split_data import split_data
from src.visualization.eda import plot_eda
from src.models.train_model import plot_roc_curve, plot_roc_line
from src.models.knn_model import train_knn_model
from src.models.dumb_model import train_dumb_model
from src.models.decisionTree_model import train_decision_tree_model

from src.models.evaluate_model import evaluate_model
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
    print(f"Dumb Model AUC: {auc_dumb:.3f}")
    print(f"k-NN Model AUC: {auc_knn:.3f}")
    print(f"Decision Tree Model AUC: {auc_decision_tree:.3f}")

    print("Done.")


if __name__ == "__main__":
    main()
