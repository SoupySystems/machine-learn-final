from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def evaluate_model(y_val, y_pred, model_name="Model"):
    cm = confusion_matrix(y_val, y_pred)
    tn, fp, fn, tp = cm.ravel()

    #kept throwing warnings so I added this zero division.
    accuracy = accuracy_score(y_val, y_pred)
    precision = precision_score(y_val, y_pred, zero_division=0)
    recall = recall_score(y_val, y_pred, zero_division=0)
    specificity = tn / (tn + fp)
    f1 = f1_score(y_val, y_pred, zero_division=0)

    print(f"\n--- {model_name} ---")
    print("Confusion Matrix:")
    print(cm)
    print(f"Accuracy:    {accuracy:.4f}")
    print(f"Precision:   {precision:.4f}")
    print(f"Recall:      {recall:.4f}")
    print(f"Specificity: {specificity:.4f}")
    print(f"F1 Score:    {f1:.4f}")

    return cm, accuracy, precision, recall, specificity, f1