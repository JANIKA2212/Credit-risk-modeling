import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
import joblib
import os

def evaluate_best_model(X_test, y_test, model_path="src/models/saved/best_model.joblib", output_dir="src/evaluation/results"):
    """
    Evaluate the best model and save plots.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    model = joblib.load(model_path)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # 1. Classification Report
    report = classification_report(y_test, y_pred)
    with open(os.path.join(output_dir, "classification_report.txt"), "w") as f:
        f.write(report)
    print("Classification Report saved.")

    # 2. Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig(os.path.join(output_dir, "confusion_matrix.png"))
    plt.close()

    # 3. ROC Curve
    fpr, tpr, thresholds = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC)')
    plt.legend(loc="lower right")
    plt.savefig(os.path.join(output_dir, "roc_curve.png"))
    plt.close()

    # 4. Feature Importance (for tree-based models)
    if hasattr(model, 'feature_importances_'):
        feature_importances = pd.Series(model.feature_importances_, index=X_test.columns)
        feature_importances = feature_importances.sort_values(ascending=False)
        plt.figure(figsize=(10, 8))
        feature_importances.plot(kind='bar')
        plt.title('Feature Importance')
        plt.savefig(os.path.join(output_dir, "feature_importance.png"))
        plt.close()
        print("Feature Importance plot saved.")

if __name__ == "__main__":
    from src.preprocessing.preprocessing import preprocess_data, get_train_test_split
    from src.utils.data_loader import load_raw_data
    
    df = load_raw_data()
    processed_df = preprocess_data(df)
    X_train, X_test, y_train, y_test = get_train_test_split(processed_df)
    
    evaluate_best_model(X_test, y_test)
