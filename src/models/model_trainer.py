import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, f1_score
import joblib
import os

def train_models(X_train, y_train, X_test, y_test, models_dir="src/models/saved"):
    """
    Train multiple models and return the best one based on F1-score.
    """
    if not os.path.exists(models_dir):
        os.makedirs(models_dir)

    models = {
        "Logistic Regression": LogisticRegression(random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    }

    best_model = None
    best_f1 = 0
    results = {}

    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        results[name] = {"Accuracy": acc, "F1-Score": f1}
        print(f"{name} - Accuracy: {acc:.4f}, F1-Score: {f1:.4f}")

        # Save each model
        model_path = os.path.join(models_dir, f"{name.lower().replace(' ', '_')}.joblib")
        joblib.dump(model, model_path)

        if f1 > best_f1:
            best_f1 = f1
            best_model = model
            best_model_name = name

    print(f"\nBest Model: {best_model_name} with F1-Score: {best_f1:.4f}")
    
    # Save the best model explicitly as best_model.joblib
    joblib.dump(best_model, os.path.join(models_dir, "best_model.joblib"))
    
    return results, best_model_name

if __name__ == "__main__":
    from src.preprocessing.preprocessing import preprocess_data, get_train_test_split
    from src.utils.data_loader import load_raw_data
    
    df = load_raw_data()
    processed_df = preprocess_data(df)
    X_train, X_test, y_train, y_test = get_train_test_split(processed_df)
    
    results, best_name = train_models(X_train, y_train, X_test, y_test)
    print("\nTraining Summary:")
    print(pd.DataFrame(results).T)
