import numpy as np
import pandas as pd
import joblib
import os
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report
# import shap

def load_processed_data(data_dir):
    X_train = np.load(os.path.join(data_dir, 'X_train.npy'))
    X_test = np.load(os.path.join(data_dir, 'X_test.npy'))
    y_train = np.load(os.path.join(data_dir, 'y_train.npy'))
    y_test = np.load(os.path.join(data_dir, 'y_test.npy'))
    return X_train, X_test, y_train, y_test

def train_models(X_train, y_train):
    models = {
        'LogisticRegression': LogisticRegression(max_iter=1000),
        'RandomForest': RandomForestClassifier(n_estimators=100, random_state=42),
        'GradientBoosting': GradientBoostingClassifier(random_state=42)
    }
    
    trained_models = {}
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        trained_models[name] = model
        
    return trained_models

def evaluate_models(models, X_test, y_test):
    results = {}
    for name, model in models.items():
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)
        
        results[name] = {'Accuracy': acc, 'F1': f1, 'AUC': auc}
        print(f"\n{name} Performance:")
        print(f"Accuracy: {acc:.4f}")
        print(f"F1 Score: {f1:.4f}")
        print(f"AUC-ROC: {auc:.4f}")
        
    return results

def save_best_model(models, results, output_dir):
    best_model_name = max(results, key=lambda x: results[x]['AUC'])
    best_model = models[best_model_name]
    print(f"\nBest Model: {best_model_name}")
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    joblib.dump(best_model, os.path.join(output_dir, 'best_model.joblib'))
    
    # Save SHAP explainer for the best model (if tree-based)
    # if best_model_name in ['RandomForest', 'GradientBoosting']:
    #     explainer = shap.TreeExplainer(best_model)
    #     joblib.dump(explainer, os.path.join(output_dir, 'shap_explainer.joblib'))
    #     print("SHAP explainer saved.")

if __name__ == "__main__":
    data_dir = 'd:/xtreme/data/processed'
    output_dir = 'd:/xtreme/models'
    
    X_train, X_test, y_train, y_test = load_processed_data(data_dir)
    trained_models = train_models(X_train, y_train)
    results = evaluate_models(trained_models, X_test, y_test)
    save_best_model(trained_models, results, output_dir)
