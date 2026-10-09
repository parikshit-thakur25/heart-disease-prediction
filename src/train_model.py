import joblib
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report
)

from data_preprocessing import prepare_data, get_preprocessor

def get_candidate_models():
    """
    Returns a dictionary of candidate classification algorithms for evaluation.
    """
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=7, random_state=42),
        "Support Vector Machine": SVC(probability=True, random_state=42),
        "Gaussian Naive Bayes": GaussianNB()
    }

def evaluate_models_cross_validation(X_train, y_train, preprocessor):
    """
    Evaluates candidate models using 5-Fold Stratified Cross-Validation on training set only.
    """
    models = get_candidate_models()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    cv_results = []
    
    for name, model in models.items():
        # Complete end-to-end pipeline: Preprocessor + Model Classifier
        full_pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', model)
        ])
        
        scoring = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
        scores = cross_validate(full_pipeline, X_train, y_train, cv=skf, scoring=scoring)
        
        cv_results.append({
            "Model": name,
            "CV Accuracy": np.mean(scores['test_accuracy']),
            "CV Precision": np.mean(scores['test_precision']),
            "CV Recall": np.mean(scores['test_recall']),
            "CV F1-Score": np.mean(scores['test_f1']),
            "CV ROC-AUC": np.mean(scores['test_roc_auc'])
        })
        
    return pd.DataFrame(cv_results)

def train_and_select_best_model(save_path="models/best_model.joblib"):
    """
    Trains candidate models, selects the best model based on CV F1-score/ROC-AUC,
    evaluates it on held-out test data, and saves the trained full pipeline artifact.
    """
    print("Loading and preparing stratified dataset splits...")
    X_train, X_test, y_train, y_test = prepare_data()
    preprocessor, _, _ = get_preprocessor()
    
    print("\nEvaluating 6 Candidate Models via 5-Fold Stratified Cross-Validation...")
    results_df = evaluate_models_cross_validation(X_train, y_train, preprocessor)
    print("\n--- CROSS-VALIDATION PERFORMANCE TABLE ---")
    print(results_df.to_string(index=False))
    
    # Select best model based on highest Cross-Validation F1-score
    best_model_name = results_df.sort_values(by="CV F1-Score", ascending=False).iloc[0]["Model"]
    print(f"\n---> Selected Best Candidate Model: {best_model_name}")
    
    best_classifier = get_candidate_models()[best_model_name]
    
    # Fit the complete pipeline (Preprocessor + Best Model) on full training dataset
    final_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', best_classifier)
    ])
    
    final_pipeline.fit(X_train, y_train)
    
    # Final Evaluation on Held-Out Test Set (Unseen Data)
    y_pred = final_pipeline.predict(X_test)
    y_proba = final_pipeline.predict_proba(X_test)[:, 1] if hasattr(final_pipeline, "predict_proba") else None
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba) if y_proba is not None else 0.0
    cm = confusion_matrix(y_test, y_pred)
    
    print("\n==================================================")
    print(f"   FINAL HELD-OUT TEST SET EVALUATION ({best_model_name.upper()})")
    print("==================================================")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f} (Sensitivity)")
    print(f"F1-Score:  {f1:.4f}")
    print(f"ROC-AUC:   {auc:.4f}")
    print("\nConfusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["No Disease (0)", "Heart Disease (1)"]))
    
    # Save trained pipeline artifact
    joblib.dump(final_pipeline, save_path)
    print(f"\nSuccessfully serialized and saved final model pipeline artifact to: {save_path}")
    
    return final_pipeline, results_df

if __name__ == "__main__":
    train_and_select_best_model()
