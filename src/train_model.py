import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from data_preprocessing import ClinicalFeatureEngineer, get_preprocessor, prepare_data


def build_base_pipeline(classifier):
    preprocessor, _, _ = get_preprocessor()
    return Pipeline(steps=[
        ('features', ClinicalFeatureEngineer()),
        ('preprocessor', preprocessor),
        ('classifier', classifier),
    ])


def get_candidate_configs():
    """
    Returns candidate models and hyperparameter grids for 5-fold Stratified GridSearchCV.
    """
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=2000, random_state=42),
            {"classifier__C": [0.1, 0.5, 1.0, 2.0, 5.0]}
        ),
        "Support Vector Machine": (
            SVC(probability=True, random_state=42),
            {
                "classifier__C": [0.5, 1.0, 2.0, 5.0],
                "classifier__gamma": ["scale", "auto", 0.05, 0.1],
                "classifier__kernel": ["rbf"],
            }
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=42),
            {
                "classifier__n_estimators": [150, 250],
                "classifier__max_depth": [6, 8, 12],
                "classifier__min_samples_leaf": [1, 2, 4],
            }
        ),
        "Extra Trees": (
            ExtraTreesClassifier(random_state=42),
            {
                "classifier__n_estimators": [150, 250],
                "classifier__max_depth": [8, 12, None],
                "classifier__min_samples_leaf": [1, 2],
            }
        ),
        "HistGradientBoosting": (
            HistGradientBoostingClassifier(random_state=42),
            {
                "classifier__learning_rate": [0.03, 0.05, 0.1],
                "classifier__max_depth": [3, 5, 7],
                "classifier__max_iter": [150, 250],
            }
        ),
        "K-Nearest Neighbors": (
            KNeighborsClassifier(),
            {"classifier__n_neighbors": [5, 9, 13], "classifier__weights": ["uniform", "distance"]}
        ),
        "Gaussian Naive Bayes": (
            GaussianNB(),
            {}
        ),
    }


def compute_feature_baselines(X_train):
    """
    Computes population baseline values (median for numeric, mode for categorical)
    used for fast perturbation-based per-patient explainability at inference time.
    """
    baselines = {}
    for col in X_train.columns:
        if pd.api.types.is_numeric_dtype(X_train[col]):
            baselines[col] = float(X_train[col].median())
        else:
            baselines[col] = str(X_train[col].mode().iloc[0])
    return baselines


def train_and_select_best_model(
    save_path="models/best_model.joblib",
    metadata_path="models/model_metadata.json",
):
    print("Loading and preparing stratified dataset splits...")
    X_train, X_test, y_train, y_test = prepare_data()

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    configs = get_candidate_configs()
    cv_results = []
    tuned_estimators = {}

    print("\nTuning & Evaluating 7 Candidate Models via 5-Fold Stratified CV...")
    for name, (clf, param_grid) in configs.items():
        pipe = build_base_pipeline(clf)
        if param_grid:
            search = GridSearchCV(
                pipe,
                param_grid=param_grid,
                cv=skf,
                scoring="roc_auc",
                n_jobs=-1,
            )
            search.fit(X_train, y_train)
            best_pipe = search.best_estimator_
            best_params = search.best_params_
        else:
            best_pipe = pipe.fit(X_train, y_train)
            best_params = {}

        scores = cross_validate(
            best_pipe,
            X_train,
            y_train,
            cv=skf,
            scoring=["accuracy", "precision", "recall", "f1", "roc_auc"],
            n_jobs=-1,
        )
        cv_row = {
            "Model": name,
            "CV Accuracy": round(float(np.mean(scores["test_accuracy"])), 4),
            "CV Precision": round(float(np.mean(scores["test_precision"])), 4),
            "CV Recall": round(float(np.mean(scores["test_recall"])), 4),
            "CV F1-Score": round(float(np.mean(scores["test_f1"])), 4),
            "CV ROC-AUC": round(float(np.mean(scores["test_roc_auc"])), 4),
        }
        cv_results.append(cv_row)
        tuned_estimators[name] = (best_pipe, best_params)

    results_df = pd.DataFrame(cv_results).sort_values(by="CV ROC-AUC", ascending=False)
    print("\n--- TUNED CROSS-VALIDATION PERFORMANCE TABLE ---")
    print(results_df.to_string(index=False))

    best_model_name = results_df.iloc[0]["Model"]
    best_base_pipe, best_params = tuned_estimators[best_model_name]
    print(f"\n---> Selected Best Model: {best_model_name} | Params: {best_params}")

    # Wrap in CalibratedClassifierCV for reliable clinical risk probabilities
    calibrated_pipeline = CalibratedClassifierCV(
        estimator=best_base_pipe,
        method="sigmoid",
        cv=skf,
    )
    calibrated_pipeline.fit(X_train, y_train)

    # Final Evaluation on Held-Out Test Set
    y_pred = calibrated_pipeline.predict(X_test)
    y_proba = calibrated_pipeline.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
    brier = brier_score_loss(y_test, y_proba)
    cm = confusion_matrix(y_test, y_pred)

    print("\n==================================================")
    print(f"   HELD-OUT TEST SET ({best_model_name.upper()} + CALIBRATION)")
    print("==================================================")
    print(f"Accuracy:    {acc:.4f}")
    print(f"Precision:   {prec:.4f}")
    print(f"Recall:      {rec:.4f}")
    print(f"F1-Score:    {f1:.4f}")
    print(f"ROC-AUC:     {auc:.4f}")
    print(f"Brier Score: {brier:.4f}")
    print("\nConfusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["No Disease (0)", "Heart Disease (1)"]))

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    joblib.dump(calibrated_pipeline, save_path)
    print(f"\nSaved calibrated pipeline to: {save_path}")

    metadata = {
        "selected_model": best_model_name,
        "calibrated": True,
        "best_params": best_params,
        "cv_leaderboard": results_df.to_dict(orient="records"),
        "test_metrics": {
            "accuracy": round(float(acc), 4),
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1_score": round(float(f1), 4),
            "roc_auc": round(float(auc), 4),
            "brier_score": round(float(brier), 4),
        },
        "feature_baselines": compute_feature_baselines(X_train),
    }
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved model metadata & baselines to: {metadata_path}")

    return calibrated_pipeline, results_df


if __name__ == "__main__":
    train_and_select_best_model()
