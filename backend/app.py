import json
import os
import sys
import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

# Ensure src/ is importable when unpickling custom transformers in best_model.joblib
SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '../src'))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

app = Flask(__name__, static_folder='../frontend', template_folder='../frontend')
CORS(app)

MODEL_PATH = os.path.join(os.path.dirname(__file__), '../models/best_model.joblib')
METADATA_PATH = os.path.join(os.path.dirname(__file__), '../models/model_metadata.json')

pipeline = None
model_metadata = None


def get_model_pipeline():
    global pipeline
    if pipeline is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model artifact not found at {MODEL_PATH}. Train model first.")
        pipeline = joblib.load(MODEL_PATH)
    return pipeline


def get_model_metadata():
    global model_metadata
    if model_metadata is None and os.path.exists(METADATA_PATH):
        with open(METADATA_PATH, 'r') as f:
            model_metadata = json.load(f)
    return model_metadata or {}


FEATURE_RANGES = {
    'Age': (1, 120),
    'RestingBP': (50, 250),
    'Cholesterol': (0, 700),
    'MaxHR': (40, 230),
    'Oldpeak': (-3.0, 10.0),
    'FastingBS': (0, 1),
    'Sex': ['M', 'F'],
    'ChestPainType': ['TA', 'ATA', 'NAP', 'ASY'],
    'RestingECG': ['Normal', 'ST', 'LVH'],
    'ExerciseAngina': ['Y', 'N'],
    'ST_Slope': ['Up', 'Flat', 'Down']
}

FEATURE_LABELS = {
    'Age': 'Age',
    'Sex': 'Biological Sex',
    'ChestPainType': 'Chest Pain Type',
    'RestingBP': 'Resting BP',
    'Cholesterol': 'Cholesterol',
    'FastingBS': 'Fasting Blood Sugar',
    'RestingECG': 'Resting ECG',
    'MaxHR': 'Max Heart Rate',
    'ExerciseAngina': 'Exercise Angina',
    'Oldpeak': 'ST Depression (Oldpeak)',
    'ST_Slope': 'ST Segment Slope',
}


def validate_input(data):
    """
    Validates payload dictionary against expected types, ranges, and categorical values.
    """
    errors = []
    for feat in FEATURE_RANGES:
        if feat not in data or str(data[feat]).strip() == '':
            errors.append(f"Missing required field: '{feat}'")
            continue

        val = data[feat]
        if feat in ['Age', 'RestingBP', 'Cholesterol', 'MaxHR', 'Oldpeak', 'FastingBS']:
            try:
                num_val = float(val)
                min_v, max_v = FEATURE_RANGES[feat]
                if not (min_v <= num_val <= max_v):
                    errors.append(f"Field '{feat}' must be between {min_v} and {max_v}. Got: {num_val}")
            except (ValueError, TypeError):
                errors.append(f"Field '{feat}' must be a valid number. Got: '{val}'")
        else:
            allowed = FEATURE_RANGES[feat]
            if str(val).strip() not in allowed:
                errors.append(f"Field '{feat}' must be one of {allowed}. Got: '{val}'")

    return errors


def compute_risk_factors(model, input_df, base_prob, baselines):
    """
    Computes fast, vectorized per-patient feature contributions by comparing
    the patient's risk probability against single-feature population baselines.
    """
    if not baselines:
        return []

    features = list(input_df.columns)
    perturbed_rows = []
    for feat in features:
        row = input_df.iloc[0].to_dict()
        if feat in baselines:
            row[feat] = baselines[feat]
        perturbed_rows.append(row)

    perturbed_df = pd.DataFrame(perturbed_rows)
    perturbed_probs = model.predict_proba(perturbed_df)[:, 1]

    factors = []
    for feat, p_prob in zip(features, perturbed_probs):
        impact_pct = round(float((base_prob - p_prob) * 100.0), 1)
        raw_val = input_df.iloc[0][feat]
        display_val = "N/A (0)" if pd.isna(raw_val) else str(raw_val)
        factors.append({
            "feature": feat,
            "label": FEATURE_LABELS.get(feat, feat),
            "value": display_val,
            "impact": impact_pct,
            "direction": "increases_risk" if impact_pct >= 0 else "reduces_risk",
        })

    factors.sort(key=lambda item: abs(item["impact"]), reverse=True)
    return factors[:6]


@app.route('/')
def index():
    return send_from_directory('../frontend', 'index.html')


@app.route('/<path:path>')
def static_files(path):
    return send_from_directory('../frontend', path)


@app.route('/api/health', methods=['GET'])
def health():
    try:
        get_model_pipeline()
        meta = get_model_metadata()
        return jsonify({
            "status": "healthy",
            "model_loaded": True,
            "selected_model": meta.get("selected_model", "ML Pipeline"),
            "message": "Heart Disease Prediction API is operational."
        }), 200
    except Exception as e:
        return jsonify({
            "status": "unhealthy",
            "model_loaded": False,
            "error": str(e)
        }), 500


@app.route('/api/model-info', methods=['GET'])
def model_info():
    meta = get_model_metadata()
    if not meta:
        return jsonify({"status": "unavailable", "message": "Model metadata not found."}), 404
    return jsonify({
        "status": "success",
        "selected_model": meta.get("selected_model"),
        "calibrated": meta.get("calibrated", False),
        "test_metrics": meta.get("test_metrics", {}),
        "cv_leaderboard": meta.get("cv_leaderboard", []),
    }), 200


@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json(force=True)
        if not data:
            return jsonify({"status": "error", "message": "Invalid or missing JSON payload."}), 400

        validation_errors = validate_input(data)
        if validation_errors:
            return jsonify({
                "status": "error",
                "message": "Validation failed.",
                "errors": validation_errors
            }), 422

        model = get_model_pipeline()
        meta = get_model_metadata()

        input_df = pd.DataFrame([{
            'Age': int(float(data['Age'])),
            'Sex': str(data['Sex']).strip(),
            'ChestPainType': str(data['ChestPainType']).strip(),
            'RestingBP': float(data['RestingBP']) if float(data['RestingBP']) > 0 else np.nan,
            'Cholesterol': float(data['Cholesterol']) if float(data['Cholesterol']) > 0 else np.nan,
            'FastingBS': int(float(data['FastingBS'])),
            'RestingECG': str(data['RestingECG']).strip(),
            'MaxHR': float(data['MaxHR']),
            'ExerciseAngina': str(data['ExerciseAngina']).strip(),
            'Oldpeak': float(data['Oldpeak']),
            'ST_Slope': str(data['ST_Slope']).strip()
        }])

        pred_class = int(model.predict(input_df)[0])
        probabilities = model.predict_proba(input_df)[0]
        prob_heart_disease = float(probabilities[1])

        label = "Heart Disease Present" if pred_class == 1 else "No Heart Disease Detected"
        risk_level = (
            "High Risk" if prob_heart_disease >= 0.7
            else ("Moderate Risk" if prob_heart_disease >= 0.4 else "Low Risk")
        )

        risk_factors = compute_risk_factors(
            model, input_df, prob_heart_disease, meta.get("feature_baselines", {})
        )

        return jsonify({
            "status": "success",
            "prediction": pred_class,
            "label": label,
            "risk_level": risk_level,
            "probability": round(prob_heart_disease, 4),
            "confidence_percentage": f"{round(prob_heart_disease * 100, 1)}%",
            "model_used": meta.get("selected_model", "ML Pipeline"),
            "risk_factors": risk_factors,
            "medical_disclaimer": "This prediction is generated by a machine learning model for educational purposes only and does NOT constitute clinical medical advice."
        }), 200

    except Exception as e:
        return jsonify({
            "status": "error",
            "message": "An internal error occurred during prediction inference.",
            "details": str(e)
        }), 500


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=True)
