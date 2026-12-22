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
    'Age': (18, 120),
    'RestingBP': (60, 250),
    'Cholesterol': (80, 600),
    'MaxHR': (50, 220),
    'Oldpeak': (0.0, 10.0),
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

VALUE_DISPLAY_MAPS = {
    'Sex': {'M': 'Male', 'F': 'Female'},
    'FastingBS': {0: '≤ 120 mg/dl', 1: '> 120 mg/dl', '0': '≤ 120 mg/dl', '1': '> 120 mg/dl'},
    'ChestPainType': {
        'ASY': 'Asymptomatic',
        'NAP': 'Non-Anginal',
        'ATA': 'Atypical Angina',
        'TA': 'Typical Angina',
    },
    'RestingECG': {
        'Normal': 'Normal',
        'ST': 'ST-T Abnormality',
        'LVH': 'LV Hypertrophy',
    },
    'ExerciseAngina': {'Y': 'Yes', 'N': 'No'},
    'ST_Slope': {'Up': 'Upsloping', 'Flat': 'Flat', 'Down': 'Downsloping'},
}


def format_feature_value(feat, raw_val):
    """Formats a raw biomarker value into a clean, human-readable string."""
    if pd.isna(raw_val):
        return "N/A"
    if feat in VALUE_DISPLAY_MAPS:
        return VALUE_DISPLAY_MAPS[feat].get(raw_val, str(raw_val))
    if feat == 'Age':
        return f"{int(round(float(raw_val)))} yrs"
    if feat == 'RestingBP':
        return f"{int(round(float(raw_val)))} mmHg"
    if feat == 'Cholesterol':
        return f"{int(round(float(raw_val)))} mg/dl"
    if feat == 'MaxHR':
        return f"{int(round(float(raw_val)))} bpm"
    if feat == 'Oldpeak':
        return f"{round(float(raw_val), 1)} mm"
    return str(raw_val)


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
                    errors.append(f"{FEATURE_LABELS.get(feat, feat)} must be between {min_v} and {max_v}.")
            except (ValueError, TypeError):
                errors.append(f"{FEATURE_LABELS.get(feat, feat)} must be a valid number.")
        else:
            allowed = FEATURE_RANGES[feat]
            if str(val).strip() not in allowed:
                errors.append(f"{FEATURE_LABELS.get(feat, feat)} must be one of {allowed}.")

    return errors


def compute_risk_factors(model, input_df, base_prob, baselines):
    """
    Computes deterministic Shapley-style additive feature attributions across all 11
    parent clinical features relative to the population baseline, guaranteeing that
    positive/negative contributions sum to (patient_prob - baseline_prob) and avoid
    single-feature saturation artifacts.
    """
    if not baselines:
        return [], None

    features = list(input_df.columns)
    patient_row = input_df.iloc[0].to_dict()
    baseline_row = {f: baselines.get(f, patient_row[f]) for f in features}

    # Build antithetic permutation coalitions for fast, deterministic Shapley estimation
    rng = np.random.default_rng(42)
    n_perms = 20
    n_feats = len(features)

    coalitions = [baseline_row.copy()]
    step_records = []  # (perm_idx, feat, prev_row_idx, curr_row_idx)

    for _ in range(n_perms):
        perm = rng.permutation(n_feats)
        for seq in (perm, perm[::-1]):
            curr = baseline_row.copy()
            prev_idx = 0
            for idx in seq:
                feat = features[idx]
                curr = curr.copy()
                curr[feat] = patient_row[feat]
                curr_idx = len(coalitions)
                coalitions.append(curr)
                step_records.append((feat, prev_idx, curr_idx))
                prev_idx = curr_idx

    probs = model.predict_proba(pd.DataFrame(coalitions))[:, 1]
    baseline_prob = float(probs[0])

    shap_sums = {f: 0.0 for f in features}
    shap_counts = {f: 0 for f in features}
    for feat, prev_idx, curr_idx in step_records:
        shap_sums[feat] += float(probs[curr_idx] - probs[prev_idx])
        shap_counts[feat] += 1

    factors = []
    for feat in features:
        phi = shap_sums[feat] / max(shap_counts[feat], 1)
        impact_pct = round(phi * 100.0, 1)
        factors.append({
            "feature": feat,
            "label": FEATURE_LABELS.get(feat, feat),
            "value": format_feature_value(feat, patient_row[feat]),
            "impact": impact_pct,
            "direction": "increases_risk" if impact_pct >= 0 else "reduces_risk",
        })

    factors.sort(key=lambda item: abs(item["impact"]), reverse=True)
    return factors[:5], round(baseline_prob * 100.0, 1)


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
            'RestingBP': float(data['RestingBP']),
            'Cholesterol': float(data['Cholesterol']),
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
            else ("Moderate Risk" if prob_heart_disease >= 0.3 else "Low Risk")
        )

        risk_factors, baseline_pct = compute_risk_factors(
            model, input_df, prob_heart_disease, meta.get("feature_baselines", {})
        )

        return jsonify({
            "status": "success",
            "prediction": pred_class,
            "label": label,
            "risk_level": risk_level,
            "probability": round(prob_heart_disease, 4),
            "confidence_percentage": f"{round(prob_heart_disease * 100, 1)}%",
            "baseline_percentage": baseline_pct,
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
