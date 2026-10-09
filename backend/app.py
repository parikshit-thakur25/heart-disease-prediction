import os
import joblib
import pandas as pd
import numpy as np
from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS

app = Flask(__name__, static_folder='../frontend', template_folder='../frontend')
CORS(app)

MODEL_PATH = os.path.join(os.path.dirname(__file__), '../models/best_model.joblib')

# Global cached model pipeline
pipeline = None

def get_model_pipeline():
    global pipeline
    if pipeline is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model artifact not found at {MODEL_PATH}. Train model first.")
        pipeline = joblib.load(MODEL_PATH)
    return pipeline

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

def validate_input(data):
    """
    Validates payload dictionary against expected types, ranges, and categorical values.
    """
    errors = []
    required_features = list(FEATURE_RANGES.keys())
    
    for feat in required_features:
        if feat not in data:
            errors.append(f"Missing required field: '{feat}'")
            continue
            
        val = data[feat]
        
        # Numerical feature validation
        if feat in ['Age', 'RestingBP', 'Cholesterol', 'MaxHR', 'Oldpeak', 'FastingBS']:
            try:
                num_val = float(val)
                min_v, max_v = FEATURE_RANGES[feat]
                if not (min_v <= num_val <= max_v):
                    errors.append(f"Field '{feat}' must be between {min_v} and {max_v}. Got: {num_val}")
            except (ValueError, TypeError):
                errors.append(f"Field '{feat}' must be a valid number. Got: '{val}'")
                
        # Categorical feature validation
        elif feat in ['Sex', 'ChestPainType', 'RestingECG', 'ExerciseAngina', 'ST_Slope']:
            allowed = FEATURE_RANGES[feat]
            if str(val).strip() not in allowed:
                errors.append(f"Field '{feat}' must be one of {allowed}. Got: '{val}'")
                
    return errors

@app.route('/')
def index():
    return send_from_directory('../frontend', 'index.html')

@app.route('/<path:path>')
def static_files(path):
    return send_from_directory('../frontend', path)

@app.route('/api/health', methods=['GET'])
def health():
    try:
        model = get_model_pipeline()
        return jsonify({
            "status": "healthy",
            "model_loaded": True,
            "message": "Heart Disease Prediction API is operational."
        }), 200
    except Exception as e:
        return jsonify({
            "status": "unhealthy",
            "model_loaded": False,
            "error": str(e)
        }), 500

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
        
        # Prepare DataFrame with exact feature ordering
        input_df = pd.DataFrame([{
            'Age': int(data['Age']),
            'Sex': str(data['Sex']).strip(),
            'ChestPainType': str(data['ChestPainType']).strip(),
            'RestingBP': float(data['RestingBP']) if float(data['RestingBP']) > 0 else np.nan,
            'Cholesterol': float(data['Cholesterol']) if float(data['Cholesterol']) > 0 else np.nan,
            'FastingBS': int(data['FastingBS']),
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
        risk_level = "High Risk" if prob_heart_disease >= 0.7 else ("Moderate Risk" if prob_heart_disease >= 0.4 else "Low Risk")
        
        return jsonify({
            "status": "success",
            "prediction": pred_class,
            "label": label,
            "risk_level": risk_level,
            "probability": round(prob_heart_disease, 4),
            "confidence_percentage": f"{round(prob_heart_disease * 100, 1)}%",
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
