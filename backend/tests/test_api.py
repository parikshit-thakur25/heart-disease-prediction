import sys
import os
import pytest
import json

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from app import app


@pytest.fixture
def client():
    app.config['TESTING'] = True
    with app.test_client() as client:
        yield client


def test_lightweight_health_check(client):
    response = client.get('/health')
    assert response.status_code == 200
    data = json.loads(response.data)
    assert data['status'] == 'ok'
    assert data['model_loaded'] is True


def test_api_health_check(client):
    response = client.get('/api/health')
    assert response.status_code == 200
    data = json.loads(response.data)
    assert data['status'] == 'healthy'
    assert data['model_loaded'] is True


def test_model_info(client):
    response = client.get('/api/model-info')
    assert response.status_code == 200
    data = json.loads(response.data)
    assert data['status'] == 'success'
    assert 'selected_model' in data
    assert 'test_metrics' in data
    assert data['test_metrics']['roc_auc'] > 0.85


def test_low_risk_sample_preset(client):
    low_risk_payload = {
        "Age": 42,
        "Sex": "F",
        "FastingBS": 0,
        "RestingBP": 118,
        "Cholesterol": 195,
        "MaxHR": 172,
        "ChestPainType": "ATA",
        "RestingECG": "Normal",
        "ExerciseAngina": "N",
        "Oldpeak": 0.0,
        "ST_Slope": "Up",
    }
    response = client.post('/api/predict', data=json.dumps(low_risk_payload), content_type='application/json')
    assert response.status_code == 200
    data = json.loads(response.data)
    assert data['status'] == 'success'
    assert data['probability'] < 0.30
    assert data['risk_level'] == 'Low Risk'
    assert len(data['risk_factors']) > 0


def test_high_risk_sample_preset(client):
    high_risk_payload = {
        "Age": 58,
        "Sex": "M",
        "FastingBS": 1,
        "RestingBP": 145,
        "Cholesterol": 260,
        "MaxHR": 110,
        "ChestPainType": "ASY",
        "RestingECG": "ST",
        "ExerciseAngina": "Y",
        "Oldpeak": 2.5,
        "ST_Slope": "Flat",
    }
    response = client.post('/api/predict', data=json.dumps(high_risk_payload), content_type='application/json')
    assert response.status_code == 200
    data = json.loads(response.data)
    assert data['status'] == 'success'
    assert data['probability'] >= 0.70
    assert data['risk_level'] == 'High Risk'
    assert len(data['risk_factors']) > 0


def test_invalid_prediction_missing_field(client):
    invalid_payload = {
        "Age": 54,
        "Sex": "M"
    }
    response = client.post('/api/predict', data=json.dumps(invalid_payload), content_type='application/json')
    assert response.status_code == 422
    data = json.loads(response.data)
    assert data['error'] == 'Validation failed'
    assert 'fields' in data
    assert 'RestingBP' in data['fields']


def test_invalid_prediction_physiological_bounds_and_category(client):
    invalid_payload = {
        "Age": 5,
        "Sex": "X",
        "ChestPainType": "ASY",
        "RestingBP": 0,
        "Cholesterol": 0,
        "FastingBS": 0,
        "RestingECG": "Normal",
        "MaxHR": 150,
        "ExerciseAngina": "N",
        "Oldpeak": 1.5,
        "ST_Slope": "Flat"
    }
    response = client.post('/api/predict', data=json.dumps(invalid_payload), content_type='application/json')
    assert response.status_code == 422
    data = json.loads(response.data)
    assert data['error'] == 'Validation failed'
    assert 'Age' in data['fields']
    assert 'Sex' in data['fields']
    assert 'RestingBP' in data['fields']
    assert 'Cholesterol' in data['fields']
