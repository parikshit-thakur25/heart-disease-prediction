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


def test_health_check(client):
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


def test_valid_prediction_with_explainability(client):
    valid_payload = {
        "Age": 54,
        "Sex": "M",
        "ChestPainType": "ASY",
        "RestingBP": 140,
        "Cholesterol": 289,
        "FastingBS": 0,
        "RestingECG": "Normal",
        "MaxHR": 150,
        "ExerciseAngina": "N",
        "Oldpeak": 1.5,
        "ST_Slope": "Flat"
    }
    response = client.post('/api/predict', data=json.dumps(valid_payload), content_type='application/json')
    assert response.status_code == 200
    data = json.loads(response.data)
    assert data['status'] == 'success'
    assert 'prediction' in data
    assert 'label' in data
    assert 'confidence_percentage' in data
    assert 'risk_factors' in data
    assert len(data['risk_factors']) > 0
    assert 'impact' in data['risk_factors'][0]


def test_invalid_prediction_missing_field(client):
    invalid_payload = {
        "Age": 54,
        "Sex": "M"
    }
    response = client.post('/api/predict', data=json.dumps(invalid_payload), content_type='application/json')
    assert response.status_code == 422
    data = json.loads(response.data)
    assert data['status'] == 'error'
    assert 'errors' in data


def test_invalid_prediction_out_of_range(client):
    invalid_payload = {
        "Age": 250,
        "Sex": "M",
        "ChestPainType": "ASY",
        "RestingBP": 140,
        "Cholesterol": 289,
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
    assert data['status'] == 'error'
    assert any("Age" in err for err in data['errors'])
