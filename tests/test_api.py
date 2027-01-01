"""pytest tests for the Customer Churn Prediction API."""
import pytest
from unittest.mock import patch, MagicMock
import numpy as np
from fastapi.testclient import TestClient


@pytest.fixture
def mock_model():
    """Mock model that returns churn probability."""
    model = MagicMock()
    model.predict_proba.return_value = np.array([[0.3, 0.7]])
    return model


@pytest.fixture
def mock_pipeline():
    """Mock preprocessing pipeline."""
    pipeline = MagicMock()
    pipeline.transform.return_value = np.zeros((1, 20))
    return pipeline


@pytest.fixture
def client(mock_model, mock_pipeline):
    """Test client with mocked model artifacts."""
    with patch.dict("src.api.main.model_artifacts", {
        "model": mock_model,
        "pipeline": mock_pipeline,
        "metadata": {"metrics": {"auc_roc": 0.81}, "training_samples": 800},
    }):
        from src.api.main import app
        yield TestClient(app)


MODEL_INPUT = {
    "tenure": 24,
    "monthly_charges": 65.5,
    "total_charges": 1572.0,
    "contract_type": "Month-to-month",
    "internet_service": "Fiber optic",
    "tech_support": "No",
}

VALID_CUSTOMER = {
    **MODEL_INPUT,
    "online_security": "No",
    "payment_method": "Electronic check",
    "senior_citizen": 0,
    "partner": "Yes",
    "dependents": "No",
}


def test_health_check(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "model_loaded" in data


def test_model_info(client):
    response = client.get("/model/info")
    assert response.status_code == 200
    data = response.json()
    assert "model_name" in data
    assert "metrics" in data
    assert "auc_roc" in data["metrics"]


def test_predict_single_valid(client):
    response = client.post("/predict", json=VALID_CUSTOMER)
    assert response.status_code == 200
    data = response.json()
    assert "churn_probability" in data
    assert "churn_prediction" in data
    assert "risk_level" in data
    assert data["risk_level"] in ["LOW", "MEDIUM", "HIGH"]
    assert 0.0 <= data["churn_probability"] <= 1.0


def test_only_model_features_are_required(client):
    features = client.get("/model/info").json()["features"]
    schema = client.get("/openapi.json").json()["components"]["schemas"]["CustomerFeatures"]
    assert set(schema["required"]) == set(features) == set(MODEL_INPUT)


def test_predict_with_only_model_features(client):
    response = client.post("/predict", json=MODEL_INPUT)
    assert response.status_code == 200
    assert response.json()["churn_probability"] == 0.7


def test_mixed_batch_uses_same_features_for_minimal_and_legacy_inputs(client, mock_pipeline):
    response = client.post("/predict/batch", json={"customers": [MODEL_INPUT, VALID_CUSTOMER]})
    assert response.status_code == 200
    assert response.json()["total_customers"] == 2
    assert mock_pipeline.transform.call_count == 2
    for call in mock_pipeline.transform.call_args_list:
        assert call.args[0].to_dict(orient="records") == [MODEL_INPUT]


def test_optional_senior_citizen_still_validated_when_supplied(client, mock_pipeline):
    response = client.post("/predict", json={**MODEL_INPUT, "senior_citizen": 2})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "senior_citizen"]
    mock_pipeline.transform.assert_not_called()


def test_predict_invalid_contract(client):
    bad_customer = VALID_CUSTOMER.copy()
    bad_customer["contract_type"] = "Invalid"
    response = client.post("/predict", json=bad_customer)
    assert response.status_code == 422  # Validation error


@pytest.mark.parametrize("value", ["No internet service", "Unknown", ""])
def test_predict_rejects_unsupported_tech_support(client, mock_pipeline, value):
    response = client.post("/predict", json={**VALID_CUSTOMER, "tech_support": value})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "tech_support"]
    mock_pipeline.transform.assert_not_called()


def test_invalid_tech_support_rejects_entire_batch_before_inference(client, mock_pipeline):
    invalid = {**VALID_CUSTOMER, "tech_support": "No internet service"}
    response = client.post("/predict/batch", json={"customers": [VALID_CUSTOMER, invalid]})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "customers", 1, "tech_support"]
    mock_pipeline.transform.assert_not_called()


def test_predict_batch(client):
    request = {"customers": [VALID_CUSTOMER, {**VALID_CUSTOMER, "tech_support": "Yes"}]}
    response = client.post("/predict/batch", json=request)
    assert response.status_code == 200
    data = response.json()
    assert data["total_customers"] == 2
    assert len(data["predictions"]) == 2
    assert "high_risk_count" in data


def test_predict_batch_too_large(client):
    request = {"customers": [VALID_CUSTOMER] * 1001}
    response = client.post("/predict/batch", json=request)
    assert response.status_code == 422


def test_metrics_are_not_fabricated(client):
    from src.api.main import model_artifacts
    model_artifacts.pop('metadata', None)
    response = client.get('/model/info')
    assert response.json()['metrics'] == {}
    assert response.json()['training_samples'] == 0


def test_dashboard_serves(client):
    assert client.get('/').status_code == 200
    assert 'AegisML' in client.get('/').text
    assert client.get('/assets/app.js').status_code == 200
