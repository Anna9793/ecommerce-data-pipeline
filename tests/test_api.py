import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock

from app.main import app, get_feature_store, get_drift_calculator

client = TestClient(app)


@pytest.fixture(autouse=True)
def clear_dependency_overrides():
    app.dependency_overrides.clear()
    yield
    app.dependency_overrides.clear()


def test_health_check():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


@patch("app.main.insert_clustering_prediction")
@patch("app.main.predict_clustering_service")
def test_predict_endpoint_returns_prediction(mock_predict, mock_insert):
    mock_predict.return_value = (123, "Test Segment")

    response = client.post(
        "/predict/clustering",
        json={
            "recency": 30,
            "frequency": 40,
            "avg_order_value": 100
        }
    )

    assert response.status_code == 200
    data = response.json()
    assert data["cluster"] == 123
    assert data["label"] == "Test Segment"
    assert mock_insert.called


@patch("app.main.insert_clustering_prediction")
@patch("app.main.predict_clustering_service")
def test_predict_by_customer_id_via_feature_store_clustering(mock_predict, mock_insert):
    fake_fetch = MagicMock(return_value={
        "customer_id": "C_101",
        "recency": 15.0,
        "frequency": 8.0,
        "avg_order_value": 250.0,
    })
    app.dependency_overrides[get_feature_store] = lambda: fake_fetch
    mock_predict.return_value = (0, "Frequent Buyers")

    response = client.post(
        "/predict/clustering",
        json={"customer_id": "C_101"}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["customer_id"] == "C_101"
    assert data["cluster"] == 0
    assert data["label"] == "Frequent Buyers"
    fake_fetch.assert_called_once_with("C_101")
    assert mock_insert.called


@patch("app.main.insert_churn_prediction")
@patch("app.main.predict_churn_service")
def test_predict_by_customer_id_via_feature_store(mock_predict, mock_insert):
    fake_fetch = MagicMock(return_value={
        "customer_id": "12345",
        "recency": 12.0,
        "frequency": 5,
        "avg_order_value": 150.0,
        "spending_velocity": 1.1,
        "cancellation_rate": 0.05,
        "preferred_shopping_hour": 14,
    })
    app.dependency_overrides[get_feature_store] = lambda: fake_fetch
    mock_predict.return_value = (1, 0.85, 0.31)

    response = client.post(
        "/predict/churn",
        json={"customer_id": "12345"}
    )

    assert response.status_code == 200
    data = response.json()
    assert data["customer_id"] == "12345"
    assert data["is_churn"] == 1
    assert data["churn_probability"] == 0.85
    assert data["threshold_applied"] == 0.31
    fake_fetch.assert_called_once_with("12345")


def test_predict_missing_features_rejects_with_422():
    response = client.post(
        "/predict/clustering",
        json={"recency": 10.0}
    )
    assert response.status_code == 422
    assert "Incomplete Cluster feature set" in response.json()["detail"]


def test_monitoring_drift_endpoint():
    app.dependency_overrides[get_drift_calculator] = lambda: (
        lambda: {"status": "Healthy", "drift_detected": False, "features": {}}
    )
    response = client.get("/monitoring/drift")
    assert response.status_code == 200
    assert "status" in response.json()
    assert "drift_detected" in response.json()
