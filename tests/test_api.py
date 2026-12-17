import pytest
from fastapi.testclient import TestClient
from app.main import (
    app,
    get_feature_store,
    get_clustering_audit_writer,
    get_churn_audit_writer,
)
from app.service import CHURN_DECISION_THRESHOLD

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


def test_predict_by_customer_id_via_feature_store_clustering():
    fetched_ids = []
    logged_records = []

    def fake_fetch(customer_id: str):
        fetched_ids.append(customer_id)
        return {
            "customer_id": customer_id,
            "recency": 15.0,
            "frequency": 8.0,
            "avg_order_value": 250.0,
        }

    app.dependency_overrides[get_feature_store] = lambda: fake_fetch
    app.dependency_overrides[get_clustering_audit_writer] = lambda: logged_records.append

    response = client.post(
        "/predict/clustering",
        json={"customer_id": "C_101"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["customer_id"] == "C_101"
    assert isinstance(data["cluster"], int)
    assert isinstance(data["label"], str) and data["label"] != "Unknown"
    assert fetched_ids == ["C_101"]
    assert len(logged_records) == 1
    assert logged_records[0]["customer_id"] == "C_101"


def test_predict_by_customer_id_via_feature_store_churn():
    fetched_ids = []
    logged_records = []

    def fake_fetch(customer_id: str):
        fetched_ids.append(customer_id)
        return {
            "customer_id": customer_id,
            "recency": 12.0,
            "frequency": 5,
            "avg_order_value": 150.0,
            "spending_velocity": 1.1,
            "cancellation_rate": 0.05,
            "preferred_shopping_hour": 14,
        }

    app.dependency_overrides[get_feature_store] = lambda: fake_fetch
    app.dependency_overrides[get_churn_audit_writer] = lambda: logged_records.append

    response = client.post(
        "/predict/churn",
        json={"customer_id": "12345"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["customer_id"] == "12345"
    assert data["is_churn"] in (0, 1)
    assert 0.0 <= data["churn_probability"] <= 1.0
    assert data["threshold_applied"] == CHURN_DECISION_THRESHOLD
    assert fetched_ids == ["12345"]
    assert len(logged_records) == 1
    assert logged_records[0]["customer_id"] == "12345"


def test_predict_missing_features_rejects_with_422():
    response = client.post(
        "/predict/clustering",
        json={"recency": 10.0}
    )
    assert response.status_code == 422
    assert "Incomplete Cluster feature set" in response.json()["detail"]
