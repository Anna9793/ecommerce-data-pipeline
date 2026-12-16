from fastapi.testclient import TestClient
from unittest.mock import patch
import numpy as np
import pandas as pd

from app.main import app
from app.service import predict_churn_service
from src.churn_models import find_optimal_threshold
from src.pipelines.churn_pipeline import prepare_churn_data

client = TestClient(app)


def test_prepare_churn_data_direct():
    base_date = pd.Timestamp("2026-01-01")
    df = pd.DataFrame({
        "customer_id": ["C1", "C1", "C2", "C2"],
        "invoice_date": [
            base_date,
            base_date + pd.Timedelta(days=10),
            base_date + pd.Timedelta(days=5),
            base_date + pd.Timedelta(days=100)
        ],
        "quantity": [2, 1, 3, 1],
        "unit_price": [10.0, 20.0, 15.0, 50.0],
        "order_value": [20.0, 20.0, 45.0, 50.0],
        "invoice_no": ["INV1", "INV2", "INV3", "INV4"]
    })

    feature_cols = ["recency", "frequency", "avg_order_value"]
    X, y, training_df = prepare_churn_data(
        cutoff_days=30,
        feature_cols=feature_cols,
        df=df
    )

    assert list(X.columns) == feature_cols
    assert len(X) == len(y)
    assert "churn" in training_df.columns
    # C2 bought at Day 100 (future) -> churn = 0
    assert training_df.loc[training_df["customer_id"] == "C2", "churn"].values[0] == 0
    # C1 only bought in past -> churn = 1
    assert training_df.loc[training_df["customer_id"] == "C1", "churn"].values[0] == 1


def test_find_optimal_threshold():
    y_true = pd.Series([0, 0, 1, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.45, 0.7, 0.9])

    thresh, metrics = find_optimal_threshold(y_true, y_prob)
    assert isinstance(thresh, float)
    assert 0.1 <= thresh <= 0.9
    assert metrics["f1"] > 0.0


def test_predict_churn_service_threshold_logic():
    features = {
        "recency": 90.0,
        "frequency": 2.0,
        "avg_order_value": 50.0,
        "spending_velocity": 1.0,
        "cancellation_rate": 0.0,
        "preferred_shopping_hour": 12
    }
    is_churn_high, prob_high, applied_high = predict_churn_service(features, threshold=0.999)
    assert applied_high == 0.999
    assert is_churn_high == 0

    is_churn_low, prob_low, applied_low = predict_churn_service(features, threshold=0.001)
    assert applied_low == 0.001
    assert is_churn_low == 1


@patch("app.main.insert_churn_prediction")
@patch("app.main.predict_churn_service")
def test_predict_churn_endpoint_custom_threshold(mock_predict, mock_insert):
    mock_predict.return_value = (1, 0.45, 0.40)
    response = client.post(
        "/predict/churn",
        json={
            "recency": 90,
            "frequency": 2,
            "avg_order_value": 50,
            "spending_velocity": 1.0,
            "cancellation_rate": 0.0,
            "preferred_shopping_hour": 12,
            "threshold": 0.40
        }
    )
    assert response.status_code == 200
    data = response.json()
    assert data["is_churn"] == 1
    assert data["churn_probability"] == 0.45
    assert data["threshold_applied"] == 0.40
