from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock
import numpy as np
import pandas as pd

from app.main import app
from app.service import predict_churn_service
from config.schema import ChurnConfig
from src.churn_models import find_optimal_threshold
from src.pipelines.churn_pipeline import prepare_churn_data, run_churn_pipeline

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


@patch("src.pipelines.churn_pipeline.save_churn_outputs")
@patch("src.pipelines.churn_pipeline.VertexExperimentTracker")
@patch("src.pipelines.churn_pipeline.prepare_churn_data")
@patch("src.pipelines.churn_pipeline.train_and_evaluate_churn_models")
def test_run_churn_pipeline_direct(
    mock_train_models,
    mock_prepare_data,
    mock_tracker_cls,
    mock_save_churn
):
    mock_tracker = MagicMock()
    mock_tracker_cls.return_value = mock_tracker

    X_dummy = pd.DataFrame({"recency": [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]})
    y_dummy = pd.Series([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    training_dummy = pd.DataFrame({"churn": y_dummy})
    mock_prepare_data.return_value = (X_dummy, y_dummy, training_dummy)

    mock_pipeline = MagicMock()
    mock_pipeline.predict_proba.return_value = np.zeros((len(X_dummy), 2))
    candidate_mock = [{"model_name": "LogisticRegression", "params": {}, "metrics": {}}]
    mock_train_models.return_value = (mock_pipeline, 0.90, "LogisticRegression", candidate_mock, {}, 0.40)

    cfg = ChurnConfig()
    result = run_churn_pipeline(cfg)

    assert result["status"] == "registered"
    assert result["f1_score"] == 0.90
    assert mock_tracker.save_and_register_model.called
    assert mock_tracker.log_classification_metrics.called
    assert mock_save_churn.called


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
