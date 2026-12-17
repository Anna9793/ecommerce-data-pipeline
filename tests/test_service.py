import pytest
from unittest.mock import patch, MagicMock

from app.service import predict_clustering_service, predict_churn_service, _load_all_models


def test_predict_cluster_returns_cluster_and_label():
    features = {
        "recency": 30,
        "frequency": 5,
        "avg_order_value": 100
    }

    cluster, label = predict_clustering_service(features)

    assert isinstance(cluster, int)
    assert isinstance(label, str)
    assert len(label) > 0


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


@patch("joblib.load")
def test_load_all_models_enforces_cluster_labels_contract(mock_joblib_load):
    mock_bad_model = MagicMock(spec=["predict"])
    mock_joblib_load.return_value = mock_bad_model

    with pytest.raises(ValueError, match="Model Contract Violation"):
        _load_all_models()
