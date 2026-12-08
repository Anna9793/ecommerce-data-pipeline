import numpy as np
import pandas as pd
import pytest
from unittest.mock import patch
from src.monitoring import calculate_feature_drift


def _sample_df(seed: int = 42, shift_aov: float = 0.0, size: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "recency": rng.uniform(0, 100, size=size),
        "frequency": rng.integers(1, 20, size=size).astype(float),
        "avg_order_value": rng.normal(50.0 + shift_aov, 10.0, size=size),
        "spending_velocity": rng.normal(1.0, 0.2, size=size),
        "cancellation_rate": rng.uniform(0.0, 0.2, size=size),
        "preferred_shopping_hour": rng.integers(8, 20, size=size).astype(float),
    })


@patch("src.monitoring._load_baseline_and_target")
def test_calculate_feature_drift_healthy(mock_load):
    df = _sample_df()
    mock_load.return_value = (df, df.copy())

    report = calculate_feature_drift()

    assert report["status"] == "Healthy"
    assert report["drift_detected"] is False
    assert report["baseline_samples"] == 200
    assert report["target_samples"] == 200
    assert "avg_order_value" in report["features"]
    # Verify raw per-customer arrays are not bloated into the JSON payload
    assert "baseline_values" not in report["features"]["avg_order_value"]
    assert "target_values" not in report["features"]["avg_order_value"]


@patch("src.monitoring._load_baseline_and_target")
def test_calculate_feature_drift_detects_real_shift(mock_load):
    baseline = _sample_df(seed=1, shift_aov=0.0)
    drifted = _sample_df(seed=2, shift_aov=40.0)
    mock_load.return_value = (baseline, drifted)

    report = calculate_feature_drift()

    assert report["status"] == "Drift Detected"
    assert report["drift_detected"] is True
    assert report["features"]["avg_order_value"]["drifted"] is True
    assert report["features"]["avg_order_value"]["ks_statistic"] > 0.10


def test_calculate_feature_drift_fail_fast_missing_local_file(monkeypatch, tmp_path):
    monkeypatch.setenv("USE_BIGQUERY", "false")
    missing_path = tmp_path / "does_not_exist.csv"
    with patch("src.monitoring.GOLD_RFM", str(missing_path)):
        with pytest.raises(FileNotFoundError, match="Baseline RFM file not found"):
            calculate_feature_drift()


@patch("google.cloud.bigquery.Client")
def test_calculate_feature_drift_fail_fast_empty_bigquery_target(mock_bq_client, monkeypatch):
    monkeypatch.setenv("USE_BIGQUERY", "true")
    client = mock_bq_client.return_value
    client.query.return_value.to_dataframe.side_effect = [_sample_df(), pd.DataFrame()]

    with pytest.raises(RuntimeError, match="Live target feature dataset is empty"):
        calculate_feature_drift(project_id="test-proj")
