import numpy as np
import pandas as pd
import pytest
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


def test_calculate_feature_drift_healthy():
    df = _sample_df()
    report = calculate_feature_drift(baseline_df=df, target_df=df.copy())

    assert report["status"] == "Healthy"
    assert report["drift_detected"] is False
    assert report["baseline_samples"] == 200
    assert report["target_samples"] == 200
    assert "avg_order_value" in report["features"]
    assert "baseline_values" not in report["features"]["avg_order_value"]
    assert "target_values" not in report["features"]["avg_order_value"]


def test_calculate_feature_drift_detects_real_shift():
    baseline = _sample_df(seed=1, shift_aov=0.0)
    drifted = _sample_df(seed=2, shift_aov=40.0)

    report = calculate_feature_drift(baseline_df=baseline, target_df=drifted)

    assert report["status"] == "Drift Detected"
    assert report["drift_detected"] is True
    assert report["features"]["avg_order_value"]["drifted"] is True
    assert report["features"]["avg_order_value"]["ks_statistic"] > 0.10


def test_calculate_feature_drift_fail_fast_missing_column():
    baseline = _sample_df()
    broken_target = _sample_df().drop(columns=["cancellation_rate"])

    with pytest.raises(ValueError, match="Feature schema mismatch"):
        calculate_feature_drift(baseline_df=baseline, target_df=broken_target)
