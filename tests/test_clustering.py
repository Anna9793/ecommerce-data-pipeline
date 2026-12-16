import pytest
from unittest.mock import patch, MagicMock
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from config.schema import ClusteringConfig
from src.clustering import (
    build_pipeline,
    find_best_kmeans,
    profile_clusters,
)
from src.pipelines.clustering_pipeline import run_clustering_pipeline


@pytest.fixture
def sample_rfm_df():
    """Synthetic customer RFM dataset for testing clustering logic."""
    np.random.seed(42)
    n = 60
    return pd.DataFrame({
        "customer_id": [f"C_{i}" for i in range(n)],
        "recency": np.concatenate([
            np.random.uniform(5, 30, size=20),    # Recent
            np.random.uniform(40, 90, size=20),   # Moderate
            np.random.uniform(180, 300, size=20)  # Inactive
        ]),
        "frequency": np.concatenate([
            np.random.uniform(15, 30, size=20),   # Frequent
            np.random.uniform(2, 6, size=20),     # Moderate
            np.random.uniform(1, 2, size=20)      # Rare
        ]),
        "avg_order_value": np.concatenate([
            np.random.uniform(200, 600, size=20),
            np.random.uniform(50, 150, size=20),
            np.random.uniform(20, 80, size=20)
        ])
    })


def test_build_pipeline_fit_predict(sample_rfm_df):
    features = ["recency", "frequency", "avg_order_value"]
    pipeline = build_pipeline(k=3, random_state=42, feature_columns=features)

    predictions = pipeline.fit_predict(sample_rfm_df)
    assert len(predictions) == len(sample_rfm_df)
    assert set(predictions).issubset({0, 1, 2})

    # Verify preprocessing outputs correct shape and finite values
    X_transformed = pipeline[:-1].transform(sample_rfm_df)
    assert X_transformed.shape == (len(sample_rfm_df), len(features))
    assert np.all(np.isfinite(X_transformed))


def test_find_best_kmeans(sample_rfm_df):
    features = ["recency", "frequency", "avg_order_value"]
    best_pipeline, best_k, best_score, scores = find_best_kmeans(
        sample_rfm_df,
        feature_columns=features,
        cluster_range=[2, 3],
        random_state=42
    )

    assert best_k in [2, 3]
    assert -1.0 <= best_score <= 1.0
    assert len(scores) == 2
    assert isinstance(best_pipeline, Pipeline)


def test_profile_clusters_and_business_labels():
    # Synthetic clustered data with distinct cluster characteristics
    df = pd.DataFrame({
        "customer_id": [f"C_{i}" for i in range(4)],
        "cluster": [0, 1, 2, 3],
        "recency": [200.0, 10.0, 30.0, 50.0],
        "frequency": [1.0, 15.0, 3.0, 4.0],
        "avg_order_value": [30.0, 100.0, 600.0, 100.0]
    })

    df_labeled, profile = profile_clusters(df)

    assert "customers" in profile.columns
    assert "avg_recency" in profile.columns
    assert "segment" in profile.columns
    assert len(profile) == 4

    # Check rule-based segment mappings:
    # cluster 0: recency 200 > 150 -> Inactive Customers
    assert profile.loc[0, "segment"] == "Inactive Customers"
    # cluster 1: frequency 15 > 10 -> Frequent Buyers
    assert profile.loc[1, "segment"] == "Frequent Buyers"
    # cluster 2: avg_order_value 600 > 500 -> Occasional High Value Buyers
    assert profile.loc[2, "segment"] == "Occasional High Value Buyers"
    # cluster 3: default -> Medium Customers
    assert profile.loc[3, "segment"] == "Medium Customers"

    # Verify customer dataframe contains segment column
    assert "segment" in df_labeled.columns
    assert not df_labeled["segment"].isna().any()
    assert df_labeled.loc[0, "segment"] == "Inactive Customers"


@patch("src.pipelines.clustering_pipeline.save_clustering_outputs")
@patch("src.pipelines.clustering_pipeline.VertexExperimentTracker")
@patch("src.pipelines.clustering_pipeline.run_clustering")
@patch("src.pipelines.clustering_pipeline.load_gold")
def test_run_clustering_pipeline_rejects_missing_contract(
    mock_load_gold,
    mock_run_clustering,
    mock_tracker_cls,
    mock_save_clustering_outputs,
    sample_rfm_df
):
    mock_load_gold.return_value = sample_rfm_df
    # Model without cluster_labels_
    mock_model = MagicMock(spec=["predict"])
    mock_profile = pd.DataFrame({"segment": ["Medium Customers"]}, index=[0])
    mock_run_clustering.return_value = (mock_model, 4, {"silhouette_score": 0.45}, mock_profile, {})

    cfg = ClusteringConfig()
    with pytest.raises(ValueError, match="Model Contract Violation"):
        run_clustering_pipeline(cfg)
