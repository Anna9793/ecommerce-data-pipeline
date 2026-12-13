import os
# Force local mode for repository tests to bypass remote BigQuery queries
os.environ["USE_BIGQUERY"] = "false"

from unittest.mock import patch
import pandas as pd

from app.repository import (
    get_churn_population_predictions,
    get_clustering_segment_distribution,
)


@patch("app.repository.get_connection")
def test_get_churn_population_predictions_returns_dataframe(mock_conn):
    with patch("pandas.read_sql") as mock_read_sql:
        mock_read_sql.return_value = pd.DataFrame([
            {
                "customer_id": "17850",
                "churn_probability": 0.72,
                "recency": 90,
                "frequency": 2,
                "avg_order_value": 45.0,
                "spending_velocity": 1.1,
                "cancellation_rate": 0.05,
            }
        ])

        df = get_churn_population_predictions()

        assert isinstance(df, pd.DataFrame)
        assert "customer_id" in df.columns
        assert "churn_probability" in df.columns
        assert "spending_velocity" in df.columns
        assert "cancellation_rate" in df.columns


@patch("app.repository.get_connection")
def test_get_segment_distribution_returns_dataframe(mock_conn):
    # Set up mock pd.read_sql return value
    with patch("pandas.read_sql") as mock_read_sql:
        mock_read_sql.return_value = pd.DataFrame([
            {"label": "Test Segment", "count": 5}
        ])

        df = get_clustering_segment_distribution()

        assert isinstance(df, pd.DataFrame)
        assert "label" in df.columns
        assert "count" in df.columns
