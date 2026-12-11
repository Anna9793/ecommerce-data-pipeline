import os
# Force local mode for repository tests to bypass remote BigQuery queries
os.environ["USE_BIGQUERY"] = "false"

from unittest.mock import patch, MagicMock
import pandas as pd
import pytest

from app.repository import (
    get_churn_population_summary,
    get_clustering_segment_distribution,
    get_latest_clustering_predictions,
)


@patch("app.repository.get_db_cursor")
def test_get_churn_population_summary_returns_dict(mock_get_cursor):
    mock_cursor = MagicMock()
    mock_cursor.fetchone.return_value = (10, 3, 0.35)
    mock_get_cursor.return_value.__enter__.return_value = mock_cursor

    summary = get_churn_population_summary(threshold=0.6)

    assert mock_cursor.execute.call_args[0][1] == (0.6,)
    assert summary == {
        "total_customers": 10,
        "high_risk_customers": 3,
        "low_risk_customers": 7,
        "avg_churn_probability": 0.35,
    }


def test_get_churn_population_summary_rejects_invalid_threshold():
    with pytest.raises(ValueError, match="between 0.0 and 1.0"):
        get_churn_population_summary(threshold=1.5)


@patch("app.repository.get_connection")
def test_get_latest_predictions_returns_dataframe(mock_conn):
    # Set up mock pd.read_sql return value
    with patch("pandas.read_sql") as mock_read_sql:
        mock_read_sql.return_value = pd.DataFrame([
            {"cluster": 1, "label": "Test Segment"}
        ])

        df = get_latest_clustering_predictions()

        assert isinstance(df, pd.DataFrame)
        assert "cluster" in df.columns
        assert "label" in df.columns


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
