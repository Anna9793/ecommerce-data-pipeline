import logging
import os
from typing import Any

import pandas as pd

from app.db_bigquery import get_bigquery_client
from app.db_postgres import get_connection, get_db_cursor, release_connection

logger = logging.getLogger(__name__)


def _use_bigquery() -> bool:
    return os.getenv("USE_BIGQUERY", "false").lower() == "true"


def _validate_limit(limit: int) -> int:
    parsed = int(limit)
    if parsed < 1:
        raise ValueError("limit must be a positive integer")
    return parsed


def _validate_threshold(threshold: float) -> float:
    parsed = float(threshold)
    if not 0.0 <= parsed <= 1.0:
        raise ValueError("threshold must be between 0.0 and 1.0")
    return parsed


def query_bigquery(query_str: str) -> pd.DataFrame:
    client = get_bigquery_client()
    query_job = client.query(query_str)
    return query_job.to_dataframe()


def get_latest_clustering_predictions(limit: int = 10) -> pd.DataFrame:
    safe_limit = _validate_limit(limit)
    if _use_bigquery():
        query = f"""
        SELECT *
        FROM `retail_data.clustering_predictions_log`
        ORDER BY created_at DESC
        LIMIT {safe_limit};
        """
        return query_bigquery(query)

    conn = get_connection()
    try:
        latest_query = f"""
        SELECT *
        FROM clustering_predictions
        ORDER BY created_at DESC
        LIMIT {safe_limit};
        """
        return pd.read_sql(latest_query, conn)
    finally:
        release_connection(conn)


def get_clustering_segment_distribution() -> pd.DataFrame:
    if _use_bigquery():
        query = """
        SELECT
            segment AS label,
            COUNT(*) AS count,
            ROUND(AVG(recency), 1) AS avg_recency,
            ROUND(AVG(frequency), 1) AS avg_frequency,
            ROUND(AVG(avg_order_value), 2) AS avg_order_value
        FROM `retail_data.customer_segments`
        GROUP BY segment
        ORDER BY count DESC;
        """
        return query_bigquery(query)

    conn = get_connection()
    try:
        segment_query = """
        SELECT
            label,
            COUNT(*) as count
        FROM clustering_predictions
        GROUP BY label
        ORDER BY count DESC;
        """
        return pd.read_sql(segment_query, conn)
    finally:
        release_connection(conn)


def get_churn_population_summary(threshold: float = 0.5) -> dict[str, Any]:
    safe_threshold = _validate_threshold(threshold)
    if _use_bigquery():
        query = f"""
        SELECT
            COUNT(*) AS total_customers,
            COUNTIF(churn_probability >= {safe_threshold}) AS high_risk_customers,
            COALESCE(AVG(churn_probability), 0.0) AS avg_churn_probability
        FROM `retail_data.customer_churn_predictions`;
        """
        row = query_bigquery(query).iloc[0]
        total, high_risk, avg_prob = (
            row["total_customers"],
            row["high_risk_customers"],
            row["avg_churn_probability"],
        )
    else:
        with get_db_cursor() as cursor:
            cursor.execute(
                "SELECT COUNT(*), COALESCE(SUM(CASE WHEN churn_probability >= %s THEN 1 ELSE 0 END), 0), COALESCE(AVG(churn_probability), 0.0) FROM churn_predictions;",
                (safe_threshold,),
            )
            total, high_risk, avg_prob = cursor.fetchone()

    total_int = int(total or 0)
    high_int = int(high_risk or 0)
    return {
        "total_customers": total_int,
        "high_risk_customers": high_int,
        "low_risk_customers": max(total_int - high_int, 0),
        "avg_churn_probability": float(avg_prob or 0.0),
    }


def get_latest_churn_predictions(limit: int = 10) -> pd.DataFrame:
    safe_limit = _validate_limit(limit)
    if _use_bigquery():
        query = f"""
        SELECT *
        FROM `retail_data.churn_predictions_log`
        ORDER BY created_at DESC
        LIMIT {safe_limit};
        """
        return query_bigquery(query)

    conn = get_connection()
    try:
        latest_query = f"""
        SELECT *
        FROM churn_predictions
        ORDER BY created_at DESC
        LIMIT {safe_limit};
        """
        return pd.read_sql(latest_query, conn)
    finally:
        release_connection(conn)
