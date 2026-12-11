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


def query_bigquery(query_str: str) -> pd.DataFrame:
    client = get_bigquery_client()
    query_job = client.query(query_str)
    return query_job.to_dataframe()


def query_bigquery_scalar(query_str: str) -> Any:
    client = get_bigquery_client()
    query_job = client.query(query_str)
    results = query_job.result()
    for row in results:
        return row[0]
    return None


def get_total_clustering_predictions() -> int:
    if _use_bigquery():
        val = query_bigquery_scalar("SELECT COUNT(*) FROM `retail_data.clustering_predictions_log`")
        return int(val) if val is not None else 0

    with get_db_cursor() as cursor:
        cursor.execute("SELECT COUNT(*) FROM clustering_predictions;")
        return int(cursor.fetchone()[0])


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
            label,
            COUNT(*) as count
        FROM `retail_data.clustering_predictions_log`
        GROUP BY label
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


def get_total_churn_predictions() -> int:
    if _use_bigquery():
        val = query_bigquery_scalar("SELECT COUNT(*) FROM `retail_data.churn_predictions_log`")
        return int(val) if val is not None else 0

    with get_db_cursor() as cursor:
        cursor.execute("SELECT COUNT(*) FROM churn_predictions;")
        return int(cursor.fetchone()[0])


def get_average_churn_probability() -> float:
    if _use_bigquery():
        val = query_bigquery_scalar("SELECT AVG(churn_probability) FROM `retail_data.churn_predictions_log`")
        return float(val) if val is not None else 0.0

    with get_db_cursor() as cursor:
        cursor.execute("SELECT AVG(churn_probability) FROM churn_predictions;")
        avg = cursor.fetchone()[0]
        return float(avg) if avg is not None else 0.0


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
