import logging
import os

import pandas as pd

from app.db_bigquery import get_bigquery_client
from app.db_postgres import get_connection, release_connection

logger = logging.getLogger(__name__)


def _use_bigquery() -> bool:
    return os.getenv("USE_BIGQUERY", "false").lower() == "true"


def query_bigquery(query_str: str) -> pd.DataFrame:
    client = get_bigquery_client()
    query_job = client.query(query_str)
    return query_job.to_dataframe()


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


def get_churn_population_predictions() -> pd.DataFrame:
    if _use_bigquery():
        query = """
        SELECT
            customer_id,
            churn_probability,
            recency,
            frequency,
            avg_order_value,
            spending_velocity,
            cancellation_rate
        FROM `retail_data.customer_churn_predictions`
        ORDER BY churn_probability DESC;
        """
        return query_bigquery(query)

    conn = get_connection()
    try:
        pop_query = """
        SELECT
            customer_id,
            churn_probability,
            recency,
            frequency,
            avg_order_value,
            spending_velocity,
            cancellation_rate
        FROM churn_predictions
        ORDER BY churn_probability DESC;
        """
        return pd.read_sql(pop_query, conn)
    finally:
        release_connection(conn)
