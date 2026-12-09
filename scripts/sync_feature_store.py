import os
import sys
import logging

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
from dotenv import load_dotenv
from config.loader import load_config
from config.paths import EXPERIMENT_CONFIG_PATH

logger = logging.getLogger(__name__)
load_dotenv()


def sync_to_postgres(df: pd.DataFrame) -> int:
    """Upserts customer feature profiles into PostgreSQL/Neon online_customer_features."""
    from psycopg2.extras import execute_values
    from app.db_postgres import get_db_cursor, init_online_features_table

    init_online_features_table()

    data_tuples = [
        (
            str(row["customer_id"]),
            float(row["recency"]),
            int(row["frequency"]),
            float(row["avg_order_value"]),
            float(row["spending_velocity"]),
            float(row["cancellation_rate"]),
            int(row["preferred_shopping_hour"]),
        )
        for _, row in df.iterrows()
        if pd.notna(row["customer_id"]) and str(row["customer_id"]).strip() != ""
    ]

    if not data_tuples:
        raise RuntimeError("No valid customer feature profiles to sync to PostgreSQL.")

    query = """
        INSERT INTO online_customer_features (
            customer_id, recency, frequency, avg_order_value,
            spending_velocity, cancellation_rate, preferred_shopping_hour
        )
        VALUES %s
        ON CONFLICT (customer_id) DO UPDATE SET
            recency = EXCLUDED.recency,
            frequency = EXCLUDED.frequency,
            avg_order_value = EXCLUDED.avg_order_value,
            spending_velocity = EXCLUDED.spending_velocity,
            cancellation_rate = EXCLUDED.cancellation_rate,
            preferred_shopping_hour = EXCLUDED.preferred_shopping_hour,
            updated_at = CURRENT_TIMESTAMP
    """

    with get_db_cursor(commit=True) as cursor:
        execute_values(cursor, query, data_tuples, page_size=500)

    logger.info("PostgreSQL/Neon feature store sync complete! Upserted %d profiles.", len(data_tuples))
    return len(data_tuples)


def sync_feature_store() -> int:
    """Loads latest Gold customer features (BigQuery or local) and syncs them to PostgreSQL/Neon."""
    use_bigquery = os.getenv("USE_BIGQUERY", "false").lower() == "true"

    from src.gold import load_gold

    logger.info("Loading Gold customer features (use_bigquery=%s)...", use_bigquery)
    df = load_gold(use_bigquery=use_bigquery)

    config = load_config(EXPERIMENT_CONFIG_PATH)
    required_cols = ["customer_id"] + list(dict.fromkeys(config.clustering.features + config.churn.features))
    missing = set(required_cols) - set(df.columns)
    if missing:
        raise ValueError(f"Gold layer schema violation! Missing required feature columns: {missing}")

    return sync_to_postgres(df)


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(name)s - %(message)s")
    argparse.ArgumentParser(description="Sync Gold customer features to PostgreSQL/Neon Online Feature Store.").parse_args()
    sync_feature_store()
