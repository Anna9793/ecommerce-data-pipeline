import os
import sys
import logging
from datetime import timedelta

# Ensure project root is in Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from google.cloud import bigquery

logger = logging.getLogger(__name__)

# Cutoff splitting historical baseline (Dec 2010 - Sep 2011) from real Q4 replay queue (Oct - Dec 2011)
REPLAY_START_DATE = "2011-10-01"


def replay_next_window(days: int = 7, project_id: str = "anna-ml-pipeline", publish: bool = True) -> dict:
    """
    Replays the next chronological window of real Q4 2011 transactions from
    retail_data.replay_queue into retail_data.transactions.
    """
    if days < 1:
        raise ValueError("days must be at least 1")

    client = bigquery.Client(project=project_id)
    transactions_table = f"`{project_id}.retail_data.transactions`"
    replay_table = f"`{project_id}.retail_data.replay_queue`"

    # Find the earliest un-replayed timestamp in replay_queue after the current transactions watermark
    watermark_query = f"""
        SELECT MIN(InvoiceDate) AS next_ts
        FROM {replay_table}
        WHERE InvoiceDate > (
            SELECT COALESCE(MAX(InvoiceDate), TIMESTAMP('{REPLAY_START_DATE}'))
            FROM {transactions_table}
        )
    """
    next_ts = next(iter(client.query(watermark_query).result())).next_ts

    if next_ts is None:
        logger.info("All Q4 replay transactions have already been ingested.")
        return {
            "status": "completed",
            "rows_replayed": 0,
            "window_start": None,
            "window_end": None,
            "message": "All Q4 replay data has been ingested. Run with --reset to restart from baseline.",
        }

    window_start = next_ts
    window_end = window_start + timedelta(days=days)

    insert_query = f"""
        INSERT INTO {transactions_table}
        SELECT *
        FROM {replay_table}
        WHERE InvoiceDate >= @window_start
          AND InvoiceDate < @window_end
    """
    job_config = bigquery.QueryJobConfig(
        query_parameters=[
            bigquery.ScalarQueryParameter("window_start", "TIMESTAMP", window_start),
            bigquery.ScalarQueryParameter("window_end", "TIMESTAMP", window_end),
        ]
    )
    job = client.query(insert_query, job_config=job_config)
    job.result()

    rows_replayed = job.num_dml_affected_rows or 0
    logger.info(
        "Replayed %d real transactions for window [%s, %s).",
        rows_replayed,
        window_start.isoformat(),
        window_end.isoformat(),
    )
    if publish and rows_replayed > 0:
        from src.events import publish_event

        publish_event(
            "features-updates",
            {
                "event": "transactions_replayed",
                "rows_replayed": rows_replayed,
                "window_start": window_start.isoformat(),
                "window_end": window_end.isoformat(),
            },
            project_id=project_id,
        )
    return {
        "status": "success",
        "message": f"Replayed {rows_replayed} rows ({window_start.isoformat()} → {window_end.isoformat()}).",
        "rows_replayed": rows_replayed,
        "window_start": window_start.isoformat(),
        "window_end": window_end.isoformat(),
    }


def reset_replay(project_id: str = "anna-ml-pipeline") -> dict:
    """Restores retail_data.transactions to the clean pre-Q4 baseline (< 2011-10-01)."""
    client = bigquery.Client(project=project_id)
    transactions_table = f"`{project_id}.retail_data.transactions`"

    delete_query = f"""
        DELETE FROM {transactions_table}
        WHERE InvoiceDate >= TIMESTAMP('{REPLAY_START_DATE}')
    """
    job = client.query(delete_query)
    job.result()

    rows_removed = job.num_dml_affected_rows or 0
    logger.info("Reset replay: removed %d post-%s rows from transactions.", rows_removed, REPLAY_START_DATE)
    return {
        "status": "reset",
        "message": f"Replay reset to baseline (< {REPLAY_START_DATE}). Removed {rows_removed} rows.",
        "rows_removed": rows_removed,
        "baseline_cutoff": REPLAY_START_DATE,
    }


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(name)s - %(message)s")
    parser = argparse.ArgumentParser(description="Temporal Replay producer for GiftShop UK real Q4 2011 transactions.")
    parser.add_argument("--days", "-d", type=int, default=7, help="Number of real calendar days to replay per run")
    parser.add_argument("--reset", action="store_true", help="Reset transactions table back to the 2011-10-01 baseline")
    parser.add_argument("--no-publish", action="store_true", help="Skip publishing a features-updates Pub/Sub event after replay")
    args = parser.parse_args()

    project = os.getenv("GCP_PROJECT", "anna-ml-pipeline")
    if args.reset:
        reset_replay(project_id=project)
    else:
        replay_next_window(days=args.days, project_id=project, publish=not args.no_publish)
