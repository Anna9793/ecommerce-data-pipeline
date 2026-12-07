import os
import sys
import random
import logging

# Ensure project root is in Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from google.cloud import bigquery

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# Real Customer IDs and products from the UCI Online Retail dataset (epoch ends 2011-12-09)
DATASET_EPOCH_DATE = "2011-12-09"
SAMPLE_CUSTOMER_IDS = ["17850", "13047", "12583", "13748", "15100", "15291", "14688", "17809", "15311", "16098"]
SAMPLE_COUNTRIES = ["United Kingdom", "France", "Germany", "Spain", "Netherlands"]
SAMPLE_PRODUCTS = [
    ("85123A", "WHITE HANGING HEART T-LIGHT HOLDER"),
    ("71053", "WHITE METAL LANTERN"),
    ("84406B", "CREAM CUPID HEARTS COAT HANGER"),
    ("22752", "JAM MAKING SET WITH JARS"),
    ("21730", "RED WOOLLY HATTIE SHOES"),
    ("22633", "FELTCRAFT PRINCESS CHARLOTTE DOLL"),
    ("22632", "HAND WARMER RED POLKA DOT"),
    ("22386", "JUMBO BAG PINK POLKA DOT"),
    ("84029G", "KNITTED UNION FLAG HOT WATER BOTTLE"),
]


def generate_mock_transactions(mode: str = "standard", num_records: int = 50) -> list[dict]:
    """
    Generates mock transactions matching the schema of retail_data.transactions.
    Supports standard, drift_cancellations, and drift_velocity modes.
    """
    cancel_prob = 0.40 if mode == "drift_cancellations" else 0.05
    rows = []

    for _ in range(num_records):
        stock, desc = random.choice(SAMPLE_PRODUCTS)
        is_cancel = random.random() < cancel_prob

        if is_cancel:
            qty = -random.randint(1, 5)
            inv_no = f"C{random.randint(536365, 581587)}"
        else:
            qty = random.randint(20, 100) if mode == "drift_velocity" else random.randint(1, 10)
            inv_no = str(random.randint(536365, 581587))

        price = round(
            random.uniform(15.0, 75.0) if mode == "drift_velocity" else random.uniform(0.5, 12.0),
            2,
        )
        # Keep dataset epoch date so recency = MAX(InvoiceDate) - last_purchase stays realistic
        inv_date = f"{DATASET_EPOCH_DATE} {random.randint(13, 23)}:{random.randint(10, 59)}:{random.randint(10, 59)}"

        rows.append({
            "InvoiceNo": inv_no,
            "StockCode": stock,
            "Description": desc,
            "Quantity": qty,
            "InvoiceDate": inv_date,
            "UnitPrice": price,
            "CustomerID": random.choice(SAMPLE_CUSTOMER_IDS),
            "Country": random.choice(SAMPLE_COUNTRIES),
        })

    return rows


def insert_transactions_to_bq(rows: list[dict], project_id: str = "anna-ml-pipeline") -> int:
    """Streams rows to the BigQuery transactions table."""
    client = bigquery.Client(project=project_id)
    table_id = f"{project_id}.retail_data.transactions"

    logging.info("Streaming %s records to BigQuery table: %s", len(rows), table_id)
    errors = client.insert_rows_json(table_id, rows)
    if errors:
        raise RuntimeError(f"BigQuery streaming failed: {errors}")

    logging.info("Streaming successfully completed.")
    return len(rows)


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Simulate real-time transactions ingestion stream for GiftShop UK.")
    parser.add_argument("--mode", type=str, default="standard", choices=["standard", "drift_cancellations", "drift_velocity"], help="Simulation mode")
    parser.add_argument("--records", "-n", type=int, default=10, help="Number of records to simulate")
    parser.add_argument("--dry-run", action="store_true", help="Print sample records locally without calling BigQuery")
    args = parser.parse_args()

    project = os.getenv("GCP_PROJECT", "anna-ml-pipeline")
    logging.info("Simulating transactions for GiftShop UK (mode: %s, records: %d)...", args.mode, args.records)
    rows = generate_mock_transactions(mode=args.mode, num_records=args.records)

    if args.dry_run:
        print("\n--- [DRY RUN: GiftShop UK Transactions Preview] ---")
        for i, row in enumerate(rows[:5], 1):
            print(f"[{i}] {json.dumps(row, indent=2)}")
        if len(rows) > 5:
            print(f"... and {len(rows) - 5} more records.")
        print("---------------------------------------------------\n")
    else:
        insert_transactions_to_bq(rows, project_id=project)

