"""Retrains clustering and/or churn models and triggers hot model reload on api-service."""

import logging
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import requests
from config.loader import load_config
from config.paths import EXPERIMENT_CONFIG_PATH

logger = logging.getLogger(__name__)
VALID_TARGETS = {"all", "churn", "clustering"}


def run_retrain(target: str = "all") -> None:
    """Runs the selected training pipeline(s) and reloads api-service models if API_SERVICE_URL is set."""
    if target not in VALID_TARGETS:
        raise ValueError(f"Invalid retrain target '{target}'. Must be one of {sorted(VALID_TARGETS)}.")

    config = load_config(EXPERIMENT_CONFIG_PATH)

    if target in ("clustering", "all"):
        from src.pipelines.clustering_pipeline import run_clustering_pipeline

        logger.info("Running clustering retraining pipeline...")
        run_clustering_pipeline(config.clustering)

    if target in ("churn", "all"):
        from src.pipelines.churn_pipeline import run_churn_pipeline

        logger.info("Running churn retraining pipeline...")
        run_churn_pipeline(config.churn)

    api_url = os.getenv("API_SERVICE_URL")
    if api_url:
        reload_url = f"{api_url.rstrip('/')}/reload-models"
        logger.info("Triggering hot model reload at %s...", reload_url)
        response = requests.post(reload_url, timeout=30)
        response.raise_for_status()
        logger.info("Successfully triggered model reload on api-service.")


def main() -> None:
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(name)s - %(message)s")
    parser = argparse.ArgumentParser(description="Retrain production ML models and reload api-service.")
    parser.add_argument(
        "--target",
        choices=["all", "churn", "clustering"],
        default="all",
        help="Which model pipeline(s) to retrain.",
    )
    args = parser.parse_args()
    run_retrain(target=args.target)


if __name__ == "__main__":
    main()
