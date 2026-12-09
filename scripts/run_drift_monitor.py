"""Drift monitoring and automated retraining worker for Cloud Run Jobs batch execution."""

import os
import sys
import logging
from typing import Any

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

logger = logging.getLogger(__name__)


def evaluate_drift_and_retrain() -> dict[str, Any]:
    """
    Core business logic for MLOps drift evaluation and retraining trigger.
    Reusable across CLI batch executions (Cloud Run Jobs) and API endpoints.
    """
    from src.monitoring import calculate_feature_drift
    from scripts.train_on_vertex import submit_vertex_training_job

    logger.info("Starting automated feature drift evaluation...")
    report = calculate_feature_drift()

    if report["drift_detected"]:
        logger.warning("🚨 Data drift detected! Launching automated retraining pipeline on Vertex AI...")
        job_name = submit_vertex_training_job()
        project_id = os.getenv("GCP_PROJECT", "anna-ml-pipeline")
        location = os.getenv("GCP_LOCATION", "us-central1")
        console_url = f"https://console.cloud.google.com/vertex-ai/pipelines/locations/{location}/runs/{job_name}?project={project_id}"
        
        logger.info("✅ Retraining job submitted successfully: %s", job_name)
        return {
            "status": "drift_detected",
            "message": "Data drift detected! Retraining pipeline submitted successfully.",
            "drift_details": report,
            "job_name": job_name,
            "console_url": console_url
        }
    else:
        logger.info("✅ Production features are healthy. No retraining triggered.")
        return {
            "status": "healthy",
            "message": "Features are healthy. Retraining is not required.",
            "drift_details": report
        }


def main():
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(name)s - %(message)s")
    argparse.ArgumentParser(description="Evaluate feature drift and trigger Vertex AI retraining if needed.").parse_args()

    try:
        result = evaluate_drift_and_retrain()
        logger.info("Drift monitor completed: status=%s", result["status"])
        if result["status"] == "drift_detected":
            logger.info("Vertex AI Console URL: %s", result["console_url"])
    except Exception:
        logger.exception("Drift monitoring batch job failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
