import logging
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from google.cloud import aiplatform

logger = logging.getLogger(__name__)


def get_api_service_url(project_id: str, location: str = "us-central1") -> str:
    """Resolves the live Cloud Run api-service URL via env override or Cloud Run v2 REST API."""
    env_url = os.getenv("API_SERVICE_URL")
    if env_url:
        return env_url.rstrip("/")

    import google.auth
    from google.auth.transport.requests import AuthorizedSession

    credentials, _ = google.auth.default()
    authed_session = AuthorizedSession(credentials)
    endpoint = f"https://{location}-run.googleapis.com/v2/projects/{project_id}/locations/{location}/services/api-service"
    response = authed_session.get(endpoint, timeout=15)
    response.raise_for_status()
    uri = response.json()["uri"]
    logger.info("Resolved live api-service URI: %s", uri)
    return uri


def submit_vertex_training_job(target: str = "all") -> str:
    """Submits a native Vertex AI CustomJob running model retraining inside the pipeline container image."""
    if target not in {"all", "churn", "clustering"}:
        raise ValueError(f"Invalid retrain target '{target}'. Must be one of ['all', 'churn', 'clustering'].")

    project_id = os.getenv("GCP_PROJECT", "anna-ml-pipeline")
    location = os.getenv("GCP_LOCATION", "us-central1")
    bucket_name = os.getenv("GCS_BUCKET", "anna-ml-pipeline-bucket")
    image_uri = os.getenv(
        "IMAGE_TAG",
        f"{location}-docker.pkg.dev/{project_id}/ecommerce-ml-pipeline/pipeline-image:latest",
    )

    api_url = get_api_service_url(project_id, location)

    logger.info("Initializing Vertex AI SDK for project: %s in %s", project_id, location)
    aiplatform.init(project=project_id, location=location, staging_bucket=f"gs://{bucket_name}")

    worker_pool_specs = [
        {
            "machine_spec": {"machine_type": "n1-standard-4"},
            "replica_count": 1,
            "container_spec": {
                "image_uri": image_uri,
                "command": ["python", "scripts/run_retrain.py", "--target", target],
                "env": [
                    {"name": "USE_BIGQUERY", "value": "true"},
                    {"name": "GCP_PROJECT", "value": project_id},
                    {"name": "GCS_BUCKET", "value": bucket_name},
                    {"name": "API_SERVICE_URL", "value": api_url},
                ],
            },
        }
    ]

    logger.info("Submitting Vertex AI CustomJob for %s retraining...", target)
    custom_job = aiplatform.CustomJob(
        display_name=f"ecommerce-retraining-{target}-job",
        worker_pool_specs=worker_pool_specs,
    )
    custom_job.submit()
    logger.info("Vertex AI CustomJob submitted successfully: %s", custom_job.name)
    return custom_job.name


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(name)s - %(message)s")
    parser = argparse.ArgumentParser(description="Submit a model retraining CustomJob to Vertex AI.")
    parser.add_argument(
        "--target",
        choices=["all", "churn", "clustering"],
        default="all",
        help="Which model pipeline(s) to retrain on Vertex AI.",
    )
    args = parser.parse_args()
    submit_vertex_training_job(target=args.target)
