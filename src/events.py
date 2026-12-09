import json
import logging
import os

logger = logging.getLogger(__name__)


def publish_event(topic_name: str, payload: dict, project_id: str | None = None) -> str:
    """Publishes a JSON event message to a Google Cloud Pub/Sub topic."""
    from google.cloud import pubsub_v1

    resolved_project = project_id or os.getenv("GCP_PROJECT", "anna-ml-pipeline")
    publisher = pubsub_v1.PublisherClient()
    topic_path = publisher.topic_path(resolved_project, topic_name)

    data = json.dumps(payload).encode("utf-8")
    message_id = publisher.publish(topic_path, data).result()
    logger.info("Published event to Pub/Sub topic '%s' (message_id=%s)", topic_name, message_id)
    return message_id
