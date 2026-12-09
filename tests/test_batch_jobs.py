import pytest
from unittest.mock import patch, MagicMock
from scripts.sync_all import sync_all
from scripts.run_drift_monitor import evaluate_drift_and_retrain


# ==============================================================================
# 1. Tests for scripts/sync_all.py
# ==============================================================================

@patch("scripts.sync_all.sync_feature_store")
@patch("scripts.sync_all.sync_product_vectors")
def test_sync_all_success(mock_sync_vectors, mock_sync_features):
    results = sync_all()
    assert mock_sync_features.called
    assert mock_sync_vectors.called
    assert results["features"]["status"] == "success"
    assert results["vectors"]["status"] == "success"
    assert "total_duration_seconds" in results


@patch("scripts.sync_all.sync_feature_store")
def test_sync_all_feature_failure_fail_fast(mock_sync_features):
    mock_sync_features.side_effect = RuntimeError("PostgreSQL down")
    with pytest.raises(RuntimeError, match="Feature store synchronization failed"):
        sync_all()


@patch("scripts.sync_all.sync_feature_store")
@patch("scripts.sync_all.sync_product_vectors")
def test_sync_all_vector_failure_fail_fast(mock_sync_vectors, mock_sync_features):
    mock_sync_vectors.side_effect = RuntimeError("PostgreSQL pgvector down")
    with pytest.raises(RuntimeError, match="Product vector synchronization failed"):
        sync_all()



# ==============================================================================
# 2. Tests for scripts/run_drift_monitor.py
# ==============================================================================

@patch("src.monitoring.calculate_feature_drift")
@patch("scripts.train_on_vertex.submit_vertex_training_job")
def test_run_drift_monitor_healthy(mock_submit, mock_drift):
    mock_drift.return_value = {"drift_detected": False, "p_value": 0.45}
    result = evaluate_drift_and_retrain()
    assert result["status"] == "healthy"
    assert not mock_submit.called


@patch("src.monitoring.calculate_feature_drift")
@patch("scripts.train_on_vertex.submit_vertex_training_job")
def test_run_drift_monitor_drift_triggers_retrain(mock_submit, mock_drift):
    mock_drift.return_value = {"drift_detected": True, "p_value": 0.005}
    mock_submit.return_value = "mock-vertex-job-xyz"
    result = evaluate_drift_and_retrain()
    assert result["status"] == "drift_detected"
    assert result["job_name"] == "mock-vertex-job-xyz"
    assert "console_url" in result
    assert mock_submit.called


@patch("src.events.publish_event")
@patch("scripts.simulate_stream.bigquery.Client")
def test_replay_next_window_inserts_chronological_batch(mock_bq_client, mock_publish_event):
    from datetime import datetime, timezone
    from scripts.simulate_stream import replay_next_window

    mock_client = mock_bq_client.return_value
    watermark_row = MagicMock(next_ts=datetime(2011, 10, 2, 10, 32, tzinfo=timezone.utc))
    watermark_job = MagicMock()
    watermark_job.result.return_value = [watermark_row]

    insert_job = MagicMock()
    insert_job.num_dml_affected_rows = 14658
    mock_client.query.side_effect = [watermark_job, insert_job]

    result = replay_next_window(days=7, project_id="test-proj")

    assert result["status"] == "success"
    assert result["rows_replayed"] == 14658
    assert result["window_start"] == "2011-10-02T10:32:00+00:00"
    assert result["window_end"] == "2011-10-09T10:32:00+00:00"
    assert mock_client.query.call_count == 2
    mock_publish_event.assert_called_once()
    assert mock_publish_event.call_args[0][0] == "features-updates"
    assert mock_publish_event.call_args[1]["project_id"] == "test-proj"


@patch("google.cloud.pubsub_v1.PublisherClient")
def test_publish_event_sends_json_payload(mock_publisher_cls):
    from src.events import publish_event

    mock_publisher = mock_publisher_cls.return_value
    mock_publisher.topic_path.return_value = "projects/test-proj/topics/features-updates"
    mock_publisher.publish.return_value.result.return_value = "msg-123"

    msg_id = publish_event("features-updates", {"event": "test"}, project_id="test-proj")

    assert msg_id == "msg-123"
    mock_publisher.topic_path.assert_called_once_with("test-proj", "features-updates")
    mock_publisher.publish.assert_called_once_with(
        "projects/test-proj/topics/features-updates",
        b'{"event": "test"}',
    )


@patch("scripts.simulate_stream.bigquery.Client")
def test_replay_next_window_when_queue_exhausted(mock_bq_client):
    from scripts.simulate_stream import replay_next_window

    mock_client = mock_bq_client.return_value
    watermark_job = MagicMock()
    watermark_job.result.return_value = [MagicMock(next_ts=None)]
    mock_client.query.return_value = watermark_job

    result = replay_next_window(days=7, project_id="test-proj")

    assert result["status"] == "completed"
    assert result["rows_replayed"] == 0
    assert mock_client.query.call_count == 1


def test_replay_next_window_rejects_invalid_days():
    from scripts.simulate_stream import replay_next_window

    with pytest.raises(ValueError, match="days must be at least 1"):
        replay_next_window(days=0)


@patch("scripts.simulate_stream.bigquery.Client")
def test_reset_replay_deletes_post_cutoff_rows(mock_bq_client):
    from scripts.simulate_stream import reset_replay

    mock_client = mock_bq_client.return_value
    delete_job = MagicMock()
    delete_job.num_dml_affected_rows = 14658
    mock_client.query.return_value = delete_job

    result = reset_replay(project_id="test-proj")

    assert result["status"] == "reset"
    assert result["rows_removed"] == 14658
    assert result["baseline_cutoff"] == "2011-10-01"
