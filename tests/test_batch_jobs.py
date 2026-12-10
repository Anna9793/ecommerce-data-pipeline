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


def test_get_api_service_url_uses_env_var(monkeypatch):
    from scripts.train_on_vertex import get_api_service_url

    monkeypatch.setenv("API_SERVICE_URL", "https://api.example.com/")
    assert get_api_service_url("test-proj") == "https://api.example.com"


@patch("google.auth.transport.requests.AuthorizedSession")
@patch("google.auth.default")
def test_get_api_service_url_via_rest_api(mock_auth_default, mock_authed_session, monkeypatch):
    from scripts.train_on_vertex import get_api_service_url

    monkeypatch.delenv("API_SERVICE_URL", raising=False)
    mock_auth_default.return_value = (MagicMock(), "test-proj")
    mock_resp = mock_authed_session.return_value.get.return_value
    mock_resp.json.return_value = {"uri": "https://api-service-xyz.a.run.app"}

    uri = get_api_service_url("test-proj", location="us-central1")

    assert uri == "https://api-service-xyz.a.run.app"
    mock_authed_session.return_value.get.assert_called_once_with(
        "https://us-central1-run.googleapis.com/v2/projects/test-proj/locations/us-central1/services/api-service",
        timeout=15,
    )
    assert mock_resp.raise_for_status.called


@patch("scripts.train_on_vertex.aiplatform")
@patch("scripts.train_on_vertex.get_api_service_url")
def test_submit_vertex_training_job_submits_custom_job(mock_get_url, mock_aiplatform):
    from scripts.train_on_vertex import submit_vertex_training_job

    mock_get_url.return_value = "https://api-service-xyz.a.run.app"
    mock_job = mock_aiplatform.CustomJob.return_value
    mock_job.name = "projects/test/locations/us-central1/customJobs/churn-123"

    job_name = submit_vertex_training_job()

    assert job_name == "projects/test/locations/us-central1/customJobs/churn-123"
    job_kwargs = mock_aiplatform.CustomJob.call_args[1]
    container_spec = job_kwargs["worker_pool_specs"][0]["container_spec"]
    assert container_spec["command"] == ["python", "scripts/run_retrain.py", "--target", "all"]
    assert container_spec["image_uri"].endswith("pipeline-image:latest")
    assert {"name": "API_SERVICE_URL", "value": "https://api-service-xyz.a.run.app"} in container_spec["env"]
    assert mock_job.submit.called


@patch("requests.post")
@patch("src.pipelines.churn_pipeline.run_churn_pipeline")
@patch("src.pipelines.clustering_pipeline.run_clustering_pipeline")
def test_run_retrain_runs_both_pipelines_and_reloads_api(mock_clustering, mock_churn, mock_post, monkeypatch):
    from scripts.run_retrain import run_retrain

    monkeypatch.setenv("API_SERVICE_URL", "https://api.example.com/")
    run_retrain("all")

    assert mock_clustering.call_count == 1
    assert mock_churn.call_count == 1
    mock_post.assert_called_once_with("https://api.example.com/reload-models", timeout=30)
    assert mock_post.return_value.raise_for_status.called


@patch("google.cloud.bigquery.Client")
def test_prepare_churn_data_loads_bigquery_clean_transactions_in_cloud_mode(mock_bq_client, monkeypatch):
    import pandas as pd
    from src.pipelines.churn_pipeline import prepare_churn_data

    monkeypatch.setenv("USE_BIGQUERY", "true")
    monkeypatch.setenv("GCP_PROJECT", "test-proj")

    mock_df = pd.DataFrame([
        {
            "invoice_no": "1001",
            "customer_id": "C1",
            "invoice_date": pd.Timestamp("2011-06-01 10:00:00", tz="UTC"),
            "quantity": 2,
            "order_value": 20.0,
            "invoice_hour": 10,
        },
        {
            "invoice_no": "1002",
            "customer_id": "C1",
            "invoice_date": pd.Timestamp("2011-11-15 11:00:00", tz="UTC"),
            "quantity": 1,
            "order_value": 15.0,
            "invoice_hour": 11,
        },
        {
            "invoice_no": "1003",
            "customer_id": "C2",
            "invoice_date": pd.Timestamp("2011-05-01 14:00:00", tz="UTC"),
            "quantity": 3,
            "order_value": 30.0,
            "invoice_hour": 14,
        },
    ])
    mock_client = mock_bq_client.return_value
    mock_client.query.return_value.to_dataframe.return_value = mock_df

    X, y, training_df = prepare_churn_data(cutoff_days=90, feature_cols=["recency", "frequency", "avg_order_value"])

    assert len(X) == 2
    assert list(y) == [0, 1]
    assert "test-proj.retail_data.clean_transactions" in mock_client.query.call_args[0][0]
