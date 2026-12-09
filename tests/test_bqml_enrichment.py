import pytest
import pandas as pd
from unittest.mock import patch, MagicMock
from src.bqml_enrichment import BigQueryMLEnrichmentService
from src.bq_queries import (
    STANDARD_CATEGORIES,
    build_text_enrichment_query,
    build_vector_embedding_query,
)


def test_bqml_sql_query_generation():
    # 1. Text Enrichment SQL
    text_sql = build_text_enrichment_query(project_id="test-project", dataset_id="test_dataset")
    assert "ML.GENERATE_TEXT" in text_sql
    assert "test-project.test_dataset.gemini_flash_remote" in text_sql
    assert "application/json" in text_sql
    assert "ml_generate_text_llm_result" in text_sql
    assert "ml_generate_text_result" not in text_sql
    assert "ml_generate_text_status AS enrichment_status" in text_sql
    assert "COALESCE(JSON_EXTRACT_SCALAR" not in text_sql
    assert "dim_products_enriched" in text_sql
    for cat in STANDARD_CATEGORIES:
        assert cat in text_sql
    
    # 2. Vector Embedding SQL
    vector_sql = build_vector_embedding_query(project_id="test-project", dataset_id="test_dataset")
    assert "ML.GENERATE_EMBEDDING" in vector_sql
    assert "test-project.test_dataset.text_embedding_remote" in vector_sql
    assert "768 AS output_dimensionality" in vector_sql
    assert "WHERE category IS NOT NULL AND document_text IS NOT NULL" in vector_sql
    assert "product_catalog_vectors" in vector_sql


def test_bqml_fail_fast_when_not_in_cloud_mode():
    service = BigQueryMLEnrichmentService(project_id="test-project")
    service.use_bigquery = False

    with pytest.raises(RuntimeError, match="requires cloud mode"):
        service.execute_text_enrichment_job()

    with pytest.raises(RuntimeError, match="requires cloud mode"):
        service.execute_vector_embedding_job()

    with pytest.raises(RuntimeError, match="requires cloud mode"):
        service.fetch_catalog_vectors()


@patch("google.cloud.bigquery.Client")
def test_bqml_execute_jobs_fail_fast(mock_bq_client_class):
    mock_client = mock_bq_client_class.return_value
    mock_client.query.side_effect = Exception("BigQuery connection timeout / quota exceeded")

    service = BigQueryMLEnrichmentService(project_id="test-project")
    service.use_bigquery = True

    with pytest.raises(RuntimeError, match="BigQuery ML text enrichment job failed"):
        service.execute_text_enrichment_job()

    with pytest.raises(RuntimeError, match="BigQuery ML vector embedding job failed"):
        service.execute_vector_embedding_job()

    with pytest.raises(RuntimeError, match="Failed to fetch product catalog vectors"):
        service.fetch_catalog_vectors()


@patch("src.events.publish_event")
@patch("google.cloud.bigquery.Client")
def test_bqml_execute_jobs_in_database(mock_bq_client_class, mock_publish_event):
    mock_client = mock_bq_client_class.return_value
    mock_query_job = MagicMock()
    mock_client.query.return_value = mock_query_job

    service = BigQueryMLEnrichmentService(project_id="test-project")
    service.use_bigquery = True

    # 1. Full in-database pipeline (text enrichment + vector embedding)
    service.execute_catalog_vectorization_pipeline()
    assert mock_client.query.call_count == 2
    assert mock_query_job.result.call_count == 2
    mock_publish_event.assert_called_once()
    assert mock_publish_event.call_args[0][0] == "catalog-updates"
    assert mock_publish_event.call_args[1]["project_id"] == "test-project"

    # 2. Fetch vectors
    mock_df = pd.DataFrame([{"stock_code": "A1", "embedding": [0.1] * 768}])
    mock_query_job.to_dataframe.return_value = mock_df
    fetched = service.fetch_catalog_vectors()
    assert len(fetched) == 1


@patch("scripts.sync_product_vectors.execute_batch")
@patch("scripts.sync_product_vectors.BigQueryMLEnrichmentService")
@patch("scripts.sync_product_vectors.get_connection")
@patch("scripts.sync_product_vectors.init_pgvector_table")
def test_sync_product_vectors_success(mock_init_pg, mock_get_conn, mock_service_class, mock_execute_batch, monkeypatch):
    monkeypatch.setenv("USE_BIGQUERY", "true")
    mock_service = mock_service_class.return_value
    mock_service.fetch_catalog_vectors.return_value = pd.DataFrame([
        {
            "stock_code": "85123A",
            "description": "WHITE HANGING HEART T-LIGHT HOLDER",
            "category": "Home Decor & Lighting",
            "unit_price": 2.55,
            "document_text": "Product: WHITE HANGING HEART T-LIGHT HOLDER...",
            "embedding": [0.05] * 768
        }
    ])
    
    mock_conn = MagicMock()
    mock_cursor = MagicMock()
    mock_get_conn.return_value = mock_conn
    mock_conn.cursor.return_value = mock_cursor

    from scripts.sync_product_vectors import sync_product_vectors
    sync_product_vectors()

    assert mock_service.fetch_catalog_vectors.called
    assert mock_execute_batch.called
    assert mock_cursor.close.called
    assert mock_conn.commit.called


@patch("scripts.sync_product_vectors.BigQueryMLEnrichmentService")
@patch("scripts.sync_product_vectors.get_connection")
@patch("scripts.sync_product_vectors.init_pgvector_table")
def test_sync_product_vectors_postgres_fail_fast(mock_init_pg, mock_get_conn, mock_service_class, monkeypatch):
    monkeypatch.setenv("USE_BIGQUERY", "true")
    mock_service = mock_service_class.return_value
    mock_service.fetch_catalog_vectors.return_value = pd.DataFrame([
        {
            "stock_code": "85123A",
            "description": "WHITE HANGING HEART T-LIGHT HOLDER",
            "category": "Home Decor & Lighting",
            "unit_price": 2.55,
            "document_text": "Product: WHITE HANGING HEART T-LIGHT HOLDER...",
            "embedding": [0.05] * 768
        }
    ])
    mock_get_conn.side_effect = Exception("Connection refused to PostgreSQL")

    from scripts.sync_product_vectors import sync_product_vectors
    with pytest.raises(Exception, match="Connection refused to PostgreSQL"):
        sync_product_vectors()

