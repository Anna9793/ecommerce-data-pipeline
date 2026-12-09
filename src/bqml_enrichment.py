"""In-Database BigQuery ML orchestration service for catalog enrichment and vectorization."""

import os
import logging
import pandas as pd

from src.bq_queries import (
    build_text_enrichment_query,
    build_vector_embedding_query,
)

logger = logging.getLogger(__name__)


class BigQueryMLEnrichmentService:
    """
    In-Database Machine Learning & GenAI Service using Google BigQuery ML (BQML).
    Executes ML.GENERATE_TEXT (Gemini 1.5 Flash) for automated taxonomy categorization
    and ML.GENERATE_EMBEDDING (text-embedding-004) for in-warehouse vectorization.
    """

    def __init__(self, project_id: str | None = None, dataset_id: str = "retail_data"):
        self.project_id = project_id or os.getenv("GCP_PROJECT", "anna-ml-pipeline")
        self.dataset_id = dataset_id
        self.use_bigquery = os.getenv("USE_BIGQUERY", "false").lower() == "true"

    def execute_text_enrichment_job(self, source_table: str = "raw_products", target_table: str = "dim_products_enriched") -> None:
        """
        Executes BigQuery ML Gemini 1.5 Flash text enrichment query in-database.
        """
        if not self.use_bigquery:
            raise RuntimeError("BigQueryMLEnrichmentService requires cloud mode (USE_BIGQUERY=true).")
        try:
            from google.cloud import bigquery
            client = bigquery.Client(project=self.project_id)
            query = build_text_enrichment_query(
                project_id=self.project_id,
                dataset_id=self.dataset_id,
                source_table=source_table,
                target_table=target_table,
            )
            logger.info("Executing BigQuery ML Gemini text enrichment job in project %s...", self.project_id)
            query_job = client.query(query)
            query_job.result()
            logger.info("Successfully materialized %s.%s.%s in BigQuery.", self.project_id, self.dataset_id, target_table)
        except Exception as e:
            logger.error("BigQuery ML text enrichment job failed: %s", e)
            raise RuntimeError(f"BigQuery ML text enrichment job failed: {e}") from e

    def execute_vector_embedding_job(
        self,
        source_table: str = "dim_products_enriched",
        target_table: str = "product_catalog_vectors",
        publish: bool = True,
    ) -> None:
        """
        Executes BigQuery ML text-embedding-004 vector embedding query in-database.
        """
        if not self.use_bigquery:
            raise RuntimeError("BigQueryMLEnrichmentService requires cloud mode (USE_BIGQUERY=true).")
        try:
            from google.cloud import bigquery
            client = bigquery.Client(project=self.project_id)
            query = build_vector_embedding_query(
                project_id=self.project_id,
                dataset_id=self.dataset_id,
                source_table=source_table,
                target_table=target_table,
            )
            logger.info("Executing BigQuery ML vector embedding job in project %s...", self.project_id)
            query_job = client.query(query)
            query_job.result()
            logger.info("Successfully materialized %s.%s.%s in BigQuery.", self.project_id, self.dataset_id, target_table)
        except Exception as e:
            logger.error("BigQuery ML vector embedding job failed: %s", e)
            raise RuntimeError(f"BigQuery ML vector embedding job failed: {e}") from e

        if publish:
            from src.events import publish_event

            publish_event(
                "catalog-updates",
                {
                    "event": "catalog_vectors_updated",
                    "table": f"{self.dataset_id}.{target_table}",
                },
                project_id=self.project_id,
            )

    def execute_catalog_vectorization_pipeline(self) -> None:
        """
        Executes the complete in-database BQML pipeline:
        1. raw_products -> dim_products_enriched (Gemini)
        2. dim_products_enriched -> product_catalog_vectors (Embeddings)
        """
        self.execute_text_enrichment_job()
        self.execute_vector_embedding_job()

    def fetch_catalog_vectors(self) -> pd.DataFrame:
        """
        Fetches the precomputed product vectors from BigQuery table product_catalog_vectors.
        """
        if not self.use_bigquery:
            raise RuntimeError("BigQueryMLEnrichmentService requires cloud mode (USE_BIGQUERY=true).")
        try:
            from google.cloud import bigquery
            client = bigquery.Client(project=self.project_id)
            query = f"""
                SELECT stock_code, description, category, unit_price, document_text, embedding
                FROM `{self.project_id}.{self.dataset_id}.product_catalog_vectors`
            """
            return client.query(query).to_dataframe()
        except Exception as e:
            logger.error("Failed to fetch product catalog vectors from BigQuery: %s", e)
            raise RuntimeError(f"Failed to fetch product catalog vectors from BigQuery: {e}") from e
