import os
import logging
from typing import Optional, Dict, Any
import pandas as pd
from sklearn.model_selection import train_test_split

from config.paths import (
    SEGMENTATION_MODEL_PKL,
    CUSTOMER_CLUSTERS,
    CLUSTER_PROFILE,
)
from config.schema import ClusteringConfig
from src.gold import load_gold
from src.clustering import run_clustering
from src.utils.tracker import VertexExperimentTracker

logger = logging.getLogger(__name__)


def run_clustering_pipeline(
    config: ClusteringConfig,
    df: Optional[pd.DataFrame] = None
) -> Dict[str, Any]:
    """Executes the end-to-end Medallion customer segmentation training and batch scoring pipeline."""
    logger.info("Starting Medallion clustering training pipeline")

    tracker = VertexExperimentTracker(experiment_name=config.experiment_name)

    # 1. Load customer feature store
    if df is None:
        use_bq = os.getenv("USE_BIGQUERY", "false").lower() == "true"
        df = load_gold(use_bigquery=use_bq)

    # 2. Train / Test Split (for unbiased hyperparameter selection)
    train_df, test_df = train_test_split(
        df,
        test_size=config.test_size,
        random_state=config.random_state
    )
    train_df = train_df.copy()

    # 3. Model Training, Evaluation, and Vertex AI Tracking
    with tracker.start_run(run_name="customer_segmentation_kmeans"):
        logger.info("Executing clustering training run in Vertex AI Experiments")

        model, best_k, metrics, profile, figures = run_clustering(
            train_df=train_df,
            feature_columns=config.features,
            cluster_range=config.cluster_range,
            random_state=config.random_state
        )

        tracker.log_metrics(metrics)
        tracker.log_params({
            "feature_set": ",".join(config.features),
            "n_clusters": int(best_k),
            "random_state": config.random_state,
            "test_size": config.test_size
        })

        for fig_name, fig in figures.items():
            tracker.log_figure(fig, fig_name)

        # Enforce model inference contract before persistence and registration
        if not hasattr(model, "cluster_labels_") or not isinstance(model.cluster_labels_, dict):
            raise ValueError(
                "Model Contract Violation: El modelo de segmentación no contiene "
                "el atributo obligatorio 'cluster_labels_'. Registro abortado."
            )

        tracker.save_and_register_model(
            model=model,
            model_name="customer_segmentation_model",
            local_path=SEGMENTATION_MODEL_PKL
        )

    # 4. Batch Scoring & Persistence (Local CSV + BigQuery)
    scored_customers = df.copy()
    scored_customers["cluster"] = model.predict(scored_customers[config.features])
    scored_customers["segment"] = scored_customers["cluster"].map(profile["segment"])
    save_clustering_outputs(profile, scored_df=scored_customers)

    logger.info("Clustering pipeline completed successfully")
    return {
        "status": "registered",
        "model_name": "customer_segmentation_model",
        "best_k": int(best_k),
        "silhouette_score": float(metrics["silhouette_score"])
    }


def save_clustering_outputs(profile: pd.DataFrame, scored_df: Optional[pd.DataFrame] = None):
    """Persists cluster profile and scored customers to local CSV and BigQuery."""
    logger.info("Saving cluster profile to %s", CLUSTER_PROFILE)
    profile.to_csv(CLUSTER_PROFILE)

    if scored_df is not None:
        logger.info("Saving batch customer segmentation to %s", CUSTOMER_CLUSTERS)
        scored_df.to_csv(CUSTOMER_CLUSTERS, index=False)

        if os.getenv("USE_BIGQUERY", "false").lower() == "true":
            project_id = os.getenv("GCP_PROJECT", "anna-ml-pipeline")
            destination_table = "retail_data.customer_segments"
            logger.info("Exporting %d scored customers to BigQuery: %s", len(scored_df), destination_table)
            try:
                import pandas_gbq
                bq_df = scored_df.copy()
                if "customer_id" in bq_df.columns:
                    bq_df["customer_id"] = bq_df["customer_id"].astype(str)
                pandas_gbq.to_gbq(
                    bq_df,
                    destination_table=destination_table,
                    project_id=project_id,
                    if_exists="replace"
                )
                logger.info("Successfully exported batch customer segments to BigQuery table %s", destination_table)
            except Exception as e:
                logger.error("Failed to export customer segments to BigQuery: %s", e)
                raise
