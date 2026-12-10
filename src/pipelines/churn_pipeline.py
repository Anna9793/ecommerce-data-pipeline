import os
import logging
from pathlib import Path
from typing import Optional, Dict, Any
import pandas as pd

from config.paths import SILVER_RETAIL, CHURN_MODEL_PKL, CHURN_PREDICTIONS
from config.schema import ChurnConfig
from src.silver import run_silver
from src.gold import compute_gold_features
from src.churn_models import train_and_evaluate_churn_models
from src.utils.tracker import VertexExperimentTracker
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)


def prepare_churn_data(
    cutoff_days: int,
    feature_cols: list,
    df: Optional[pd.DataFrame] = None
):
    """
    Loads curated transactions and constructs the churn feature matrix X and target y
    using temporal cutoff splitting to prevent data leakage.
    """
    if df is None:
        if os.getenv("USE_BIGQUERY", "false").lower() == "true":
            from google.cloud import bigquery

            project_id = os.getenv("GCP_PROJECT", "anna-ml-pipeline")
            logger.info("Loading curated transactions from BigQuery Silver Layer (%s.retail_data.clean_transactions)", project_id)
            client = bigquery.Client(project=project_id)
            df = client.query(f"SELECT * FROM `{project_id}.retail_data.clean_transactions`").to_dataframe()
            df["invoice_date"] = pd.to_datetime(df["invoice_date"], utc=True).dt.tz_localize(None)
        else:
            logger.info("Loading curated transactions from Silver Layer (%s)", SILVER_RETAIL)
            if not SILVER_RETAIL.exists():
                run_silver()
            df = pd.read_csv(SILVER_RETAIL, parse_dates=["invoice_date"])
    else:
        logger.info("Using provided DataFrame for training")
        if "invoice_date" in df.columns:
            df["invoice_date"] = pd.to_datetime(df["invoice_date"])

    max_date = df["invoice_date"].max()
    cutoff_date = max_date - pd.Timedelta(days=cutoff_days)
    logger.info("Cutoff date for churn split: %s", cutoff_date)

    feature_df = df[df["invoice_date"] < cutoff_date]
    future_df = df[df["invoice_date"] >= cutoff_date]
    logger.info("Historical feature rows: %d | Future target rows: %d", len(feature_df), len(future_df))

    # 1. Feature engineering on historical window (past)
    training_df = compute_gold_features(feature_df)

    # 2. Churn target labeling on evaluation window (future)
    # Churn = 1 if customer did not purchase in future window, 0 if active
    active_in_future = set(future_df["customer_id"].unique())
    training_df["churn"] = (~training_df["customer_id"].isin(active_in_future)).astype(int)

    X = training_df[feature_cols]
    y = training_df["churn"]
    return X, y, training_df


def run_churn_pipeline(
    config: ChurnConfig,
    df: Optional[pd.DataFrame] = None
) -> Dict[str, Any]:
    """Executes the end-to-end customer churn training, benchmarking, and batch prediction pipeline."""
    logger.info("Starting Customer Churn training pipeline")

    tracker = VertexExperimentTracker(experiment_name=config.experiment_name)

    # 1. Prepare data
    X, y, training_df = prepare_churn_data(
        df=df,
        cutoff_days=config.cutoff_days,
        feature_cols=config.features
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=y
    )

    # 2. Train and benchmark candidate models (Pure ML, tracker-agnostic)
    best_pipeline, best_f1, best_model_name, candidate_runs, figures, best_threshold = train_and_evaluate_churn_models(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        feature_cols=config.features,
        cutoff_days=config.cutoff_days,
        test_size=config.test_size,
        random_state=config.random_state,
        churn_rate=float(training_df["churn"].mean()),
        classification_threshold=config.classification_threshold,
        auto_optimize_threshold=config.auto_optimize_threshold
    )

    # 3. Log candidate benchmark runs & register winning model in Vertex AI Experiments
    for run_info in candidate_runs:
        model_name = run_info["model_name"]

        with tracker.start_run(run_name=model_name):
            tracker.log_params(run_info["params"])
            tracker.log_metrics(run_info["metrics"])

            if model_name == best_model_name:
                for fig_name, fig in figures.items():
                    tracker.log_figure(fig, fig_name)

                best_prob = best_pipeline.predict_proba(X_test)[:, 1]
                tracker.log_classification_metrics(
                    y_true=y_test,
                    y_pred=(best_prob >= best_threshold).astype(int),
                    y_prob=best_prob,
                    labels=("Active", "Churn"),
                    display_name="churn-evaluation"
                )

                tracker.save_and_register_model(
                    model=best_pipeline,
                    model_name="customer_churn_model",
                    local_path=CHURN_MODEL_PKL
                )

    # 4. Batch Customer Scoring & Persistence (Local CSV + BigQuery)
    scored_churn = training_df.copy()
    scored_churn["churn_probability"] = best_pipeline.predict_proba(X)[:, 1]
    scored_churn["churn_prediction"] = (scored_churn["churn_probability"] >= best_threshold).astype(int)
    save_churn_outputs(scored_churn)

    logger.info(
        "Customer churn pipeline completed successfully (winner: %s, F1=%.4f, threshold=%.4f)",
        best_model_name, best_f1, best_threshold
    )
    return {
        "status": "registered",
        "model_name": "customer_churn_model",
        "f1_score": float(best_f1),
        "decision_threshold": float(best_threshold)
    }


def save_churn_outputs(scored_df: pd.DataFrame):
    """Persists batch customer churn predictions to local CSV and BigQuery."""
    logger.info("Saving batch customer churn predictions to %s", CHURN_PREDICTIONS)
    scored_df.to_csv(CHURN_PREDICTIONS, index=False)

    if os.getenv("USE_BIGQUERY", "false").lower() == "true":
        project_id = os.getenv("GCP_PROJECT", "anna-ml-pipeline")
        destination_table = "retail_data.customer_churn_predictions"
        logger.info("Exporting %d churn-scored customers to BigQuery: %s", len(scored_df), destination_table)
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
            logger.info("Successfully exported churn predictions to BigQuery table %s", destination_table)
        except Exception as e:
            logger.error("Failed to export customer churn predictions to BigQuery: %s", e)
            raise
