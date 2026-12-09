import os
import logging
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from config.loader import load_config
from config.paths import EXPERIMENT_CONFIG_PATH

logger = logging.getLogger(__name__)

P_VALUE_THRESHOLD = 0.05
KS_STATISTIC_THRESHOLD = 0.10


def _get_monitored_features() -> list[str]:
    """Returns the ordered union of model features defined in experiment.yaml."""
    config = load_config(EXPERIMENT_CONFIG_PATH)
    return list(dict.fromkeys(config.clustering.features + config.churn.features))


def _load_baseline_and_target(project_id: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Loads baseline snapshot and live target feature tables from BigQuery."""
    if os.getenv("USE_BIGQUERY", "false").lower() != "true":
        raise RuntimeError(
            "Feature drift monitoring requires cloud mode (USE_BIGQUERY=true) "
            "or explicit baseline_df and target_df DataFrames."
        )

    from google.cloud import bigquery

    client = bigquery.Client(project=project_id)
    logger.info("Loading baseline and live customer features from BigQuery (%s)...", project_id)
    baseline_df = client.query(
        f"SELECT * FROM `{project_id}.retail_data.customer_features_baseline`"
    ).to_dataframe()
    target_df = client.query(
        f"SELECT * FROM `{project_id}.retail_data.customer_features`"
    ).to_dataframe()
    return baseline_df, target_df


def calculate_feature_drift(
    project_id: str | None = None,
    baseline_df: pd.DataFrame | None = None,
    target_df: pd.DataFrame | None = None,
    p_value_threshold: float = P_VALUE_THRESHOLD,
    ks_threshold: float = KS_STATISTIC_THRESHOLD,
) -> dict:
    """
    Computes two-sample Kolmogorov-Smirnov tests between the training baseline
    and live customer features. Flags drift only when both statistically
    significant (p_value < p_value_threshold) and practically meaningful
    (ks_statistic > ks_threshold).
    """
    if baseline_df is None or target_df is None:
        resolved_project = project_id or os.getenv("GCP_PROJECT", "anna-ml-pipeline")
        baseline_df, target_df = _load_baseline_and_target(resolved_project)

    if baseline_df.empty:
        raise RuntimeError("Baseline feature dataset is empty; cannot evaluate drift.")
    if target_df.empty:
        raise RuntimeError("Live target feature dataset is empty; cannot evaluate drift.")

    features_to_check = _get_monitored_features()
    missing_baseline = set(features_to_check) - set(baseline_df.columns)
    missing_target = set(features_to_check) - set(target_df.columns)
    if missing_baseline or missing_target:
        raise ValueError(
            f"Feature schema mismatch: missing in baseline={sorted(missing_baseline)}, "
            f"missing in target={sorted(missing_target)}"
        )

    results = {}
    drift_detected = False

    for feature in features_to_check:
        baseline_vals = baseline_df[feature].dropna().values
        target_vals = target_df[feature].dropna().values

        if len(baseline_vals) < 5 or len(target_vals) < 5:
            raise RuntimeError(
                f"Insufficient non-null samples for feature '{feature}' "
                f"(baseline={len(baseline_vals)}, target={len(target_vals)})."
            )

        stat, p_val = ks_2samp(baseline_vals, target_vals)
        has_drifted = bool(p_val < p_value_threshold and stat > ks_threshold)
        if has_drifted:
            drift_detected = True

        results[feature] = {
            "ks_statistic": round(float(stat), 4),
            "p_value": round(float(p_val), 6),
            "drifted": has_drifted,
            "baseline_mean": round(float(np.mean(baseline_vals)), 4),
            "target_mean": round(float(np.mean(target_vals)), 4),
        }

    return {
        "status": "Drift Detected" if drift_detected else "Healthy",
        "drift_detected": drift_detected,
        "baseline_samples": len(baseline_df),
        "target_samples": len(target_df),
        "features": results,
    }


if __name__ == "__main__":
    import argparse
    import json

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(name)s - %(message)s")
    argparse.ArgumentParser(description="Evaluate feature drift between baseline and live customer features.").parse_args()
    drift_report = calculate_feature_drift()
    print(json.dumps(drift_report, indent=2))
