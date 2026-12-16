from config.loader import load_config
from config.schema import ExperimentConfig, ClusteringConfig, ChurnConfig
from config.paths import EXPERIMENT_CONFIG_PATH


def test_load_production_config():
    """Verify that the production experiment.yaml loads and passes Pydantic validation."""
    config = load_config(EXPERIMENT_CONFIG_PATH)

    assert isinstance(config, ExperimentConfig)
    assert isinstance(config.clustering, ClusteringConfig)
    assert isinstance(config.churn, ChurnConfig)

    assert config.clustering.experiment_name == "customer_segmentation"
    assert config.clustering.features == ["recency", "frequency", "avg_order_value"]
    assert config.clustering.cluster_range == [4]
    assert config.clustering.random_state == 42
    assert config.clustering.test_size == 0.2

    assert config.churn.cutoff_days == 90
    assert config.churn.test_size == 0.2
    assert config.churn.random_state == 42
    assert config.churn.experiment_name == "customer_churn"
    assert "recency" in config.churn.features
