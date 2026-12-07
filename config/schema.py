from pydantic import BaseModel, Field
from typing import List


class ClusteringConfig(BaseModel):
    experiment_name: str = "customer_segmentation"
    feature_version: str = "clustering_v1"
    features: List[str] = ["recency", "frequency", "avg_order_value"]
    cluster_range: List[int] = [4]
    random_state: int = 42
    test_size: float = Field(0.2, gt=0.0, lt=1.0)


class ChurnConfig(BaseModel):
    experiment_name: str = "customer_churn"
    feature_version: str = "churn_v1"
    cutoff_days: int = Field(90, ge=1)
    test_size: float = Field(0.2, gt=0.0, lt=1.0)
    random_state: int = 42
    classification_threshold: float = Field(0.40, ge=0.0, le=1.0)
    auto_optimize_threshold: bool = True
    features: List[str] = [
        "recency",
        "frequency",
        "avg_order_value",
        "spending_velocity",
        "cancellation_rate",
        "preferred_shopping_hour",
    ]


class ExperimentConfig(BaseModel):
    clustering: ClusteringConfig = Field(default_factory=ClusteringConfig)
    churn: ChurnConfig = Field(default_factory=ChurnConfig)


