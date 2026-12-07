from pydantic import BaseModel, Field
from typing import Optional, List

class ClusterFeatures(BaseModel):
    recency: float = Field(description="Days since last customer transaction")
    frequency: float = Field(description="Total number of purchases")
    avg_order_value: float = Field(description="Average order monetary value")

class ClusterPredictionRequest(BaseModel):
    customer_id: Optional[str] = None
    recency: Optional[float] = None
    frequency: Optional[float] = None
    avg_order_value: Optional[float] = None

class ClusterPredictionResponse(BaseModel):
    customer_id: Optional[str] = Field(None, description="Customer identifier")
    cluster: int = Field(description="Assigned RFM cluster index")
    label: str = Field(description="Human-readable RFM segment label")

class ChurnFeatures(BaseModel):
    recency: float = Field(description="Days since last customer transaction")
    frequency: float = Field(description="Total number of purchases")
    avg_order_value: float = Field(description="Average order monetary value")
    spending_velocity: float = Field(description="Recent vs historical spending ratio")
    cancellation_rate: float = Field(description="Ratio of cancelled orders")
    preferred_shopping_hour: int = Field(description="Peak shopping hour of day (0-23)")

class ChurnPredictionRequest(BaseModel):
    customer_id: Optional[str] = None
    recency: Optional[float] = None
    frequency: Optional[float] = None
    avg_order_value: Optional[float] = None
    spending_velocity: Optional[float] = None
    cancellation_rate: Optional[float] = None
    preferred_shopping_hour: Optional[int] = None
    threshold: Optional[float] = Field(None, ge=0.0, le=1.0, description="Custom decision threshold (default: 0.40)")

class ChurnPredictionResponse(BaseModel):
    customer_id: Optional[str] = None
    churn_probability: float
    is_churn: int
    threshold_applied: float = Field(0.40, description="Decision threshold applied for churn classification")

class ProductAdvisorRequest(BaseModel):
    query: str = Field(..., description="Customer natural language search query")
    budget_max: Optional[float] = Field(None, description="Optional maximum price filter")
    top_k: Optional[int] = Field(4, description="Number of products to retrieve")

class ProductJustification(BaseModel):
    stock_code: str = Field(description="Product SKU code from the provided candidates")
    why_recommended: str = Field(description="1-2 sentences explaining why this matches the user's request")

class AdvisorLLMOutput(BaseModel):
    intro_message: str = Field(description="Warm, helpful 1-2 sentence assistant opening")
    recommendations: List[ProductJustification] = Field(description="Justifications for the matching candidate products")
    shopping_tip: str = Field(description="A helpful styling, gifting, or shopping tip")

class RecommendedProduct(BaseModel):
    stock_code: str = Field(description="Product SKU code")
    description: str = Field(description="Product title")
    category: str = Field(description="Product category")
    unit_price: float = Field(description="Unit price in USD")
    similarity: float = Field(description="Vector match similarity score between 0.0 and 1.0")
    why_recommended: str = Field(description="1-2 sentences explaining why this matches the user's request")

class ProductAdvisorResponse(BaseModel):
    user_query: str = Field(description="Original user search request")
    budget_applied: Optional[float] = Field(default=None, description="Max budget constraint if applied, or None if not specified")
    intro_message: str = Field(description="Warm, helpful 1-2 sentence assistant opening")
    recommendations: List[RecommendedProduct] = Field(description="List of top matching products with justifications")
    shopping_tip: str = Field(description="A helpful styling, gifting, or shopping tip")

