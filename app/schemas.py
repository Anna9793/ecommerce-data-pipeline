from typing import Literal
from pydantic import BaseModel, Field

class ClusterFeatures(BaseModel):
    recency: float = Field(description="Days since last customer transaction")
    frequency: float = Field(description="Total number of purchases")
    avg_order_value: float = Field(description="Average order monetary value")

class ClusterPredictionRequest(BaseModel):
    customer_id: str | None = None
    recency: float | None = Field(None, ge=0.0)
    frequency: float | None = Field(None, ge=0.0)
    avg_order_value: float | None = Field(None, ge=0.0)

class ClusterPredictionResponse(BaseModel):
    customer_id: str | None = Field(None, description="Customer identifier")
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
    customer_id: str | None = None
    recency: float | None = Field(None, ge=0.0)
    frequency: float | None = Field(None, ge=0.0)
    avg_order_value: float | None = Field(None, ge=0.0)
    spending_velocity: float | None = Field(None, ge=0.0)
    cancellation_rate: float | None = Field(None, ge=0.0, le=1.0)
    preferred_shopping_hour: int | None = Field(None, ge=0, le=23)
    threshold: float | None = Field(None, ge=0.0, le=1.0, description="Custom decision threshold (default: 0.40)")

class ChurnPredictionResponse(BaseModel):
    customer_id: str | None = Field(None, description="Customer identifier")
    churn_probability: float = Field(description="Predicted churn probability between 0.0 and 1.0")
    is_churn: int = Field(description="Binary churn prediction (0 = active, 1 = churn)")
    threshold_applied: float = Field(0.40, description="Decision threshold applied for churn classification")

class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)

class ProductAdvisorRequest(BaseModel):
    query: str = Field(min_length=1, description="Customer natural language search query")
    budget_max: float | None = Field(None, gt=0.0, description="Optional maximum price filter")
    top_k: int = Field(4, ge=1, le=20, description="Number of products to retrieve")
    history: list[ChatMessage] = Field(
        default_factory=list,
        max_length=20,
        description="Recent conversation turns for multi-turn context",
    )

class ProductJustification(BaseModel):
    stock_code: str = Field(description="Product SKU code from the provided candidates")
    why_recommended: str = Field(description="1-2 sentences explaining why this matches the user's request")

class AdvisorLLMOutput(BaseModel):
    intro_message: str = Field(description="Natural, conversational reply to the customer")
    recommendations: list[ProductJustification] = Field(
        default_factory=list,
        description="Justifications for the matching candidate products",
    )
    shopping_tip: str = Field(
        default="",
        description="Optional short styling or gifting tip; return an empty string unless it adds genuine value",
    )

class RecommendedProduct(BaseModel):
    stock_code: str = Field(description="Product SKU code")
    description: str = Field(description="Product title")
    category: str = Field(description="Product category")
    unit_price: float = Field(description="Unit price in GBP")
    similarity: float = Field(description="Vector match similarity score between 0.0 and 1.0")
    why_recommended: str = Field(description="1-2 sentences explaining why this matches the user's request")

class ProductAdvisorResponse(BaseModel):
    user_query: str = Field(description="Original user search request")
    budget_applied: float | None = Field(default=None, description="Max budget constraint if applied, or None if not specified")
    intro_message: str = Field(description="Natural, conversational reply to the customer")
    recommendations: list[RecommendedProduct] = Field(description="List of top matching products with justifications")
    shopping_tip: str | None = Field(default=None, description="Optional helpful styling, gifting, or shopping tip")


class ToolCallTrace(BaseModel):
    step: int = Field(description="1-based agent loop iteration")
    tool_name: str = Field(description="Name of the tool invoked by Gemini")
    args: dict = Field(default_factory=dict, description="Arguments passed by Gemini to the tool")
    result: dict = Field(description="Structured JSON result returned by the tool")


class CRMAgentRequest(BaseModel):
    message: str = Field(min_length=1, description="CRM analyst prompt or question")
    history: list[ChatMessage] = Field(
        default_factory=list,
        max_length=20,
        description="Recent conversation turns for multi-turn context",
    )


class CRMAgentResponse(BaseModel):
    user_message: str = Field(description="Original analyst message")
    reply: str = Field(description="Final analysis, recommendation, or retention draft from the CRM Copilot")
    tool_trace: list[ToolCallTrace] = Field(
        default_factory=list,
        description="Chronological trace of tools executed by the agent during this turn",
    )

