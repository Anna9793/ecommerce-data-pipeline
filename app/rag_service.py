import os
import json
import logging
from functools import lru_cache
from typing import Optional, List
import vertexai
from vertexai.language_models import TextEmbeddingModel, TextEmbeddingInput
from vertexai.generative_models import GenerativeModel, GenerationConfig
from app.db_postgres import search_product_catalog_pgvector
from app.schemas import AdvisorLLMOutput

logger = logging.getLogger(__name__)

# ==========================================
# Product Advisor RAG Service (GiftShop UK)
# ==========================================

STORE_NAME = "GiftShop UK Boutique"
STORE_DESCRIPTION = "specialized boutique gift, vintage tea sets, home decor, ambient lighting, and holiday lifestyle shop"
SYSTEM_INSTRUCTION = (
    f"You are a personal shopper for {STORE_NAME}, a {STORE_DESCRIPTION}. "
    "Recommend the retrieved catalog candidates based on the customer's query and budget. "
    "When conversation_history is provided, use it to understand follow-up requests naturally. "
    "All catalog prices are in British Pounds (GBP, £) — always format prices with £, never $. "
    "If the customer asks for items the store does not sell, politely explain our specialty "
    "and recommend the closest matches from the provided candidates. "
    "Only reference stock_code values present in the provided candidates."
)


def _build_retrieval_query(query_text: str, history: Optional[list[dict]]) -> str:
    """Appends recent user turns to keep follow-up vector searches grounded."""
    if not history:
        return query_text
    recent_user_turns = [m["content"] for m in history if m.get("role") == "user"][-2:]
    if not recent_user_turns:
        return query_text
    return " | ".join(recent_user_turns + [query_text])


class ProductAdvisorService:
    def __init__(self):
        self.project_id = os.getenv("GCP_PROJECT", "anna-ml-pipeline")
        self.embedding_model = None
        self.gemini_model = None

        if os.getenv("USE_BIGQUERY", "false").lower() == "true":
            vertexai.init(project=self.project_id, location="us-central1")
            self.embedding_model = TextEmbeddingModel.from_pretrained("text-embedding-004")
            vertexai.init(project=self.project_id, location="global")
            self.gemini_model = GenerativeModel(
                "gemini-4-carbon",
                system_instruction=SYSTEM_INSTRUCTION,
            )

    def get_query_embedding(self, query_text: str) -> List[float]:
        """Generates a 768-dimensional embedding for user query using Vertex AI text-embedding-004."""
        if not self.embedding_model:
            raise RuntimeError(
                "ProductAdvisorService requires cloud mode (USE_BIGQUERY=true) "
                "with Vertex AI initialized."
            )
        try:
            inputs = [TextEmbeddingInput(query_text, "RETRIEVAL_QUERY")]
            embeddings = self.embedding_model.get_embeddings(inputs)
            return embeddings[0].values
        except Exception as e:
            raise RuntimeError(f"Vertex AI query embedding failed: {e}") from e

    def search_products(self, query_text: str, budget_max: Optional[float] = None, top_k: int = 4) -> list:
        """Retrieves top products from pgvector filtered by optional budget."""
        query_vector = self.get_query_embedding(query_text)
        return search_product_catalog_pgvector(query_vector, budget_max=budget_max, top_k=top_k) or []

    def advise(
        self,
        query_text: str,
        budget_max: Optional[float] = None,
        top_k: int = 4,
        history: Optional[list[dict]] = None,
    ) -> dict:
        """
        Executes full RAG workflow for GiftShop UK:
        1. Retrieval: Vector search & catalog filtering
        2. Reasoning: Gemini generates personalized justifications per product
        """
        if not self.gemini_model:
            raise RuntimeError(
                "ProductAdvisorService requires cloud mode (USE_BIGQUERY=true) "
                "with Vertex AI Gemini initialized."
            )

        retrieval_query = _build_retrieval_query(query_text, history)
        retrieved_products = self.search_products(retrieval_query, budget_max=budget_max, top_k=top_k)
        logger.info(
            "RAG retrieval returned %d candidates (budget_max=%s)",
            len(retrieved_products),
            budget_max,
        )
        if not retrieved_products:
            return {
                "user_query": query_text,
                "budget_applied": budget_max,
                "intro_message": f"No matching products were found in {STORE_NAME} for \"{query_text}\".",
                "recommendations": [],
                "shopping_tip": "Try broadening your search terms or increasing your budget limit.",
            }
        
        prompt_payload = {
            "customer_query": query_text,
            "budget_max": budget_max,
            "conversation_history": (history or [])[-6:],
            "candidates": retrieved_products,
        }

        try:
            config = GenerationConfig(
                response_mime_type="application/json",
                response_schema=AdvisorLLMOutput.model_json_schema(),
            )
            response = self.gemini_model.generate_content(
                json.dumps(prompt_payload, indent=2),
                generation_config=config,
            )
            data = json.loads(response.text)

            justifications = {
                item["stock_code"]: item["why_recommended"]
                for item in data["recommendations"]
            }
            recs = [
                {
                    "stock_code": p["stock_code"],
                    "description": p["description"],
                    "category": p["category"],
                    "unit_price": p["unit_price"],
                    "similarity": p["similarity"],
                    "why_recommended": justifications[p["stock_code"]],
                }
                for p in retrieved_products
                if p["stock_code"] in justifications
            ]

            return {
                "user_query": query_text,
                "budget_applied": budget_max,
                "intro_message": data["intro_message"],
                "recommendations": recs,
                "shopping_tip": data["shopping_tip"],
            }
        except Exception as e:
            raise RuntimeError(f"Vertex AI Gemini advisor failed: {e}") from e


@lru_cache(maxsize=1)
def get_advisor_service() -> ProductAdvisorService:
    return ProductAdvisorService()
