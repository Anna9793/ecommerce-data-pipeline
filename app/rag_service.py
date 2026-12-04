import os
import json
import logging
from typing import Optional, List
from pydantic import BaseModel, Field
import vertexai
from vertexai.language_models import TextEmbeddingModel, TextEmbeddingInput
from vertexai.generative_models import GenerativeModel, GenerationConfig
from app.db_postgres import search_product_catalog_pgvector

logger = logging.getLogger(__name__)

# ==========================================
# 1. Pydantic Structured Output Schemas
# ==========================================

def _get_pydantic_schema(model_cls):
    """Safely extracts dictionary JSON schema from Pydantic model for Vertex AI SDK compatibility."""
    if hasattr(model_cls, "model_json_schema"):
        return model_cls.model_json_schema()
    elif hasattr(model_cls, "schema"):
        return model_cls.schema()
    return model_cls

from app.schemas import RecommendedProduct, ProductAdvisorResponse

# ==========================================
# 2. Product Advisor RAG Service
# ==========================================
# 2. Product Advisor RAG Service (GiftShop UK)
# ==========================================

STORE_NAME = "GiftShop UK Boutique"
STORE_DESCRIPTION = "specialized boutique gift, vintage tea sets, home decor, ambient lighting, and holiday lifestyle shop"
STORE_DEPARTMENTS = """
- Home Decor & Lighting (lanterns, candles, wall signs, clocks, vases)
- Kitchen & Dining (vintage tea sets, mugs, cake stands, tableware)
- Holiday & Seasonal (Christmas ornaments, festive decor, seasonal gifts)
- Storage & Accessories (tote bags, trinket boxes, cases)
- Party & Celebration (bunting, banners, party supplies)
- Kids & Toys (playful novelty items, plush toys, puzzles)
"""


class ProductAdvisorService:
    def __init__(self):
        self.project_id = os.getenv("GCP_PROJECT", "anna-ml-pipeline")
        
        use_bq = os.getenv("USE_BIGQUERY", "false").lower() == "true"
        if use_bq:
            try:
                vertexai.init(project=self.project_id, location="us-central1")
                self.embedding_model = TextEmbeddingModel.from_pretrained("text-embedding-004")
                self.gemini_model = GenerativeModel("gemini-1.5-flash")
            except Exception as e:
                logger.warning("Vertex AI initialization skipped in local test mode: %s", e)
                self.embedding_model = None
                self.gemini_model = None
        else:
            self.embedding_model = None
            self.gemini_model = None

    def get_query_embedding(self, query_text: str) -> Optional[List[float]]:
        """
        Generates a 768-dimensional embedding for user query using Vertex AI text-embedding-004.
        Fails fast if Vertex AI fails in cloud mode.
        """
        if self.embedding_model:
            try:
                inputs = [TextEmbeddingInput(query_text, "RETRIEVAL_QUERY")]
                embeddings = self.embedding_model.get_embeddings(inputs)
                return embeddings[0].values
            except Exception as e:
                logger.error("Vertex query embedding failed: %s", e)
                raise RuntimeError(f"Vertex AI query embedding failed: {e}") from e
                
        return None

    def search_products(self, query_text: str, budget_max: Optional[float] = None, top_k: int = 4) -> list:
        """Retrieves top products from pgvector filtered by optional budget."""
        if not self.embedding_model:
            logger.warning("Embedding model unavailable; returning empty product search results.")
            return []

        query_vector = self.get_query_embedding(query_text)
        if not query_vector:
            return []

        return search_product_catalog_pgvector(query_vector, budget_max=budget_max, top_k=top_k) or []

    def advise(self, query_text: str, budget_max: Optional[float] = None, top_k: int = 4) -> dict:
        """
        Executes full RAG workflow for GiftShop UK:
        1. Retrieval: Vector search & catalog filtering
        2. Reasoning: Gemini generates personalized justifications per product
        """
        retrieved_products = self.search_products(query_text, budget_max=budget_max, top_k=top_k)
        
        products_context = ""
        for idx, p in enumerate(retrieved_products, 1):
            doc_context = f" | Details: {p['document_text']}" if p.get("document_text") else ""
            products_context += (
                f"{idx}. Code: {p['stock_code']} | '{p['description']}' | "
                f"Category: {p['category']} | Price: ${p['unit_price']:.2f} | "
                f"Match Score: {p['similarity']*100:.1f}%{doc_context}\n"
            )

        prompt = f"""
        You are an expert E-Commerce Personal Shopper & Product Advisor Agent for '{STORE_NAME}', a {STORE_DESCRIPTION}.
        
        STORE SPECIALTY & DEPARTMENTS:
        {STORE_DEPARTMENTS}
        
        CUSTOMER SEARCH QUERY: "{query_text}"
        APPLIED BUDGET LIMIT: {f"${budget_max:.2f}" if budget_max else "None specified"}
        
        RETRIEVED CATALOG CANDIDATES (Retrieved via store catalog semantic search):
        {products_context}
        
        INSTRUCTIONS:
        1. Write a friendly, engaging intro message tailored to '{STORE_NAME}'. If the customer asked for items our store does not sell, politely clarify our store's specialty and recommend the closest high-quality match from our catalog.
        2. For each retrieved product, provide a specific justification ('why_recommended') explaining why it perfectly matches their search.
        3. Provide an insightful 'shopping_tip' aligned with '{STORE_NAME}' products (e.g. holiday gift wrapping, ambient lighting, or tea set care).
        """
        
        try:
            if not self.gemini_model:
                raise ValueError("Gemini model not initialized.")
                
            config = GenerationConfig(
                response_mime_type="application/json",
                response_schema=_get_pydantic_schema(ProductAdvisorResponse)
            )
            response = self.gemini_model.generate_content(prompt, generation_config=config)
            data = json.loads(response.text)
            
            # Merge vector similarity scores into final structure
            recs = []
            for item in data.get("recommendations", []):
                recs.append({
                    "stock_code": item.get("stock_code", ""),
                    "description": item.get("description", ""),
                    "category": item.get("category", "Gifts & Living"),
                    "unit_price": float(item.get("unit_price", 0.0)),
                    "similarity": float(item.get("similarity", 0.85)),
                    "why_recommended": item.get("why_recommended", "Matches your search criteria.")
                })
                
            return {
                "store_name": STORE_NAME,
                "user_query": query_text,
                "budget_applied": budget_max,
                "intro_message": data.get("intro_message", f"Welcome to {STORE_NAME}! Here are our top handpicked recommendations:"),
                "recommendations": recs if recs else retrieved_products,
                "shopping_tip": data.get("shopping_tip", "Pair with coordinating accessories for a memorable gift!")
            }
        except Exception as e:
            logger.warning("Advisor LLM reasoning failed: %s. Using deterministic RAG output.", e)
            recs = []
            for p in retrieved_products:
                recs.append({
                    "stock_code": p["stock_code"],
                    "description": p["description"],
                    "category": p.get("category", "Gifts & Living"),
                    "unit_price": p["unit_price"],
                    "similarity": p.get("similarity", 0.85),
                    "why_recommended": f"A top-tier {p.get('category', 'selection')} from {STORE_NAME} that fits your query '{query_text}'."
                })
            return {
                "store_name": STORE_NAME,
                "user_query": query_text,
                "budget_applied": budget_max,
                "intro_message": f"Welcome to {STORE_NAME}! Here are top options matching your search for \"{query_text}\":",
                "recommendations": recs,
                "shopping_tip": "Check out our newest vintage arrivals updated weekly!"
            }
