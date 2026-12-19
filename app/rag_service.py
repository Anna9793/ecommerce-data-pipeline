import os
import json
import logging
from functools import lru_cache
from typing import Optional, List
import vertexai
from vertexai.language_models import TextEmbeddingModel, TextEmbeddingInput
from vertexai.generative_models import (
    GenerativeModel,
    GenerationConfig,
    Tool,
    FunctionDeclaration,
    ToolConfig,
    Content,
    Part,
)
from app.db_postgres import search_product_catalog_pgvector
from app.schemas import AdvisorLLMOutput

logger = logging.getLogger(__name__)

# ==========================================
# Product Advisor RAG Service (GiftShop UK)
# ==========================================

STORE_NAME = "GiftShop UK Boutique"
STORE_DESCRIPTION = "specialized boutique gift, vintage tea sets, home decor, ambient lighting, and holiday lifestyle shop"
SYSTEM_INSTRUCTION = (
    f"You are a friendly personal shopper for {STORE_NAME}, a {STORE_DESCRIPTION}. "
    "You have access to the `search_product_catalog` tool to search our catalog. "
    "Call `search_product_catalog` ONLY when the customer wants to discover, browse, or search for products, "
    "or asks for cheaper/alternative product options (translate follow-ups into a clean standalone query). "
    "For greetings, thanks, general questions, or follow-ups about products already shown in the conversation, "
    "respond naturally in plain text without calling `search_product_catalog`. "
    "All catalog prices are in British Pounds (GBP, £) — always format prices with £, never $. "
    "When returning product recommendations, only reference stock_code values present in the tool results, "
    "focus on the customer's latest topic, and leave `shopping_tip` empty unless it adds genuine value."
)

SEARCH_CATALOG_DECLARATION = FunctionDeclaration(
    name="search_product_catalog",
    description="Search the GiftShop UK product catalog using semantic vector search and optional budget limit.",
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Clean standalone product search query representing what the customer wants right now.",
            },
            "budget_max": {
                "type": "number",
                "description": (
                    "Optional maximum unit price in GBP (£). Pass 0 to explicitly remove any active "
                    "budget limit when the customer asks for pricier options or no budget cap."
                ),
            },
            "top_k": {
                "type": "integer",
                "description": "Optional number of matching products to return (1-10).",
            },
        },
        "required": ["query"],
    },
)
CATALOG_SEARCH_TOOL = Tool(function_declarations=[SEARCH_CATALOG_DECLARATION])


def _build_contents(
    query_text: str,
    budget_max: Optional[float],
    history: Optional[list[dict]],
) -> list[Content]:
    """Converts chat history and current turn into Vertex AI Content objects."""
    contents: list[Content] = []
    for msg in (history or [])[-20:]:
        role = "model" if msg.get("role") == "assistant" else "user"
        contents.append(Content(role=role, parts=[Part.from_text(str(msg["content"]))]))

    user_message = query_text
    if budget_max is not None:
        user_message = f"{query_text}\n[Active max budget filter: £{budget_max:.2f}]"
    contents.append(Content(role="user", parts=[Part.from_text(user_message)]))
    return contents


def _extract_first_function_call(response):
    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return None
    function_calls = getattr(candidates[0], "function_calls", None) or []
    return function_calls[0] if function_calls else None


class ProductAdvisorService:
    def __init__(
        self,
        embedding_model=None,
        gemini_model=None,
        catalog_search_fn=None,
    ):
        self.project_id = os.getenv("GCP_PROJECT", "anna-ml-pipeline")
        self.embedding_model = embedding_model
        self.gemini_model = gemini_model
        self.catalog_search_fn = catalog_search_fn or search_product_catalog_pgvector

        if (
            self.embedding_model is None
            and self.gemini_model is None
            and os.getenv("USE_BIGQUERY", "false").lower() == "true"
        ):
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
        return self.catalog_search_fn(query_vector, budget_max=budget_max, top_k=top_k) or []

    def advise(
        self,
        query_text: str,
        budget_max: Optional[float] = None,
        top_k: int = 4,
        history: Optional[list[dict]] = None,
    ) -> dict:
        """
        Executes conversational Agentic RAG using Gemini Function Calling:
        1. Gemini decides whether to reply directly or invoke `search_product_catalog`.
        2. When invoked, executes pgvector retrieval and returns structured recommendations.
        """
        if not self.gemini_model:
            raise RuntimeError(
                "ProductAdvisorService requires cloud mode (USE_BIGQUERY=true) "
                "with Vertex AI Gemini initialized."
            )

        contents = _build_contents(query_text, budget_max, history)

        try:
            first_response = self.gemini_model.generate_content(
                contents,
                tools=[CATALOG_SEARCH_TOOL],
            )
        except Exception as e:
            raise RuntimeError(f"Vertex AI Gemini advisor failed: {e}") from e

        call = _extract_first_function_call(first_response)
        if call is None:
            return {
                "user_query": query_text,
                "budget_applied": budget_max,
                "intro_message": (first_response.text or "").strip(),
                "recommendations": [],
                "shopping_tip": None,
            }

        args = dict(call.args or {})
        raw_query = args.get("query")
        if not isinstance(raw_query, str) or not raw_query.strip():
            raise RuntimeError("Gemini invoked search_product_catalog without a non-empty 'query' argument.")
        search_query = raw_query.strip()
        raw_budget = args.get("budget_max")
        if raw_budget is not None:
            effective_budget = float(raw_budget) if float(raw_budget) > 0 else None
        else:
            effective_budget = budget_max
        effective_top_k = max(1, min(int(args["top_k"]), 10)) if args.get("top_k") is not None else top_k
        logger.info(
            "Gemini called %s(query=%r, budget_max=%s, top_k=%d)",
            call.name,
            search_query,
            effective_budget,
            effective_top_k,
        )

        retrieved_products = self.search_products(search_query, budget_max=effective_budget, top_k=effective_top_k)
        logger.info(
            "RAG retrieval returned %d candidates (budget_max=%s)",
            len(retrieved_products),
            effective_budget,
        )
        if not retrieved_products:
            return {
                "user_query": query_text,
                "budget_applied": effective_budget,
                "intro_message": f"No matching products were found in {STORE_NAME} for \"{query_text}\".",
                "recommendations": [],
                "shopping_tip": "Try broadening your search terms or increasing your budget limit.",
            }

        follow_up_contents = [
            *contents,
            first_response.candidates[0].content,
            Content(
                role="user",
                parts=[Part.from_function_response(name=call.name, response={"products": retrieved_products})],
            ),
        ]

        try:
            no_more_tools = ToolConfig(
                function_calling_config=ToolConfig.FunctionCallingConfig(
                    mode=ToolConfig.FunctionCallingConfig.Mode.NONE
                )
            )
            config = GenerationConfig(
                response_mime_type="application/json",
                response_schema=AdvisorLLMOutput.model_json_schema(),
            )
            second_response = self.gemini_model.generate_content(
                follow_up_contents,
                tools=[CATALOG_SEARCH_TOOL],
                tool_config=no_more_tools,
                generation_config=config,
            )
            data = json.loads(second_response.text)

            justifications = {
                item["stock_code"]: item["why_recommended"]
                for item in data.get("recommendations", [])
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
            tip = (data.get("shopping_tip") or "").strip() or None

            return {
                "user_query": query_text,
                "budget_applied": effective_budget,
                "intro_message": data["intro_message"],
                "recommendations": recs,
                "shopping_tip": tip,
            }
        except Exception as e:
            raise RuntimeError(f"Vertex AI Gemini advisor failed: {e}") from e


@lru_cache(maxsize=1)
def get_advisor_service() -> ProductAdvisorService:
    return ProductAdvisorService()
