import os
import logging
from functools import lru_cache
from typing import Optional

import pandas as pd
import vertexai
from vertexai.generative_models import (
    Content,
    FunctionDeclaration,
    GenerativeModel,
    Part,
    Tool,
    ToolConfig,
)

from app.db_postgres import get_online_features
from app.repository import get_churn_population_predictions
from app.schemas import ChurnFeatures, ClusterFeatures
from app.service import (
    CHURN_DECISION_THRESHOLD,
    predict_churn_service,
    predict_clustering_service,
)

logger = logging.getLogger(__name__)

# ==========================================
# Multi-Tool Retention & CRM Copilot Agent
# ==========================================

CRM_SYSTEM_INSTRUCTION = (
    "You are the internal Retention & CRM Copilot for GiftShop UK Boutique, "
    "assisting CRM and retention analysts with customer insights and outreach drafts. "
    "Privacy rule (Zero PII): operate strictly on pseudonymized `customer_id` values and "
    "aggregated behavioral metrics. Never invent personal names, emails, or contact details; "
    "use placeholders like `{{first_name}}` when drafting retention emails. "
    "Grounding rule: always call the provided tools to fetch real customer profiles, "
    "ML segment predictions, churn risk scores, high-risk rankings, and catalog products — "
    "never fabricate metrics, probabilities, segments, or SKUs. "
    "All prices are in British Pounds (GBP, £) — always format prices with £, never $. "
    "Keep responses concise, structured, and actionable (segment, churn risk, key behavioral "
    "drivers, and concrete GiftShop UK product offers or retention email drafts when requested)."
)

CRM_TOOL_DECLARATIONS = [
    FunctionDeclaration(
        name="get_high_risk_customers",
        description=(
            "Retrieve the highest churn-risk customers from batch churn predictions, "
            "sorted by descending churn probability."
        ),
        parameters={
            "type": "object",
            "properties": {
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of customers to return (1-20, default 5).",
                },
                "min_probability": {
                    "type": "number",
                    "description": (
                        "Optional minimum churn probability filter between 0.0 and 1.0 "
                        f"(defaults to the configured churn decision threshold: {CHURN_DECISION_THRESHOLD:.2f})."
                    ),
                },
            },
        },
    ),
    FunctionDeclaration(
        name="get_customer_profile",
        description=(
            "Fetch pseudonymized RFM and behavioral metrics from the Online Feature Store "
            "for a given customer_id (recency, frequency, avg_order_value, spending_velocity, "
            "cancellation_rate, preferred_shopping_hour)."
        ),
        parameters={
            "type": "object",
            "properties": {
                "customer_id": {
                    "type": "string",
                    "description": "Pseudonymized customer identifier (e.g. '17850').",
                },
            },
            "required": ["customer_id"],
        },
    ),
    FunctionDeclaration(
        name="predict_customer_segment",
        description=(
            "Run the production K-Means clustering model to predict the RFM segment label "
            "for a given customer_id using their Online Feature Store metrics."
        ),
        parameters={
            "type": "object",
            "properties": {
                "customer_id": {
                    "type": "string",
                    "description": "Pseudonymized customer identifier (e.g. '17850').",
                },
            },
            "required": ["customer_id"],
        },
    ),
    FunctionDeclaration(
        name="predict_customer_churn",
        description=(
            "Run the production churn classification model to predict churn probability "
            "and binary churn flag for a given customer_id using their Online Feature Store metrics."
        ),
        parameters={
            "type": "object",
            "properties": {
                "customer_id": {
                    "type": "string",
                    "description": "Pseudonymized customer identifier (e.g. '17850').",
                },
                "threshold": {
                    "type": "number",
                    "description": "Optional custom decision threshold between 0.0 and 1.0.",
                },
            },
            "required": ["customer_id"],
        },
    ),
    FunctionDeclaration(
        name="search_product_catalog",
        description=(
            "Search the GiftShop UK product catalog using semantic pgvector search "
            "with an optional maximum unit price in GBP (£)."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural language description of products or gifts to search for.",
                },
                "budget_max": {
                    "type": "number",
                    "description": "Optional maximum unit price in GBP (£).",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Number of matching products to return (1-10, default 3).",
                },
            },
            "required": ["query"],
        },
    ),
]
CRM_TOOLS = Tool(function_declarations=CRM_TOOL_DECLARATIONS)


def _build_contents(message: str, history: Optional[list[dict]]) -> list[Content]:
    """Converts chat history and current analyst prompt into Vertex AI Content objects."""
    contents: list[Content] = []
    for msg in (history or [])[-20:]:
        role = "model" if msg.get("role") == "assistant" else "user"
        contents.append(Content(role=role, parts=[Part.from_text(str(msg["content"]))]))
    contents.append(Content(role="user", parts=[Part.from_text(message)]))
    return contents


def _extract_function_calls(response) -> list:
    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return []
    return list(getattr(candidates[0], "function_calls", None) or [])


def _normalize_customer_id(val) -> str:
    if isinstance(val, float) and val.is_integer():
        return str(int(val))
    return str(val).strip()


def _safe_float(val, digits: int = 4) -> Optional[float]:
    if pd.isna(val):
        return None
    return round(float(val), digits)


def _safe_int(val) -> Optional[int]:
    if pd.isna(val):
        return None
    return int(val)


def _default_search_catalog(query: str, budget_max: Optional[float] = None, top_k: int = 3) -> list:
    from app.rag_service import get_advisor_service

    return get_advisor_service().search_products(query, budget_max=budget_max, top_k=top_k)


class CRMAgentService:
    MAX_STEPS = 5

    def __init__(
        self,
        gemini_model=None,
        fetch_features_fn=None,
        predict_clustering_fn=None,
        predict_churn_fn=None,
        get_churn_population_fn=None,
        search_catalog_fn=None,
    ):
        self.project_id = os.getenv("GCP_PROJECT", "anna-ml-pipeline")
        self.gemini_model = gemini_model
        self.fetch_features_fn = fetch_features_fn or get_online_features
        self.predict_clustering_fn = predict_clustering_fn or predict_clustering_service
        self.predict_churn_fn = predict_churn_fn or predict_churn_service
        self.get_churn_population_fn = get_churn_population_fn or get_churn_population_predictions
        self.search_catalog_fn = search_catalog_fn or _default_search_catalog

        if self.gemini_model is None and os.getenv("USE_BIGQUERY", "false").lower() == "true":
            vertexai.init(project=self.project_id, location="global")
            self.gemini_model = GenerativeModel(
                "gemini-4-carbon",
                system_instruction=CRM_SYSTEM_INSTRUCTION,
            )

        self.tool_handlers = {
            "get_high_risk_customers": self._tool_get_high_risk_customers,
            "get_customer_profile": self._tool_get_customer_profile,
            "predict_customer_segment": self._tool_predict_customer_segment,
            "predict_customer_churn": self._tool_predict_customer_churn,
            "search_product_catalog": self._tool_search_product_catalog,
        }

    def _fetch_customer_raw(self, customer_id: str) -> tuple[str, Optional[dict]]:
        cid = _normalize_customer_id(customer_id)
        if not cid:
            raise ValueError("customer_id must be a non-empty string.")
        return cid, self.fetch_features_fn(cid)

    def _tool_get_high_risk_customers(self, limit=5, min_probability=None) -> dict:
        capped_limit = max(1, min(int(limit), 20))
        min_prob = float(min_probability) if min_probability is not None else CHURN_DECISION_THRESHOLD

        df = self.get_churn_population_fn()
        if df is None or df.empty:
            return {
                "count": 0,
                "total_matching": 0,
                "limit_applied": capped_limit,
                "truncated": False,
                "min_probability": min_prob,
                "customers": [],
            }

        matching = (
            df[df["churn_probability"] >= min_prob]
            .sort_values("churn_probability", ascending=False)
            .drop_duplicates(subset=["customer_id"], keep="first")
        )
        total_matching = len(matching)
        top_rows = matching.head(capped_limit)

        customers = [
            {
                "customer_id": _normalize_customer_id(row["customer_id"]),
                "churn_probability": _safe_float(row["churn_probability"]),
                "recency": _safe_float(row.get("recency"), 2),
                "frequency": _safe_int(row.get("frequency")),
                "avg_order_value": _safe_float(row.get("avg_order_value"), 2),
                "spending_velocity": _safe_float(row.get("spending_velocity"), 4),
                "cancellation_rate": _safe_float(row.get("cancellation_rate"), 4),
            }
            for _, row in top_rows.iterrows()
        ]
        return {
            "count": len(customers),
            "total_matching": total_matching,
            "limit_applied": capped_limit,
            "truncated": total_matching > capped_limit,
            "min_probability": min_prob,
            "customers": customers,
        }

    def _tool_get_customer_profile(self, customer_id: str) -> dict:
        cid, raw = self._fetch_customer_raw(customer_id)
        if not raw:
            return {
                "found": False,
                "customer_id": cid,
                "error": f"Customer {cid} not found in the Online Feature Store.",
            }
        features = ChurnFeatures(**raw)
        return {"found": True, "customer_id": cid, **features.model_dump()}

    def _tool_predict_customer_segment(self, customer_id: str) -> dict:
        cid, raw = self._fetch_customer_raw(customer_id)
        if not raw:
            return {
                "found": False,
                "customer_id": cid,
                "error": f"Customer {cid} not found in the Online Feature Store.",
            }
        features = ClusterFeatures(**raw)
        cluster, label = self.predict_clustering_fn(features)
        return {
            "found": True,
            "customer_id": cid,
            "cluster": int(cluster),
            "segment_label": str(label),
        }

    def _tool_predict_customer_churn(self, customer_id: str, threshold=None) -> dict:
        cid, raw = self._fetch_customer_raw(customer_id)
        if not raw:
            return {
                "found": False,
                "customer_id": cid,
                "error": f"Customer {cid} not found in the Online Feature Store.",
            }
        features = ChurnFeatures(**raw)
        parsed_threshold = float(threshold) if threshold is not None else None
        is_churn, probability, applied_threshold = self.predict_churn_fn(
            features, threshold=parsed_threshold
        )
        return {
            "found": True,
            "customer_id": cid,
            "churn_probability": round(float(probability), 4),
            "is_churn": int(is_churn),
            "threshold_applied": float(applied_threshold),
        }

    def _tool_search_product_catalog(
        self,
        query: str,
        budget_max=None,
        top_k=3,
    ) -> dict:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")
        capped_k = max(1, min(int(top_k), 10))
        parsed_budget = float(budget_max) if budget_max is not None else None

        raw_products = self.search_catalog_fn(
            query.strip(),
            budget_max=parsed_budget,
            top_k=capped_k,
        ) or []
        products = [
            {
                "stock_code": p["stock_code"],
                "description": str(p["description"]).strip(),
                "category": p["category"],
                "unit_price": float(p["unit_price"]),
                "similarity": float(p["similarity"]),
            }
            for p in raw_products
        ]
        return {"count": len(products), "products": products}

    def run(self, message: str, history: Optional[list[dict]] = None) -> dict:
        """
        Executes a multi-step agentic loop with native Gemini Function Calling:
        Gemini can invoke one or multiple read-only tools across up to MAX_STEPS turns
        before synthesizing its final response.
        """
        if not self.gemini_model:
            raise RuntimeError(
                "CRMAgentService requires cloud mode (USE_BIGQUERY=true) "
                "with Vertex AI Gemini initialized."
            )

        contents = _build_contents(message, history)
        tool_trace: list[dict] = []

        for step in range(1, self.MAX_STEPS + 1):
            try:
                response = self.gemini_model.generate_content(
                    contents,
                    tools=[CRM_TOOLS],
                )
            except Exception as e:
                raise RuntimeError(f"Vertex AI CRM agent failed at step {step}: {e}") from e

            function_calls = _extract_function_calls(response)
            if not function_calls:
                return {
                    "user_message": message,
                    "reply": (response.text or "").strip(),
                    "tool_trace": tool_trace,
                }

            response_parts = []
            for call in function_calls:
                tool_name = call.name
                handler = self.tool_handlers.get(tool_name)
                if handler is None:
                    raise RuntimeError(f"Gemini invoked unknown CRM agent tool: {tool_name!r}")

                call_args = dict(call.args or {})
                logger.info("CRM Agent step %d calling %s(%s)", step, tool_name, call_args)
                result = handler(**call_args)

                tool_trace.append({
                    "step": step,
                    "tool_name": tool_name,
                    "args": call_args,
                    "result": result,
                })
                response_parts.append(
                    Part.from_function_response(name=tool_name, response=result)
                )

            contents = [
                *contents,
                response.candidates[0].content,
                Content(role="user", parts=response_parts),
            ]

        # Synthesize final answer once MAX_STEPS is exhausted
        try:
            no_more_tools = ToolConfig(
                function_calling_config=ToolConfig.FunctionCallingConfig(
                    mode=ToolConfig.FunctionCallingConfig.Mode.NONE
                )
            )
            final_response = self.gemini_model.generate_content(
                contents,
                tools=[CRM_TOOLS],
                tool_config=no_more_tools,
            )
        except Exception as e:
            raise RuntimeError(f"Vertex AI CRM agent final synthesis failed: {e}") from e

        return {
            "user_message": message,
            "reply": (final_response.text or "").strip(),
            "tool_trace": tool_trace,
        }


@lru_cache(maxsize=1)
def get_crm_agent_service() -> CRMAgentService:
    return CRMAgentService()
