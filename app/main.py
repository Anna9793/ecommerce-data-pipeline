import os
import uuid
import time
import logging
from contextlib import asynccontextmanager
from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from pydantic import ValidationError
from app.schemas import (
    ClusterPredictionRequest,
    ClusterPredictionResponse,
    ClusterFeatures,
    ChurnFeatures,
    ChurnPredictionRequest,
    ChurnPredictionResponse,
    ProductAdvisorRequest,
    ProductAdvisorResponse,
    CRMAgentRequest,
    CRMAgentResponse,
)
from app.service import (
    predict_clustering_service,
    CLUSTERING_MODEL_VERSION,
    predict_churn_service,
    CHURN_MODEL_VERSION,
    CLUSTERING_FEATURE_VERSION,
    CHURN_FEATURE_VERSION,
)
import sys
from app.db_postgres import get_pool, close_pool

# Configure application-wide logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    stream=sys.stdout
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI Lifespan Context Manager implementing 12-Factor App Factor IX (Disposability).
    Handles pre-warming connection pools on startup and clean connection teardown upon SIGTERM/shutdown.
    """
    logger.info("Starting up E-Commerce ML & AI Platform (12-Factor App Factor IX: Fast Startup)...")
    db_pool = get_pool()
    if db_pool:
        logger.info("PostgreSQL connection pool pre-warmed and ready.")
    else:
        logger.warning("PostgreSQL connection pool unavailable; operating without PostgreSQL.")
    yield
    logger.info("Shutting down gracefully: closing PostgreSQL connection pools...")
    close_pool()


app = FastAPI(
    title="E-Commerce Cloud ML & Vector Search Platform",
    description="Production Cloud ML, Feature Store, and pgvector Semantic Search Platform",
    version="1.0.0",
    lifespan=lifespan
)


# ==============================================================================
# Global Exception Handlers & Request Telemetry Middleware
# ==============================================================================

@app.middleware("http")
async def log_requests_middleware(request: Request, call_next):
    """
    Structured HTTP Request Logging Middleware (12-Factor App Factor XI: Logs as Event Streams).
    Records method, path, response status, and processing duration for Cloud Logging observability.
    """
    start_time = time.time()
    response = await call_next(request)
    duration_ms = (time.time() - start_time) * 1000.0

    logger.info(
        f"{request.method} {request.url.path} completed with status {response.status_code} in {duration_ms:.2f}ms",
        extra={
            "http_method": request.method,
            "http_path": request.url.path,
            "status_code": response.status_code,
            "latency_ms": round(duration_ms, 2),
            "client_ip": request.client.host if request.client else "unknown"
        }
    )
    return response


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError):
    """Translates mathematical or data validation ValueErrors into HTTP 400 Bad Request."""
    logger.warning("Validation error during %s %s: %s", request.method, request.url.path, exc)
    return JSONResponse(
        status_code=400,
        content={"detail": str(exc)}
    )


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Catches unhandled errors across all endpoints, logs traceback, and returns HTTP 500."""
    logger.exception("Unhandled error during %s %s: %s", request.method, request.url.path, exc)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"}
    )


# ==============================================================================
# Health & Machine Learning Inference Endpoints
# ==============================================================================

def get_feature_store():
    from app.db_postgres import get_online_features
    return get_online_features


def get_clustering_audit_writer():
    from app.db_postgres import insert_clustering_prediction
    return insert_clustering_prediction


def get_churn_audit_writer():
    from app.db_postgres import insert_churn_prediction
    return insert_churn_prediction


def get_advisor_dependency():
    from app.rag_service import get_advisor_service
    return get_advisor_service()


def get_crm_agent_dependency():
    from app.crm_agent import get_crm_agent_service
    return get_crm_agent_service()


@app.get("/")
def health_check():
    return {"status": "healthy"}


@app.post("/predict/clustering", response_model=ClusterPredictionResponse, tags=["Inference"])
def predict_clustering_endpoint(
    request: ClusterPredictionRequest,
    background_tasks: BackgroundTasks,
    fetch_online_features=Depends(get_feature_store),
    log_prediction=Depends(get_clustering_audit_writer),
):
    customer_id = request.customer_id
    
    # 1. Resolve raw data: Online Feature Store lookup vs Direct inputs
    if customer_id:
        raw_data = fetch_online_features(customer_id)
        if not raw_data:
            raise HTTPException(status_code=404, detail=f"Customer {customer_id} not found in the Feature Store.")
    else:
        raw_data = request.model_dump(exclude={"customer_id"})

    # 2. Strict Pydantic validation: ensures all 3 Cluster features exist with correct types
    try:
        features = ClusterFeatures(**raw_data)
    except ValidationError as err:
        raise HTTPException(
            status_code=422,
            detail=f"Incomplete Cluster feature set in Feature Store or payload: {err.errors()}"
        )

    # 3. Model inference with latency profiling
    start_time = time.perf_counter()
    cluster, label = predict_clustering_service(features)
    duration_ms = (time.perf_counter() - start_time) * 1000.0

    # 4. Audit persistence
    record = {
        "request_id": str(uuid.uuid4()),
        "customer_id": customer_id,
        **features.model_dump(),
        "cluster": cluster,
        "label": label,
        "model_version": str(CLUSTERING_MODEL_VERSION),
        "feature_version": str(CLUSTERING_FEATURE_VERSION),
        "response_time_ms": round(duration_ms, 2)
    }

    background_tasks.add_task(log_prediction, record)

    return ClusterPredictionResponse(
        customer_id=customer_id or "unknown",
        cluster=cluster,
        label=label        
    )


@app.post("/predict/churn", response_model=ChurnPredictionResponse, tags=["Inference"])
def predict_churn_endpoint(
    request: ChurnPredictionRequest,
    background_tasks: BackgroundTasks,
    fetch_online_features=Depends(get_feature_store),
    log_prediction=Depends(get_churn_audit_writer),
):
    customer_id = request.customer_id
    
    # 1. Resolve raw data: Online Feature Store lookup vs Direct inputs
    if customer_id:
        raw_data = fetch_online_features(customer_id)
        if not raw_data:
            raise HTTPException(status_code=404, detail=f"Customer {customer_id} not found in the Feature Store.")
    else:
        raw_data = request.model_dump(exclude={"customer_id", "threshold"})

    # 2. Strict Pydantic validation: ensures all 6 features exist with correct types
    try:
        features = ChurnFeatures(**raw_data)
    except ValidationError as err:
        raise HTTPException(
            status_code=422,
            detail=f"Incomplete feature set in Feature Store or payload: {err.errors()}"
        )

    # 3. Model inference with latency profiling
    start_time = time.perf_counter()
    is_churn, churn_probability, applied_threshold = predict_churn_service(
        features, threshold=request.threshold
    )
    duration_ms = (time.perf_counter() - start_time) * 1000.0

    # 4. Audit persistence
    record = {
        "request_id": str(uuid.uuid4()),
        "customer_id": customer_id,
        **features.model_dump(),
        "churn_probability": churn_probability,
        "is_churn": is_churn,
        "model_version": str(CHURN_MODEL_VERSION),
        "feature_version": str(CHURN_FEATURE_VERSION),
        "response_time_ms": round(duration_ms, 2)
    }

    background_tasks.add_task(log_prediction, record)

    return ChurnPredictionResponse(
        customer_id=customer_id,
        churn_probability=churn_probability,
        is_churn=is_churn,
        threshold_applied=applied_threshold
    )


# ==============================================================================
# Vector Search & Semantic Product Advisor (pgvector + RAG)
# ==============================================================================


@app.post("/rag/advisor", response_model=ProductAdvisorResponse)
def product_advisor_endpoint(
    request: ProductAdvisorRequest,
    advisor_service=Depends(get_advisor_dependency),
):
    return advisor_service.advise(
        query_text=request.query,
        budget_max=request.budget_max,
        top_k=request.top_k or 4,
        history=[m.model_dump() for m in request.history],
    )


@app.post("/agent/crm", response_model=CRMAgentResponse, tags=["CRM Agent"])
def crm_agent_endpoint(
    request: CRMAgentRequest,
    crm_agent=Depends(get_crm_agent_dependency),
):
    return crm_agent.run(
        message=request.message,
        history=[m.model_dump() for m in request.history],
    )





# ==============================================================================
# MLOps Training, Drift Monitoring & Administration Endpoints
# ==============================================================================

@app.post("/reload-models")
def reload_models():
    from app.service import reload_production_models
    reload_production_models()
    return {"status": "success", "message": "Production models reloaded successfully."}


@app.get("/monitoring/drift")
def get_drift_report():
    from src.monitoring import calculate_feature_drift
    return calculate_feature_drift()


@app.post("/events/trigger-job")
def trigger_cloud_run_job_endpoint(job_name: str):
    """
    Triggers execution of a Google Cloud Run Job asynchronously.
    Can be invoked manually, via Webhook, or by a Pub/Sub Push Subscription.
    """
    from scripts.setup_cloud_jobs import CLOUD_RUN_JOBS

    valid_jobs = [name for name, _ in CLOUD_RUN_JOBS]
    if job_name not in valid_jobs:
        raise HTTPException(status_code=400, detail=f"Invalid job name '{job_name}'. Must be one of {valid_jobs}")

    project_id = os.getenv("GCP_PROJECT", "anna-ml-pipeline")
    location = os.getenv("GCP_LOCATION", "us-central1")

    if os.getenv("USE_BIGQUERY", "false").lower() == "true":
        import google.auth
        from google.auth.transport.requests import AuthorizedSession

        credentials, _ = google.auth.default()
        authed_session = AuthorizedSession(credentials)
        url = f"https://{location}-run.googleapis.com/v2/projects/{project_id}/locations/{location}/jobs/{job_name}:run"
        response = authed_session.post(url, timeout=15)
        if response.status_code not in (200, 202):
            logger.error("Failed to trigger Cloud Run Job %s: %s %s", job_name, response.status_code, response.text)
            raise HTTPException(status_code=response.status_code, detail=f"Failed to trigger Cloud Run Job: {response.text}")
        return {
            "status": "success",
            "message": f"Cloud Run Job '{job_name}' dispatched successfully via Google Cloud REST API.",
            "execution": response.json() if response.text else {},
        }
    else:
        return {
            "status": "success",
            "message": f"Local simulation mode: successfully triggered mock execution for '{job_name}'.",
        }

