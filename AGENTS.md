# Project Instructions (`ecommerce-data-pipeline`)

## Testing Policy
- **No automatic test sprawl on refactors**: Do not create or expand unit tests during refactors unless explicitly requested or introducing new non-trivial business logic.
- **Data Story rule**: Every test must prevent a concrete production or data catastrophe (e.g., temporal data leakage, hallucinated SKUs, silent fallbacks, broken model contracts). Skip low-signal or tautological tests.
- **Do not duplicate Pydantic**: Rely on Pydantic schemas in `app/schemas.py` for type and range validation; do not write unit tests just to verify Pydantic raises `ValidationError`.
- **Boundary DI, no internal `@patch`**: Run local `.pkl` models and real internal services directly. Mock or replace only external boundaries (Neon/PostgreSQL, BigQuery, Vertex AI) via FastAPI `Depends()` / `app.dependency_overrides` or constructor injection.
- **Quality over quantity**: Prefer one clear end-to-end test over multiple mock-heavy unit tests.
- **Run command**: Always execute tests locally with `USE_BIGQUERY=false venv/bin/pytest -v`.

## Core Engineering Rules
- **Fail-Fast / Data Integrity**: Never introduce silent fallbacks, fabricated defaults, or error-swallowing `try/except` blocks that mask missing required inputs or broken contracts.
- **Privacy (Zero PII to LLMs)**: Pass only pseudonymized `customer_id` values and aggregated behavioral metrics to LLMs/agents — never personal names, emails, or contact details.
