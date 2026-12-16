import pytest
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


@pytest.fixture(autouse=True)
def clear_advisor_service_cache():
    from app.rag_service import get_advisor_service
    get_advisor_service.cache_clear()
    yield
    get_advisor_service.cache_clear()

@patch("app.rag_service.ProductAdvisorService")
def test_rag_advisor_endpoint(mock_service_class):
    mock_instance = mock_service_class.return_value
    mock_instance.advise.return_value = {
        "user_query": "Cozy winter gift under $20",
        "budget_applied": 20.0,
        "intro_message": "Here are wonderful cozy winter gifts matching your budget!",
        "recommendations": [
            {
                "stock_code": "85123A",
                "description": "WHITE HANGING HEART T-LIGHT HOLDER",
                "category": "Home Decor & Lighting",
                "unit_price": 2.55,
                "similarity": 0.91,
                "why_recommended": "Creates a warm, cozy ambient light perfect for winter evenings."
            }
        ],
        "shopping_tip": "Pair with scented tea lights for an extra special holiday gift."
    }

    response = client.post("/rag/advisor", json={
        "query": "Cozy winter gift under $20",
        "budget_max": 20.0,
        "top_k": 3
    })
    
    assert response.status_code == 200
    data = response.json()
    assert data["user_query"] == "Cozy winter gift under $20"
    assert data["budget_applied"] == 20.0
    assert len(data["recommendations"]) == 1
    assert data["recommendations"][0]["stock_code"] == "85123A"
    assert "why_recommended" in data["recommendations"][0]
    assert "shopping_tip" in data

@patch("app.db_postgres.get_connection")
def test_search_product_catalog_pgvector(mock_get_conn):
    mock_conn = MagicMock()
    mock_cursor = MagicMock()
    mock_get_conn.return_value = mock_conn
    mock_conn.cursor.return_value = mock_cursor
    
    mock_cursor.fetchall.return_value = [
        ("85123A", "WHITE HANGING HEART T-LIGHT HOLDER", "Home Decor", 2.55, "Product: ...", 0.9123),
        ("22423", "REGENCY CAKESTAND 3 TIER", "Kitchen", 12.75, "Product: ...", 0.8245)
    ]
    
    from app.db_postgres import search_product_catalog_pgvector
    fake_vector = [0.1] * 768
    results = search_product_catalog_pgvector(fake_vector, budget_max=15.0, top_k=2)
    
    assert len(results) == 2
    assert results[0]["stock_code"] == "85123A"
    assert results[0]["unit_price"] == 2.55
    assert results[0]["similarity"] == 0.9123
    assert mock_cursor.execute.called

def _make_tool_call_response(query: str, budget_max: float | None = None):
    call = MagicMock()
    call.name = "search_product_catalog"
    call.args = {"query": query} if budget_max is None else {"query": query, "budget_max": budget_max}
    candidate = MagicMock()
    candidate.function_calls = [call]
    candidate.content = MagicMock()
    response = MagicMock()
    response.candidates = [candidate]
    return response


def _make_text_response(text: str):
    candidate = MagicMock()
    candidate.function_calls = []
    response = MagicMock()
    response.candidates = [candidate]
    response.text = text
    return response


@patch("app.rag_service.vertexai.init")
@patch("app.rag_service.TextEmbeddingModel.from_pretrained")
@patch("app.rag_service.GenerativeModel")
@patch("app.rag_service.search_product_catalog_pgvector")
def test_product_advisor_service_advise(mock_search, mock_gen_model, mock_embed_model, mock_vertex, monkeypatch):
    monkeypatch.setenv("USE_BIGQUERY", "true")
    mock_embed_model.return_value.get_embeddings.return_value = [MagicMock(values=[0.1] * 768)]
    mock_search.return_value = [
        {
            "stock_code": "47566",
            "description": "PARTY BUNTING",
            "category": "Party & Celebration",
            "unit_price": 4.95,
            "document_text": "Product: ...",
            "similarity": 0.88
        }
    ]
    
    first_resp = _make_tool_call_response("party decor", budget_max=10.0)
    second_resp = MagicMock()
    second_resp.text = (
        '{"intro_message": "Here are festive decor picks!", '
        '"recommendations": ['
        '{"stock_code": "47566", "why_recommended": "Vibrant party bunting adds instant festive energy."}, '
        '{"stock_code": "HALLUCINATED_SKU", "why_recommended": "Should be filtered out."}'
        '], '
        '"shopping_tip": "Hang above the dessert table!"}'
    )
    mock_model_instance = mock_gen_model.return_value
    mock_model_instance.generate_content.side_effect = [first_resp, second_resp]
    
    from app.rag_service import ProductAdvisorService
    service = ProductAdvisorService()
    advice = service.advise("party decor", budget_max=10.0, top_k=1)
    
    assert advice["user_query"] == "party decor"
    assert advice["budget_applied"] == 10.0
    assert advice["intro_message"] == "Here are festive decor picks!"
    assert len(advice["recommendations"]) == 1
    assert advice["recommendations"][0] == {
        "stock_code": "47566",
        "description": "PARTY BUNTING",
        "category": "Party & Celebration",
        "unit_price": 4.95,
        "similarity": 0.88,
        "why_recommended": "Vibrant party bunting adds instant festive energy.",
    }
    assert advice["shopping_tip"] == "Hang above the dessert table!"
    assert mock_model_instance.generate_content.call_count == 2
    assert mock_search.called


@patch("app.rag_service.vertexai.init")
@patch("app.rag_service.TextEmbeddingModel.from_pretrained")
@patch("app.rag_service.GenerativeModel")
@patch("app.rag_service.search_product_catalog_pgvector")
def test_product_advisor_service_chat_without_tool_call(
    mock_search, mock_gen_model, mock_embed_model, mock_vertex, monkeypatch
):
    monkeypatch.setenv("USE_BIGQUERY", "true")
    mock_model_instance = mock_gen_model.return_value
    mock_model_instance.generate_content.return_value = _make_text_response(
        "You're welcome! Let me know if you'd like more gift ideas."
    )

    from app.rag_service import ProductAdvisorService
    service = ProductAdvisorService()
    advice = service.advise("thanks!")

    assert advice["user_query"] == "thanks!"
    assert advice["intro_message"] == "You're welcome! Let me know if you'd like more gift ideas."
    assert advice["recommendations"] == []
    assert advice["shopping_tip"] is None
    assert mock_model_instance.generate_content.call_count == 1
    assert not mock_search.called

def test_product_advisor_search_fail_fast_without_embedding_model():
    from app.rag_service import ProductAdvisorService
    service = ProductAdvisorService()

    with pytest.raises(RuntimeError, match="requires cloud mode"):
        service.search_products("cozy winter gifts", budget_max=10.0, top_k=2)


@patch("app.rag_service.vertexai.init")
@patch("app.rag_service.TextEmbeddingModel.from_pretrained")
@patch("app.rag_service.GenerativeModel")
def test_product_advisor_embedding_fail_fast(mock_gen_model, mock_embed_model, mock_vertex, monkeypatch):
    monkeypatch.setenv("USE_BIGQUERY", "true")
    mock_instance = mock_embed_model.return_value
    mock_instance.get_embeddings.side_effect = Exception("Vertex AI quota exceeded")

    from app.rag_service import ProductAdvisorService
    service = ProductAdvisorService()
    
    with pytest.raises(RuntimeError, match="Vertex AI query embedding failed"):
        service.get_query_embedding("any search query")


def test_product_advisor_advise_fail_fast_when_offline():
    from app.rag_service import ProductAdvisorService
    service = ProductAdvisorService()

    with pytest.raises(RuntimeError, match="requires cloud mode"):
        service.advise("cozy winter gifts")


@patch("app.rag_service.vertexai.init")
@patch("app.rag_service.TextEmbeddingModel.from_pretrained")
@patch("app.rag_service.GenerativeModel")
@patch("app.rag_service.search_product_catalog_pgvector")
def test_product_advisor_advise_empty_search_skips_gemini(mock_search, mock_gen_model, mock_embed_model, mock_vertex, monkeypatch):
    monkeypatch.setenv("USE_BIGQUERY", "true")
    mock_embed_model.return_value.get_embeddings.return_value = [MagicMock(values=[0.1] * 768)]
    mock_gen_model.return_value.generate_content.return_value = _make_tool_call_response("nonexistent item", budget_max=1.0)
    mock_search.return_value = []

    from app.rag_service import ProductAdvisorService
    service = ProductAdvisorService()
    advice = service.advise("nonexistent item", budget_max=1.0)

    assert advice["recommendations"] == []
    assert mock_gen_model.return_value.generate_content.call_count == 1


@patch("app.rag_service.vertexai.init")
@patch("app.rag_service.TextEmbeddingModel.from_pretrained")
@patch("app.rag_service.GenerativeModel")
@patch("app.rag_service.search_product_catalog_pgvector")
def test_product_advisor_advise_gemini_fail_fast(mock_search, mock_gen_model, mock_embed_model, mock_vertex, monkeypatch):
    monkeypatch.setenv("USE_BIGQUERY", "true")
    mock_gen_model.return_value.generate_content.side_effect = Exception("Gemini quota exceeded")

    from app.rag_service import ProductAdvisorService
    service = ProductAdvisorService()

    with pytest.raises(RuntimeError, match="Vertex AI Gemini advisor failed"):
        service.advise("party decor")


@pytest.mark.parametrize("payload", [
    {"query": ""},
    {"query": "tea set", "budget_max": 0},
    {"query": "tea set", "budget_max": -5.0},
    {"query": "tea set", "top_k": 0},
    {"query": "tea set", "top_k": 50},
    {"query": "tea set", "top_k": None},
    {"query": "tea set", "history": [{"role": "system", "content": "hack"}]},
])
def test_rag_advisor_rejects_invalid_request(payload):
    response = client.post("/rag/advisor", json=payload)
    assert response.status_code == 422


@patch("app.rag_service.ProductAdvisorService")
def test_rag_advisor_forwards_history(mock_service_class):
    mock_instance = mock_service_class.return_value
    mock_instance.advise.return_value = {
        "user_query": "something cheaper",
        "budget_applied": 15.0,
        "intro_message": "Here are more affordable options.",
        "recommendations": [],
        "shopping_tip": "Compare sizes before ordering.",
    }
    history = [
        {"role": "user", "content": "vintage tea sets"},
        {"role": "assistant", "content": "Recommended: REGENCY TEACUP (£4.95)"},
    ]

    response = client.post("/rag/advisor", json={
        "query": "something cheaper",
        "budget_max": 15.0,
        "top_k": 4,
        "history": history,
    })

    assert response.status_code == 200
    mock_instance.advise.assert_called_once_with(
        query_text="something cheaper",
        budget_max=15.0,
        top_k=4,
        history=history,
    )


@patch("app.rag_service.vertexai.init")
@patch("app.rag_service.TextEmbeddingModel.from_pretrained")
@patch("app.rag_service.GenerativeModel")
@patch("app.rag_service.search_product_catalog_pgvector")
def test_product_advisor_service_uses_history_for_retrieval_and_prompt(
    mock_search, mock_gen_model, mock_embed_model, mock_vertex, monkeypatch
):
    monkeypatch.setenv("USE_BIGQUERY", "true")
    mock_search.return_value = [
        {
            "stock_code": "22423",
            "description": "REGENCY CAKESTAND 3 TIER",
            "category": "Kitchen",
            "unit_price": 12.75,
            "document_text": "Product: REGENCY CAKESTAND 3 TIER",
            "similarity": 0.89,
        }
    ]
    mock_embed_model.return_value.get_embeddings.return_value = [MagicMock(values=[0.1] * 768)]

    first_resp = _make_tool_call_response("vintage tea sets", budget_max=15.0)
    second_resp = MagicMock()
    second_resp.text = (
        '{"intro_message": "These fit your lower budget.", '
        '"recommendations": [{"stock_code": "22423", "why_recommended": "Matches your vintage tea theme."}], '
        '"shopping_tip": ""}'
    )
    advisor_model = mock_gen_model.return_value
    advisor_model.generate_content.side_effect = [first_resp, second_resp]

    from app.rag_service import ProductAdvisorService
    service = ProductAdvisorService()
    history = [
        {"role": "user", "content": "vintage tea sets"},
        {"role": "assistant", "content": "Recommended: TEAPOT (£25.00)"},
    ]
    advice = service.advise("something cheaper", budget_max=15.0, top_k=2, history=history)

    assert advice["user_query"] == "something cheaper"
    assert advice["shopping_tip"] is None
    first_contents = advisor_model.generate_content.call_args_list[0][0][0]
    assert [c.role for c in first_contents] == ["user", "model", "user"]
    assert first_contents[0].parts[0].text == "vintage tea sets"
    assert "something cheaper" in first_contents[2].parts[0].text

    embed_call_inputs = mock_embed_model.return_value.get_embeddings.call_args[0][0]
    assert embed_call_inputs[0].text == "vintage tea sets"
    mock_search.assert_called_once_with([0.1] * 768, budget_max=15.0, top_k=2)


@patch("app.rag_service.vertexai.init")
@patch("app.rag_service.TextEmbeddingModel.from_pretrained")
@patch("app.rag_service.GenerativeModel")
def test_product_advisor_tool_call_missing_query_fail_fast(
    mock_gen_model, mock_embed_model, mock_vertex, monkeypatch
):
    monkeypatch.setenv("USE_BIGQUERY", "true")
    call = MagicMock()
    call.name = "search_product_catalog"
    call.args = {}
    candidate = MagicMock()
    candidate.function_calls = [call]
    response = MagicMock()
    response.candidates = [candidate]
    mock_gen_model.return_value.generate_content.return_value = response

    from app.rag_service import ProductAdvisorService
    service = ProductAdvisorService()

    with pytest.raises(RuntimeError, match="without a non-empty 'query' argument"):
        service.advise("tea sets")
