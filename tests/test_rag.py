import pytest
from unittest.mock import MagicMock
from fastapi.testclient import TestClient

from app.main import app, get_advisor_dependency
from app.rag_service import ProductAdvisorService

client = TestClient(app)


@pytest.fixture(autouse=True)
def clear_dependency_overrides():
    app.dependency_overrides.clear()
    yield
    app.dependency_overrides.clear()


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


def _make_fake_embed_model():
    embed_model = MagicMock()
    embed_model.get_embeddings.return_value = [MagicMock(values=[0.1] * 768)]
    return embed_model


def test_rag_advisor_endpoint():
    fake_service = MagicMock()
    fake_service.advise.return_value = {
        "user_query": "Cozy winter gift under £20",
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
    app.dependency_overrides[get_advisor_dependency] = lambda: fake_service

    response = client.post("/rag/advisor", json={
        "query": "Cozy winter gift under £20",
        "budget_max": 20.0,
        "top_k": 3
    })

    assert response.status_code == 200
    data = response.json()
    assert data["user_query"] == "Cozy winter gift under £20"
    assert data["budget_applied"] == 20.0
    assert len(data["recommendations"]) == 1
    assert data["recommendations"][0]["stock_code"] == "85123A"
    assert "why_recommended" in data["recommendations"][0]
    assert "shopping_tip" in data


def test_rag_advisor_forwards_history():
    fake_service = MagicMock()
    fake_service.advise.return_value = {
        "user_query": "something cheaper",
        "budget_applied": 15.0,
        "intro_message": "Here are more affordable options.",
        "recommendations": [],
        "shopping_tip": "Compare sizes before ordering.",
    }
    app.dependency_overrides[get_advisor_dependency] = lambda: fake_service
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
    fake_service.advise.assert_called_once_with(
        query_text="something cheaper",
        budget_max=15.0,
        top_k=4,
        history=history,
    )


def test_product_advisor_service_advise():
    fake_search = MagicMock(return_value=[
        {
            "stock_code": "47566",
            "description": "PARTY BUNTING",
            "category": "Party & Celebration",
            "unit_price": 4.95,
            "document_text": "Product: ...",
            "similarity": 0.88,
        }
    ])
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
    fake_gemini = MagicMock()
    fake_gemini.generate_content.side_effect = [first_resp, second_resp]

    service = ProductAdvisorService(
        embedding_model=_make_fake_embed_model(),
        gemini_model=fake_gemini,
        catalog_search_fn=fake_search,
    )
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
    assert fake_gemini.generate_content.call_count == 2
    assert fake_search.called


def test_product_advisor_service_chat_without_tool_call():
    fake_search = MagicMock()
    fake_gemini = MagicMock()
    fake_gemini.generate_content.return_value = _make_text_response(
        "You're welcome! Let me know if you'd like more gift ideas."
    )

    service = ProductAdvisorService(
        embedding_model=_make_fake_embed_model(),
        gemini_model=fake_gemini,
        catalog_search_fn=fake_search,
    )
    advice = service.advise("thanks!")

    assert advice["user_query"] == "thanks!"
    assert advice["intro_message"] == "You're welcome! Let me know if you'd like more gift ideas."
    assert advice["recommendations"] == []
    assert advice["shopping_tip"] is None
    assert fake_gemini.generate_content.call_count == 1
    assert not fake_search.called


def test_product_advisor_service_uses_history_for_retrieval_and_prompt():
    fake_embed = _make_fake_embed_model()
    fake_search = MagicMock(return_value=[
        {
            "stock_code": "22423",
            "description": "REGENCY CAKESTAND 3 TIER",
            "category": "Kitchen",
            "unit_price": 12.75,
            "document_text": "Product: REGENCY CAKESTAND 3 TIER",
            "similarity": 0.89,
        }
    ])
    first_resp = _make_tool_call_response("vintage tea sets", budget_max=15.0)
    second_resp = MagicMock()
    second_resp.text = (
        '{"intro_message": "These fit your lower budget.", '
        '"recommendations": [{"stock_code": "22423", "why_recommended": "Matches your vintage tea theme."}], '
        '"shopping_tip": ""}'
    )
    fake_gemini = MagicMock()
    fake_gemini.generate_content.side_effect = [first_resp, second_resp]

    service = ProductAdvisorService(
        embedding_model=fake_embed,
        gemini_model=fake_gemini,
        catalog_search_fn=fake_search,
    )
    history = [
        {"role": "user", "content": "vintage tea sets"},
        {"role": "assistant", "content": "Recommended: TEAPOT (£25.00)"},
    ]
    advice = service.advise("something cheaper", budget_max=15.0, top_k=2, history=history)

    assert advice["user_query"] == "something cheaper"
    assert advice["shopping_tip"] is None
    first_contents = fake_gemini.generate_content.call_args_list[0][0][0]
    assert [c.role for c in first_contents] == ["user", "model", "user"]
    assert first_contents[0].parts[0].text == "vintage tea sets"
    assert "something cheaper" in first_contents[2].parts[0].text

    embed_call_inputs = fake_embed.get_embeddings.call_args[0][0]
    assert embed_call_inputs[0].text == "vintage tea sets"
    fake_search.assert_called_once_with([0.1] * 768, budget_max=15.0, top_k=2)


def test_product_advisor_tool_call_missing_query_fail_fast():
    call = MagicMock()
    call.name = "search_product_catalog"
    call.args = {}
    candidate = MagicMock()
    candidate.function_calls = [call]
    response = MagicMock()
    response.candidates = [candidate]

    fake_gemini = MagicMock()
    fake_gemini.generate_content.return_value = response

    service = ProductAdvisorService(
        embedding_model=_make_fake_embed_model(),
        gemini_model=fake_gemini,
        catalog_search_fn=MagicMock(),
    )

    with pytest.raises(RuntimeError, match="without a non-empty 'query' argument"):
        service.advise("tea sets")
