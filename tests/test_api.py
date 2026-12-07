import pytest
from fastapi.testclient import TestClient
from types import SimpleNamespace

import api

client = TestClient(api.app)

ARTICLE = (
    "Shares in the bank fell 4% on Monday after the company reported a "
    "$2 billion loss and warned of tighter liquidity."
)
VALID_CATEGORIES = {"business", "entertainment", "politics", "sport", "tech", api.UNCERTAIN_LABEL}


@pytest.fixture
def fake_llm(monkeypatch):
    # No real Groq calls in tests: free, offline, deterministic
    monkeypatch.setattr(api, "summarize_article", lambda text, category: "fake summary")


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_root_points_to_docs():
    assert client.get("/").json()["docs"] == "/docs"


def test_analyze_valid(fake_llm):
    r = client.post("/analyze", json={"text": ARTICLE})
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"category", "confidence", "summary", "entities"}
    assert body["category"] in VALID_CATEGORIES
    assert 0 <= body["confidence"] <= 1
    assert body["summary"] == "fake summary"


def test_bank_article_is_business(fake_llm):
    assert client.post("/analyze", json={"text": ARTICLE}).json()["category"] == "business"


def test_very_short_text_is_uncertain(fake_llm):
    r = client.post("/analyze", json={"text": "hey what you doing"})
    assert r.status_code == 200
    assert r.json()["category"] == api.UNCERTAIN_LABEL


def test_gibberish_still_returns_valid_category(fake_llm):
    r = client.post("/analyze", json={"text": "asdf qwer zxcv lorem ipsum 12345 qwerty uiop"})
    assert r.status_code == 200
    assert r.json()["category"] in VALID_CATEGORIES


def test_text_at_max_length_is_accepted(fake_llm):
    text = ("The bank reported a loss on Monday. " * 1000)[: api.MAX_TEXT_CHARS]
    assert len(text) == api.MAX_TEXT_CHARS
    assert client.post("/analyze", json={"text": text}).status_code == 200


def test_text_over_max_length_rejected():
    r = client.post("/analyze", json={"text": "a" * (api.MAX_TEXT_CHARS + 1)})
    assert r.status_code == 422


def test_empty_text_rejected():
    assert client.post("/analyze", json={"text": ""}).status_code == 422


def test_blank_text_rejected():
    assert client.post("/analyze", json={"text": "   "}).status_code == 422


def test_missing_field_rejected():
    assert client.post("/analyze", json={}).status_code == 422


def test_wrong_type_rejected():
    assert client.post("/analyze", json={"text": ["not", "a", "string"]}).status_code == 422


def test_entities_found_and_sorted(fake_llm):
    entities = client.post("/analyze", json={"text": ARTICLE}).json()["entities"]
    assert set(entities) == set(api.RELEVANT_LABELS)
    assert "$2 billion" in entities["MONEY"]
    assert "4%" in entities["PERCENT"]
    assert "Monday" in entities["DATE"]
    for values in entities.values():
        assert values == sorted(values)


def test_llm_failure_returns_safe_502(monkeypatch):
    def boom(text, category):
        raise api.SummarizationError("LLM request failed")

    monkeypatch.setattr(api, "summarize_article", boom)
    r = client.post("/analyze", json={"text": ARTICLE})
    assert r.status_code == 502
    assert "unavailable" in r.json()["detail"]
    assert "Traceback" not in r.text


def test_missing_api_key_becomes_summarization_error(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(api, "_client", None)
    with pytest.raises(api.SummarizationError):
        api.summarize_article(ARTICLE, "business")





def test_summarize_uses_category_prompt(monkeypatch):
    captured = {}

    def fake_create(model, messages):
        captured["prompt"] = messages[0]["content"]
        reply = SimpleNamespace(message=SimpleNamespace(content="fake summary"))
        return SimpleNamespace(choices=[reply])

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))
    )
    monkeypatch.setattr(api, "get_client", lambda: fake_client)

    assert api.summarize_article(ARTICLE, "business") == "fake summary"
    assert ARTICLE in captured["prompt"]
    assert "financial and operational risk" in captured["prompt"]