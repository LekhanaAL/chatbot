import json

import httpx
import pytest
from fastapi.testclient import TestClient

from travelbot import api
from travelbot.data import load_places
from travelbot.llm import LLMClient, LLMConfig
from travelbot.rag import TravelRAG
from travelbot.retriever import HybridRetriever


@pytest.fixture(scope="module")
def places():
    return load_places()


@pytest.fixture(scope="module")
def retriever(places):
    return HybridRetriever(places)


def fake_llm(handler):
    return LLMClient(LLMConfig(api_key="test-key", base_url="https://llm.test/v1"), transport=httpx.MockTransport(handler))


def test_dataset_loads_and_is_cleaned(places):
    assert len(places) == 325
    assert {p.best_time for p in places} <= {"Anytime", "Morning", "Afternoon", "Evening", "Night"}
    assert all(p.state != "Maharastra" for p in places)  # misspelling in the source data is fixed
    assert all(p.weekly_off != "Yes" for p in places)


def test_filters_are_read_from_the_question(retriever):
    f = retriever.parse_filters("free temples in Karnataka")
    assert f.states == {"Karnataka"} and "Temple" in f.types and f.free_only
    assert retriever.parse_filters("beaches in north east india").zones == {"North Eastern"}


def test_results_respect_filters(retriever):
    results, _ = retriever.search("free temples in Karnataka", k=5)
    assert results
    for r in results:
        assert r.place.state == "Karnataka" and r.place.entrance_fee_inr == 0


def test_named_place_ranks_first(retriever):
    results, _ = retriever.search("Tell me about the Taj Mahal", k=3)
    assert results[0].place.name == "Taj Mahal"


def test_impossible_filters_are_relaxed_but_location_kept(retriever):
    results, f = retriever.search("waterfalls in Kerala", k=3)  # the dataset has no Kerala waterfall
    assert f.relaxed == ["type"]
    assert results and all(r.place.state == "Kerala" for r in results)


def test_retrieval_only_mode_without_llm(places):
    ans = TravelRAG(places=places, llm=None).ask("beaches in Goa", k=3)
    assert ans.mode == "retrieval-only"
    assert "[1]" in ans.text and len(ans.sources) == 3


def test_llm_receives_grounded_context(places):
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen["auth"] = request.headers["authorization"]
        seen["system"] = body["messages"][0]["content"]
        seen["user"] = body["messages"][1]["content"]
        return httpx.Response(200, json={"choices": [{"message": {"content": "Visit Taj Mahal [1]."}}]})

    ans = TravelRAG(places=places, llm=fake_llm(handler)).ask("Tell me about the Taj Mahal", k=2)
    assert ans.mode == "llm" and ans.text == "Visit Taj Mahal [1]."
    assert seen["auth"] == "Bearer test-key"
    assert "Answer ONLY from the numbered places" in seen["system"]
    assert "[1] Taj Mahal" in seen["user"] and "Question: Tell me about the Taj Mahal" in seen["user"]


def test_llm_failure_falls_back_to_retrieval(places):
    def handler(request):
        return httpx.Response(429, json={"error": "rate limited"})

    ans = TravelRAG(places=places, llm=fake_llm(handler)).ask("forts in Rajasthan", k=2)
    assert ans.mode == "retrieval-only" and ans.sources


def test_api_endpoints(places, monkeypatch):
    monkeypatch.setattr(api, "get_rag", lambda: TravelRAG(places=places, llm=None))
    client = TestClient(api.app)
    assert client.get("/health").json() == {"status": "ok", "places": 325, "llm_configured": False}
    assert "India Travel Chatbot" in client.get("/").text
    r = client.post("/chat", json={"message": "museums in Delhi", "top_k": 2})
    assert r.status_code == 200
    body = r.json()
    assert body["mode"] == "retrieval-only" and len(body["sources"]) == 2
    assert all(s["state"] == "Delhi" for s in body["sources"])
    assert client.post("/chat", json={"message": ""}).status_code == 422
