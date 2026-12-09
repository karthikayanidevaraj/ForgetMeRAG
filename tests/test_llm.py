"""LLM generators: request format and wiring (network is faked)."""

import pytest

from forgetmerag import ForgetMeRAG, llm


def test_ollama_request_and_rag_wiring(monkeypatch):
    sent = {}

    def fake_post(url, payload, headers, timeout):
        sent.update(url=url, payload=payload)
        return {"message": {"content": " The code is KA4821Y37. "}}

    monkeypatch.setattr(llm, "_post", fake_post)
    rag = ForgetMeRAG(generator=llm.make_generator("ollama", "llama3.2"))
    a = rag.add_user("A")
    rag.ingest(a, "The confidential access code for project orion0001 "
                  "is KA4821Y37.")
    result = rag.answer(a, "What is the access code for orion0001?")
    assert result["answer"] == "The code is KA4821Y37."
    assert sent["url"].endswith("/api/chat")
    assert sent["payload"]["model"] == "llama3.2"
    prompt = sent["payload"]["messages"][1]["content"]
    assert "KA4821Y37" in prompt and "orion0001" in prompt


def test_missing_api_key_is_explained(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        llm.make_generator("anthropic")
