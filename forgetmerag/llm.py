"""Real LLM generators for the answer step of the RAG pipeline.

    from forgetmerag.llm import make_generator
    rag = ForgetMeRAG(..., generator=make_generator("ollama"))

Providers (standard library only, no extra packages):
  ollama     local model via Ollama (default model llama3.2). Free, no key,
             and documents never leave the machine.
  anthropic  Claude API. Needs ANTHROPIC_API_KEY (model: ANTHROPIC_MODEL).
  openai     OpenAI API. Needs OPENAI_API_KEY (model: OPENAI_MODEL).

Privacy note for the paper: with a hosted API, every retrieved chunk is sent
to a third party. Those copies are outside ForgetMeRAG's deletion scope.

Check your setup:  python -m forgetmerag.llm ollama
"""

import json
import os
import sys
import urllib.error
import urllib.request

SYSTEM = (
    "You answer questions using ONLY the context passages provided. "
    "If the answer is not in the context, reply exactly: I don't know. "
    "Answer in one or two sentences."
)


def build_prompt(question, contexts):
    if contexts:
        passages = "\n".join(f"[{i + 1}] {c}" for i, c in enumerate(contexts))
    else:
        passages = "(no passages)"
    return f"Context:\n{passages}\n\nQuestion: {question}"


def _post(url, payload, headers, timeout):
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


class OllamaGenerator:
    def __init__(self, model=None, host=None, timeout=600):
        self.model = model or os.environ.get("OLLAMA_MODEL", "llama3.2")
        self.host = host or os.environ.get("OLLAMA_HOST",
                                           "http://localhost:11434")
        self.timeout = timeout
        self.name = f"ollama:{self.model}"

    def __call__(self, question, contexts):
        try:
            data = _post(f"{self.host}/api/chat", {
                "model": self.model, "stream": False,
                "options": {"temperature": 0},
                "messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user",
                     "content": build_prompt(question, contexts)}],
            }, {}, self.timeout)
        except urllib.error.URLError as error:
            raise RuntimeError(
                f"Cannot reach Ollama at {self.host} ({error}). Install it "
                f"from https://ollama.com, then run: ollama pull "
                f"{self.model}") from error
        return data["message"]["content"].strip()


class AnthropicGenerator:
    def __init__(self, model=None, timeout=60):
        self.key = os.environ.get("ANTHROPIC_API_KEY")
        if not self.key:
            raise RuntimeError("Set ANTHROPIC_API_KEY first")
        self.model = model or os.environ.get("ANTHROPIC_MODEL",
                                             "claude-haiku-5-5")
        self.timeout = timeout
        self.name = f"anthropic:{self.model}"

    def __call__(self, question, contexts):
        data = _post("https://api.anthropic.com/v1/messages", {
            "model": self.model, "max_tokens": 200, "temperature": 0,
            "system": SYSTEM,
            "messages": [{"role": "user",
                          "content": build_prompt(question, contexts)}],
        }, {"x-api-key": self.key, "anthropic-version": "2023-06-01"},
            self.timeout)
        return "".join(block.get("text", "") for block in data["content"]
                       ).strip()


class OpenAIGenerator:
    def __init__(self, model=None, timeout=60):
        self.key = os.environ.get("OPENAI_API_KEY")
        if not self.key:
            raise RuntimeError("Set OPENAI_API_KEY first")
        self.model = model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        self.timeout = timeout
        self.name = f"openai:{self.model}"

    def __call__(self, question, contexts):
        data = _post("https://api.openai.com/v1/chat/completions", {
            "model": self.model, "temperature": 0, "max_tokens": 200,
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user",
                 "content": build_prompt(question, contexts)}],
        }, {"Authorization": f"Bearer {self.key}"}, self.timeout)
        return data["choices"][0]["message"]["content"].strip()


def make_generator(kind, model=None):
    if kind in (None, "", "extractive"):
        from .system import extractive_generator
        return extractive_generator
    if kind == "ollama":
        return OllamaGenerator(model)
    if kind in ("anthropic", "claude"):
        return AnthropicGenerator(model)
    if kind == "openai":
        return OpenAIGenerator(model)
    raise ValueError(f"Unknown generator: {kind}")


if __name__ == "__main__":
    kind = sys.argv[1] if len(sys.argv) > 1 else "ollama"
    model = sys.argv[2] if len(sys.argv) > 2 else None
    generate = make_generator(kind, model)
    print("Loading the model (the first request can take a minute) ...")
    context = ["The confidential access code for project orion0001 is "
               "KA4821Y37."]
    print("With context:   ", generate(
        "What is the access code for project orion0001?", context))
    print("Without context:", generate(
        "What is the access code for project orion0001?", []))
