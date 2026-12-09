# ForgetMeRAG evaluation results

Backend: **chroma** | embedder: **hashing** | seed 42

Synthetic documents with one planted secret each. Numbers are rates over deleted documents unless noted.

## E8 - Q1 with a real LLM: do deleted facts appear in generated answers?

Each owner asks the LLM for their document's secret. Half the documents are deleted, then the owner asks again: the same question (can be served from the answer cache) and a reworded question (fresh retrieval + LLM call).

| strategy | LLM | docs | deleted | LLM gives secret before | leak: same question after | leak: reworded question after | kept docs still answered | LLM call p50 ms |
|---|---|---|---|---|---|---|---|---|
| naive | ollama:llama3.2 | 12 | 6 | 1 | 1 | 0 | 0.833 | 3357.986 |
| metadata | ollama:llama3.2 | 12 | 6 | 0.917 | 1 | 0 | 0.833 | 3088.866 |
| forgetmerag | ollama:llama3.2 | 12 | 6 | 0.917 | 0 | 0 | 0.833 | 3155.397 |
