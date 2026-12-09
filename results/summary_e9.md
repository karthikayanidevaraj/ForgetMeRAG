# ForgetMeRAG evaluation results

Backend: **chroma** | embedder: **hashing** | seed 42

Synthetic documents with one planted secret each. Numbers are rates over deleted documents unless noted.

## E9 - Ablation: which feature prevents which failure?

ForgetMeRAG with one feature switched off at a time. Each column is a scenario designed to need a feature; values are failure rates over 10 trials (lower is better).

| variant | cached answer after deletion | cached answer after leaving a shared doc | hidden copy found by raw search after deletion | old text served after a crashed edit | deletion left incomplete after a crash | lost vector delete + id reuse leaks to next uploader | deleted text readable in the database file |
|---|---|---|---|---|---|---|---|
| full ForgetMeRAG | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| without cache invalidation | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| without content certificate | 0 | 0 | 1 | 0 | 0 | 0 | 0 |
| without write-ahead log | 0 | 0 | 0 | 0 | 1 | 0 | 0 |
| without retrieval check | 0 | 0 | 0 | 1 | 0 | 0 | 0 |
| without permanent ids | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| without secure delete | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| without permanent ids and retrieval check | 0 | 0 | 0 | 1 | 0 | 0.900 | 0 |
