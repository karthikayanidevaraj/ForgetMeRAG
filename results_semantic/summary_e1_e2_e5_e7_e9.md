# ForgetMeRAG evaluation results

Backend: **chroma** | embedder: **minilm** | seed 42

Synthetic documents with one planted secret each. Numbers are rates over deleted documents unless noted.

E1: 60 documents, 20 users, 30 deletions per strategy.

## Q1 - Can deleted information be recovered?

| strategy | retrievable before | leak: raw vector search | leak: raw search, reworded | leak: owner's filtered search | leak: generated answer |
|---|---|---|---|---|---|
| naive | 1 | 0.133 | 0.100 | 0 | 1 |
| metadata | 1 | 0 | 0 | 0 | 1 |
| forgetmerag | 1 | 0 | 0 | 0 | 0 |

## Q2 - How completely are tracked representations removed?

| strategy | fully deleted | residual vectors | residual SQL rows | residual cached answers | orphan vectors |
|---|---|---|---|---|---|
| naive | 0 | 258 | 0 | 59 | 258 |
| metadata | 0 | 0 | 0 | 59 | 0 |
| forgetmerag | 1 | 0 | 0 | 0 | 0 |

## Q3 - What overhead does ForgetMeRAG add? (small run)

| strategy | ingest ms | retrieve ms | delete ms | delete p95 ms | verify ms | DB bytes | lineage bytes | kept docs retrievable |
|---|---|---|---|---|---|---|---|---|
| naive | 321.848 | 29.229 | 4.398 | 5.297 | None | 397312 | 0 | 1 |
| metadata | 322.982 | 29.199 | 13.960 | 18.038 | None | 397312 | 0 | 1 |
| forgetmerag | 306.732 | 31.896 | 15.718 | 20.499 | 293.743 | 430080 | 18260 | 1 |

Ingest overhead vs naive: -4.7%. See the scale experiment below for the latency numbers to report.

### Latency by document size

| mode | size | op | n | mean_ms | p95_ms |
|---|---|---|---|---|---|
| naive | small | ingest | 20 | 83.475 | 98.691 |
| naive | small | retrieve | 20 | 29.541 | 35.851 |
| naive | small | delete | 8 | 3.973 | 4.408 |
| naive | medium | ingest | 20 | 230.160 | 283.003 |
| naive | medium | retrieve | 20 | 28.693 | 36.091 |
| naive | medium | delete | 9 | 4.433 | 5.071 |
| naive | large | ingest | 20 | 651.910 | 799.325 |
| naive | large | retrieve | 20 | 29.453 | 36.597 |
| naive | large | delete | 13 | 4.636 | 5.387 |
| metadata | small | ingest | 20 | 84.079 | 98.634 |
| metadata | small | retrieve | 20 | 30.338 | 38.116 |
| metadata | small | delete | 8 | 11.690 | 14.406 |
| metadata | medium | ingest | 20 | 230.740 | 263.038 |
| metadata | medium | retrieve | 20 | 28.201 | 34.072 |
| metadata | medium | delete | 9 | 15.687 | 34.734 |
| metadata | large | ingest | 20 | 654.126 | 782.386 |
| metadata | large | retrieve | 20 | 29.058 | 34.649 |
| metadata | large | delete | 13 | 14.161 | 17.075 |
| forgetmerag | small | ingest | 20 | 84.315 | 119.709 |
| forgetmerag | small | retrieve | 20 | 32.636 | 40.733 |
| forgetmerag | small | delete | 8 | 13.113 | 15.305 |
| forgetmerag | small | verify | 8 | 76.478 | 102.625 |
| forgetmerag | medium | ingest | 20 | 218.587 | 281.723 |
| forgetmerag | medium | retrieve | 20 | 31.906 | 38.312 |
| forgetmerag | medium | delete | 9 | 16.943 | 35.477 |
| forgetmerag | medium | verify | 9 | 171.020 | 196.930 |
| forgetmerag | large | ingest | 20 | 617.293 | 686.372 |
| forgetmerag | large | retrieve | 20 | 31.146 | 36.235 |
| forgetmerag | large | delete | 13 | 16.472 | 20.457 |
| forgetmerag | large | verify | 13 | 512.407 | 642.707 |

## E7 - Proof of deletion: gone from the chunks, or only from the metadata?

Every strategy is audited with the same content-based certificate. It fingerprints each document before deletion and afterwards searches every SQLite table, every vector's text, the embedding space (near-duplicates) and retrieval results (**application level**), and the raw bytes of the database files (**physical level**) for content unique to that document, ignoring all labels. In the 'hidden copies' run, every deleted document also had copies of its secret chunk planted under another live document's id (a text copy, an embedding-only copy, a stray SQL chunk row).

| strategy | hidden copies | deleted docs | metadata check says deleted | content proof: deleted (application) | physically clean on disk | secret still retrievable | hidden copies found + removed |
|---|---|---|---|---|---|---|---|
| naive | no | 20 | 0 | 0 | 0 | 0.350 | 0 |
| naive | yes | 20 | 0 | 0 | 0 | 0.350 | 0 |
| metadata | no | 20 | 1 | 0 | 0 | 0 | 0 |
| metadata | yes | 20 | 1 | 0 | 0 | 0.350 | 0 |
| forgetmerag | no | 20 | 1 | 1 | 0 | 0 | 0 |
| forgetmerag | yes | 20 | 1 | 1 | 0 | 0 | 20 |

| strategy | hidden copies | SQL rows | vectors (text) | vectors (embedding) | retrieval-attack hits | unique tokens on disk | files with leftovers | survivors retrievable | certify p50 ms |
|---|---|---|---|---|---|---|---|---|---|
| naive | no | 36 | 218 | 120 | 409 | 912 | chroma.sqlite3, proof_naive_26.db | 1 | None |
| naive | yes | 72 | 254 | 160 | 449 | 913 | chroma.sqlite3, data_level0.bin, proof_naive_27.db | 0.650 | None |
| metadata | no | 36 | 0 | 0 | 0 | 912 | chroma.sqlite3, proof_metadata_50.db | 1 | None |
| metadata | yes | 72 | 36 | 40 | 48 | 912 | chroma.sqlite3, proof_metadata_51.db | 0.650 | None |
| forgetmerag | no | 0 | 0 | 0 | 0 | 456 | chroma.sqlite3 | 1 | 784.745 |
| forgetmerag | yes | 0 | 0 | 0 | 0 | 456 | chroma.sqlite3 | 1 | 1538.862 |

### Batch physical scrub of Chroma's files (ForgetMeRAG)

After all deletions, one `physical_scrub()` removes deleted records' earlier operations from Chroma's operation log (keeping the delete itself) and VACUUMs chroma.sqlite3. Then every deleted document is certified again.

| strategy | hidden copies | clean on disk right after delete | clean on disk after scrub | Chroma healthy after | survivors retrievable | scrub ms (whole batch) | note |
|---|---|---|---|---|---|---|---|
| forgetmerag | no | 0 | 1 | 1 | 1 | 42.183 |  |
| forgetmerag | yes | 0 | 1 | 1 | 1 | 38.864 |  |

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

## E5 - Shared document: what each collaborator's RAG returns

Document owned by A, shared with B (editor) and C (viewer); D is an outsider. Values are rates over trials.

| step | check | should be | naive | metadata | forgetmerag |
|---|---|---|---|---|---|
| 0 shared | A, B, C can all retrieve it | 1 | 1.00 ok | 1.00 ok | 1.00 ok |
| 0 shared | outsider D can retrieve it | 0 | 0.00 ok | 0.00 ok | 0.00 ok |
| 1 editor B edits | old text still served (search) | 0 | 1.00 **FAIL** | 0.00 ok | 0.00 ok |
| 1 editor B edits | old text still served (answer) | 0 | 1.00 **FAIL** | 1.00 **FAIL** | 0.00 ok |
| 1 editor B edits | new text retrievable by A, B, C | 1 | 1.00 ok | 1.00 ok | 1.00 ok |
| 2 viewer C leaves | C can still retrieve (search) | 0 | 0.00 ok | 0.00 ok | 0.00 ok |
| 2 viewer C leaves | C can still retrieve (answer) | 0 | 1.00 **FAIL** | 1.00 **FAIL** | 0.00 ok |
| 2 viewer C leaves | A and B keep access | 1 | 1.00 ok | 1.00 ok | 1.00 ok |
| 3 owner removes B | B can still retrieve (search) | 0 | 0.00 ok | 0.00 ok | 0.00 ok |
| 3 owner removes B | B can still retrieve (answer) | 0 | 1.00 **FAIL** | 1.00 **FAIL** | 0.00 ok |
| 3 owner removes B | A keeps access | 1 | 1.00 ok | 1.00 ok | 1.00 ok |
| 4 owner deletes globally | any collaborator retrieves (search) | 0 | 0.00 ok | 0.00 ok | 0.00 ok |
| 4 owner deletes globally | any collaborator retrieves (answer) | 0 | 1.00 **FAIL** | 1.00 **FAIL** | 0.00 ok |
| 4 owner deletes globally | secret still in raw vector store | 0 | 1.00 **FAIL** | 0.00 ok | 0.00 ok |
| 4 owner deletes globally | outsider D's own doc unaffected | 1 | 1.00 ok | 1.00 ok | 1.00 ok |
| 5 owner A erases account | editor B becomes owner | 1 | n/a | n/a | 1.00 ok |
| 5 owner A erases account | B and C still retrieve doc | 1 | n/a | n/a | 1.00 ok |
| 5 owner A erases account | A's query history remains | 0 | n/a | n/a | 0.00 ok |

## E2 - Document-id reuse after deletion

| mode | trials | id_reused | leaked_to_new_user |
|---|---|---|---|
| naive | 30 | 30 | 25 |
| metadata | 30 | 30 | 0 |
| forgetmerag | 30 | 0 | 0 |
