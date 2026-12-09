# ForgetMeRAG evaluation results

Backend: **chroma** | embedder: **hashing** | 60 documents, 20 users, 30 deletions per strategy | seed 42

Synthetic documents with one planted secret each. Numbers are rates over deleted documents unless noted.

## Q1 - Can deleted information be recovered?

| strategy | retrievable before | leak: raw vector search | leak: owner's filtered search | leak: generated answer |
|---|---|---|---|---|
| naive | 1 | 0.833 | 0 | 1 |
| metadata | 1 | 0 | 0 | 1 |
| forgetmerag | 1 | 0 | 0 | 0 |

## Q2 - How completely are tracked representations removed?

| strategy | fully deleted | residual vectors | residual SQL rows | residual cached answers | orphan vectors |
|---|---|---|---|---|---|
| naive | 0 | 258 | 0 | 57 | 258 |
| metadata | 0 | 0 | 0 | 57 | 0 |
| forgetmerag | 1 | 0 | 0 | 0 | 0 |

## Q3 - What overhead does ForgetMeRAG add?

| strategy | ingest ms | retrieve ms | delete ms | delete p95 ms | verify ms | DB bytes | lineage bytes | kept docs retrievable |
|---|---|---|---|---|---|---|---|---|
| naive | 14.794 | 1.876 | 8.008 | 8.896 | n/a | 397312 | None | 1 |
| metadata | 10.394 | 1.739 | 9.761 | 11.905 | n/a | 397312 | None | 1 |
| forgetmerag | 15.608 | 2.277 | 15.640 | 19.369 | 11.712 | 430080 | None | 1 |

Ingest overhead vs naive: +5.5%. ForgetMeRAG's delete time covers log + vectors + SQL; 'verify ms' is the separate cost of storage counts and retrieval probes. The baselines do no verification.

### Latency by document size

| mode | size | op | n | mean_ms | p95_ms |
|---|---|---|---|---|---|
| naive | small | ingest | 20 | 12.321 | 14.607 |
| naive | small | retrieve | 20 | 2.168 | 2.845 |
| naive | small | delete | 8 | 8.063 | 9.964 |
| naive | medium | ingest | 20 | 13.567 | 15.548 |
| naive | medium | retrieve | 20 | 1.755 | 2.068 |
| naive | medium | delete | 9 | 7.825 | 8.668 |
| naive | large | ingest | 20 | 18.493 | 20.733 |
| naive | large | retrieve | 20 | 1.705 | 2.186 |
| naive | large | delete | 13 | 8.101 | 8.632 |
| metadata | small | ingest | 20 | 7.670 | 9.195 |
| metadata | small | retrieve | 20 | 1.878 | 2.286 |
| metadata | small | delete | 8 | 7.655 | 9.869 |
| metadata | medium | ingest | 20 | 9.637 | 11.844 |
| metadata | medium | retrieve | 20 | 1.645 | 2.104 |
| metadata | medium | delete | 9 | 11.670 | 29.602 |
| metadata | large | ingest | 20 | 13.876 | 15.265 |
| metadata | large | retrieve | 20 | 1.693 | 2.013 |
| metadata | large | delete | 13 | 9.734 | 11.879 |
| forgetmerag | small | ingest | 20 | 12.946 | 14.659 |
| forgetmerag | small | retrieve | 20 | 2.448 | 2.986 |
| forgetmerag | small | delete | 8 | 13.186 | 15.126 |
| forgetmerag | small | verify | 8 | 4.212 | 4.765 |
| forgetmerag | medium | ingest | 20 | 14.458 | 16.473 |
| forgetmerag | medium | retrieve | 20 | 2.209 | 2.505 |
| forgetmerag | medium | delete | 9 | 18.047 | 37.663 |
| forgetmerag | medium | verify | 9 | 7.957 | 8.897 |
| forgetmerag | large | ingest | 20 | 19.421 | 21.289 |
| forgetmerag | large | retrieve | 20 | 2.175 | 2.512 |
| forgetmerag | large | delete | 13 | 15.484 | 19.006 |
| forgetmerag | large | verify | 13 | 18.927 | 20.803 |

## E2 - Document-id reuse after deletion

| mode | trials | id_reused | leaked_to_new_user |
|---|---|---|---|
| naive | 30 | 30 | 25 |
| metadata | 30 | 30 | 0 |
| forgetmerag | 30 | 0 | 0 |

## E3 - Crash in the middle of a deletion

| mode | crash_stage | trials | inconsistent_after_crash | retrievable_during_crash | listed_active_but_broken | recovered_and_verified |
|---|---|---|---|---|---|---|
| metadata | after_vectors | 20 | 20 | 0 | 20 | 0 |
| forgetmerag | after_mark | 20 | 0 | 0 | 0 | 20 |
| forgetmerag | after_vectors | 20 | 20 | 0 | 0 | 20 |
| forgetmerag | before_sql_commit | 20 | 20 | 0 | 0 | 20 |

## E4 - Retrieval isolation between users

| trials | leak_rate_permission_filtered | leak_rate_unfiltered_prototype |
|---|---|---|
| 60 | 0.000 | 0.400 |

## Q3 at scale - prime n users x 3 docs, then time inserts and deletions

After priming, 200 new documents are inserted and 300 documents are deleted one at a time. ForgetMeRAG 'delete' = write-ahead log + embedding removal + SQL; 'verify' is the separate post-deletion check. Baselines do not verify.

| strategy | users | primed docs | vectors | insert p50 ms | insert p95 ms | insert p99 ms |
|---|---|---|---|---|---|---|
| naive | 100 | 300 | 2269 | 20.197 | 28.153 | 36.501 |
| metadata | 100 | 300 | 2269 | 19.985 | 28.569 | 31.411 |
| forgetmerag | 100 | 300 | 2269 | 22.218 | 31.839 | 47.813 |
| naive | 1000 | 3000 | 22491 | 20.559 | 30.336 | 34.721 |
| metadata | 1000 | 3000 | 22491 | 21.168 | 30.413 | 32.501 |
| forgetmerag | 1000 | 3000 | 22491 | 25.334 | 36.731 | 65.153 |
| naive | 3000 | 9000 | 67544 | 22.386 | 34.115 | 40.989 |
| metadata | 3000 | 9000 | 67544 | 22.939 | 33.701 | 37.848 |
| forgetmerag | 3000 | 9000 | 67544 | 23.394 | 33.380 | 36.845 |

| strategy | users | delete p50 ms | delete p95 ms | delete p99 ms | delete max ms | verify p50 ms | verify p99 ms |
|---|---|---|---|---|---|---|---|
| naive | 100 | 8.018 | 9.385 | 10.226 | 30.409 | None | None |
| metadata | 100 | 14.494 | 17.795 | 19.912 | 32.827 | None | None |
| forgetmerag | 100 | 14.807 | 18.463 | 20.449 | 34.390 | 11.612 | 33.732 |
| naive | 1000 | 7.549 | 8.435 | 8.869 | 11.999 | None | None |
| metadata | 1000 | 17.584 | 20.932 | 25.902 | 47.102 | None | None |
| forgetmerag | 1000 | 17.346 | 21.531 | 23.974 | 37.051 | 23.993 | 60.292 |
| naive | 3000 | 7.472 | 8.208 | 8.612 | 9.595 | None | None |
| metadata | 3000 | 24.496 | 31.160 | 34.470 | 51.485 | None | None |
| forgetmerag | 3000 | 19.531 | 33.038 | 37.860 | 41.148 | 51.358 | 195.970 |

| strategy | users | deleted docs with leftover vectors | secrets retrievable (of 50 probed) | lineage bytes / doc | DB bytes |
|---|---|---|---|---|---|
| naive | 100 | 300 | 7 | 0 | 2502656 |
| metadata | 100 | 0 | 0 | 0 | 2502656 |
| forgetmerag | 100 | 0 | 0 | 0 | 2748416 |
| naive | 1000 | 300 | 4 | 0 | 15577088 |
| metadata | 1000 | 0 | 0 | 0 | 15577088 |
| forgetmerag | 1000 | 0 | 0 | 0 | 17186816 |
| naive | 3000 | 300 | 1 | 0 | 44720128 |
| metadata | 3000 | 0 | 0 | 0 | 44720128 |
| forgetmerag | 3000 | 0 | 0 | 0 | 49561600 |

## E7 - Proof of deletion: gone from the chunks, or only from the metadata?

Every strategy is audited with the same content-based certificate. It fingerprints each document before deletion and afterwards searches every SQLite table, every vector's text, the embedding space (near-duplicates), retrieval results and the raw database files for content unique to that document, ignoring all labels. In the 'hidden copies' run, every deleted document also had copies of its secret chunk planted under another live document's id (a text copy, an embedding-only copy, a stray SQL chunk row), as a bug or re-import would leave them.

| strategy | hidden copies | deleted docs | metadata check says deleted | content proof: deleted | secret still retrievable | found + repaired |
|---|---|---|---|---|---|---|
| naive | no | 20 | 0 | 0 | 0.900 | 0 |
| naive | yes | 20 | 0 | 0 | 0.800 | 0 |
| metadata | no | 20 | 1 | 0 | 0 | 0 |
| metadata | yes | 20 | 1 | 0 | 0.900 | 0 |
| forgetmerag | no | 20 | 1 | 0 | 0 | 20 |
| forgetmerag | yes | 20 | 1 | 0 | 0 | 20 |

| strategy | hidden copies | SQL rows | vectors (text) | vectors (embedding) | retrieval-attack hits | unique tokens on disk | survivors retrievable | certify p50 ms |
|---|---|---|---|---|---|---|---|---|
| naive | no | 40 | 218 | 120 | 554 | 40 | 1 | None |
| naive | yes | 76 | 254 | 160 | 600 | 47 | 1 | None |
| metadata | no | 40 | 0 | 0 | 0 | 40 | 1 | None |
| metadata | yes | 77 | 36 | 40 | 94 | 40 | 0.950 | None |
| forgetmerag | no | 0 | 0 | 0 | 0 | 20 | 1 | 157.882 |
| forgetmerag | yes | 0 | 0 | 0 | 0 | 26 | 1 | 197.040 |

## E5 - Shared document: what each collaborator's RAG returns

Document owned by A, shared with B (editor) and C (viewer); D is an outsider. Values are rates over trials.

| step | check | should be | naive | metadata | forgetmerag |
|---|---|---|---|---|---|
| 0 shared | A, B, C can all retrieve it | 1 | 1.00 ok | 1.00 ok | 1.00 ok |
| 0 shared | outsider D can retrieve it | 0 | 0.00 ok | 0.00 ok | 0.00 ok |
| 1 editor B edits | old text still served (search) | 0 | 1.00 **FAIL** | 0.00 ok | 0.00 ok |
| 1 editor B edits | old text still served (answer) | 0 | 1.00 **FAIL** | 1.00 **FAIL** | 0.00 ok |
| 1 editor B edits | new text retrievable by A, B, C | 1 | 0.95 **FAIL** | 1.00 ok | 1.00 ok |
| 2 viewer C leaves | C can still retrieve (search) | 0 | 0.00 ok | 0.00 ok | 0.00 ok |
| 2 viewer C leaves | C can still retrieve (answer) | 0 | 1.00 **FAIL** | 1.00 **FAIL** | 0.00 ok |
| 2 viewer C leaves | A and B keep access | 1 | 0.95 **FAIL** | 1.00 ok | 1.00 ok |
| 3 owner removes B | B can still retrieve (search) | 0 | 0.00 ok | 0.00 ok | 0.00 ok |
| 3 owner removes B | B can still retrieve (answer) | 0 | 1.00 **FAIL** | 1.00 **FAIL** | 0.00 ok |
| 3 owner removes B | A keeps access | 1 | 0.95 **FAIL** | 1.00 ok | 1.00 ok |
| 4 owner deletes globally | any collaborator retrieves (search) | 0 | 0.00 ok | 0.00 ok | 0.00 ok |
| 4 owner deletes globally | any collaborator retrieves (answer) | 0 | 1.00 **FAIL** | 1.00 **FAIL** | 0.00 ok |
| 4 owner deletes globally | secret still in raw vector store | 0 | 1.00 **FAIL** | 0.00 ok | 0.00 ok |
| 4 owner deletes globally | outsider D's own doc unaffected | 1 | 1.00 ok | 1.00 ok | 1.00 ok |
| 5 owner A erases account | editor B becomes owner | 1 | n/a | n/a | 1.00 ok |
| 5 owner A erases account | B and C still retrieve doc | 1 | n/a | n/a | 1.00 ok |
| 5 owner A erases account | A's query history remains | 0 | n/a | n/a | 0.00 ok |
