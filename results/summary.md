# ForgetMeRAG evaluation results

Backend: **chroma** | embedder: **hashing** | seed 42

Synthetic documents with one planted secret each. Numbers are rates over deleted documents unless noted.

E1: 60 documents, 20 users, 30 deletions per strategy.

## Q1 - Can deleted information be recovered?

| strategy | retrievable before | leak: raw vector search | leak: raw search, reworded | leak: owner's filtered search | leak: generated answer |
|---|---|---|---|---|---|
| naive | 1 | 0.800 | 0.067 | 0 | 1 |
| metadata | 1 | 0 | 0 | 0 | 1 |
| forgetmerag | 1 | 0 | 0 | 0 | 0 |

## Q2 - How completely are tracked representations removed?

| strategy | fully deleted | residual vectors | residual SQL rows | residual cached answers | orphan vectors |
|---|---|---|---|---|---|
| naive | 0 | 258 | 0 | 57 | 258 |
| metadata | 0 | 0 | 0 | 57 | 0 |
| forgetmerag | 1 | 0 | 0 | 0 | 0 |

## Q3 - What overhead does ForgetMeRAG add? (small run)

| strategy | ingest ms | retrieve ms | delete ms | delete p95 ms | verify ms | DB bytes | lineage bytes | kept docs retrievable |
|---|---|---|---|---|---|---|---|---|
| naive | 3.315 | 0.607 | 0.400 | 0.516 | n/a | 397312 | 12288 | 1 |
| metadata | 3.308 | 0.612 | 5.733 | 4.392 | n/a | 397312 | 12288 | 1 |
| forgetmerag | 3.500 | 0.660 | 6.399 | 4.361 | 4.449 | 430080 | 45056 | 1 |

Ingest overhead vs naive: +5.6%. See the scale experiment below for the latency numbers to report.

### Latency by document size

| mode | size | op | n | mean_ms | p95_ms |
|---|---|---|---|---|---|
| naive | small | ingest | 20 | 2.301 | 3.180 |
| naive | small | retrieve | 20 | 0.678 | 0.815 |
| naive | small | delete | 8 | 0.385 | 0.502 |
| naive | medium | ingest | 20 | 2.817 | 3.535 |
| naive | medium | retrieve | 20 | 0.570 | 0.639 |
| naive | medium | delete | 9 | 0.377 | 0.430 |
| naive | large | ingest | 20 | 4.826 | 5.799 |
| naive | large | retrieve | 20 | 0.574 | 0.654 |
| naive | large | delete | 13 | 0.425 | 0.588 |
| metadata | small | ingest | 20 | 2.175 | 2.937 |
| metadata | small | retrieve | 20 | 0.695 | 0.864 |
| metadata | small | delete | 8 | 2.119 | 3.222 |
| metadata | medium | ingest | 20 | 2.921 | 3.914 |
| metadata | medium | retrieve | 20 | 0.563 | 0.626 |
| metadata | medium | delete | 9 | 13.344 | 62.601 |
| metadata | large | ingest | 20 | 4.829 | 5.815 |
| metadata | large | retrieve | 20 | 0.576 | 0.673 |
| metadata | large | delete | 13 | 2.688 | 4.148 |
| forgetmerag | small | ingest | 20 | 2.356 | 3.038 |
| forgetmerag | small | retrieve | 20 | 0.761 | 1.185 |
| forgetmerag | small | delete | 8 | 2.631 | 3.576 |
| forgetmerag | small | verify | 8 | 1.212 | 1.306 |
| forgetmerag | medium | ingest | 20 | 3.011 | 3.975 |
| forgetmerag | medium | retrieve | 20 | 0.589 | 0.641 |
| forgetmerag | medium | delete | 9 | 14.373 | 65.440 |
| forgetmerag | medium | verify | 9 | 2.897 | 3.364 |
| forgetmerag | large | ingest | 20 | 5.135 | 7.183 |
| forgetmerag | large | retrieve | 20 | 0.629 | 0.799 |
| forgetmerag | large | delete | 13 | 3.198 | 3.977 |
| forgetmerag | large | verify | 13 | 7.516 | 8.174 |

## Q3 at scale - prime n users x 3 docs, then time inserts and deletions

After priming, 200 new documents are inserted and 300 documents are deleted one at a time. ForgetMeRAG 'delete' = write-ahead log + embedding removal + SQL; 'verify' is the separate post-deletion check. Baselines do not verify.

| strategy | users | primed docs | vectors | insert p50 ms | insert p95 ms | insert p99 ms |
|---|---|---|---|---|---|---|
| naive | 100 | 300 | 2269 | 7.236 | 11.148 | 12.142 |
| metadata | 100 | 300 | 2269 | 7.268 | 10.893 | 14.499 |
| forgetmerag | 100 | 300 | 2269 | 7.340 | 11.689 | 20.519 |
| naive | 1000 | 3000 | 22491 | 8.211 | 12.650 | 14.274 |
| metadata | 1000 | 3000 | 22491 | 7.792 | 11.881 | 13.072 |
| forgetmerag | 1000 | 3000 | 22491 | 9.175 | 13.986 | 15.460 |
| naive | 3000 | 9000 | 67544 | 9.822 | 15.208 | 20.652 |
| metadata | 3000 | 9000 | 67544 | 8.335 | 12.878 | 13.887 |
| forgetmerag | 3000 | 9000 | 67544 | 8.611 | 13.533 | 16.787 |

| strategy | users | delete p50 ms | delete p95 ms | delete p99 ms | delete max ms | verify p50 ms | verify p99 ms |
|---|---|---|---|---|---|---|---|
| naive | 100 | 0.406 | 0.486 | 0.544 | 0.574 | n/a | n/a |
| metadata | 100 | 4.364 | 6.307 | 7.741 | 20.409 | n/a | n/a |
| forgetmerag | 100 | 4.547 | 5.919 | 6.670 | 13.140 | 6.261 | 18.263 |
| naive | 1000 | 0.453 | 0.562 | 0.608 | 0.708 | n/a | n/a |
| metadata | 1000 | 5.458 | 6.752 | 8.892 | 21.150 | n/a | n/a |
| forgetmerag | 1000 | 5.155 | 6.577 | 8.205 | 20.339 | 10.660 | 30.498 |
| naive | 3000 | 0.517 | 0.599 | 0.652 | 0.698 | n/a | n/a |
| metadata | 3000 | 7.556 | 10.543 | 20.883 | 22.922 | n/a | n/a |
| forgetmerag | 3000 | 5.132 | 7.559 | 7.952 | 19.905 | 16.664 | 44.458 |

| strategy | users | deleted docs with leftover vectors | secrets retrievable (of 50 probed) | lineage bytes / doc | DB bytes |
|---|---|---|---|---|---|
| naive | 100 | 300 | 7 | 24.576 | 2502656 |
| metadata | 100 | 0 | 0 | 24.576 | 2502656 |
| forgetmerag | 100 | 0 | 0 | 344.064 | 2748416 |
| naive | 1000 | 300 | 6 | 3.840 | 15577088 |
| metadata | 1000 | 0 | 0 | 3.840 | 15577088 |
| forgetmerag | 1000 | 0 | 0 | 506.880 | 17186816 |
| naive | 3000 | 300 | 1 | 1.336 | 44720128 |
| metadata | 3000 | 0 | 0 | 1.336 | 44720128 |
| forgetmerag | 3000 | 0 | 0 | 527.583 | 49561600 |

## E7 - Proof of deletion: gone from the chunks, or only from the metadata?

Every strategy is audited with the same content-based certificate. It fingerprints each document before deletion and afterwards searches every SQLite table, every vector's text, the embedding space (near-duplicates) and retrieval results (**application level**), and the raw bytes of the database files (**physical level**) for content unique to that document, ignoring all labels. In the 'hidden copies' run, every deleted document also had copies of its secret chunk planted under another live document's id (a text copy, an embedding-only copy, a stray SQL chunk row).

| strategy | hidden copies | deleted docs | metadata check says deleted | content proof: deleted (application) | physically clean on disk | secret still retrievable | hidden copies found + removed |
|---|---|---|---|---|---|---|---|
| naive | no | 20 | 0 | 0 | 0 | 0.900 | 0 |
| naive | yes | 20 | 0 | 0 | 0 | 0.800 | 0 |
| metadata | no | 20 | 1 | 0 | 0 | 0 | 0 |
| metadata | yes | 20 | 1 | 0 | 0 | 0.900 | 0 |
| forgetmerag | no | 20 | 1 | 1 | 0 | 0 | 0 |
| forgetmerag | yes | 20 | 1 | 1 | 0 | 0 | 20 |

| strategy | hidden copies | SQL rows | vectors (text) | vectors (embedding) | retrieval-attack hits | unique tokens on disk | files with leftovers | survivors retrievable | certify p50 ms |
|---|---|---|---|---|---|---|---|---|---|
| naive | no | 40 | 218 | 120 | 554 | 912 | chroma.sqlite3, proof_naive_26.db | 1 | n/a |
| naive | yes | 76 | 254 | 160 | 604 | 918 | chroma.sqlite3, data_level0.bin, proof_naive_27.db | 1 | n/a |
| metadata | no | 40 | 0 | 0 | 0 | 912 | chroma.sqlite3, proof_metadata_70.db | 1 | n/a |
| metadata | yes | 76 | 36 | 40 | 94 | 918 | chroma.sqlite3, data_level0.bin, proof_metadata_71.db | 1 | n/a |
| forgetmerag | no | 0 | 0 | 0 | 0 | 456 | chroma.sqlite3 | 1 | 30.827 |
| forgetmerag | yes | 0 | 0 | 0 | 0 | 456 | chroma.sqlite3 | 1 | 67.424 |

### Batch physical scrub of Chroma's files (ForgetMeRAG)

After all deletions, one `physical_scrub()` removes deleted records' earlier operations from Chroma's operation log (keeping the delete itself) and VACUUMs chroma.sqlite3. Then every deleted document is certified again.

| strategy | hidden copies | clean on disk right after delete | clean on disk after scrub | Chroma healthy after | survivors retrievable | scrub ms (whole batch) | note |
|---|---|---|---|---|---|---|---|
| forgetmerag | no | 0 | 1 | 1 | 1 | 9.176 |  |
| forgetmerag | yes | 0 | 1 | 1 | 1 | 9.417 |  |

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

## E10 - The same content in more than one document

Alice deletes her document while a copy exists: her own duplicate under another name, her own near-duplicate, or the secret quoted in Bob's document. 'Alice still gets secret' should be 0 only when the copy is hers and she chose to delete her copies; Bob's copy is his and must be kept.

| case | strategy | Alice still gets the secret | copy reported | Bob's copy kept |
|---|---|---|---|---|
| same text, another name (mine) | naive | 1 | n/a | n/a |
| same text, another name (mine) | metadata | 1 | n/a | n/a |
| same text, another name (mine) | forgetmerag | 1 | 1 | n/a |
| same text, another name (mine) | forgetmerag + delete my copies | 0 | 1 | n/a |
| one sentence changed, another name (mine) | naive | 1 | n/a | n/a |
| one sentence changed, another name (mine) | metadata | 1 | n/a | n/a |
| one sentence changed, another name (mine) | forgetmerag | 1 | 1 | n/a |
| one sentence changed, another name (mine) | forgetmerag + delete my copies | 0 | 1 | n/a |
| secret quoted in another user's document | naive | 0 | n/a | 1 |
| secret quoted in another user's document | metadata | 0 | n/a | 1 |
| secret quoted in another user's document | forgetmerag | 0 | 1 | 1 |
| secret quoted in another user's document | forgetmerag + delete my copies | 0 | 1 | 1 |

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
