# ForgetMeRAG evaluation results

Backend: **chroma** | embedder: **hashing** | seed 42

Synthetic documents with one planted secret each. Numbers are rates over deleted documents unless noted.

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
| naive | no | 40 | 218 | 120 | 554 | 40 | chroma.sqlite3, proof_naive_1.db | 1 | None |
| naive | yes | 76 | 254 | 160 | 604 | 40 | chroma.sqlite3, proof_naive_2.db | 1 | None |
| metadata | no | 40 | 0 | 0 | 0 | 40 | chroma.sqlite3, proof_metadata_3.db | 1 | None |
| metadata | yes | 76 | 36 | 40 | 94 | 60 | chroma.sqlite3, data_level0.bin, proof_metadata_4.db | 1 | None |
| forgetmerag | no | 0 | 0 | 0 | 0 | 21 | chroma.sqlite3, data_level0.bin | 1 | 85.551 |
| forgetmerag | yes | 0 | 0 | 0 | 0 | 21 | chroma.sqlite3, data_level0.bin | 1 | 182.207 |

### Batch physical scrub of Chroma's files (ForgetMeRAG)

After all deletions, one `physical_scrub()` removes deleted records' earlier operations from Chroma's operation log (keeping the delete itself) and VACUUMs chroma.sqlite3. Then every deleted document is certified again.

| strategy | hidden copies | clean on disk right after delete | clean on disk after scrub | Chroma healthy after | survivors retrievable | scrub ms (whole batch) | note |
|---|---|---|---|---|---|---|---|
| forgetmerag | no | 0 | 0.950 | 1 | 1 | 29.375 |  |
| forgetmerag | yes | 0 | 0.950 | 1 | 1 | 28.198 |  |
