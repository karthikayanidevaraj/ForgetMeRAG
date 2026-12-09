# ForgetMeRAG

Verifiable data deletion in Retrieval-Augmented Generation systems.
Karthikayani Devaraj · Athila Koli · Boston University

When a document enters a RAG pipeline it becomes a stored file, chunks,
embeddings, metadata and cached answers. ForgetMeRAG tracks that lineage and
uses it to delete every derived representation, verify the deletion, and keep
shared documents available to the collaborators who still have access.

## Repository layout

| Path | What it is |
|---|---|
| `forgetmerag/system.py` | The system: roles, permission-filtered search, answers + cache, three deletion types, versioned updates, crash recovery |
| `forgetmerag/vector_backends.py` | ChromaDB backend, plus an in-memory store with the same API for tests |
| `forgetmerag/audit.py` | Content-based deletion certificate: proves deletion from the content itself, not from metadata |
| `forgetmerag/scrub.py` | Batch physical scrub of ChromaDB's operation log and free pages |
| `forgetmerag/llm.py` | Real LLM answer step: Ollama (local), Claude or OpenAI |
| `forgetmerag/embeddings.py` | Deterministic hashing embedder (default) and optional sentence-transformers |
| `tests/` | pytest suite: 29 tests, run against both backends when ChromaDB is installed (53 runs) |
| `experiments/run_evaluation.py` | Evaluation for proposal questions Q1–Q3 plus three extra experiments |
| `database.py`, `vector_store.py`, `deletion.py`, `test_*.py`, `benchmark.py` | Original prototype, left unchanged for comparison |

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q                        # runs against memory and Chroma
python experiments/run_evaluation.py       # writes results/ (CSV + summary.md)
python experiments/run_evaluation.py --scale-users 100,1000,3000   # bigger Q3 run
python experiments/run_evaluation.py --only e7                     # one experiment
python experiments/run_evaluation.py --docs 150 --users 50 --seed 7
python experiments/run_evaluation.py --embedder st   # real embeddings
```

`--backend auto` (default) uses ChromaDB when it is installed.

## Design

### Data model (SQLite)

- `documents` – owner, current content, `status` (`active` / `deleting`),
  `current_version`
- `permissions` – one row per (document, user) with role
  `owner` / `editor` / `viewer`
- `document_versions` – version history as hashes and chunk counts, not
  old content
- `chunks` – chunk text tagged with document and version
- `lineage` – vector id → chunk → document → version
- `answer_cache` + `answer_sources` – generated answers and which documents
  they came from
- `deletion_log` – write-ahead log of every revoke / global / user / update
  request. It stores ids and counts only, never deleted content.

Vector metadata holds `document_id`, `chunk_id` and `version`. It
deliberately has no `user_id` (the prototype stored one). Ownership can change,
and a user id inside the vector store is personal data that would itself need
erasing.

### Roles

| Permission | Owner | Editor | Viewer |
|---|---|---|---|
| Read / ask RAG questions | ✓ | ✓ | ✓ |
| Edit (creates a new version) | ✓ | ✓ | – |
| Share | ✓ | – | – |
| Remove own access | after transfer | ✓ | ✓ |
| Permanently delete | ✓ | – | – |

### Privacy-aware retrieval

`search(user, query)` authenticates the user and computes the documents they
may read. It pushes that set into the vector query as a filter
(`document_id $in [...]`). Before any chunk reaches the generator, it checks
each hit again on the server. A hit is kept only if the document is authorized
and the vector is a live, current-version lineage entry. Cached answers are
re-checked against current permissions before they are served.
`enforce_permissions=False` reproduces the original prototype's unfiltered
`search_chunks()` so it can be measured.

### Three deletion types

1. **Access revocation** (`revoke_access`): removes one permission row and
   purges that user's cached answers that used the document. It then checks
   with retrieval probes that the user can no longer reach it. The document
   stays for everyone else.
2. **User data deletion** (`delete_user_data`): this is the right to erasure.
   For shared documents the user owns, ownership passes to the longest-standing
   editor and the content is preserved. Owned documents with no editor are
   deleted globally. The user's access elsewhere, query history and cached
   answers are removed, and their id is cleared from version and grant
   records. Policy choice: a viewer is never promoted to owner automatically.
3. **Global deletion** (`delete_document`, owner only):
   1. Write a `pending` log entry with the lineage plan and set
      `status='deleting'` in **one commit**. From here on nobody can retrieve
      the document.
   2. Delete vectors by lineage id, then sweep by metadata for any orphans.
   3. In one SQL transaction, delete cache, lineage, chunks, permissions,
      versions and the document.
   4. Verify. This means counting traces in every store and running retrieval
      probes against the raw vector store. Then mark the log entry
      `completed` or `failed`.

`recover()` re-runs any `pending` request. Every step can safely be repeated,
so a crash at any point ends in a complete, verified deletion.

### Proving deletion from the content, not the metadata

Checking "no rows or vectors are *labelled* `document_id = X`" proves only
that the labels are gone. A chunk copied under another id, a vector stored
without its text, or deleted rows left in the database file's free pages
all pass that check. `delete_document(owner, doc, certify=True)` therefore
produces a **content-based deletion certificate** (`forgetmerag/audit.py`)
that trusts no label:

1. **Fingerprint (before deletion, in memory only).** This covers the
   document's chunk texts, sentences, word 6-gram shingles, tokens that
   appear nowhere else, and chunk embeddings.
2. **Search everywhere after deletion.**
   - every text value in **every SQLite table**
   - the text of **every vector** in the store, whatever its metadata says
   - the **embedding space**: each deleted chunk's embedding is queried, and
     any vector with cosine ≥ 0.98 that has no text or carries the deleted
     content counts as residue. This catches vectors kept without text.
   - **retrieval attacks**: every chunk and every unique sentence is used as
     an unfiltered query
   - **raw bytes on disk**: the SQLite file, plus the Chroma directory if you
     add it to `rag.disk_paths`
3. **Shared vs unique content.** Text the deleted document shares with a
   document that still exists (boilerplate, a quoted paragraph) is
   legitimately kept and reported as `shared_shingles_kept_in_live_docs`.
   Only content *unique* to the deleted document counts as residue.
4. **Repair and certify again.** Residue vectors and stray rows in derived
   tables are removed, and the certificate is recomputed. The certificate
   stores counts only, never content.

ForgetMeRAG also turns on `PRAGMA secure_delete`, so SQLite overwrites
deleted rows instead of leaving them readable in the file.

### Updates

`update_document` indexes the new version first so the document never
disappears from search. It then switches `current_version`, deletes old-version
vectors, chunks and lineage, and purges cached answers that may now be stale.
A crash after the switch leaves stale vectors behind, but retrieval
verification drops them until `recover()` cleans up.

## Evaluation

`experiments/run_evaluation.py` runs the same seeded workload under three
strategies:

- **naive**: regular application deletion. It removes the SQLite rows only
  and does no verification.
- **metadata**: a stronger baseline. It also deletes vectors with a
  `where document_id = X` filter, but has no lineage, log, cache invalidation
  or verification.
- **forgetmerag**: the full design.

Every document has one planted secret ("canary"), e.g. *"The confidential
access code for project orion0012 is KA4821Y37."*

| Experiment | Proposal question | Measures |
|---|---|---|
| E1 lifecycle | Q1, Q2, Q3 | leak via raw vector search, owner search, generated answer; residual vectors / SQL rows / cached answers; latency by size; storage |
| E2 id reuse | Q1 | does a deleted document leak to the next uploader who gets its id? |
| E3 crash injection | “incomplete deletion” | consistency after a crash, access during a crash, recovery |
| E4 isolation | Component B | other users retrieving a private document, filtered vs unfiltered |
| E6 scale (Q3) | Q3 | prime n users × 3 docs; insert and per-deletion latency, p50/p95/p99 |
| E7 proof of deletion | Q1, Q2 | metadata check vs content-based certificate; hidden mislabelled / embedding-only copies; raw bytes on disk |
| E5 shared document | Components A–D | what each collaborator's search and generated answer return after an edit, a viewer leaving, the owner removing an editor, global deletion, and the owner erasing their account |

### How deletion works for a shared document

Document owned by A, shared with B (editor) and C (viewer):

| Event | Removed | Preserved |
|---|---|---|
| C leaves (`revoke_access(C, doc)`) | C's permission; C's cached answers that used the doc | the document, chunks, vectors; A's and B's access and caches |
| A removes B (`revoke_access(A, doc, B)`) | B's permission; B's cached answers that used the doc | everything else |
| B edits (`update_document(B, doc, ...)`) | old-version chunks, vectors, lineage; **every** collaborator's cached answers (they may be stale) | the document, now at version n+1, for A, B, C |
| A deletes (`delete_document(A, doc)`) | access blocked for all, then vectors, chunks, lineage, permissions, versions, every collaborator's cached answers; verified | other documents |
| A erases account (`delete_user_data(A)`) | A's permissions, query history, cached answers, A's id in history | the document, now owned by B, still available to B and C |

Shared derived data (chunks, vectors) belongs to the *document*, not to a
user. So when one collaborator leaves, nothing shared is deleted. Only the
data tied to that person goes: their permission row and their cached
answers. Shared data is deleted only by a global deletion, which only the
owner can request.

E5 result: when access is removed, both baselines block *search* correctly
but still serve the content from the **answer cache**, to the viewer who left,
the editor who was removed, and every collaborator after global deletion. The
naive baseline also keeps serving pre-edit text. ForgetMeRAG passes all 18
checks.

### Q3 at scale (professor's design)

The script primes the app with *n* users × 3 documents, then times 200
single-document inserts and 300 single-document deletions. It reports the
median (p50) and the tail (p95/p99/max). ForgetMeRAG's deletion time (write-ahead log + removing
embeddings via lineage + SQL) is reported separately from its verification
time.

**Results with ChromaDB** (Windows laptop, hashing embedder, seed 42):

| users / docs / vectors | strategy | insert p50 / p99 ms | delete p50 / p95 / p99 ms | verify p50 / p99 ms |
|---|---|---|---|---|
| 100 / 300 / 2.3k | naive | 20.2 / 36.5 | 8.0 / 9.4 / 10.2 | – |
| | metadata | 20.0 / 31.4 | 14.5 / 17.8 / 19.9 | – |
| | ForgetMeRAG | 22.2 / 47.8 | 14.8 / 18.5 / 20.4 | 11.6 / 33.7 |
| 1000 / 3000 / 22k | naive | 20.6 / 34.7 | 7.5 / 8.4 / 8.9 | – |
| | metadata | 21.2 / 32.5 | 17.6 / 20.9 / 25.9 | – |
| | ForgetMeRAG | 25.3 / 65.2 | 17.3 / 21.5 / 24.0 | 24.0 / 60.3 |
| 3000 / 9000 / 68k | naive | 22.4 / 41.0 | 7.5 / 8.2 / 8.6 | – |
| | metadata | 22.9 / 37.8 | 24.5 / 31.2 / 34.5 | – |
| | ForgetMeRAG | 23.4 / 36.8 | 19.5 / 33.0 / 37.9 | 51.4 / 196.0 |

- **Insert:** lineage adds 0–5 ms to a median of about 20–25 ms, and less as
  scale grows. The DB grows about 0.5 KB per document.
- **Delete:** naive is fastest only because it never removes embeddings: all
  300 deleted documents kept their vectors. Lineage deletion (by id) and
  metadata-filter deletion cost about the same at small scale. At 9,000
  documents lineage is about 20% faster at the median (19.5 vs 24.5 ms) with
  a similar tail. The gap is smaller than with our in-memory store because
  Chroma indexes metadata.
- **Verification** is the cost that grows with the collection (p50 12 → 51
  ms, p99 up to 196 ms). It is a separate, optional step.

Use `--only e6` to re-run just this experiment, e.g.
`python experiments/run_evaluation.py --only e6 --scale-users 100,1000,3000`.

### Proof of deletion (E7, 20 deletions per condition)

The certificate has two levels. **Application level** means nothing the
application can read or retrieve: SQL rows, vector texts, embeddings and
retrieval attacks. **Physical level** means no bytes left in the database
files on disk.

| strategy | hidden copies | metadata check says deleted | content proof, application | physically clean on disk | secret still retrievable |
|---|---|---|---|---|---|
| naive | no / yes | 0% / 0% | 0% / 0% | 0% / 0% | 90% / 80% |
| metadata | no / yes | **100% / 100%** | **0% / 0%** | 0% / 0% | 0% / 90% |
| ForgetMeRAG (in-memory store) | no / yes | 100% / 100% | **100% / 100%** | 100% / 100% | 0% / 0% |
| ForgetMeRAG (ChromaDB) | no / yes | 100% / 100% | **100% / 100%** | **0% / 0%** | 0% / 0% |

- The metadata baseline *looks* perfect to a metadata check, yet the
  content proof fails every time. Cached answers still contain the text, and
  the SQLite file still holds the deleted rows' bytes. With hidden copies,
  90% of secrets were still retrievable.
- ForgetMeRAG's certificate found the hidden copies (text, embedding-only and
  SQL) after all 20 planted deletions, removed them, and re-certified. Zero
  application-level residue, and surviving documents were unaffected.
- **Physical deletion depends on the storage engine.** Our own SQLite file is
  clean thanks to `secure_delete`. With ChromaDB, though, words unique to
  every deleted document were still in Chroma's files on disk after a
  successful delete through Chroma's API. This is the boundary between
  application-level and physical deletion that the proposal scoped out, now
  measured. The "files with leftovers" column names the file. Chroma's
  internal SQLite and write-ahead log are the likely place.

### Physical deletion in ChromaDB

`experiments/chroma_physical_deletion.py` deletes one record through
Chroma's API and then inspects Chroma's files. With chromadb 1.5.9 on
Windows:

| step (cumulative, on a copy of chroma.sqlite3) | occurrences of the deleted text in the file |
|---|---|
| after `collection.delete()` (Chroma no longer returns it) | 6 |
| checkpoint write-ahead log | 6 |
| full-text-search `optimize` | 6 |
| remove the record's earlier rows from Chroma's operation log (`embeddings_queue`) | 6 |
| VACUUM | **0** |

Chroma's delete is **logical**. The deleted text stays in a live row of
Chroma's operation log, which keeps the original "add" operation, and in
freed pages that are never overwritten. Neither step alone helps. Only
removing the log row *and* rewriting the file does.

`rag.physical_scrub()` (`forgetmerag/scrub.py`) does this safely as a
**batch job**:
- It only touches this collection's log rows, and only for ids the
  collection no longer contains.
- It removes only the operations *before* the final delete. The delete
  itself is kept, so replaying the log still ends with the record deleted.
- It then runs VACUUM and checks that Chroma still answers.

It checks Chroma's schema first and skips, with a reason, if the layout is
different. VACUUM rewrites the whole file, so run it periodically or at
shutdown, not after every deletion.

**E7 result with ChromaDB** (20 deletions per condition, one scrub after the
batch):

| hidden copies | clean on disk right after delete | clean on disk after scrub | Chroma healthy after | survivors retrievable | scrub time (whole batch) |
|---|---|---|---|---|---|
| no | 0% | **95%** | yes | 100% | 29 ms |
| yes | 0% | **95%** | yes | 100% | 28 ms |

The scrub cleaned `chroma.sqlite3` for every deleted document. The one
remaining document (the same one in both runs) failed only on
`data_level0.bin`, Chroma's HNSW vector-index file. That is a binary file
the scrub does not touch. We have not confirmed the cause; one plausible
explanation is that the index file is written from a preallocated buffer
whose unused slots can hold stale memory. Removing that too would mean
rebuilding the index, i.e. copying the live records into a fresh collection
and dropping the old one. We list it as a limitation.

### Real LLM (E8)

The answer step takes any LLM: `ForgetMeRAG(generator=make_generator(
"ollama"))` (or `"anthropic"` / `"openai"`, see `forgetmerag/llm.py`). The
default stand-in generator just picks the context sentences that share the
most words with the question, which keeps the other experiments fast and
reproducible. E8 asks a real LLM about each document's secret, deletes half
the documents, then asks again. It asks once with the same question, which
the answer cache can serve, and once with a reworded question, which needs a
fresh retrieval and LLM call.

```bash
# one-time: install Ollama from https://ollama.com, then
ollama pull llama3.2
python -m forgetmerag.llm ollama                      # check the setup
python experiments/run_evaluation.py --only e8         # about 5 minutes
```

**Result** (llama3.2 via Ollama on a Windows laptop, ChromaDB, 12 documents,
6 deleted):

| strategy | LLM gives secret before | leak: same question after | leak: reworded question after | kept docs still answered |
|---|---|---|---|---|
| naive | 100% | **100%** | 0% | 83% |
| metadata | 92% | **100%** | 0% | 83% |
| ForgetMeRAG | 92% | **0%** | 0% | 83% |

With a real LLM, both baselines kept giving the deleted secret to every
repeated question, because it came from the answer cache. ForgetMeRAG never
did. Reworded questions leaked in no strategy: permission filtering stops
orphaned vectors from reaching the LLM, which answers "I don't know". So in
this pipeline, deleted facts reach generated answers through the **cache**,
not the vector store. The 83–92% are the LLM's own accuracy and are the same
for all strategies. A median LLM call took about 3.1 s.

Privacy note: with a hosted API (Claude, OpenAI), retrieved chunks are sent
to a third party, and those copies are outside the deletion's reach. A local
model keeps the whole pipeline inside the system that ForgetMeRAG can
delete from.

### Other findings (90 documents)

- Naive deletion left every deleted document's vectors behind. Raw vector
  search recovered most of the secrets (71–83% depending on run).
- Permission filtering hid those orphans from the owner, but **only until the
  id was reused**. In 25 of 30 trials the next uploader received the deleted
  document's id and could retrieve its secret.
- Both baselines kept serving deleted secrets from the **answer cache** in
  100% of cases. Deleting vectors alone is not enough.
- ForgetMeRAG: 0 leaks in every experiment, 100% fully deleted, 60/60 crash
  trials recovered and verified.
- Unfiltered search, the original prototype's behaviour, let another user
  retrieve a private document's secret about 28–40% of the time. Filtered
  search: 0%.

### Limitations

Synthetic documents. The hashing embedder is lexical. The extractive
"generator" stands in for an LLM (pass `generator=` to plug one in). Deletion
is verified at the application level: Chroma's on-disk segments, SQLite free
pages, backups and LLM provider logs are out of scope, as stated in the
proposal. Run with `PRAGMA secure_delete` and Chroma compaction if you want
to discuss physical deletion.
