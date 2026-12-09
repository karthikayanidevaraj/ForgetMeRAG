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
| `forgetmerag/embeddings.py` | Deterministic hashing embedder (default) and optional sentence-transformers |
| `tests/` | pytest suite (20 tests) |
| `experiments/run_evaluation.py` | Evaluation for proposal questions Q1–Q3 plus three extra experiments |
| `database.py`, `vector_store.py`, `deletion.py`, `test_*.py`, `benchmark.py` | Original prototype, left unchanged for comparison |

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q                        # runs against memory and Chroma
python experiments/run_evaluation.py       # writes results/ (CSV + summary.md)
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

### Findings from a first run

90 documents, in-memory backend, hashing embedder. **Re-run on your machine
with Chroma before quoting numbers.**

- Naive deletion left 330 orphan vectors. Raw vector search recovered 71% of
  deleted secrets.
- Permission filtering hid those orphans from the owner, but **only until the
  id was reused**. In 25 of 30 trials the next user to upload received the
  deleted document's id and could retrieve its secret.
- Both baselines kept serving deleted secrets from the **answer cache** in
  100% of cases. Deleting vectors alone is not enough.
- ForgetMeRAG: 0 leaks in every experiment, 100% fully deleted, and 60/60
  crash trials recovered and verified. Ingest and retrieval latency stayed
  within run-to-run noise of the baselines. The lineage table took about
  45 KB for 90 documents.
- The real cost is **verification**, not deletion: about 1 ms to delete versus
  about 94 ms to verify here. Retrieval probes dominate, and the in-memory
  store is pure Python, so expect this to be much smaller with Chroma.
- Unfiltered search, the original prototype's behaviour, let another user
  retrieve a private document's secret 28% of the time. Filtered search: 0%.

### Limitations

Synthetic documents. The hashing embedder is lexical. The extractive
"generator" stands in for an LLM (pass `generator=` to plug one in). Deletion
is verified at the application level: Chroma's on-disk segments, SQLite free
pages, backups and LLM provider logs are out of scope, as stated in the
proposal. Run with `PRAGMA secure_delete` and Chroma compaction if you want
to discuss physical deletion.
