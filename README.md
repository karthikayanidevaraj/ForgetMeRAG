# ForgetMeRAG

**Verifiable data deletion in Retrieval-Augmented Generation systems.**
Karthikayani Devaraj · Athila Koli · Boston University

**Can a chatbot still repeat a fact after its source document is deleted?**

In our synthetic tests, both baseline systems returned the deleted fact every time we repeated a cached question. ForgetMeRAG returned it **0% of the time** in that test. It also recovered **60 of 60 interrupted deletions**.

We track how a document becomes chunks, embeddings, metadata and cached answers. When someone removes a document, the system follows those links, checks what other collaborators still own, then tests whether the deleted content can still be retrieved.

These checks cover the application. Physical storage is a separate problem. We found residual data in ChromaDB's on-disk index even after cleanup.

[Evaluation results](#headline-results) · [Run the demo](#live-demo) · [System design](#design)

## How to check our work

```bash
pip install -r requirements.txt
python run_all.py            # about 5-10 minutes
```

`run_all.py` checks the setup, runs the test suite, plays the narrated demo,
runs a quick version of every experiment into `results_check/`, and draws
the figures into `figures_check/`. Your existing `results/` are not touched.
`python run_all.py --full` reruns the full evaluation reported below, which
takes 30-40 minutes. `--llm` adds the real-LLM experiment if Ollama is
running. For the live demo, run `python app/server.py` and open
http://localhost:8000.

## Headline results

Measured with ChromaDB on a Windows laptop, synthetic documents with one
planted secret each, seed 42. Reproduce with the commands below.

| | Naive deletion | Metadata-filter deletion | **ForgetMeRAG** |
|---|---|---|---|
| Deleted secret still returned in a generated answer (cache) | 100% | 100% | **0%** |
| Same, with a real LLM (llama3.2, same question) | 100% | 100% | **0%** |
| Deleted secret found by raw vector search | 83% | 0% | **0%** |
| Next uploader receives the deleted document's id and its secret | 25/30 | 0/30 | **0/30** |
| Metadata check says "deleted" | 0% | **100%** | 100% |
| Content proof says "deleted" (application level) | 0% | **0%** | **100%** |
| Hidden copies under another document's id found and removed | – | – | **20/20** |
| Crashed deletions recovered and verified | – | 0/20 | **60/60** |
| Shared-document checks passed | 6 of 15 | 11 of 15 | **18 of 18** |
| Insert latency, p50 at 9,000 documents | 22.4 ms | 22.9 ms | 23.4 ms |
| Delete latency, p50 / p99 at 9,000 documents | 7.5 / 8.6 ms* | 24.5 / 34.5 ms | **19.5 / 37.9 ms** |

\* Naive is fastest because it never removes embeddings. All 300 deleted
documents kept their vectors.

An ablation (e9) shows that every ForgetMeRAG feature is load-bearing:
switching off any one of them reopens exactly the failure it was built to
prevent. Two of them (permanent ids, retrieval check) back each other up.

Three findings stand out:
1. **Deleting from the metadata is not deleting from the content.** The
   metadata baseline passes a metadata check 100% of the time and a content
   proof 0% of the time: cached answers and database files still hold the
   text.
2. **In a RAG app, deleted facts reach answers through the cache.** With a
   real LLM, both baselines kept giving deleted secrets to repeated questions,
   while reworded questions leaked in no strategy.
3. **ChromaDB's delete is logical, not physical.** After a successful delete,
   the text remains in Chroma's operation log and free pages. A batch
   physical scrub cleans 95% of deleted documents on disk. The rest sit in
   Chroma's HNSW index file, which the scrub does not touch.

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q                       # tests (x2 backends with Chroma)
python app/server.py                      # live demo in the browser
python demo.py                            # same story in the terminal
python experiments/run_evaluation.py      # e1-e7, e9 -> results/summary.md
python experiments/make_figures.py        # results/ -> figures/*.png
```

Useful variants:

```bash
python experiments/run_evaluation.py --only e6 --scale-users 100,1000,3000
python experiments/run_evaluation.py --only e7
python experiments/run_evaluation.py --only e9                     # ablation
python experiments/run_evaluation.py --seeds 1,2,3 --only e1,e2,e3,e5,e7,e9
python experiments/run_evaluation.py --only e8 --generator ollama   # real LLM
python experiments/chroma_physical_deletion.py   # where Chroma keeps deleted data
python demo.py --llm ollama --step               # demo with a real LLM
```

For a real LLM: install [Ollama](https://ollama.com), then
`ollama pull llama3.2`. Claude and OpenAI work too (`--generator anthropic` /
`openai` with an API key). See the privacy note under *Limitations*.

## Repository layout

| Path | What it is |
|---|---|
| `forgetmerag/system.py` | The system: users and roles, permission-filtered retrieval, answers with cache, three deletion types, versioned updates, crash recovery |
| `forgetmerag/audit.py` | Content-based deletion certificate: proves deletion without trusting metadata |
| `forgetmerag/scrub.py` | Batch physical scrub of ChromaDB's operation log and free pages |
| `forgetmerag/llm.py` | Real LLM answer step: Ollama (local), Claude or OpenAI |
| `forgetmerag/vector_backends.py` | ChromaDB backend + an in-memory store with the same API (for tests) |
| `forgetmerag/embeddings.py` | Deterministic hashing embedder (default) and semantic MiniLM embeddings |
| `app/` | Live demo web app for the presentation (`python app/server.py`) |
| `run_all.py` | One command that runs everything (tests, demo, experiments, figures) |
| `demo.py` | The same story as a narrated terminal walkthrough |
| `experiments/run_evaluation.py` | All experiments (e1–e8) |
| `experiments/chroma_physical_deletion.py` | Diagnoses where Chroma keeps deleted text on disk |
| `experiments/make_figures.py` | Paper figures from `results/` |
| `tests/` | pytest suite |
| `results/` | CSVs and `summary*.md` from the evaluation |
| `prototype/` | Original prototype (single owner, no lineage), kept for comparison |

## Live demo

```bash
python app/server.py              # then open http://localhost:8000
python app/server.py --llm ollama # answers from a real local LLM
```

Before presenting, run `python app/server.py --check`. It plays the demo
once in each mode with your real vector store, prints what the audience will
see, and ends with "Ready for the live demo." if everything behaves.

### Try your own secret

```bash
python try_my_secret.py "PURPLE-OTTER-42"
```

Puts any secret you choose into a new shared document, deletes it with both
systems, then tries to get it back by asking, by searching the raw vector
store, and by searching the files on disk byte by byte.

### The demo page

One screen, standard library only, runs entirely on this machine. Alice
owns a research paper shared with Bob (editor) and Carol (viewer). Dave has
no access. Everyone can ask "What is the experiment codename?".

- **Mode switch:** *Regular deletion* or *ForgetMeRAG*. Switching starts the
  story over.
- **Research paper:** its chunks, vectors and cached answers as tiles, with
  four buttons in story order: *1. Carol leaves*, *2. Bob (editor) tries
  to delete it* (refused: only the owner can), *3. Alice uploads it again
  as "Research paper (1)"*, *4. Alice deletes it*. After deletion the tiles show what is still in the
  system.
- **The documents:** each document's actual text, owner and who can see
  it. Deleted files turn into grey "Deleted" pages.
- **Codename box:** type any made-up codename (for example one your
  professor suggests) and the story runs with it instead of BLUEHERON-7731.
- **Is it really gone?** shows the label check next to the content check,
  and an attacker who searches the raw vector store.

Step *3. Alice uploads it again as "Research paper (1)"* adds the same paper
under a different file name, the way a browser saves a second download.
After *4. Alice deletes it*, regular deletion stays silent and the copy still
answers with the codename. ForgetMeRAG compares the content, reports the copy
and offers *Delete my copies too*. It never deletes another person's copy.

Suggested script (about 3 minutes):
1. *Regular deletion.* Alice, Carol and Dave ask. Dave gets nothing.
2. Click *4. Alice deletes it*, then Alice and Carol ask again. They still
   get the codename from the answer cache. The tiles stay red, and the
   attacker finds it.
3. Switch to *ForgetMeRAG*. Carol asks, then *1. Carol leaves*. Carol gets
   nothing, Bob still does. Click *2. Bob (editor) tries to delete it*: it is
   refused, because only the owner can delete a shared document for
   everyone.
4. *3. Alice uploads it again as "Research paper (1)"*, then *4. Alice
   deletes it*. ForgetMeRAG reports the copy it found by content; click
   *Delete my copies too*. Everyone asks again: nothing. The attacker finds
   nothing.

## Design

### Data model

SQLite holds the relational side. The vector store holds embeddings.

| Table | Purpose |
|---|---|
| `documents` | owner, current content, `status` (`active` / `deleting`), `current_version` |
| `permissions` | one row per (document, user): `owner` / `editor` / `viewer` |
| `chunks` | chunk text, tagged with document and version |
| `lineage` | vector id → chunk → document → version |
| `document_versions` | version history as hashes and chunk counts, not old content |
| `answer_cache`, `answer_sources` | generated answers and which documents they used |
| `deletion_log` | write-ahead log of every revoke / global / user / update request; ids and counts only, never content |

Vector metadata holds `document_id`, `chunk_id` and `version`, and
deliberately no `user_id`. Ownership changes, and a user id inside the
vector store is personal data that would itself need erasing.

### Roles

| Permission | Owner | Editor | Viewer |
|---|---|---|---|
| Read / ask RAG questions | ✓ | ✓ | ✓ |
| Edit (creates a new version) | ✓ | ✓ | – |
| Share (incl. adding a co-owner) | ✓ | – | – |
| Remove own access | if another owner remains | ✓ | ✓ |
| Permanently delete | ✓ (see shared ownership) | – | – |

A document can have several owners (`share(owner, doc, user, "owner")`).
Every owner has the same rights, but no owner can remove another owner.

### Privacy-aware retrieval

`search(user, query)` authenticates the user and computes the documents they
may read. It pushes that set into the vector query as a filter, then checks
every hit again on the server before it reaches the LLM. A hit is kept only
if its document is authorized and the vector is a live, current-version
lineage entry. Cached answers are re-checked against current permissions
before they are served.

### Three kinds of deletion

**1. Access revocation** (`revoke_access`): a collaborator leaves, or the
owner removes one. Their permission and their cached answers that used the
document are removed. Retrieval probes then confirm they can no longer reach
it. The document itself stays for everyone else.

**2. User data deletion** (`delete_user_data`), the right to erasure. For
shared documents the user owns, ownership passes to the longest-standing
editor and the content is preserved. Owned documents with no editor are
deleted globally; a viewer is never promoted to owner automatically. The
user's access elsewhere, query history and cached answers are removed, and
their id is cleared from version and grant records.

**3. Global deletion** (`delete_document`, owner only):
1. Write a `pending` log entry with the lineage plan and set
   `status='deleting'` in one commit. Nobody can retrieve the document from
   this point on.
2. Delete its vectors by lineage id.
3. In one SQL transaction, delete cache, lineage, chunks, permissions,
   versions and the document.
4. Verify: count traces in every store and run retrieval probes, then mark
   the log entry `completed` or `failed`.

`recover()` re-runs any `pending` request. Every step can safely be repeated,
so a crash at any point ends in a complete, verified deletion.

**How this answers "how does deletion work for a shared document?"**
Chunks and embeddings belong to the *document*, not to a user. When one
collaborator leaves, nothing shared is deleted, only the data tied to that
person. Shared data is deleted only by a global deletion, which only the
owner can request.

### Shared ownership: one owner or all owners?

When a document has several owners and one of them asks to delete it,
`delete_document` follows the system's `co_owner_policy`:

| Policy | One owner asks | Every owner has asked |
|---|---|---|
| `last_owner_out` (default) | That owner's claim is erased at once: their access and their cached answers, verified by retrieval probes. The document stays for the other owners. | Global deletion for everyone, verified |
| `unanimous` | The request is recorded (`deletion_requests`); nothing changes yet | Global deletion for everyone, verified |
| `any_owner` | Global deletion for everyone, immediately | (already deleted) |

So, under the default, **the data is deleted for everyone only after all
owners have asked**, but **each owner's own right to erasure is honored
immediately**: what is erased at once is everything tied to that person.
`unanimous` keeps the requester's access until everyone agrees, and
`any_owner` lets one owner destroy data the others still need. If a co-owner
erases their account (`delete_user_data`), only their claim is removed;
under `unanimous`, if every remaining owner had already asked, the deletion
is then carried out. The baselines have no notion of shared ownership: any
owner's delete removes the document for everyone.

Results (E11, 20 trials per strategy, A = uploader, B = co-owner, C = viewer,
everyone with a cached answer):

| strategy | A asks: document | A still gets secret | B / C still get it | both asked: anyone gets secret |
|---|---|---|---|---|
| naive, metadata | deleted | **yes** (cache) | yes (cache) | **yes** |
| ForgetMeRAG, any owner | deleted | no | no | no |
| ForgetMeRAG, unanimous | kept | yes | yes | no |
| ForgetMeRAG, last owner out | kept | **no** | yes | no |

The baselines fail twice: B loses the document without agreeing, and A's
deletion does not even work, because the answer cache still repeats it.

### Updates

`update_document` indexes the new version first, so the document never
disappears from search. It then switches `current_version`, removes the old
version's vectors, chunks and lineage, and purges every collaborator's cached
answers about the document, since they may now be stale.

### Proof of deletion from the content

A check like "nothing is labelled `document_id = X`" only proves the labels
are gone. A copied chunk, a mislabelled vector, an embedding stored without
text, or deleted rows in a database file's free pages all pass it.
`delete_document(owner, doc, certify=True)` therefore produces a
**content-based certificate** (`audit.py`):

1. **Fingerprint before deletion, in memory only.** It records the chunk
   texts, sentences, word 6-gram shingles, identifier-like tokens and chunk
   embeddings.
2. **Search everywhere after deletion, ignoring all labels.** At the
   *application level* it searches every text value in every SQLite table,
   the text of every vector, the embedding space (near-duplicates catch
   vectors kept without text), and retrieval attacks that use every chunk
   and unique sentence as a query. At the *physical level* it searches the
   raw bytes of the database files, including Chroma's directory.
3. **Keep shared content.** Text the deleted document shares with a document
   that still exists is legitimately kept and reported separately. Only
   content unique to the deleted document counts as residue.
4. **Repair and certify again** when application-level residue is found.

ForgetMeRAG enables `PRAGMA secure_delete`, so SQLite overwrites deleted rows
instead of leaving them readable in the file.

### Physical scrub for ChromaDB

`experiments/chroma_physical_deletion.py` found that after
`collection.delete()` (chromadb 1.5.9), the deleted text is still in
`chroma.sqlite3`. It is in a live row of Chroma's operation log
(`embeddings_queue`, which keeps the original "add" operation) and in free
pages. Removing the log row alone, or running VACUUM alone, does not help.
Only both together brought it to 0.

`rag.physical_scrub()` does that safely as a batch job:
- It only touches this collection's log rows, and only for ids the
  collection no longer contains.
- It removes only the operations *before* the final delete, so replaying the
  log still ends with the record deleted.
- It then runs VACUUM and checks that Chroma still answers.

It checks the schema first and skips, with a reason, on an unknown layout.

## Answer cache: design and limitations

Answers are cached per user, keyed by the exact question text
(`answer_cache`), and every cached answer records which documents and chunks
it was generated from (`answer_sources`).

- **Read-time check.** A cached answer is served only if the user can still
  access *every* source document (`_cache_entry_valid`).
- **Write-time purge.** A global deletion deletes every cached answer built
  from the document, for all users, in the same transaction as the rows. A
  revocation deletes that user's answers built from it. An update purges
  answers built from older versions. With `secure_delete` on, purged rows
  are overwritten in the database file.

Without these two rules both baselines served deleted secrets from the cache
in 100% of cases (E1, E8), also to people whose access had ended (E5, E11).
Switching off cache invalidation alone brings the leak back (E9).

Limitations:
- **Over-invalidation.** An answer that used several documents is purged as
  soon as any one of them is deleted, even if the rest is still valid.
  Correct, but it costs cache hits.
- **Exact-match cache only.** A *semantic* cache, which reuses an answer for
  a similar question, would need the same source tracking; we do not
  implement one.
- **Per-user cache.** Answers are never shared between users, which avoids
  cross-user leaks but gives a lower hit rate than a shared cache.
- **Purge depends on correct source records.** If an answer used text that
  was not recorded in `answer_sources`, it would not be purged. All context
  passed to the generator is recorded in our pipeline.
- **Out of scope:** caches and logs outside our application (an LLM
  provider's prompt cache or logs, a browser, a proxy, a CDN) and answers a
  user has already copied elsewhere.

## Threat model

**What we protect.** The content of a document after its owner(s) delete it,
or after a user's access ends.

**Adversaries.**
1. *A former collaborator or other user of the application*, using only the
   normal interface: asking the chatbot (any wording) and searching. They
   may have had access before (e.g. a viewer who left).
2. *A new user* who uploads documents after a deletion (id reuse).
3. *Someone with read access to the stored data* after deletion: the SQLite
   tables, the vector store, and the raw database files on disk (a curious
   operator, a stolen disk image taken after the deletion).

**Trusted.** The ForgetMeRAG server code and the machine it runs on while
running, the authentication of users, and the embedding model and LLM, which
run locally (Ollama) in the default setup.

**Failures we consider.** Crashes in the middle of a deletion, bugs that
leave copies under another document's label, duplicate uploads, edits, and
shared or co-owned documents.

**Guarantee.** After a verified deletion, the document's content cannot be
retrieved or generated through the application, is not in any table, vector
or cached answer, and (after a physical scrub) not in the raw bytes of the
SQLite and Chroma database files. Content that other users still
legitimately own (their own copies, co-owners under `last_owner_out`) is kept
on purpose.

**Out of scope.** Backups and replicas, filesystem or SSD remnants outside
the database files, hosted LLM providers that saw the text, copies a user
made outside the system, an attacker who controls the server *before or
during* the deletion, and model weights (we do not fine-tune on user data,
so there is nothing to unlearn).

## Evaluation

| Exp. | Question | What it measures |
|---|---|---|
| e1 | Proposal Q1/Q2 | upload → index → query → delete → verify → query again: leaks via raw search, owner search and generated answers; residual vectors, SQL rows, cached answers |
| e2 | Q1 | does a deleted document leak to the next uploader who gets its id? |
| e3 | reliability | crash injected at three points of a deletion; consistency, access during the crash, recovery |
| e4 | retrieval isolation | other users retrieving a private document, filtered vs unfiltered |
| e5 | shared documents | what each collaborator's search and answers return after an edit, a viewer leaving, the owner removing an editor, global deletion and account erasure |
| e6 | Proposal Q3 at scale | prime *n* users × 3 documents (300 / 3,000 / 9,000), then time 200 inserts and 300 deletions; p50 / p95 / p99 / max |
| e7 | proof of deletion | metadata check vs content certificate, with hidden copies; raw bytes on disk; batch physical scrub |
| e8 | Q1 with a real LLM | same and reworded questions after deletion |
| e9 | ablation | ForgetMeRAG with one feature switched off at a time, each against the scenario it is meant to stop |
| e10 | copies | the same content in several documents: duplicate under another name, near-duplicate, quoted by another user |

Add `--seeds 1,2,3` to run the selected experiments once per seed. Tables
then show the mean with (min-max), figures get error bars, and per-seed rows
go to `*_by_seed.csv`.

### Q3 at scale (e6, ChromaDB)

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

- **Insert:** lineage adds 0–5 ms to a median of about 20–25 ms. The database
  grows by about 0.5 KB per document.
- **Delete:** lineage deletes embeddings by id. It matches the metadata
  filter at small scale and is about 20% faster at the median at 9,000
  documents, with a similar tail.
- **Verification** is the cost that grows with the collection. It is a
  separate step that can be sampled or run asynchronously.

### Proof of deletion (e7, ChromaDB, 20 deletions with hidden copies)

| strategy | metadata check says deleted | content proof (application) | clean on disk right after | clean on disk after scrub |
|---|---|---|---|---|
| naive | 0% | 0% | 0% | – |
| metadata | **100%** | **0%** | 0% | – |
| ForgetMeRAG | 100% | **100%** | 0% | **95%** |

The scrub took about 29 ms for the whole batch. Chroma stayed healthy and
surviving documents remained retrievable.

### Shared documents (e5)

Both baselines block *search* correctly when access is removed. But they keep
serving the content from the answer cache: to a viewer who left, to an
editor who was removed, and to every collaborator after global deletion.
Naive also keeps serving pre-edit text. ForgetMeRAG passes all 18 checks.

### Real LLM (e8, llama3.2 via Ollama)

| strategy | gives secret before | leak: same question after | leak: reworded question after | kept docs answered |
|---|---|---|---|---|
| naive | 100% | **100%** | 0% | 83% |
| metadata | 92% | **100%** | 0% | 83% |
| ForgetMeRAG | 92% | **0%** | 0% | 83% |

The 83–92% are the LLM's own accuracy and are the same for every strategy.
A median LLM call took about 3.1 s.

### Ablation (e9)

Failure rates over 10 trials per cell (in-memory store; regenerate with
`--only e9`):

| variant | cached answer after deletion | cached answer after leaving | hidden copy after deletion | old text after crashed edit | incomplete after crashed delete | lost vector delete + id reuse | text left in database file |
|---|---|---|---|---|---|---|---|
| full ForgetMeRAG | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| without cache invalidation | **100%** | **100%** | 0% | 0% | 0% | 0% | 0% |
| without content certificate | 0% | 0% | **100%** | 0% | 0% | 0% | 0% |
| without write-ahead log | 0% | 0% | 0% | 0% | **100%** | 0% | 0% |
| without retrieval check | 0% | 0% | 0% | **100%** | 0% | 0% | 0% |
| without permanent ids | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| without secure delete | 0% | 0% | 0% | 0% | 0% | 0% | **100%** |
| without permanent ids **and** retrieval check | 0% | 0% | 0% | 100% | 0% | **90%** | 0% |

Each feature stops a distinct failure. Permanent ids and the retrieval check
are two independent defences against the same leak: a vector whose delete
was lost survives under the old id, and the next uploader receives that id.
Either one alone is enough, and switching off both leaks the secret.

### The same content in more than one document (e10)

A document can be uploaded twice under different names (`paper.pdf`,
`paper (1).pdf`), lightly edited, or quoted inside someone else's document.
Each upload is its own document with its own lineage, so deleting one
correctly leaves the others. The danger is the user believing the content is
gone. The certificate therefore lists **copies elsewhere**: duplicates
(≥ 90% of the text), near-duplicates (≥ 50%) and documents that quote it
(sharing a code or id). Boilerplate shared by many documents is not
reported. `delete_document(owner, doc, include_my_copies=True)` also deletes
the owner's own duplicates and near-duplicates. Other people's copies are
reported but never deleted, because they are not ours to remove.

| case | naive / metadata | ForgetMeRAG | ForgetMeRAG + delete my copies |
|---|---|---|---|
| same text, another name (Alice's) | secret survives, not reported | survives, **reported** | **gone** |
| one sentence changed (Alice's) | secret survives, not reported | survives, **reported** | **gone** |
| secret quoted in Bob's document | Bob's copy kept | Bob's copy kept, **reported** | Bob's copy kept, never deleted |

### Semantic embeddings (MiniLM, ChromaDB)

E1, E2, E5, E7 and E9 rerun with all-MiniLM-L6-v2 instead of the lexical
hashing embedder (`--embedder minilm`, results in `results_semantic/`):

| measure | hashing | MiniLM (semantic) |
|---|---|---|
| ForgetMeRAG: leaks (cache, raw search, reworded search, id reuse, shared docs) | 0% | **0%** |
| ForgetMeRAG: content proof, with hidden copies | 100% (20/20 repaired) | **100% (20/20 repaired)** |
| ForgetMeRAG: clean on disk after batch scrub | 95% | **100%** |
| Ablation pattern | each feature stops its failure | **identical** |
| Naive: deleted vectors left in the store | 258 | **258** |
| Naive: secret found by raw search / reworded search | 83% / 7% | 13% / 10% |
| Naive and metadata: secret returned from the answer cache | 100% | 100% |

Every ForgetMeRAG result holds with semantic search. For the naive
baseline, the *residue* is identical (all 258 vectors remain), but finding a
specific secret by raw search got harder. Semantic models are poor at
matching opaque ids like "orion0012", and all planted-secret documents look
alike to them. So the search-leak rate is a lower bound that depends on the
attacker's query. Residue is the measure that matters. Semantic search did
connect "password" with "access code" slightly more often (10% vs 7%).

With the neural model, embedding dominates every timing: about 300 ms to
add a document on a laptop CPU vs about 15 ms with hashing, and 0.3–0.8 s
per certified deletion. The overhead of lineage is lost in the noise. Scale
measurements (e6) therefore use the hashing embedder.

### Other results

- **e2:** with SQLite's default ids, a deleted document's id goes to the next
  upload, and in 25 of 30 trials that user could retrieve the old secret
  from orphaned vectors. ForgetMeRAG never reuses ids.
- **e3:** a crash after the access block, after vector removal, or before the
  SQL commit never exposed the document. `recover()` completed and verified
  all 60 cases. The metadata baseline was left half-deleted and still
  listed as active in all 20.
- **e4:** the original prototype's unfiltered search let another user
  retrieve a private document's secret 40% of the time. Filtered search: 0%.

## Limitations

- **Synthetic workload.** Documents are template text with one planted
  secret each. The headline numbers use the lexical (hashing) embedder;
  the semantic rerun above confirms them. E1 also runs a *reworded* attack
  ("orion0012: tell me the password"), which only a semantic embedder can
  connect to the document. To repeat the key experiments with semantic
  embeddings (all-MiniLM-L6-v2, run through ChromaDB, so PyTorch isn't needed):
  `python experiments/run_evaluation.py --embedder minilm --only e1,e2,e5,e7,e9 --out results_semantic`.
- **Seeds.** The headline numbers use seed 42. Run `--seeds 1,2,3` for mean
  and range. Most rates are identical across seeds; naive raw-search leakage
  varies most (53–100% in our runs).
- **Baselines are our own implementations.** Naive deletion is exactly what
  our original prototype did. The metadata baseline is the strongest simple
  alternative we could build.
- **Physical deletion is best effort.** Our SQLite file is clean, and
  Chroma's SQLite file is clean after a scrub (100% of deleted documents in
  the full run). Chroma's HNSW index file is not rewritten by the scrub, and
  filesystem blocks, SSD wear levelling and backups are out of scope, as
  stated in the proposal.
- **Hosted LLMs.** With Claude or OpenAI, retrieved chunks are sent to a third
  party, and those copies are outside the deletion's reach. A local model
  (Ollama) keeps the whole pipeline deletable.
- **Verification cost** grows with the collection (p99 44.5 ms at 9,000
  documents in the full run). Sampling the retrieval probes is the obvious
  next step.
- **Co-ownership policy is fixed per system.** One `co_owner_policy` applies
  to every document; a per-document policy, or a time limit after which a
  unanimous request is carried out, would be natural extensions.
