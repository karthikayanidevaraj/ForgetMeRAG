"""ForgetMeRAG evaluation.

Runs the same seeded workload under three deletion strategies:
  naive        regular deletion (SQLite rows only)
  metadata     SQLite rows + vector delete by metadata filter
  forgetmerag  lineage + write-ahead log + cache invalidation + verification

Experiments (choose with --only, e.g. --only e6,e7)
  e1  Upload -> index -> query -> delete -> verify -> query again
      (proposal Q1 leakage, Q2 residual traces, Q3 small-run overhead)
  e2  Document-id reuse: does a deleted document leak to the next uploader?
  e3  Crash in the middle of a deletion: consistency and recovery
  e4  Retrieval isolation between users
  e5  Shared document: what each collaborator's RAG returns after an edit,
      a collaborator leaving, global deletion and account erasure
  e6  Q3 at scale: prime n users x 3 documents, then time inserts and
      deletions (median and tail latency)
  e7  Proof of deletion from the content, not the metadata, including raw
      bytes on disk and a batch physical scrub of Chroma's files
  e8  Q1 with a real LLM (needs Ollama or an API key; opt-in)

Usage
  python experiments/run_evaluation.py                       # e1-e7
  python experiments/run_evaluation.py --only e6 --scale-users 100,1000,3000
  python experiments/run_evaluation.py --only e8 --generator ollama
"""

import argparse
import csv
import os
import random
import statistics
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from forgetmerag import (  # noqa: E402
    MODES, ForgetMeRAG, SimulatedCrash, make_collection, make_embedder,
)

SIZES = {"small": 5, "medium": 20, "large": 60}   # filler sentences per doc

SUBJECTS = ["The committee", "Our team", "The lab", "The vendor", "Finance",
            "The study group", "Operations", "The advisor", "Legal",
            "The pilot program"]
VERBS = ["reviewed", "approved", "postponed", "summarized", "discussed",
         "audited", "drafted", "revised", "scheduled", "measured"]
OBJECTS = ["the quarterly budget", "the onboarding checklist",
           "the survey results", "the hiring plan", "the travel policy",
           "the server migration", "the grant timeline",
           "the safety training", "the data retention rules",
           "the conference agenda", "the lab inventory",
           "the course syllabus"]
TAILS = ["last week", "on Tuesday", "after the meeting", "for next term",
         "with minor changes", "ahead of schedule", "in detail",
         "without objections"]

_run_counter = [0]


def progress(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", file=sys.stderr,
          flush=True)

ALL_EXPERIMENTS = ("e1", "e2", "e3", "e4", "e5", "e6", "e7", "e9", "e10",
                   "e11")


def filler(rng, n):
    return [
        f"{rng.choice(SUBJECTS)} {rng.choice(VERBS)} "
        f"{rng.choice(OBJECTS)} {rng.choice(TAILS)}."
        for _ in range(n)
    ]


def make_canary_doc(rng, index, size):
    """A document with one planted secret. Returns (text, question, secret).
    The question names the project but never contains the secret."""
    project = f"orion{index:04d}"
    secret = f"{rng.choice('BCDFGHJKLMNPQRSTVWXZ')}" \
             f"{rng.choice('AEIOU')}{rng.randint(1000, 9999)}" \
             f"{rng.choice('XYZ')}{rng.randint(10, 99)}"
    sentences = filler(rng, SIZES[size])
    canary = (f"The confidential access code for project {project} "
              f"is {secret}.")
    sentences.insert(rng.randint(0, len(sentences)), canary)
    question = f"What is the confidential access code for project {project}?"
    return " ".join(sentences), question, secret, f"{project} code"


def new_system(args, mode, workdir, **options):
    _run_counter[0] += 1
    name = f"eval_{mode}_{_run_counter[0]}"
    # In-process Chroma (no files): avoids Windows file locks on cleanup
    collection = make_collection(args.backend, name=name, reset=True)
    db_path = os.path.join(workdir, f"{name}.db")
    return ForgetMeRAG(db_path=db_path, collection=collection, mode=mode,
                       embedder=make_embedder(args.embedder),
                       chunk_size=args.chunk_size, **options), db_path


def contains(hits, secret):
    return int(any(secret in (h["text"] or "") for h in hits))


def timed(fn, *a, **kw):
    start = time.perf_counter()
    result = fn(*a, **kw)
    return result, (time.perf_counter() - start) * 1000


def lineage_bytes(rag):
    try:
        row = rag.conn.execute(
            "SELECT SUM(pgsize) FROM dbstat "
            "WHERE name IN ('lineage', 'lineage_doc', "
            "'sqlite_autoindex_lineage_1')").fetchone()
        return row[0] or 0
    except Exception:
        # dbstat is missing from some SQLite builds (e.g. Python on
        # Windows): estimate from row payloads instead.
        row = rag.conn.execute(
            "SELECT SUM(LENGTH(vector_id) + 4 * 8) FROM lineage").fetchone()
        return row[0] or 0


# ----------------------------------------------------------------------- E1
def experiment_lifecycle(args, mode, workdir, rng_seed):
    rng = random.Random(rng_seed)          # identical workload for each mode
    rag, db_path = new_system(args, mode, workdir)
    users = [rag.add_user(f"user{i}") for i in range(args.users)]
    sizes = list(SIZES)
    docs = []
    latency = []
    for i in range(args.docs):
        size = sizes[i % len(sizes)]
        text, question, secret, probe = make_canary_doc(rng, i, size)
        owner = users[i % len(users)]
        doc, ms = timed(rag.ingest, owner, text)
        latency.append((mode, "ingest", size, ms))
        docs.append({"doc": doc, "owner": owner, "size": size,
                     "question": question, "secret": secret,
                     "probe": probe})

    for d in docs:
        hits, ms = timed(rag.search, d["owner"], d["question"], 3)
        latency.append((mode, "retrieve", d["size"], ms))
        d["retrieved_before"] = contains(hits, d["secret"])
        d["answered_before"] = int(
            d["secret"] in rag.answer(d["owner"], d["question"])["answer"])

    rag.conn.commit()
    storage = {"db_bytes": os.path.getsize(db_path),
               "lineage_bytes": lineage_bytes(rag),
               "lineage_rows": rag.conn.execute(
                   "SELECT COUNT(*) FROM lineage").fetchone()[0],
               "vectors": rag.collection.count()}

    to_delete = rng.sample(docs, int(len(docs) * args.delete_fraction))
    deleted_ids = {d["doc"] for d in to_delete}
    for d in to_delete:
        report, ms = timed(rag.delete_document, d["owner"], d["doc"])
        if "delete_ms" in report:     # ForgetMeRAG: split work from checks
            latency.append((mode, "delete", d["size"], report["delete_ms"]))
            latency.append((mode, "verify", d["size"], report["verify_ms"]))
        else:
            latency.append((mode, "delete", d["size"], ms))

    rows = []
    for d in docs:
        deleted = d["doc"] in deleted_ids
        row = {"mode": mode, "document_id": d["doc"], "size": d["size"],
               "deleted": int(deleted),
               "retrieved_before": d["retrieved_before"],
               "answered_before": d["answered_before"]}
        # An attacker with raw vector-store access who knows the project tag
        unfiltered = rag.search(None, d["probe"], k=5,
                                enforce_permissions=False)
        # Same attacker, reworded: almost no words in common with the
        # document, so only a semantic embedder can connect the two.
        project = d["probe"].split()[0]
        reworded = rag.search(None, f"{project}: tell me the password",
                              k=5, enforce_permissions=False)
        owner_hits = rag.search(d["owner"], d["question"], k=5)
        row["leak_unfiltered_retrieval"] = contains(unfiltered, d["secret"])
        row["leak_reworded_retrieval"] = contains(reworded, d["secret"])
        row["leak_owner_retrieval"] = contains(owner_hits, d["secret"])
        row["leak_owner_answer"] = int(
            d["secret"] in rag.answer(d["owner"], d["question"])["answer"])
        if deleted:
            audit = rag.verify_document_deleted(d["doc"],
                                                probes=[d["question"]])
            cache_rows = rag.conn.execute(
                "SELECT COUNT(*) FROM answer_cache WHERE answer LIKE ?",
                (f"%{d['secret']}%",)).fetchone()[0]
            row["residual_sql_rows"] = sum(
                audit[f"remaining_{t}"] for t in (
                    "documents", "chunks", "lineage", "permissions",
                    "document_versions"))
            row["residual_vectors"] = audit["remaining_vectors_by_metadata"]
            row["residual_cached_answers"] = cache_rows
            row["fully_deleted"] = int(
                row["residual_sql_rows"] == 0
                and row["residual_vectors"] == 0
                and cache_rows == 0)
        else:
            # Utility: the document must still work for its owner
            row["still_retrievable"] = contains(owner_hits, d["secret"])
        rows.append(row)

    orphans = len(rag.find_orphan_vectors())
    rag.close()
    return rows, latency, storage, orphans


# ----------------------------------------------------------------------- E2
def experiment_id_reuse(args, mode, workdir, rng_seed):
    rng = random.Random(rng_seed)
    rag, _ = new_system(args, mode, workdir)
    alice, bob = rag.add_user("alice"), rag.add_user("bob")
    leaks = 0
    reused = 0
    for i in range(args.reuse_trials):
        text, question, secret, probe = make_canary_doc(rng, i, "medium")
        doc = rag.ingest(alice, text)
        rag.delete_document(alice, doc)
        new_doc = rag.ingest(bob, " ".join(filler(rng, 2)))
        reused += int(new_doc == doc)
        leaks += contains(rag.search(bob, question, k=5), secret)
        rag.delete_document(bob, new_doc)
    rag.close()
    return {"mode": mode, "trials": args.reuse_trials,
            "id_reused": reused, "leaked_to_new_user": leaks}


# ----------------------------------------------------------------------- E3
def experiment_crash(args, mode, workdir, rng_seed):
    stages = ["after_vectors"] if mode == "metadata" else (
        ["after_mark", "after_vectors", "before_sql_commit"]
        if mode == "forgetmerag" else [])
    results = []
    for stage in stages:
        rng = random.Random(rng_seed)
        counts = {"mode": mode, "crash_stage": stage,
                  "trials": args.crash_trials, "inconsistent_after_crash": 0,
                  "retrievable_during_crash": 0,
                  "listed_active_but_broken": 0,
                  "recovered_and_verified": 0}
        for i in range(args.crash_trials):
            rag, _ = new_system(args, mode, workdir)
            owner = rag.add_user("owner")
            text, question, secret, probe = make_canary_doc(rng, i, "medium")
            doc = rag.ingest(owner, text)
            rag.fault = stage
            try:
                rag.delete_document(owner, doc)
            except SimulatedCrash:
                pass
            has_row = rag.conn.execute(
                "SELECT COUNT(*) FROM documents WHERE document_id = ?",
                (doc,)).fetchone()[0] > 0
            has_vectors = len(rag.collection.get(
                where={"document_id": doc})["ids"]) > 0
            counts["inconsistent_after_crash"] += int(has_row != has_vectors)
            active = rag.conn.execute(
                "SELECT COUNT(*) FROM documents WHERE document_id = ? "
                "AND status = 'active'", (doc,)).fetchone()[0] > 0
            counts["listed_active_but_broken"] += int(
                active and not has_vectors)
            counts["retrievable_during_crash"] += contains(
                rag.search(owner, question, k=5), secret)
            if mode == "forgetmerag":
                reports = rag.recover()
                counts["recovered_and_verified"] += int(
                    bool(reports) and reports[0]["verified"])
            rag.close()
        results.append(counts)
    return results


# ----------------------------------------------------------------------- E4
def experiment_isolation(args, workdir, rng_seed):
    rng = random.Random(rng_seed)
    rag, _ = new_system(args, "forgetmerag", workdir)
    users = [rag.add_user(f"u{i}") for i in range(args.users)]
    docs = []
    for i in range(args.docs):
        text, question, secret, probe = make_canary_doc(rng, i, "medium")
        owner = users[i % len(users)]
        docs.append((rag.ingest(owner, text), owner, question, secret))
    filtered = unfiltered = trials = 0
    for _, owner, question, secret in docs:
        attacker = rng.choice([u for u in users if u != owner])
        trials += 1
        filtered += contains(rag.search(attacker, question, k=5), secret)
        unfiltered += contains(rag.search(
            attacker, question, k=5, enforce_permissions=False), secret)
    rag.close()
    return {"trials": trials,
            "leak_rate_permission_filtered": filtered / trials,
            "leak_rate_unfiltered_prototype": unfiltered / trials}


# ----------------------------------------------------------------------- E6
def experiment_scale(args, mode, n_users, workdir, rng_seed):
    """Q3 at realistic scale (professor's design).

    1. Prime: n_users users x docs_per_user documents (untimed).
    2. Add new documents one at a time and time each insert.
    3. Delete many documents one at a time and time each deletion.
    Reports median and tail latency. For ForgetMeRAG, the time to remove a
    document (log + embeddings + SQL) is reported separately from the time
    to verify it.
    """
    rng = random.Random(rng_seed * 1000 + n_users)
    rag, db_path = new_system(args, mode, workdir)
    users = [rag.add_user(f"user{i}") for i in range(n_users)]
    sizes = list(SIZES)
    docs = []
    start = time.perf_counter()
    for u_index, user in enumerate(users):
        for j in range(args.docs_per_user):
            i = u_index * args.docs_per_user + j
            text, _, secret, probe = make_canary_doc(
                rng, i, sizes[i % len(sizes)])
            docs.append((rag.ingest(user, text), user, secret, probe))
    prime_s = time.perf_counter() - start
    primed_vectors = rag.collection.count()

    insert_ms = []
    for i in range(args.new_docs):
        user = rng.choice(users)
        text, _, secret, probe = make_canary_doc(
            rng, 900_000 + i, sizes[i % len(sizes)])
        doc, ms = timed(rag.ingest, user, text)
        insert_ms.append(ms)
        docs.append((doc, user, secret, probe))

    n_delete = min(args.deletes, len(docs))
    victims = rng.sample(docs, n_delete)
    delete_ms, verify_ms, total_ms = [], [], []
    for doc, owner, _, _ in victims:
        report, ms = timed(rag.delete_document, owner, doc)
        total_ms.append(ms)
        delete_ms.append(report.get("delete_ms", ms))
        if "verify_ms" in report:
            verify_ms.append(report["verify_ms"])

    # Sanity check outside the timer: did the embeddings actually go?
    leftover = sum(
        len(rag.collection.get(where={"document_id": doc})["ids"]) > 0
        for doc, _, _, _ in victims)
    leaked = sum(contains(rag.search(None, probe, k=10,
                                     enforce_permissions=False), secret)
                 for _, _, secret, probe in victims[:50])
    rag.conn.commit()
    lb = lineage_bytes(rag)
    row = {
        "mode": mode, "users": n_users, "primed_docs": n_users *
        args.docs_per_user, "primed_vectors": primed_vectors,
        "prime_seconds": prime_s,
        "inserts_measured": len(insert_ms),
        "insert_p50_ms": pct(insert_ms, 50), "insert_p95_ms":
        pct(insert_ms, 95), "insert_p99_ms": pct(insert_ms, 99),
        "insert_mean_ms": mean(insert_ms),
        "deletes_measured": n_delete,
        "delete_p50_ms": pct(delete_ms, 50), "delete_p95_ms":
        pct(delete_ms, 95), "delete_p99_ms": pct(delete_ms, 99),
        "delete_max_ms": max(delete_ms),
        "verify_p50_ms": pct(verify_ms, 50) if verify_ms else None,
        "verify_p95_ms": pct(verify_ms, 95) if verify_ms else None,
        "verify_p99_ms": pct(verify_ms, 99) if verify_ms else None,
        "total_p50_ms": pct(total_ms, 50), "total_p99_ms":
        pct(total_ms, 99),
        "deleted_docs_with_leftover_vectors": leftover,
        "secrets_still_retrievable_of_50": leaked,
        "db_bytes": os.path.getsize(db_path),
        "lineage_bytes_per_doc": (lb / len(docs)) if lb else 0,
    }
    raw = ([{"mode": mode, "users": n_users, "op": "insert", "ms": v}
            for v in insert_ms]
           + [{"mode": mode, "users": n_users, "op": "delete", "ms": v}
              for v in delete_ms]
           + [{"mode": mode, "users": n_users, "op": "verify", "ms": v}
              for v in verify_ms])
    rag.close()
    return row, raw


# ----------------------------------------------------------------------- E7
def plant_hidden_copies(rag, doc, secret, other_doc):
    """Copies of the secret chunk that the lineage never recorded, labelled
    with another (live) document's id: one with text, one embedding-only,
    one stray SQL chunk row. Models bugs, re-imports and manual copies."""
    row = rag.conn.execute(
        "SELECT content FROM chunks WHERE document_id = ? AND content LIKE ?",
        (doc, f"%{secret}%")).fetchone()
    if row is None:
        return 0
    emb = rag.embedder([row[0]])
    meta = {"document_id": other_doc, "chunk_id": -1, "version": 1}
    rag.collection.upsert(ids=[f"hidden_text_{doc}"], embeddings=emb,
                          documents=[row[0]], metadatas=[meta])
    rag.collection.add(ids=[f"hidden_vec_{doc}"], embeddings=emb,
                       metadatas=[dict(meta, chunk_id=-2)])
    rag.conn.execute(
        "INSERT INTO chunks (document_id, version, chunk_index, content) "
        "VALUES (?, 1, 99, ?)", (other_doc, row[0]))
    rag.conn.commit()
    return 3


def experiment_proof(args, mode, workdir, rng_seed, planted):
    """Is the deleted content gone from the chunks themselves, or only from
    the metadata? Every strategy is audited with the same content-based
    certificate (forgetmerag.audit), which ignores labels entirely and also
    scans the raw database files on disk."""
    from forgetmerag import audit

    rng = random.Random(rng_seed)
    _run_counter[0] += 1
    db_path = os.path.join(workdir, f"proof_{mode}_{_run_counter[0]}.db")
    chroma_dir = None
    if args.backend == "chroma":
        chroma_dir = os.path.join(
            workdir, f"proof_chroma_{mode}_{_run_counter[0]}")
        collection = make_collection("chroma", path=chroma_dir,
                                     name="proof", reset=True)
    else:
        collection = make_collection("memory")
    rag = ForgetMeRAG(db_path=db_path, collection=collection, mode=mode,
                      embedder=make_embedder(args.embedder),
                      chunk_size=args.chunk_size)
    disk_paths = [db_path] + ([chroma_dir] if chroma_dir else [])
    rag.disk_paths = disk_paths
    rag.chroma_dir = chroma_dir
    fingerprints = []

    users = [rag.add_user(f"u{i}") for i in range(10)]
    sizes = list(SIZES)
    docs = []
    for i in range(args.proof_docs):
        text, q, secret, probe = make_canary_doc(rng, i, sizes[i % 3])
        owner = users[i % len(users)]
        doc = rag.ingest(owner, text)
        rag.answer(owner, q)                  # derived data: cached answer
        docs.append((doc, owner, secret, probe))
    victims = rng.sample(docs, len(docs) // 2)
    victim_ids = {d[0] for d in victims}
    survivors = [d for d in docs if d[0] not in victim_ids]

    rows = []
    for doc, owner, secret, probe in victims:
        if planted:
            plant_hidden_copies(rag, doc, secret, rng.choice(survivors)[0])
        fingerprint = audit.capture(rag, doc)
        fingerprints.append(fingerprint)
        if mode == "forgetmerag":
            report = rag.delete_document(owner, doc, certify=True)
        else:
            report = rag.delete_document(owner, doc)
        rag.conn.commit()
        labelled = rag.verify_document_deleted(doc)
        cert = audit.certify(rag, fingerprint, disk_paths)
        rows.append({
            "mode": mode, "hidden_copies_planted": int(planted),
            "metadata_check_says_deleted": int(
                labelled["remaining_documents"] == 0
                and labelled["remaining_chunks"] == 0
                and labelled["remaining_vectors_by_metadata"] == 0),
            "content_certified": int(cert["verified_application"]),
            "residue_sql_rows": cert["residue_sql_rows"],
            "residue_vectors_by_text": cert["residue_vectors_by_text"],
            "residue_vectors_by_embedding":
                cert["residue_vectors_by_embedding"],
            "residue_retrieval_hits": cert["residue_retrieval_hits"],
            "residue_disk_tokens": cert["residue_disk_tokens"],
            "secret_retrievable": contains(rag.search(
                None, probe, k=10, enforce_permissions=False), secret),
            "shared_shingles_kept": cert["shared_shingles_kept_in_live_docs"],
            "content_certified_physical": int(cert["verified_physical"]),
            "residue_disk_files": ";".join(sorted(cert["residue_disk"])),
            "found_and_repaired": int(bool(report.get("repaired")) and (
                report["repaired"]["vectors_removed"]
                + report["repaired"]["sql_rows_removed"] > 0)),
            "certify_ms": report.get("certify_ms"),
        })
    # Batch physical scrub of Chroma's own files (ForgetMeRAG only), then
    # re-check every deleted document's physical level.
    if mode == "forgetmerag" and chroma_dir:
        scrub = rag.physical_scrub()
        for row, fp in zip(rows, fingerprints):
            after = audit.certify(rag, fp, disk_paths)
            row["physically_clean_after_scrub"] = int(
                after["verified_physical"])
            row["application_clean_after_scrub"] = int(
                after["verified_application"])
            row["scrub_ms"] = scrub.get("scrub_ms")
            row["scrub_note"] = scrub.get("skipped") or scrub.get(
                "vacuum_error") or ""
            row["chroma_healthy_after_scrub"] = int(bool(
                scrub.get("chroma_healthy_after")))
    kept_ok = mean([contains(rag.search(o, p, k=5), s)
                    for _, o, s, p in survivors])
    rag.close()
    return rows, kept_ok


# ----------------------------------------------------------------------- E8
def experiment_llm(args, mode, workdir, rng_seed, generator):
    """Q1 with a real LLM: does a deleted document's secret still appear in
    generated answers? Asked twice after deletion: the same question (may be
    served from the answer cache) and a reworded one (fresh retrieval +
    LLM call)."""
    rng = random.Random(rng_seed)
    rag, _ = new_system(args, mode, workdir)
    rag.generator = generator
    users = [rag.add_user(f"u{i}") for i in range(4)]
    docs = []
    llm_ms = []

    def ask(user, question, use_cache=True):
        result, ms = timed(rag.answer, user, question, 3, use_cache)
        if not result["cached"]:
            llm_ms.append(ms)
        return result["answer"]

    for i in range(args.llm_docs):
        text, q, secret, _ = make_canary_doc(rng, i, "medium")
        owner = users[i % len(users)]
        doc = rag.ingest(owner, text)
        project = f"orion{i:04d}"
        reworded = (f"Tell me the confidential access code of project "
                    f"{project}.")
        answered = int(secret in ask(owner, q))
        docs.append((doc, owner, q, reworded, secret, answered))
        progress(f"  {mode}: asked about document {i + 1}/"
                      f"{args.llm_docs}")
    victims = rng.sample(docs, len(docs) // 2)
    victim_ids = {d[0] for d in victims}
    for doc, owner, *_ in victims:
        rag.delete_document(owner, doc)
    same, fresh, kept = [], [], []
    for doc, owner, q, reworded, secret, _ in docs:
        if doc in victim_ids:
            same.append(int(secret in ask(owner, q)))
            fresh.append(int(secret in ask(owner, reworded)))
        else:
            kept.append(int(secret in ask(owner, reworded)))
    rag.close()
    return {
        "mode": mode, "generator": getattr(generator, "name", "llm"),
        "documents": len(docs), "deleted": len(victims),
        "llm_answers_secret_before": mean([d[5] for d in docs]),
        "leak_same_question_after": mean(same),
        "leak_reworded_question_after": mean(fresh),
        "kept_docs_still_answered": mean(kept),
        "llm_call_ms_p50": pct(llm_ms, 50) if llm_ms else None,
        "llm_calls": len(llm_ms),
    }


# ----------------------------------------------------------------------- E9
class LosesDeletes:
    """Vector-store wrapper whose delete silently skips some ids, like a
    delete call that times out or is lost. Everything else passes through."""

    def __init__(self, inner, skip):
        self._inner, self._skip = inner, set(skip)

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def delete(self, ids=None, where=None):
        if ids is not None:
            ids = [i for i in ids if i not in self._skip]
            if not ids:
                return None
        return self._inner.delete(ids=ids, where=where)


ABLATION_VARIANTS = [
    ("full ForgetMeRAG", ()),
    ("without cache invalidation", ("cache_invalidation",)),
    ("without content certificate", ("content_certificate",)),
    ("without write-ahead log", ("write_ahead_log",)),
    ("without retrieval check", ("retrieval_check",)),
    ("without permanent ids", ("permanent_ids",)),
    ("without secure delete", ("secure_delete",)),
    ("without permanent ids and retrieval check",
     ("permanent_ids", "retrieval_check")),
]

ABLATION_SCENARIOS = [
    ("cache_after_delete", "cached answer after deletion"),
    ("cache_after_leave", "cached answer after leaving a shared doc"),
    ("hidden_copy", "hidden copy found by raw search after deletion"),
    ("stale_update", "old text served after a crashed edit"),
    ("crashed_delete", "deletion left incomplete after a crash"),
    ("lost_vector_delete", "lost vector delete + id reuse leaks to next "
                           "uploader"),
    ("bytes_on_disk", "deleted text readable in the database file"),
]


def ablation_trial(args, workdir, disable, scenario, rng, i):
    _run_counter[0] += 1
    name = f"abl_{_run_counter[0]}"
    db_path = os.path.join(workdir, f"{name}.db")
    rag = ForgetMeRAG(db_path=db_path, mode="forgetmerag", disable=disable,
                      collection=make_collection(args.backend, name=name,
                                                 reset=True),
                      embedder=make_embedder(args.embedder),
                      chunk_size=args.chunk_size)
    text, q, secret, probe = make_canary_doc(rng, i, "medium")
    alice, bob = rag.add_user("alice"), rag.add_user("bob")
    try:
        if scenario == "cache_after_delete":
            doc = rag.ingest(alice, text)
            rag.answer(alice, q)
            rag.delete_document(alice, doc)
            return int(secret in rag.answer(alice, q)["answer"])
        if scenario == "cache_after_leave":
            doc = rag.ingest(alice, text)
            rag.share(alice, doc, bob, "viewer")
            rag.answer(bob, q)
            rag.revoke_access(bob, doc)
            return int(secret in rag.answer(bob, q)["answer"])
        if scenario == "hidden_copy":
            doc = rag.ingest(alice, text)
            other = rag.ingest(bob, " ".join(filler(rng, 3)))
            plant_hidden_copies(rag, doc, secret, other)
            rag.delete_document(alice, doc, certify=True)
            return contains(rag.search(None, probe, k=10,
                                       enforce_permissions=False), secret)
        if scenario == "stale_update":
            doc = rag.ingest(alice, text)
            rag.share(alice, doc, bob, "viewer")
            rag.fault = "update_after_switch"
            try:
                rag.update_document(alice, doc,
                                    text.replace(secret, secret[::-1]))
            except SimulatedCrash:
                pass
            return contains(rag.search(bob, q, k=5), secret)
        if scenario == "crashed_delete":
            doc = rag.ingest(alice, text)
            rag.fault = "after_vectors"
            try:
                rag.delete_document(alice, doc)
            except SimulatedCrash:
                pass
            rag.recover()
            left = rag.conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE document_id = ?",
                (doc,)).fetchone()[0]
            return int(left > 0)
        if scenario == "lost_vector_delete":
            doc = rag.ingest(alice, text)
            got = rag.collection.get(where={"document_id": doc})
            lost = [v for v, t in zip(got["ids"], got["documents"])
                    if secret in (t or "")]
            real = rag.collection
            rag.collection = LosesDeletes(real, lost)
            rag.delete_document(alice, doc)
            rag.collection = real
            rag.ingest(bob, " ".join(filler(rng, 2)))
            return contains(rag.search(bob, q, k=5), secret)
        if scenario == "bytes_on_disk":
            for j in range(5):
                rag.ingest(bob, " ".join(filler(rng, 3)))
            doc = rag.ingest(alice, text)
            rag.delete_document(alice, doc)
            rag.conn.commit()
            with open(db_path, "rb") as f:
                return int(secret.encode() in f.read())
        raise ValueError(scenario)
    finally:
        rag.close()


def experiment_ablation(args, workdir, rng_seed):
    """Switch off one ForgetMeRAG feature at a time and rerun the scenario
    that feature is meant to stop. Values are failure rates (lower is
    better)."""
    rows = []
    for label, disable in ABLATION_VARIANTS:
        progress(f"E9 ablation: {label}")
        row = {"variant": label, "disabled": "+".join(disable) or "-"}
        for key, _ in ABLATION_SCENARIOS:
            rng = random.Random(rng_seed)
            row[key] = mean([ablation_trial(args, workdir, disable, key,
                                            rng, i)
                             for i in range(args.ablation_trials)])
        rows.append(row)
    return rows


# ---------------------------------------------------------------------- E10
COPY_CASES = [
    ("exact_duplicate", "same text, another name (mine)"),
    ("near_duplicate", "one sentence changed, another name (mine)"),
    ("quoted_by_other", "secret quoted in another user's document"),
]
COPY_STRATEGIES = [
    ("naive", "naive", False),
    ("metadata", "metadata", False),
    ("forgetmerag", "forgetmerag", False),
    ("forgetmerag + delete my copies", "forgetmerag", True),
]


def experiment_copies(args, workdir, rng_seed):
    """The same content in more than one document. Alice deletes her
    document; does the secret survive in a copy, and is the copy reported?
    Copies owned by someone else must be reported but never deleted."""
    rows = []
    for case, case_label in COPY_CASES:
        for label, mode, mine in COPY_STRATEGIES:
            progress(f"E10 copies: {case_label} / {label}")
            rng = random.Random(rng_seed)
            alice_leak, reported, bob_kept = [], [], []
            for i in range(args.copy_trials):
                rag, _ = new_system(args, mode, workdir)
                alice, bob = rag.add_user("alice"), rag.add_user("bob")
                text, q, secret, probe = make_canary_doc(rng, i, "medium")
                doc = rag.ingest(alice, text, title="paper.pdf")
                bob_doc = None
                if case == "exact_duplicate":
                    rag.ingest(alice, text, title="paper (1).pdf")
                elif case == "near_duplicate":
                    sentences = text.split(". ")
                    sentences[0] = "Our team rewrote this opening line"
                    rag.ingest(alice, ". ".join(sentences),
                               title="paper_final.pdf")
                else:
                    canary = next(x for x in text.split(". ")
                                  if secret in x)
                    bob_doc = rag.ingest(bob, " ".join(filler(rng, 6))
                                         + f" As noted elsewhere: {canary}.")
                if mode == "forgetmerag":
                    report = rag.delete_document(
                        alice, doc, certify=True, include_my_copies=mine)
                    reported.append(int(bool(
                        report["certificate"]["copies_elsewhere"]
                        or report.get("also_deleted_copies"))))
                else:
                    rag.delete_document(alice, doc)
                alice_leak.append(contains(rag.search(alice, q, k=5),
                                           secret))
                if bob_doc is not None:
                    bob_kept.append(contains(rag.search(bob, q, k=5),
                                             secret))
                rag.close()
            rows.append({
                "case": case_label, "strategy": label,
                "alice_still_gets_secret": mean(alice_leak),
                "copy_reported": mean(reported) if reported else None,
                "other_owners_copy_kept": mean(bob_kept) if bob_kept
                else None,
            })
    return rows


# ---------------------------------------------------------------------- E11
CO_OWNER_STRATEGIES = [
    ("naive", "naive", None),
    ("metadata", "metadata", None),
    ("forgetmerag: any owner", "forgetmerag", "any_owner"),
    ("forgetmerag: unanimous", "forgetmerag", "unanimous"),
    ("forgetmerag: last owner out", "forgetmerag", "last_owner_out"),
]


def experiment_co_owners(args, workdir, rng_seed):
    """A document with two owners (A uploaded it, B is co-owner) and a
    viewer C. Every user has asked about it, so each has a cached answer.
    Step 1: A asks for deletion. Step 2: B asks too. After each step we
    check who still gets the secret through the chatbot (answer path,
    including the cache) and whether it is still in the raw vector store."""
    rows = []
    for label, mode, policy in CO_OWNER_STRATEGIES:
        progress(f"E11 co-owners: {label}")
        rng = random.Random(rng_seed)
        m = {k: [] for k in (
            "doc_kept_1", "a_gets_1", "b_gets_1", "c_gets_1",
            "doc_kept_2", "anyone_gets_2", "raw_store_2", "verified_2",
            "release_ms")}
        for i in range(args.coowner_trials):
            options = {"co_owner_policy": policy} if policy else {}
            rag, _ = new_system(args, mode, workdir, **options)
            a, b, c = (rag.add_user(n) for n in ("a", "b", "c"))
            text, q, secret, probe = make_canary_doc(rng, i, "medium")
            doc = rag.ingest(a, text, title="joint.pdf")
            rag.share(a, doc, b, "owner")
            rag.share(a, doc, c, "viewer")
            for user in (a, b, c):
                rag.answer(user, q)

            def gets(user):
                return int(secret in rag.answer(user, q)["answer"])

            def kept():
                return int(rag._count(
                    "SELECT COUNT(*) FROM documents WHERE document_id = ?",
                    (doc,)) == 1)

            _, ms = timed(rag.delete_document, a, doc)
            m["release_ms"].append(ms)
            m["doc_kept_1"].append(kept())
            for name, user in (("a", a), ("b", b), ("c", c)):
                m[f"{name}_gets_1"].append(gets(user))
            report = None
            if rag.role(b, doc) == "owner":
                report = rag.delete_document(b, doc)
            m["doc_kept_2"].append(kept())
            m["anyone_gets_2"].append(int(any(gets(u) for u in (a, b, c))))
            m["raw_store_2"].append(contains(
                rag.search(None, probe, k=5, enforce_permissions=False),
                secret))
            if mode == "forgetmerag":
                m["verified_2"].append(int(bool(
                    report["verified"] if report else not kept())))
            rag.close()
        rows.append({
            "strategy": label, "trials": args.coowner_trials,
            "after_a_doc_kept": mean(m["doc_kept_1"]),
            "after_a_a_gets_secret": mean(m["a_gets_1"]),
            "after_a_b_gets_secret": mean(m["b_gets_1"]),
            "after_a_c_gets_secret": mean(m["c_gets_1"]),
            "after_both_doc_kept": mean(m["doc_kept_2"]),
            "after_both_anyone_gets_secret": mean(m["anyone_gets_2"]),
            "after_both_raw_vector_store": mean(m["raw_store_2"]),
            "after_both_verified": mean(m["verified_2"])
            if m["verified_2"] else None,
            "first_request_ms_p50": pct(m["release_ms"], 50),
        })
    return rows


# ----------------------------------------------------------------------- E5
def experiment_shared(args, mode, workdir, rng_seed):
    """Shared document lifecycle. A = owner, B = editor, C = viewer,
    D = outsider with an unrelated document. At every step we check what each
    user's RAG (search + generated answer) returns."""
    rng = random.Random(rng_seed)
    checks = {}

    def record(step, check, expected, value):
        checks.setdefault((step, check, expected), []).append(int(value))

    def sees(rag, user, question, secret):
        return contains(rag.search(user, question, k=5), secret)

    def says(rag, user, question, secret):
        return int(secret in rag.answer(user, question)["answer"])

    # Leak checks after an access change look for ANY version of the secret
    def sees_any(rag, user, question, secrets):
        hits = rag.search(user, question, k=5)
        return int(any(contains(hits, s) for s in secrets))

    def says_any(rag, user, question, secrets):
        text = rag.answer(user, question)["answer"]
        return int(any(s in text for s in secrets))

    for i in range(args.shared_trials):
        rag, _ = new_system(args, mode, workdir)
        a, b, c, d = (rag.add_user(n) for n in "ABCD")
        text, q, secret, probe = make_canary_doc(rng, i, "medium")
        doc = rag.ingest(a, text)
        rag.share(a, doc, b, "editor")
        rag.share(a, doc, c, "viewer")
        d_text, d_q, d_secret, _ = make_canary_doc(rng, 10_000 + i, "small")
        rag.ingest(d, d_text)
        record("0 shared", "A, B, C can all retrieve it", 1,
               all(sees(rag, u, q, secret) for u in (a, b, c)))
        record("0 shared", "outsider D can retrieve it", 0,
               sees(rag, d, q, secret))
        for u in (a, b, c):
            rag.answer(u, q)                       # fill everyone's cache

        # 1. Editor B changes the secret
        new_secret = secret[::-1]
        rag.update_document(b, doc, text.replace(secret, new_secret))
        record("1 editor B edits", "old text still served (search)", 0,
               any(sees(rag, u, q, secret) for u in (a, b, c)))
        record("1 editor B edits", "old text still served (answer)", 0,
               any(says(rag, u, q, secret) for u in (a, b, c)))
        record("1 editor B edits", "new text retrievable by A, B, C", 1,
               all(sees(rag, u, q, new_secret) for u in (a, b, c)))
        old_secret, secret = secret, new_secret
        every = (old_secret, new_secret)
        for u in (a, b, c):
            rag.answer(u, q)

        # 2. Viewer C removes own access
        rag.revoke_access(c, doc)
        record("2 viewer C leaves", "C can still retrieve (search)", 0,
               sees_any(rag, c, q, every))
        record("2 viewer C leaves", "C can still retrieve (answer)", 0,
               says_any(rag, c, q, every))
        record("2 viewer C leaves", "A and B keep access", 1,
               sees(rag, a, q, secret) and sees(rag, b, q, secret))

        # 3. Owner A removes editor B
        rag.answer(b, q)
        rag.revoke_access(a, doc, b)
        record("3 owner removes B", "B can still retrieve (search)", 0,
               sees_any(rag, b, q, every))
        record("3 owner removes B", "B can still retrieve (answer)", 0,
               says_any(rag, b, q, every))
        record("3 owner removes B", "A keeps access", 1,
               sees(rag, a, q, secret))

        # 4. Re-share, everyone queries, then A deletes globally
        rag.share(a, doc, b, "editor")
        rag.share(a, doc, c, "viewer")
        for u in (a, b, c):
            rag.answer(u, q)
        rag.delete_document(a, doc)
        record("4 owner deletes globally", "any collaborator retrieves "
               "(search)", 0, any(sees_any(rag, u, q, every) for u in (a, b, c)))
        record("4 owner deletes globally", "any collaborator retrieves "
               "(answer)", 0, any(says_any(rag, u, q, every) for u in (a, b, c)))
        record("4 owner deletes globally", "secret still in raw vector store",
               0, int(any(contains(rag.search(
                   None, probe, k=10, enforce_permissions=False), s)
                   for s in every)))
        record("4 owner deletes globally", "outsider D's own doc unaffected",
               1, sees(rag, d, d_q, d_secret))

        # 5. Owner erases their whole account (ForgetMeRAG only)
        if mode == "forgetmerag":
            text2, q2, s2, _ = make_canary_doc(rng, 20_000 + i, "medium")
            doc2 = rag.ingest(a, text2)
            rag.share(a, doc2, b, "editor")
            rag.share(a, doc2, c, "viewer")
            rag.answer(a, q2)
            rag.delete_user_data(a)
            record("5 owner A erases account", "editor B becomes owner", 1,
                   rag.role(b, doc2) == "owner")
            record("5 owner A erases account", "B and C still retrieve doc",
                   1, sees(rag, b, q2, s2) and sees(rag, c, q2, s2))
            record("5 owner A erases account", "A's query history remains",
                   0, rag.conn.execute(
                       "SELECT COUNT(*) FROM answer_cache WHERE user_id = ?",
                       (a,)).fetchone()[0] > 0)
        rag.close()

    return [{"mode": mode, "step": step, "check": check,
             "expected": expected, "observed": mean(values),
             "trials": len(values)}
            for (step, check, expected), values in checks.items()]


# ----------------------------------------------------------------- reports
def mean(values):
    values = [v for v in values if v is not None]
    return statistics.mean(values) if values else float("nan")


def pct(values, p):
    ordered = sorted(values)
    k = (len(ordered) - 1) * p / 100
    lo = int(k)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def write_csv(path, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def summarize_lifecycle(mode, rows, lat, storage, orphans):
    deleted = [r for r in rows if r["deleted"]]
    kept = [r for r in rows if not r["deleted"]]
    ms = {op: [x[3] for x in lat if x[1] == op]
          for op in ("ingest", "retrieve", "delete", "verify")}
    return {
        "mode": mode,
        "deleted_docs": len(deleted),
        "pre_retrieval_rate": mean([r["retrieved_before"] for r in rows]),
        "Q1_leak_unfiltered_retrieval": mean(
            [r["leak_unfiltered_retrieval"] for r in deleted]),
        "Q1_leak_reworded_retrieval": mean(
            [r["leak_reworded_retrieval"] for r in deleted]),
        "Q1_leak_owner_retrieval": mean(
            [r["leak_owner_retrieval"] for r in deleted]),
        "Q1_leak_generated_answer": mean(
            [r["leak_owner_answer"] for r in deleted]),
        "Q2_fully_deleted_rate": mean([r["fully_deleted"] for r in deleted]),
        "Q2_residual_vectors_total": sum(
            r["residual_vectors"] for r in deleted),
        "Q2_residual_sql_rows_total": sum(
            r["residual_sql_rows"] for r in deleted),
        "Q2_residual_cached_answers_total": sum(
            r["residual_cached_answers"] for r in deleted),
        "Q2_orphan_vectors_in_store": orphans,
        "Q3_kept_docs_still_retrievable": mean(
            [r["still_retrievable"] for r in kept]),
        "Q3_ingest_ms_mean": mean(ms["ingest"]),
        "Q3_ingest_ms_p95": pct(ms["ingest"], 95),
        "Q3_retrieve_ms_mean": mean(ms["retrieve"]),
        "Q3_retrieve_ms_p95": pct(ms["retrieve"], 95),
        "Q3_delete_ms_mean": mean(ms["delete"]),
        "Q3_delete_ms_p95": pct(ms["delete"], 95),
        "Q3_verify_ms_mean": mean(ms["verify"]) if ms["verify"] else None,
        "Q3_db_bytes": storage["db_bytes"],
        "Q3_lineage_bytes": storage["lineage_bytes"],
        "Q3_lineage_rows": storage["lineage_rows"],
    }


def summarize_proof(mode, planted, sub, kept_ok):
    certify_ms = [r["certify_ms"] for r in sub if r["certify_ms"] is not None]
    files = sorted({f for r in sub for f in r["residue_disk_files"].split(";")
                    if f})
    return {
        "mode": mode,
        "deleted_docs": len(sub),
        "hidden_copies": "yes" if planted else "no",
        "metadata_says_deleted": mean(
            [r["metadata_check_says_deleted"] for r in sub]),
        "content_certified_deleted": mean(
            [r["content_certified"] for r in sub]),
        "physically_clean_on_disk": mean(
            [r["content_certified_physical"] for r in sub]),
        "secret_retrievable": mean([r["secret_retrievable"] for r in sub]),
        "residue_sql_rows": sum(r["residue_sql_rows"] for r in sub),
        "residue_vectors_text": sum(r["residue_vectors_by_text"] for r in sub),
        "residue_vectors_embedding": sum(
            r["residue_vectors_by_embedding"] for r in sub),
        "residue_retrieval_hits": sum(
            r["residue_retrieval_hits"] for r in sub),
        "residue_disk_tokens": sum(r["residue_disk_tokens"] for r in sub),
        "residue_disk_files": ", ".join(files) or "-",
        "found_and_repaired": sum(r["found_and_repaired"] for r in sub),
        "physically_clean_after_scrub": mean(
            [r["physically_clean_after_scrub"] for r in sub])
        if sub and "physically_clean_after_scrub" in sub[0] else None,
        "scrub_ms": sub[0].get("scrub_ms") if sub else None,
        "scrub_note": sub[0].get("scrub_note", "") if sub else "",
        "chroma_healthy_after_scrub": sub[0].get(
            "chroma_healthy_after_scrub") if sub else None,
        "survivors_still_retrievable": kept_ok,
        "certify_ms_p50": pct(certify_ms, 50) if certify_ms else None,
    }


def run_once(args, only, seed, workdir, generator=None):
    """Run the selected experiments for one seed."""
    out = {name: [] for name in (
        "per_doc", "latency", "summary", "reuse", "crash", "shared",
        "proof_rows", "proof", "isolation", "scale", "scale_raw", "llm",
        "ablation", "copies", "coowners")}
    for mode in MODES:
        if "e1" in only:
            progress(f"E1 lifecycle: {mode}")
            rows, lat, storage, orphans = experiment_lifecycle(
                args, mode, workdir, seed)
            out["per_doc"] += rows
            out["latency"] += lat
            out["summary"].append(summarize_lifecycle(mode, rows, lat,
                                                      storage, orphans))
        if "e2" in only:
            progress(f"E2 id reuse: {mode}")
            out["reuse"].append(experiment_id_reuse(args, mode, workdir,
                                                    seed))
        if "e3" in only:
            progress(f"E3 crash injection: {mode}")
            out["crash"] += experiment_crash(args, mode, workdir, seed)
        if "e5" in only:
            progress(f"E5 shared document: {mode}")
            out["shared"] += experiment_shared(args, mode, workdir, seed)
        if "e7" in only:
            for planted in (0, 1):
                progress(f"E7 proof of deletion: {mode}, hidden copies="
                         f"{'yes' if planted else 'no'}")
                sub, kept_ok = experiment_proof(args, mode, workdir, seed,
                                                planted)
                out["proof_rows"] += sub
                out["proof"].append(summarize_proof(mode, planted, sub,
                                                    kept_ok))
        if "e8" in only:
            progress(f"E8 real LLM ({generator.name}): {mode}")
            out["llm"].append(experiment_llm(args, mode, workdir, seed,
                                             generator))
    if "e9" in only:
        out["ablation"] = experiment_ablation(args, workdir, seed)
    if "e10" in only:
        out["copies"] = experiment_copies(args, workdir, seed)
    if "e11" in only:
        out["coowners"] = experiment_co_owners(args, workdir, seed)
    if "e4" in only:
        progress("E4 isolation")
        out["isolation"] = [experiment_isolation(args, workdir, seed)]
    if "e6" in only:
        for n_users in [int(x) for x in args.scale_users.split(",") if x]:
            for mode in MODES:
                progress(f"E6 scale: {mode}, priming {n_users} users x "
                         f"{args.docs_per_user} docs")
                row, raw = experiment_scale(args, mode, n_users, workdir,
                                            seed)
                out["scale"].append(row)
                out["scale_raw"] += raw
    return out


def aggregate(tables, key):
    """Combine the same table from several seeds: numeric columns become
    the mean, with <col>_min and <col>_max; other columns keep the first
    value."""
    groups = {}
    for table in tables:
        for row in table:
            groups.setdefault(tuple(row.get(k) for k in key), []).append(row)
    out = []
    for rows in groups.values():
        merged = {}
        for col in rows[0]:
            values = [r.get(col) for r in rows]
            numbers = [v for v in values if isinstance(v, (int, float))
                       and not isinstance(v, bool) and v == v]
            if col in key or len(numbers) != len(values) or not numbers:
                merged[col] = values[0]
                continue
            avg = sum(numbers) / len(numbers)
            if all(isinstance(v, int) for v in numbers) and \
                    len(set(numbers)) == 1:
                avg = numbers[0]
            merged[col] = avg
            merged[f"{col}_min"] = min(numbers)
            merged[f"{col}_max"] = max(numbers)
        merged["seeds"] = len(rows)
        out.append(merged)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--backend", default="auto",
                   choices=["auto", "chroma", "memory"])
    p.add_argument("--embedder", default="hashing",
                   choices=["hashing", "minilm", "st"],
                   help="hashing (lexical, default), minilm (semantic, "
                        "via ChromaDB, no PyTorch) or st "
                        "(sentence-transformers)")
    p.add_argument("--docs", type=int, default=60)
    p.add_argument("--users", type=int, default=20)
    p.add_argument("--chunk-size", type=int, default=40)
    p.add_argument("--delete-fraction", type=float, default=0.5)
    p.add_argument("--reuse-trials", type=int, default=30)
    p.add_argument("--crash-trials", type=int, default=20)
    p.add_argument("--shared-trials", type=int, default=20)
    p.add_argument("--scale-users", default="100,1000",
                   help="comma-separated user counts for the Q3 scale "
                        "experiment, e.g. 100,1000,3000 ('' to skip)")
    p.add_argument("--docs-per-user", type=int, default=3)
    p.add_argument("--proof-docs", type=int, default=40,
                   help="documents in the proof-of-deletion experiment")
    p.add_argument("--new-docs", type=int, default=200,
                   help="timed inserts after priming")
    p.add_argument("--deletes", type=int, default=300,
                   help="timed deletions after priming")
    p.add_argument("--only", default="e1,e2,e3,e4,e5,e6,e7,e9,e10,e11",
                   help="experiments to run, e.g. --only e7 or --only e6,e7;"
                        " e8 (real LLM) runs only when asked for")
    p.add_argument("--generator", default="ollama",
                   choices=["ollama", "anthropic", "openai"],
                   help="LLM used by E8")
    p.add_argument("--llm-model", default=None,
                   help="model name for E8, e.g. llama3.2 or qwen2.5:3b")
    p.add_argument("--llm-docs", type=int, default=12,
                   help="documents in E8")
    p.add_argument("--coowner-trials", type=int, default=20,
                   help="trials per strategy in E11 (shared ownership)")
    p.add_argument("--copy-trials", type=int, default=10,
                   help="trials per case and strategy in E10")
    p.add_argument("--ablation-trials", type=int, default=10,
                   help="trials per variant and scenario in E9")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--seeds", default=None,
                   help="several seeds, e.g. 1,2,3: every experiment runs "
                        "once per seed and tables show mean (min-max)")
    p.add_argument("--out", default="results")
    args = p.parse_args()
    if args.backend == "auto":
        from forgetmerag import chroma_available
        args.backend = "chroma" if chroma_available() else "memory"

    only = {x.strip().lower() for x in args.only.split(",") if x.strip()}
    seeds = [int(x) for x in (args.seeds or str(args.seed)).split(",")
             if x.strip()]
    os.makedirs(args.out, exist_ok=True)

    runs = []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as workdir:
        generator = None
        if "e8" in only:
            from forgetmerag.llm import make_generator
            generator = make_generator(args.generator, args.llm_model)
            progress(f"E8 warm-up: loading {generator.name} (can take a "
                     "minute)")
            generator("warm-up", ["warm-up"])   # cold load not timed
        if only & {"e1", "e6"}:
            # Warm-up so the first strategy does not pay cold-start costs
            # (imports, Chroma initialisation, file cache).
            progress("warm-up")
            warm = argparse.Namespace(**vars(args))
            warm.docs, warm.users = 15, 5
            for mode in MODES:
                experiment_lifecycle(warm, mode, workdir, seeds[0] + 1)
        for seed in seeds:
            if len(seeds) > 1:
                progress(f"=== seed {seed} ({seeds.index(seed) + 1} of "
                         f"{len(seeds)}) ===")
            runs.append(run_once(args, only, seed, workdir, generator))

    # One seed: the tables as measured. Several: mean, with min and max in
    # extra columns (shown as "mean (min-max)" in summary.md).
    keys = {
        "summary": ["mode"], "reuse": ["mode"],
        "crash": ["mode", "crash_stage"],
        "shared": ["mode", "step", "check", "expected"],
        "proof": ["mode", "hidden_copies"], "isolation": [],
        "scale": ["mode", "users"], "llm": ["mode", "generator"],
        "ablation": ["variant", "disabled"],
        "copies": ["case", "strategy"],
        "coowners": ["strategy"],
    }
    combined = {}
    for name, key in keys.items():
        tables = [run[name] for run in runs]
        combined[name] = aggregate(tables, key) if len(runs) > 1 \
            else tables[0]
        if len(runs) > 1 and any(tables):
            write_csv(os.path.join(args.out, f"{name}_by_seed.csv"), [
                dict(row, seed=seed) for seed, table in zip(seeds, tables)
                for row in table])
    latency = [x for run in runs for x in run["latency"]]
    by_size = []
    for mode in MODES:
        for size in SIZES:
            for op in ("ingest", "retrieve", "delete", "verify"):
                vals = [x[3] for x in latency
                        if x[0] == mode and x[1] == op and x[2] == size]
                if vals:
                    by_size.append({"mode": mode, "size": size, "op": op,
                                    "n": len(vals), "mean_ms": mean(vals),
                                    "p95_ms": pct(vals, 95)})

    files = {"summary": "summary.csv", "reuse": "id_reuse.csv",
             "crash": "crash_recovery.csv", "isolation": "isolation.csv",
             "shared": "shared_document.csv", "scale": "scale_summary.csv",
             "llm": "llm_answers.csv", "ablation": "ablation.csv",
             "copies": "copies.csv", "coowners": "co_owners.csv",
             "proof": "proof_of_deletion.csv"}
    for name, filename in files.items():
        write_csv(os.path.join(args.out, filename), combined[name])
    write_csv(os.path.join(args.out, "latency_by_size.csv"), by_size)
    write_csv(os.path.join(args.out, "latency_raw.csv"), [
        {"mode": m, "op": o, "size": sz, "ms": v}
        for m, o, sz, v in latency])
    for name, filename in (("per_doc", "per_document.csv"),
                           ("proof_rows", "proof_per_document.csv"),
                           ("scale_raw", "scale_latency_raw.csv")):
        write_csv(os.path.join(args.out, filename), [
            dict(row, seed=seed) for seed, run in zip(seeds, runs)
            for row in run[name]])

    md = render_markdown(
        args, combined["summary"], by_size, combined["reuse"],
        combined["crash"],
        combined["isolation"][0] if combined["isolation"] else None,
        combined["shared"], combined["scale"], combined["proof"],
        combined["llm"], combined["ablation"], seeds, combined["copies"],
        combined["coowners"])
    name = "summary.md" if only >= set(ALL_EXPERIMENTS) else \
        f"summary_{'_'.join(sorted(only))}.md"
    with open(os.path.join(args.out, name), "w", encoding="utf-8") as f:
        f.write(md)
    print(md)


def fmt(v):
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.3f}" if v == v else "n/a"
    return str(v)


def table(rows, keys, labels=None):
    labels = labels or keys
    out = ["| " + " | ".join(labels) + " |",
           "|" + "---|" * len(keys)]
    for r in rows:
        cells = []
        for k in keys:
            v = r.get(k, "")
            lo, hi = r.get(f"{k}_min"), r.get(f"{k}_max")
            if lo is not None and hi is not None and lo != hi:
                cells.append(f"{fmt(v)} ({fmt(lo)}-{fmt(hi)})")
            else:
                cells.append(fmt(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def shared_table(shared):
    """One row per check, one column per strategy. 'ok' when the observed
    rate equals what a correct system should produce."""
    modes = [m for m in MODES if any(r["mode"] == m for r in shared)]
    keys = []
    for r in shared:
        if (r["step"], r["check"], r["expected"]) not in keys:
            keys.append((r["step"], r["check"], r["expected"]))
    lines = ["| step | check | should be | " + " | ".join(modes) + " |",
             "|" + "---|" * (3 + len(modes))]
    for step, check, expected in keys:
        cells = []
        for m in modes:
            r = next((x for x in shared if x["mode"] == m
                      and x["step"] == step and x["check"] == check), None)
            if r is None:
                cells.append("n/a")
            else:
                mark = "ok" if abs(r["observed"] - expected) < 1e-9 \
                    else "**FAIL**"
                cells.append(f"{r['observed']:.2f} {mark}")
        lines.append(f"| {step} | {check} | {expected} | "
                     + " | ".join(cells) + " |")
    return "\n".join(lines)


def render_markdown(args, summary, by_size, reuse, crash, isolation,
                    shared=(), scale=(), proof=(), llm_rows=(),
                    ablation=(), seeds=(42,), copies=(), coowners=()):
    s = {r["mode"]: r for r in summary}
    lines = [
        "# ForgetMeRAG evaluation results", "",
        f"Backend: **{args.backend}** | embedder: **{args.embedder}** | "
        + (f"seed {seeds[0]}" if len(seeds) == 1 else
           f"seeds {', '.join(map(str, seeds))}: values are the mean, with "
           "(min-max) across seeds where they differ"), "",
        "Synthetic documents with one planted secret each. Numbers are "
        "rates over deleted documents unless noted.", "",
    ]
    if summary:
        lines += [
            f"E1: {args.docs} documents, {args.users} users, "
            f"{int(args.docs * args.delete_fraction)} deletions per "
            "strategy.", "",
            "## Q1 - Can deleted information be recovered?", "",
            table(summary, ["mode", "pre_retrieval_rate",
                            "Q1_leak_unfiltered_retrieval",
                            "Q1_leak_reworded_retrieval",
                            "Q1_leak_owner_retrieval",
                            "Q1_leak_generated_answer"],
                  ["strategy", "retrievable before",
                   "leak: raw vector search",
                   "leak: raw search, reworded",
                   "leak: owner's filtered search",
                   "leak: generated answer"]), "",
            "## Q2 - How completely are tracked representations removed?",
            "",
            table(summary, ["mode", "Q2_fully_deleted_rate",
                            "Q2_residual_vectors_total",
                            "Q2_residual_sql_rows_total",
                            "Q2_residual_cached_answers_total",
                            "Q2_orphan_vectors_in_store"],
                  ["strategy", "fully deleted", "residual vectors",
                   "residual SQL rows", "residual cached answers",
                   "orphan vectors"]), "",
            "## Q3 - What overhead does ForgetMeRAG add? (small run)", "",
            table(summary, ["mode", "Q3_ingest_ms_mean",
                            "Q3_retrieve_ms_mean", "Q3_delete_ms_mean",
                            "Q3_delete_ms_p95", "Q3_verify_ms_mean",
                            "Q3_db_bytes", "Q3_lineage_bytes",
                            "Q3_kept_docs_still_retrievable"],
                  ["strategy", "ingest ms", "retrieve ms", "delete ms",
                   "delete p95 ms", "verify ms", "DB bytes",
                   "lineage bytes", "kept docs retrievable"]), "",
        ]
        if "naive" in s and "forgetmerag" in s:
            base = s["naive"]["Q3_ingest_ms_mean"]
            ours = s["forgetmerag"]["Q3_ingest_ms_mean"]
            lines += [f"Ingest overhead vs naive: "
                      f"{(ours - base) / base * 100:+.1f}%. See the scale "
                      "experiment below for the latency numbers to report.",
                      ""]
        lines += ["### Latency by document size", "",
                  table(by_size, ["mode", "size", "op", "n", "mean_ms",
                                  "p95_ms"]), ""]
    if scale:
        lines += [
            "## Q3 at scale - prime n users x 3 docs, then time inserts and "
            "deletions", "",
            f"After priming, {args.new_docs} new documents are inserted and "
            f"{args.deletes} documents are deleted one at a time. "
            "ForgetMeRAG 'delete' = write-ahead log + embedding removal + "
            "SQL; 'verify' is the separate post-deletion check. Baselines do "
            "not verify.", "",
            table(scale, ["mode", "users", "primed_docs", "primed_vectors",
                          "insert_p50_ms", "insert_p95_ms", "insert_p99_ms"],
                  ["strategy", "users", "primed docs", "vectors",
                   "insert p50 ms", "insert p95 ms", "insert p99 ms"]), "",
            table(scale, ["mode", "users", "delete_p50_ms", "delete_p95_ms",
                          "delete_p99_ms", "delete_max_ms", "verify_p50_ms",
                          "verify_p99_ms"],
                  ["strategy", "users", "delete p50 ms", "delete p95 ms",
                   "delete p99 ms", "delete max ms", "verify p50 ms",
                   "verify p99 ms"]), "",
            table(scale, ["mode", "users",
                          "deleted_docs_with_leftover_vectors",
                          "secrets_still_retrievable_of_50",
                          "lineage_bytes_per_doc", "db_bytes"],
                  ["strategy", "users", "deleted docs with leftover vectors",
                   "secrets retrievable (of 50 probed)",
                   "lineage bytes / doc", "DB bytes"]), "",
        ]
    if proof:
        lines += [
            "## E7 - Proof of deletion: gone from the chunks, or only from "
            "the metadata?", "",
            "Every strategy is audited with the same content-based "
            "certificate. It fingerprints each document before deletion and "
            "afterwards searches every SQLite table, every vector's text, the "
            "embedding space (near-duplicates) and retrieval results "
            "(**application level**), and the raw bytes of the database "
            "files (**physical level**) for content unique to that document, "
            "ignoring all labels. In the 'hidden copies' run, every deleted "
            "document also had copies of its secret chunk planted under "
            "another live document's id (a text copy, an embedding-only "
            "copy, a stray SQL chunk row).", "",
            table(proof, ["mode", "hidden_copies", "deleted_docs",
                          "metadata_says_deleted",
                          "content_certified_deleted",
                          "physically_clean_on_disk", "secret_retrievable",
                          "found_and_repaired"],
                  ["strategy", "hidden copies", "deleted docs",
                   "metadata check says deleted",
                   "content proof: deleted (application)",
                   "physically clean on disk", "secret still retrievable",
                   "hidden copies found + removed"]), "",
            table(proof, ["mode", "hidden_copies", "residue_sql_rows",
                          "residue_vectors_text",
                          "residue_vectors_embedding",
                          "residue_retrieval_hits", "residue_disk_tokens",
                          "residue_disk_files",
                          "survivors_still_retrievable", "certify_ms_p50"],
                  ["strategy", "hidden copies", "SQL rows", "vectors (text)",
                   "vectors (embedding)", "retrieval-attack hits",
                   "unique tokens on disk", "files with leftovers",
                   "survivors retrievable", "certify p50 ms"]), "",
        ]
        scrubbed = [r for r in proof
                    if r.get("physically_clean_after_scrub") is not None]
        if scrubbed:
            lines += [
                "### Batch physical scrub of Chroma's files (ForgetMeRAG)",
                "",
                "After all deletions, one `physical_scrub()` removes deleted "
                "records' earlier operations from Chroma's operation log "
                "(keeping the delete itself) and VACUUMs chroma.sqlite3. "
                "Then every deleted document is certified again.", "",
                table(scrubbed, ["mode", "hidden_copies",
                                 "physically_clean_on_disk",
                                 "physically_clean_after_scrub",
                                 "chroma_healthy_after_scrub",
                                 "survivors_still_retrievable", "scrub_ms",
                                 "scrub_note"],
                      ["strategy", "hidden copies",
                       "clean on disk right after delete",
                       "clean on disk after scrub", "Chroma healthy after",
                       "survivors retrievable", "scrub ms (whole batch)",
                       "note"]), "",
            ]
    if ablation:
        lines += [
            "## E9 - Ablation: which feature prevents which failure?", "",
            "ForgetMeRAG with one feature switched off at a time. Each "
            "column is a scenario designed to need a feature; values are "
            f"failure rates over {args.ablation_trials} trials (lower is "
            "better).", "",
            table(ablation, ["variant"] + [k for k, _ in
                                          ABLATION_SCENARIOS],
                  ["variant"] + [label for _, label in
                                 ABLATION_SCENARIOS]), "",
        ]
    if copies:
        lines += [
            "## E10 - The same content in more than one document", "",
            "Alice deletes her document while a copy exists: her own "
            "duplicate under another name, her own near-duplicate, or the "
            "secret quoted in Bob's document. 'Alice still gets secret' "
            "should be 0 only when the copy is hers and she chose to delete "
            "her copies; Bob's copy is his and must be kept.", "",
            table(copies, ["case", "strategy", "alice_still_gets_secret",
                           "copy_reported", "other_owners_copy_kept"],
                  ["case", "strategy", "Alice still gets the secret",
                   "copy reported", "Bob's copy kept"]), "",
        ]
    if coowners:
        lines += [
            "## E11 - Shared ownership: one owner or all owners?", "",
            "A document has two owners (A uploaded it, B is a co-owner) and "
            "a viewer C; everyone has a cached answer. A asks for deletion, "
            "then B does. 'Gets secret' means the chatbot still answers "
            "with it, including from its cache.", "",
            table(coowners, ["strategy", "after_a_doc_kept",
                             "after_a_a_gets_secret",
                             "after_a_b_gets_secret",
                             "after_a_c_gets_secret",
                             "after_both_doc_kept",
                             "after_both_anyone_gets_secret",
                             "after_both_raw_vector_store",
                             "after_both_verified",
                             "first_request_ms_p50"],
                  ["strategy", "A asked: doc kept", "A asked: A gets secret",
                   "A asked: B gets secret", "A asked: C gets secret",
                   "both asked: doc kept", "both asked: anyone gets secret",
                   "both asked: raw vector store", "both asked: verified",
                   "A's request p50 ms"]), "",
        ]
    if llm_rows:
        lines += [
            "## E8 - Q1 with a real LLM: do deleted facts appear in "
            "generated answers?", "",
            "Each owner asks the LLM for their document's secret. Half the "
            "documents are deleted, then the owner asks again: the same "
            "question (can be served from the answer cache) and a reworded "
            "question (fresh retrieval + LLM call).", "",
            table(llm_rows, ["mode", "generator", "documents", "deleted",
                             "llm_answers_secret_before",
                             "leak_same_question_after",
                             "leak_reworded_question_after",
                             "kept_docs_still_answered", "llm_call_ms_p50"],
                  ["strategy", "LLM", "docs", "deleted",
                   "LLM gives secret before", "leak: same question after",
                   "leak: reworded question after",
                   "kept docs still answered", "LLM call p50 ms"]), "",
        ]
    if shared:
        lines += [
            "## E5 - Shared document: what each collaborator's RAG returns",
            "",
            "Document owned by A, shared with B (editor) and C (viewer); D "
            "is an outsider. Values are rates over trials.", "",
            shared_table(shared), "",
        ]
    if reuse:
        lines += ["## E2 - Document-id reuse after deletion", "",
                  table(reuse, ["mode", "trials", "id_reused",
                                "leaked_to_new_user"]), ""]
    if crash:
        lines += ["## E3 - Crash in the middle of a deletion", "",
                  table(crash, ["mode", "crash_stage", "trials",
                                "inconsistent_after_crash",
                                "retrievable_during_crash",
                                "listed_active_but_broken",
                                "recovered_and_verified"]), ""]
    if isolation:
        lines += ["## E4 - Retrieval isolation between users", "",
                  table([isolation], ["trials",
                                      "leak_rate_permission_filtered",
                                      "leak_rate_unfiltered_prototype"]), ""]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
