"""ForgetMeRAG evaluation: answers Q1-Q3 from the proposal.

Compares three deletion strategies on identical synthetic workloads:
  naive        regular deletion (SQLite rows only)
  metadata     SQLite rows + vector delete by metadata filter
  forgetmerag  lineage + write-ahead log + cache invalidation + verification

Experiments
  E1 Upload -> Index -> Query -> Delete -> Verify -> Query again
     (Q1 leakage, Q2 residual traces, Q3 overhead), across document sizes
  E2 Document-id reuse: does a deleted document leak to the next uploader?
  E3 Crash injection mid-deletion: consistency and recovery
  E4 Retrieval isolation: can other users retrieve a private document?

Usage
  python experiments/run_evaluation.py                 # defaults
  python experiments/run_evaluation.py --backend chroma --docs 90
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
ALL_EXPERIMENTS = ("e1", "e2", "e3", "e4", "e5", "e6", "e7")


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


def new_system(args, mode, workdir):
    _run_counter[0] += 1
    name = f"eval_{mode}_{_run_counter[0]}"
    # In-process Chroma (no files): avoids Windows file locks on cleanup
    collection = make_collection(args.backend, name=name, reset=True)
    db_path = os.path.join(workdir, f"{name}.db")
    return ForgetMeRAG(db_path=db_path, collection=collection, mode=mode,
                       embedder=make_embedder(args.embedder),
                       chunk_size=args.chunk_size), db_path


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
        owner_hits = rag.search(d["owner"], d["question"], k=5)
        row["leak_unfiltered_retrieval"] = contains(unfiltered, d["secret"])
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
        progress_line(f"  {mode}: asked about document {i + 1}/"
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


def progress_line(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", file=sys.stderr,
          flush=True)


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


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--backend", default="auto",
                   choices=["auto", "chroma", "memory"])
    p.add_argument("--embedder", default="hashing",
                   choices=["hashing", "st"])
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
    p.add_argument("--only", default="e1,e2,e3,e4,e5,e6,e7",
                   help="experiments to run, e.g. --only e7 or --only e6,e7;"
                        " e8 (real LLM) runs only when asked for")
    p.add_argument("--generator", default="ollama",
                   choices=["ollama", "anthropic", "openai"],
                   help="LLM used by E8")
    p.add_argument("--llm-model", default=None,
                   help="model name for E8, e.g. llama3.2 or qwen2.5:3b")
    p.add_argument("--llm-docs", type=int, default=12,
                   help="documents in E8")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="results")
    args = p.parse_args()
    if args.backend == "auto":
        from forgetmerag import chroma_available
        args.backend = "chroma" if chroma_available() else "memory"

    only = {x.strip().lower() for x in args.only.split(",") if x.strip()}
    os.makedirs(args.out, exist_ok=True)
    per_doc, latency, summary, reuse, crash = [], [], [], [], []
    shared, scale, scale_raw = [], [], []
    proof_rows, proof = [], []
    isolation = None
    llm_rows = []

    def progress(message):
        print(f"[{time.strftime('%H:%M:%S')}] {message}", file=sys.stderr,
              flush=True)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as workdir:
        if only & {"e1", "e6"}:
            # Warm-up so the first strategy does not pay cold-start costs
            # (imports, Chroma initialisation, file cache).
            progress("warm-up")
            warm = argparse.Namespace(**vars(args))
            warm.docs, warm.users = 15, 5
            for mode in MODES:
                experiment_lifecycle(warm, mode, workdir, args.seed + 1)
        for mode in MODES:
            if "e1" in only:
                progress(f"E1 lifecycle: {mode}")
                rows, lat, storage, orphans = experiment_lifecycle(
                    args, mode, workdir, args.seed)
                per_doc += rows
                latency += lat
                summary.append(summarize_lifecycle(mode, rows, lat, storage,
                                                   orphans))
            if "e2" in only:
                progress(f"E2 id reuse: {mode}")
                reuse.append(experiment_id_reuse(args, mode, workdir,
                                                 args.seed))
            if "e3" in only:
                progress(f"E3 crash injection: {mode}")
                crash += experiment_crash(args, mode, workdir, args.seed)
            if "e5" in only:
                progress(f"E5 shared document: {mode}")
                shared += experiment_shared(args, mode, workdir, args.seed)
            if "e7" in only:
                for planted in (0, 1):
                    progress(f"E7 proof of deletion: {mode}, hidden copies="
                             f"{'yes' if planted else 'no'}")
                    sub, kept_ok = experiment_proof(args, mode, workdir,
                                                    args.seed, planted)
                    proof_rows += sub
                    proof.append(summarize_proof(mode, planted, sub,
                                                 kept_ok))
        if "e8" in only:
            from forgetmerag.llm import make_generator
            generator = make_generator(args.generator, args.llm_model)
            progress(f"E8 warm-up: loading {generator.name} (can take a "
                     "minute)")
            generator("warm-up", ["warm-up"])   # cold load not timed
            for mode in MODES:
                progress(f"E8 real LLM ({generator.name}): {mode}")
                llm_rows.append(experiment_llm(args, mode, workdir,
                                               args.seed, generator))
        if "e4" in only:
            progress("E4 isolation")
            isolation = experiment_isolation(args, workdir, args.seed)
        if "e6" in only:
            for n_users in [int(x) for x in args.scale_users.split(",")
                            if x]:
                for mode in MODES:
                    progress(f"E6 scale: {mode}, priming {n_users} users x "
                             f"{args.docs_per_user} docs")
                    row, raw = experiment_scale(args, mode, n_users,
                                                workdir, args.seed)
                    scale.append(row)
                    scale_raw += raw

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

    write_csv(os.path.join(args.out, "per_document.csv"), per_doc)
    write_csv(os.path.join(args.out, "summary.csv"), summary)
    write_csv(os.path.join(args.out, "latency_by_size.csv"), by_size)
    write_csv(os.path.join(args.out, "latency_raw.csv"), [
        {"mode": m, "op": o, "size": s, "ms": v} for m, o, s, v in latency])
    write_csv(os.path.join(args.out, "id_reuse.csv"), reuse)
    write_csv(os.path.join(args.out, "crash_recovery.csv"), crash)
    write_csv(os.path.join(args.out, "isolation.csv"),
              [isolation] if isolation else [])
    write_csv(os.path.join(args.out, "shared_document.csv"), shared)
    write_csv(os.path.join(args.out, "scale_summary.csv"), scale)
    write_csv(os.path.join(args.out, "llm_answers.csv"), llm_rows)
    write_csv(os.path.join(args.out, "proof_of_deletion.csv"), proof)
    write_csv(os.path.join(args.out, "proof_per_document.csv"), proof_rows)
    write_csv(os.path.join(args.out, "scale_latency_raw.csv"), scale_raw)

    md = render_markdown(args, summary, by_size, reuse, crash, isolation,
                         shared, scale, proof, llm_rows)
    name = "summary.md" if only >= set(ALL_EXPERIMENTS) else \
        f"summary_{'_'.join(sorted(only))}.md"
    with open(os.path.join(args.out, name), "w", encoding="utf-8") as f:
        f.write(md)
    print(md)


def fmt(v):
    if isinstance(v, float):
        return f"{v:.3f}" if v == v else "n/a"
    return str(v)


def table(rows, keys, labels=None):
    labels = labels or keys
    out = ["| " + " | ".join(labels) + " |",
           "|" + "---|" * len(keys)]
    for r in rows:
        out.append("| " + " | ".join(fmt(r.get(k, "")) for k in keys) + " |")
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
                    shared=(), scale=(), proof=(), llm_rows=()):
    s = {r["mode"]: r for r in summary}
    lines = [
        "# ForgetMeRAG evaluation results", "",
        f"Backend: **{args.backend}** | embedder: **{args.embedder}** | "
        f"seed {args.seed}", "",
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
                            "Q1_leak_owner_retrieval",
                            "Q1_leak_generated_answer"],
                  ["strategy", "retrievable before",
                   "leak: raw vector search",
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
