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
    return int(any(secret in h["text"] for h in hits))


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
        return None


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
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="results")
    args = p.parse_args()
    if args.backend == "auto":
        from forgetmerag import chroma_available
        args.backend = "chroma" if chroma_available() else "memory"

    os.makedirs(args.out, exist_ok=True)
    per_doc, latency, summary, reuse, crash = [], [], [], [], []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as workdir:
        for mode in MODES:
            rows, lat, storage, orphans = experiment_lifecycle(
                args, mode, workdir, args.seed)
            per_doc += rows
            latency += lat
            deleted = [r for r in rows if r["deleted"]]
            kept = [r for r in rows if not r["deleted"]]
            ms = {op: [x[3] for x in lat if x[1] == op]
                  for op in ("ingest", "retrieve", "delete", "verify")}
            summary.append({
                "mode": mode,
                "deleted_docs": len(deleted),
                "pre_retrieval_rate": mean(
                    [r["retrieved_before"] for r in rows]),
                "Q1_leak_unfiltered_retrieval": mean(
                    [r["leak_unfiltered_retrieval"] for r in deleted]),
                "Q1_leak_owner_retrieval": mean(
                    [r["leak_owner_retrieval"] for r in deleted]),
                "Q1_leak_generated_answer": mean(
                    [r["leak_owner_answer"] for r in deleted]),
                "Q2_fully_deleted_rate": mean(
                    [r["fully_deleted"] for r in deleted]),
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
                "Q3_verify_ms_mean": mean(ms["verify"]),
                "Q3_db_bytes": storage["db_bytes"],
                "Q3_lineage_bytes": storage["lineage_bytes"],
                "Q3_lineage_rows": storage["lineage_rows"],
            })
            reuse.append(experiment_id_reuse(args, mode, workdir, args.seed))
            crash += experiment_crash(args, mode, workdir, args.seed)
        isolation = experiment_isolation(args, workdir, args.seed)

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
    write_csv(os.path.join(args.out, "isolation.csv"), [isolation])

    md = render_markdown(args, summary, by_size, reuse, crash, isolation)
    with open(os.path.join(args.out, "summary.md"), "w",
              encoding="utf-8") as f:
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


def render_markdown(args, summary, by_size, reuse, crash, isolation):
    s = {r["mode"]: r for r in summary}
    lines = [
        "# ForgetMeRAG evaluation results", "",
        f"Backend: **{args.backend}** | embedder: **{args.embedder}** | "
        f"{args.docs} documents, {args.users} users, "
        f"{int(args.docs * args.delete_fraction)} deletions per strategy | "
        f"seed {args.seed}", "",
        "Synthetic documents with one planted secret each. Numbers are "
        "rates over deleted documents unless noted.", "",
        "## Q1 - Can deleted information be recovered?", "",
        table(summary, ["mode", "pre_retrieval_rate",
                        "Q1_leak_unfiltered_retrieval",
                        "Q1_leak_owner_retrieval",
                        "Q1_leak_generated_answer"],
              ["strategy", "retrievable before", "leak: raw vector search",
               "leak: owner's filtered search", "leak: generated answer"]),
        "",
        "## Q2 - How completely are tracked representations removed?", "",
        table(summary, ["mode", "Q2_fully_deleted_rate",
                        "Q2_residual_vectors_total",
                        "Q2_residual_sql_rows_total",
                        "Q2_residual_cached_answers_total",
                        "Q2_orphan_vectors_in_store"],
              ["strategy", "fully deleted", "residual vectors",
               "residual SQL rows", "residual cached answers",
               "orphan vectors"]),
        "",
        "## Q3 - What overhead does ForgetMeRAG add?", "",
        table(summary, ["mode", "Q3_ingest_ms_mean", "Q3_retrieve_ms_mean",
                        "Q3_delete_ms_mean", "Q3_delete_ms_p95",
                        "Q3_verify_ms_mean", "Q3_db_bytes", "Q3_lineage_bytes",
                        "Q3_kept_docs_still_retrievable"],
              ["strategy", "ingest ms", "retrieve ms", "delete ms",
               "delete p95 ms", "verify ms", "DB bytes", "lineage bytes",
               "kept docs retrievable"]),
        "",
    ]
    if "naive" in s and "forgetmerag" in s:
        base = s["naive"]["Q3_ingest_ms_mean"]
        ours = s["forgetmerag"]["Q3_ingest_ms_mean"]
        lines += [f"Ingest overhead vs naive: "
                  f"{(ours - base) / base * 100:+.1f}%. ForgetMeRAG's delete "
                  "time covers log + vectors + SQL; 'verify ms' is the "
                  "separate cost of storage counts and retrieval probes. "
                  "The baselines do no verification.", ""]
    lines += [
        "### Latency by document size", "",
        table(by_size, ["mode", "size", "op", "n", "mean_ms", "p95_ms"]), "",
        "## E2 - Document-id reuse after deletion", "",
        table(reuse, ["mode", "trials", "id_reused", "leaked_to_new_user"]),
        "",
        "## E3 - Crash in the middle of a deletion", "",
        table(crash, ["mode", "crash_stage", "trials",
                      "inconsistent_after_crash",
                      "retrievable_during_crash",
                      "listed_active_but_broken",
                      "recovered_and_verified"]), "",
        "## E4 - Retrieval isolation between users", "",
        table([isolation], ["trials", "leak_rate_permission_filtered",
                            "leak_rate_unfiltered_prototype"]), "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
