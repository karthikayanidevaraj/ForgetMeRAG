"""Physical scrub for ChromaDB's on-disk files.

Finding (experiments/chroma_physical_deletion.py, chromadb 1.5.9): deleting a
record through Chroma's API is logical. The record's text stays in
chroma.sqlite3:
  - as a live row in Chroma's operation log (embeddings_queue), which keeps
    the original ADD/UPSERT after the record is deleted, and
  - in freed database pages that are not overwritten.
Only removing those log rows *and* rewriting the file (VACUUM) removed it.

scrub_chroma() does that safely, as a batch job:
  - only rows of this collection's topic,
  - only for ids that the collection no longer contains,
  - only operations *before* the id's final one, and only when that final
    operation carries no vector (i.e. it is the delete). The delete itself
    is kept, so replaying the log still ends with the record deleted,
  - with secure_delete on, then VACUUM,
  - and a health check that Chroma still answers afterwards.

This touches Chroma internals. It checks the schema first and skips (with a
reason) if the layout is not the one it was written for.
"""

import os
import sqlite3
import time
from collections import defaultdict

REQUIRED_COLUMNS = {"seq_id", "topic", "id", "vector"}


def scrub_chroma(collection, chroma_dir, vacuum=True):
    started = time.perf_counter()
    db = os.path.join(chroma_dir, "chroma.sqlite3")
    if not os.path.exists(db):
        return {"skipped": f"no chroma.sqlite3 in {chroma_dir}"}
    size_before = os.path.getsize(db)
    conn = sqlite3.connect(db, timeout=30, isolation_level=None)
    try:
        columns = {r[1] for r in conn.execute(
            "PRAGMA table_info(embeddings_queue)")}
        if not REQUIRED_COLUMNS <= columns:
            return {"skipped": "unrecognised Chroma schema: "
                               f"embeddings_queue columns {sorted(columns)}"}
        topic_like = f"%{collection.id}%"
        rows = conn.execute(
            "SELECT rowid, id, seq_id, vector IS NULL FROM embeddings_queue "
            "WHERE topic LIKE ?", (topic_like,)).fetchall()
        if not rows:
            topics = [r[0] for r in conn.execute(
                "SELECT DISTINCT topic FROM embeddings_queue LIMIT 5")]
            return {"skipped": "no operation-log rows matched this "
                               f"collection's id; topics seen: {topics}"}
        by_id = defaultdict(list)
        for rowid, rid, seq, no_vector in rows:
            by_id[rid].append((seq, rowid, no_vector))

        present = set()
        ids = list(by_id)
        for i in range(0, len(ids), 500):
            present |= set(collection.get(ids=ids[i:i + 500])["ids"])

        to_remove, scrubbed, skipped_ids = [], 0, 0
        for rid, ops in by_id.items():
            if rid in present or len(ops) < 2:
                continue
            ops.sort()
            final_seq, _, final_is_delete = ops[-1]
            if not final_is_delete:
                skipped_ids += 1        # not clearly deleted: leave alone
                continue
            to_remove += [rowid for seq, rowid, _ in ops[:-1]]
            scrubbed += 1

        conn.execute("PRAGMA secure_delete = ON")
        conn.execute("BEGIN IMMEDIATE")
        conn.executemany("DELETE FROM embeddings_queue WHERE rowid = ?",
                         [(r,) for r in to_remove])
        conn.execute("COMMIT")
        vacuum_error = None
        if vacuum:
            try:
                conn.execute("VACUUM")
            except sqlite3.Error as error:
                vacuum_error = str(error)
    finally:
        conn.close()

    healthy = True
    try:
        collection.count()
        if present:
            collection.get(ids=[next(iter(present))])
    except Exception:
        healthy = False

    return {
        "log_rows_removed": len(to_remove),
        "deleted_ids_scrubbed": scrubbed,
        "ids_left_alone": skipped_ids,
        "vacuum": vacuum and vacuum_error is None,
        "vacuum_error": vacuum_error,
        "chroma_healthy_after": healthy,
        "bytes_before": size_before,
        "bytes_after": os.path.getsize(db),
        "scrub_ms": (time.perf_counter() - started) * 1000,
    }
