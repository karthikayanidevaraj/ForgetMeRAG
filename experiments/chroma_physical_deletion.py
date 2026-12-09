"""Where does ChromaDB keep a deleted document on disk, and what removes it?

Runs entirely in a temporary folder (nothing in the project is touched):

1. Create a persistent Chroma collection, add filler records plus one record
   containing a unique secret, then delete the secret record through
   Chroma's API and confirm Chroma no longer returns it.
2. Scan every file in Chroma's folder for the secret's bytes, and every
   table of chroma.sqlite3 for rows that still contain it.
3. On copies of chroma.sqlite3, try cleanup steps cumulatively and report
   whether the secret's bytes are still in the file after each:
     a. checkpoint the write-ahead log
     b. FTS5 'optimize' (rebuilds full-text-search index segments)
     c. purge rows of Chroma's operation log (embeddings_queue) that
        contain the secret
     d. VACUUM (rewrites the file, dropping free pages)

Usage:  python experiments/chroma_physical_deletion.py
Writes: results/chroma_physical_deletion.md
"""

import os
import random
import shutil
import sqlite3
import sys
import tempfile

SECRET = "ZQXVORTEX7731"
OUT = os.path.join("results", "chroma_physical_deletion.md")


def files_with_secret(folder):
    found = {}
    for root, _, names in os.walk(folder):
        for name in names:
            path = os.path.join(root, name)
            try:
                with open(path, "rb") as f:
                    count = f.read().count(SECRET.encode())
            except OSError:
                continue
            if count:
                found[os.path.relpath(path, folder)] = count
    return found


def bytes_in(path):
    total = 0
    for suffix in ("", "-wal", "-journal"):
        if os.path.exists(path + suffix):
            with open(path + suffix, "rb") as f:
                total += f.read().count(SECRET.encode())
    return total


def tables_with_secret(conn):
    hits = {}
    names = [r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type IN ('table')")]
    for name in names:
        try:
            rows = conn.execute(f'SELECT * FROM "{name}"').fetchall()
        except sqlite3.Error:
            continue
        count = 0
        for row in rows:
            for value in row:
                if isinstance(value, str) and SECRET in value:
                    count += 1
                    break
                if isinstance(value, (bytes, memoryview)) and \
                        SECRET.encode() in bytes(value):
                    count += 1
                    break
        if count:
            hits[name] = count
    return hits


def copy_db(src_dir, dst_dir):
    os.makedirs(dst_dir, exist_ok=True)
    for suffix in ("", "-wal", "-shm"):
        src = os.path.join(src_dir, "chroma.sqlite3" + suffix)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(dst_dir, "chroma.sqlite3" + suffix))
    return os.path.join(dst_dir, "chroma.sqlite3")


def main():
    import chromadb

    lines = ["# Physical deletion in ChromaDB", "",
             f"chromadb {chromadb.__version__} | SQLite "
             f"{sqlite3.sqlite_version} | Python {sys.version.split()[0]} | "
             f"{sys.platform}", ""]
    work = tempfile.mkdtemp(prefix="fmr_chroma_")
    chroma_dir = os.path.join(work, "chroma")
    try:
        rng = random.Random(0)

        def emb():
            return [rng.random() for _ in range(32)]

        client = chromadb.PersistentClient(path=chroma_dir)
        col = client.get_or_create_collection(
            "probe", embedding_function=None,
            metadata={"hnsw:space": "cosine"})
        col.add(ids=[f"filler{i}" for i in range(200)],
                embeddings=[emb() for _ in range(200)],
                documents=[f"Routine filler record number {i}."
                           for i in range(200)],
                metadatas=[{"document_id": i} for i in range(200)])
        col.add(ids=["secret"], embeddings=[emb()],
                documents=[f"The confidential access code is {SECRET}."],
                metadatas=[{"document_id": 999, "note": SECRET}])
        before = files_with_secret(chroma_dir)
        col.delete(ids=["secret"])
        gone_from_api = (col.get(ids=["secret"])["ids"] == []
                         and col.get(where={"document_id": 999})["ids"] == [])
        after = files_with_secret(chroma_dir)

        lines += [
            "## 1. Delete through Chroma's API", "",
            f"- Chroma API no longer returns the record: **{gone_from_api}**",
            f"- Files containing the secret before delete: {before or 'none'}",
            f"- Files containing the secret **after** delete: "
            f"**{after or 'none'}**", "",
        ]

        snapshot = os.path.join(work, "snapshot")
        db = copy_db(chroma_dir, snapshot)
        conn = sqlite3.connect(db)
        journal = conn.execute("PRAGMA journal_mode").fetchone()[0]
        freelist = conn.execute("PRAGMA freelist_count").fetchone()[0]
        rows = tables_with_secret(conn)
        queue = None
        try:
            queue = conn.execute(
                "SELECT COUNT(*) FROM embeddings_queue").fetchone()[0]
        except sqlite3.Error:
            pass
        conn.close()
        lines += [
            "## 2. Where it is inside chroma.sqlite3", "",
            f"- journal mode: {journal}; free pages: {freelist}; rows in "
            f"embeddings_queue (operation log): {queue}",
            f"- Tables with rows that still contain the secret: "
            f"**{rows or 'none'}**",
            "- If the file contains the secret but no table row does, the "
            "bytes are in free pages or index segments that were marked "
            "deleted but not overwritten.", "",
        ]

        trial = copy_db(chroma_dir, os.path.join(work, "trial"))
        steps = []
        conn = sqlite3.connect(trial)
        steps.append(("start (copy of the file after delete)",
                      bytes_in(trial)))
        try:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        except sqlite3.Error:
            pass
        steps.append(("a. checkpoint write-ahead log", bytes_in(trial)))
        fts = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' "
            "AND sql LIKE '%fts5%'")]
        for name in fts:
            try:
                conn.execute(f'INSERT INTO "{name}"("{name}") '
                             "VALUES('optimize')")
                conn.commit()
            except sqlite3.Error as error:
                lines.append(f"- FTS optimize on {name} failed: {error}")
        steps.append((f"b. FTS5 optimize ({', '.join(fts) or 'no FTS'})",
                      bytes_in(trial)))
        purged = 0
        try:
            cols = [r[1] for r in conn.execute(
                "PRAGMA table_info(embeddings_queue)")]
            for row in conn.execute(
                    "SELECT rowid, * FROM embeddings_queue").fetchall():
                if any(SECRET.encode() in (v.encode() if isinstance(v, str)
                                           else bytes(v))
                       for v in row[1:]
                       if isinstance(v, (str, bytes, memoryview))):
                    conn.execute(
                        "DELETE FROM embeddings_queue WHERE rowid = ?",
                        (row[0],))
                    purged += 1
            conn.commit()
            lines.append(f"- embeddings_queue columns: {cols}")
        except sqlite3.Error as error:
            lines.append(f"- embeddings_queue purge failed: {error}")
        steps.append((f"c. purge {purged} operation-log rows containing the "
                      "secret", bytes_in(trial)))
        try:
            conn.execute("VACUUM")
        except sqlite3.Error as error:
            lines.append(f"- VACUUM failed: {error}")
        steps.append(("d. VACUUM", bytes_in(trial)))
        conn.close()

        lines += ["", "## 3. Which cleanup removes the bytes?", "",
                  "Applied cumulatively to a copy of chroma.sqlite3.", "",
                  "| step | occurrences of the secret in the file |",
                  "|---|---|"]
        lines += [f"| {name} | {count} |" for name, count in steps]
        lines += ["", "Note: step c edits Chroma's internal operation log. "
                  "It is shown here to locate the data; doing it on a live "
                  "database needs care (only for operations Chroma has "
                  "already applied).", ""]
    finally:
        try:
            del client
        except Exception:
            pass
        shutil.rmtree(work, ignore_errors=True)

    os.makedirs("results", exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()
