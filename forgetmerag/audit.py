"""Content-based deletion certificate.

Metadata-based verification asks "are there rows or vectors *labelled*
document_id = X?". That passes even if a chunk was copied, mislabelled, or
kept as an embedding with no text. This module proves deletion from the
*content itself*, without trusting any label:

1. capture(): before deletion, fingerprint the document in memory: chunk
   texts, sentences, word 6-gram shingles, unique tokens, chunk embeddings.
2. certify(): after deletion, search for those fingerprints
   a. in every text value of every SQLite table,
   b. in the text of every vector in the vector store,
   c. as near-duplicate embeddings (catches vectors stored without text),
   d. through retrieval attacks (each chunk and sentence used as a query),
   e. as raw bytes in the database files on disk.

Content that the deleted document shares with a document that still exists
(boilerplate, a quoted paragraph) is legitimately kept. So only content
*unique* to the deleted document counts as residue, and shared content is
reported separately.

The certificate reports two levels: verified_application (a-d: nothing the
application can read or retrieve) and verified_physical (e: no bytes left in
files on disk). The second can fail because of storage engines we do not
control, e.g. a vector database's own files.

The fingerprint lives only in memory for the duration of the deletion. The
certificate stores counts, never content.
"""

import os
import re
from dataclasses import dataclass, field

from .embeddings import tokenize

SHINGLE = 6
NEAR_DUPLICATE = 0.98          # cosine similarity
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def shingles(text, n=SHINGLE):
    tokens = tokenize(text or "")
    if len(tokens) < n:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


@dataclass
class Fingerprint:
    document_id: int
    chunk_texts: list
    sentences: list
    shingles: set
    tokens: set
    embeddings: list = field(repr=False)


def capture(rag, document_id):
    """Fingerprint a document's current chunks (call before deleting)."""
    content_row = rag.conn.execute(
        "SELECT content FROM documents WHERE document_id = ?",
        (document_id,)).fetchone()
    chunk_texts = [r[0] for r in rag.conn.execute(
        "SELECT content FROM chunks WHERE document_id = ?",
        (document_id,)).fetchall()]
    full = " ".join(chunk_texts + ([content_row[0]] if content_row else []))
    sentences = sorted({s.strip() for s in SENTENCE_RE.split(full)
                        if s.strip()})
    sh = set()
    for text in chunk_texts + sentences:
        sh |= shingles(text)
    return Fingerprint(
        document_id=document_id,
        chunk_texts=chunk_texts,
        sentences=sentences,
        shingles=sh,
        tokens=set(tokenize(full)),
        embeddings=rag.embedder(chunk_texts) if chunk_texts else [],
    )


def _live_content(rag, exclude):
    rows = rag.conn.execute(
        "SELECT document_id, content FROM documents "
        "WHERE status = 'active' AND document_id != ?",
        (exclude,)).fetchall()
    sh, tokens = set(), set()
    for _, content in rows:
        sh |= shingles(content)
        for sentence in SENTENCE_RE.split(content):
            sh |= shingles(sentence)
        tokens |= set(tokenize(content))
    return sh, tokens


def _identifiers(tokens):
    """Tokens that look like codes or ids (letters and digits)."""
    return {t for t in tokens if len(t) >= 6
            and any(c.isdigit() for c in t) and any(c.isalpha() for c in t)}


def find_copies(rag, fp, min_overlap=0.5):
    """Other live documents that contain this document's content.

    kind = "duplicate"       (>= 90% of its text, e.g. 'paper (1).pdf')
           "near-duplicate"  (>= min_overlap, e.g. one sentence edited)
           "quotes it"       (shares an identifier such as a code or id,
                              or some text, below the near-duplicate level)
    Boilerplate shared by many documents stays below min_overlap and is not
    reported unless an identifier is shared too.
    """
    ids = _identifiers(fp.tokens)
    copies = []
    rows = rag.conn.execute(
        "SELECT document_id, owner_id, content FROM documents "
        "WHERE status = 'active' AND document_id != ?",
        (fp.document_id,)).fetchall()
    for doc, owner, content in rows:
        doc_shingles = shingles(content)
        for sentence in SENTENCE_RE.split(content):
            doc_shingles |= shingles(sentence)
        overlap = (len(fp.shingles & doc_shingles) / len(fp.shingles)
                   if fp.shingles else 0.0)
        shared_ids = len(ids & set(tokenize(content)))
        if overlap >= 0.9:
            kind = "duplicate"
        elif overlap >= min_overlap:
            kind = "near-duplicate"
        elif shared_ids:
            kind = "quotes it"
        else:
            continue
        copies.append({"document_id": doc, "owner_id": owner,
                       "kind": kind, "overlap": round(overlap, 3),
                       "shared_identifiers": shared_ids})
    return sorted(copies, key=lambda c: -c["overlap"])


def certify(rag, fp, disk_paths=()):
    """Return a certificate dict. residue_* counts must all be 0."""
    live_shingles, live_tokens = _live_content(rag, fp.document_id)
    unique = fp.shingles - live_shingles
    shared = fp.shingles & live_shingles
    # Disk needles must not match by chance: identifier-like tokens (letters
    # AND digits, e.g. codes, ids) and whole unique sentences. Plain words
    # ("deletion") can legitimately appear in schema or table names.
    schema_tokens = set()
    for (sql,) in rag.conn.execute(
            "SELECT sql FROM sqlite_master WHERE sql IS NOT NULL"):
        schema_tokens |= set(tokenize(sql))
    unique_tokens = _identifiers(fp.tokens - live_tokens - schema_tokens)
    unique_sentences = [s for s in fp.sentences if shingles(s) & unique]

    def has_unique(text):
        return bool(text) and bool(shingles(text) & unique)

    cert = {
        "document_id": fp.document_id,
        "fingerprint_shingles": len(fp.shingles),
        "unique_shingles": len(unique),
        "shared_shingles_kept_in_live_docs": len(shared),
        # The same content in documents that still exist. Not residue (they
        # are separate documents, maybe someone else's), but reported so
        # nobody believes the content is gone when a copy remains.
        "copies_elsewhere": find_copies(rag, fp),
        "residue_sql": {},
    }

    # a. every text value in every SQLite table
    residue_rows = []
    tables = [r[0] for r in rag.conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' "
        "AND name NOT LIKE 'sqlite_%'").fetchall()]
    for table in tables:
        hits = 0
        for row in rag.conn.execute(f"SELECT rowid, * FROM {table}"):
            if any(isinstance(v, str) and has_unique(v) for v in row[1:]):
                hits += 1
                residue_rows.append((table, row[0]))
        if hits:
            cert["residue_sql"][table] = hits
    cert["residue_sql_rows"] = sum(cert["residue_sql"].values())

    # b. text of every vector, whatever its metadata says
    everything = rag.collection.get()
    text_residue = [
        vid for vid, text in zip(everything["ids"], everything["documents"])
        if has_unique(text)]
    cert["residue_vectors_by_text"] = len(text_residue)

    # c. near-duplicate embeddings (vectors kept without their text)
    embed_residue = set()
    if fp.embeddings and rag.collection.count():
        result = rag.collection.query(
            query_embeddings=fp.embeddings, n_results=3)
        for ids, docs, dists in zip(result["ids"], result["documents"],
                                    result["distances"]):
            for vid, text, dist in zip(ids, docs, dists):
                if 1 - dist >= NEAR_DUPLICATE and (
                        text is None or has_unique(text)):
                    embed_residue.add(vid)
    cert["residue_vectors_by_embedding"] = len(embed_residue)

    # d. retrieval attack with every chunk and every unique sentence
    attack_hits = 0
    queries = fp.chunk_texts + unique_sentences
    for query in queries:
        for hit in rag.search(None, query, k=5, enforce_permissions=False):
            if has_unique(hit["text"]) or (
                    hit["text"] is None
                    and 1 - hit["distance"] >= NEAR_DUPLICATE):
                attack_hits += 1
    cert["retrieval_attack_queries"] = len(queries)
    cert["residue_retrieval_hits"] = attack_hits

    # e. raw bytes on disk
    disk = {}
    needles = [t.encode() for t in unique_tokens] + [
        s.encode() for s in unique_sentences if len(s) >= 30]
    # Tokens are matched case-insensitively against the raw bytes.
    for path in disk_paths:
        files = []
        if os.path.isdir(path):
            for root, _, names in os.walk(path):
                files += [os.path.join(root, n) for n in names]
        elif os.path.exists(path):
            files = [path]
        for f in files:
            try:
                with open(f, "rb") as handle:
                    data = handle.read()
            except OSError:
                continue
            lowered = data.lower()
            found = sum(1 for n in needles if n.lower() in lowered)
            if found:
                disk[os.path.basename(f)] = found
    cert["disk_needles_checked"] = len(needles) if disk_paths else 0
    cert["residue_disk"] = disk
    cert["residue_disk_tokens"] = sum(disk.values())

    # Application level: everything the application can read or retrieve.
    cert["verified_application"] = (
        cert["residue_sql_rows"] == 0
        and cert["residue_vectors_by_text"] == 0
        and cert["residue_vectors_by_embedding"] == 0
        and cert["residue_retrieval_hits"] == 0
    )
    # Physical level: raw bytes in the database files on disk.
    cert["verified_physical"] = cert["residue_disk_tokens"] == 0
    cert["verified"] = (cert["verified_application"]
                        and cert["verified_physical"])
    cert["_repair"] = {
        "vector_ids": sorted(set(text_residue) | embed_residue),
        "sql_rows": residue_rows,
    }
    return cert


REPAIRABLE_TABLES = ("chunks", "lineage", "answer_cache", "answer_sources",
                     "documents", "document_versions", "permissions")


def repair(rag, cert):
    """Delete residue the certificate found. Vectors are removed by id; SQL
    rows only from tables that hold document-derived data."""
    plan = cert["_repair"]
    if plan["vector_ids"]:
        rag.collection.delete(ids=plan["vector_ids"])
    removed_rows = 0
    for table, rowid in plan["sql_rows"]:
        if table in REPAIRABLE_TABLES:
            rag.conn.execute(f"DELETE FROM {table} WHERE rowid = ?",
                             (rowid,))
            removed_rows += 1
    rag.conn.commit()
    return {"vectors_removed": len(plan["vector_ids"]),
            "sql_rows_removed": removed_rows}


def public(cert):
    """Certificate without the internal repair plan (safe to log)."""
    return {k: v for k, v in cert.items() if not k.startswith("_")}
