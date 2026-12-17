"""ForgetMeRAG core system.

One class, three deletion strategies (set with `mode`):

- "naive":     regular application deletion. Removes the SQLite rows
               (document, chunks, permissions). Does not touch the vector
               store or the answer cache, and does not verify anything.
- "metadata":  a stronger baseline. Like naive, but also deletes vectors with
               a metadata filter (where document_id = X). No lineage, no
               deletion log, no cache invalidation, no verification.
- "forgetmerag": lineage tracking, a write-ahead deletion log, access blocked
               before physical deletion, cache invalidation, post-deletion
               verification (storage + retrieval probes) and crash recovery.

Baselines use SQLite's plain INTEGER PRIMARY KEY (ids can be reused after a
delete, like the original prototype). ForgetMeRAG uses AUTOINCREMENT so a
deleted document's id is never handed to a new document.

Public API (ForgetMeRAG mode)
  users and sharing   add_user, share, transfer_ownership, role,
                      authorized_documents
  RAG                 ingest, search, answer, update_document
  deletion            revoke_access         (type 1: one collaborator)
                      delete_user_data      (type 2: right to erasure)
                      delete_document       (type 3: global, owner only;
                                             certify=True for the content
                                             proof in audit.py)
  reliability         recover (finish crashed deletions/updates),
                      find_orphan_vectors, deletion_log
  physical            physical_scrub (batch clean-up of Chroma's files)
"""

import hashlib
import json
import re
import sqlite3
import time

from . import audit
from .embeddings import HashingEmbedder, tokenize
from .vector_backends import InMemoryCollection

MODES = ("naive", "metadata", "forgetmerag")
# ForgetMeRAG features that can be switched off one at a time (ablation).
FEATURES = ("cache_invalidation", "content_certificate", "write_ahead_log",
            "retrieval_check", "permanent_ids", "secure_delete")
ROLES = ("owner", "editor", "viewer")

CAN_EDIT = ("owner", "editor")
# What happens when a document has several owners and one of them asks to
# delete it (see delete_document):
#   last_owner_out: that owner's claim (access + cached answers) is erased
#                   at once; the document is deleted for everyone only when
#                   the last owner asks. Default.
#   unanimous:      the request is recorded and nothing changes until every
#                   owner has asked; then the document is deleted.
#   any_owner:      one owner's request deletes it for everyone.
CO_OWNER_POLICIES = ("last_owner_out", "unanimous", "any_owner")


class AccessDenied(Exception):
    pass


class SimulatedCrash(Exception):
    """Raised by fault injection to imitate a process crash mid-operation."""


SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def split_into_chunks(text, chunk_size=40):
    """Pack whole sentences into chunks of at most ~chunk_size words."""
    sentences = [s.strip() for s in SENTENCE_RE.split(text) if s.strip()]
    chunks, current, count = [], [], 0
    for sentence in sentences:
        words = len(sentence.split())
        if current and count + words > chunk_size:
            chunks.append(" ".join(current))
            current, count = [], 0
        current.append(sentence)
        count += words
    if current:
        chunks.append(" ".join(current))
    return chunks


STOPWORDS = {
    "the", "and", "for", "are", "was", "what", "which", "who", "how", "does",
    "did", "this", "that", "with", "from", "about", "tell", "use", "uses",
    "have", "has", "its", "you", "your", "our", "can", "any", "all",
}


def extractive_generator(question, contexts, max_sentences=2):
    """A tiny offline 'LLM': returns the context sentences that best match.

    It is deliberately simple so experiments are deterministic. Swap in a real
    LLM by passing generator=callable(question, contexts) -> str.
    """
    q_tokens = {t for t in tokenize(question)
                if len(t) > 2 and t not in STOPWORDS}
    scored = []
    for context in contexts:
        for sentence in SENTENCE_RE.split(context):
            overlap = len(q_tokens & set(tokenize(sentence)))
            if overlap:
                scored.append((overlap, sentence.strip()))
    if not scored:
        return "I could not find that in your documents."
    scored.sort(key=lambda pair: -pair[0])
    return " ".join(s for _, s in scored[:max_sentences])


class ForgetMeRAG:
    def __init__(self, db_path=":memory:", collection=None, embedder=None,
                 mode="forgetmerag", chunk_size=40, generator=None,
                 disable=(), co_owner_policy="last_owner_out"):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if co_owner_policy not in CO_OWNER_POLICIES:
            raise ValueError(
                f"co_owner_policy must be one of {CO_OWNER_POLICIES}")
        unknown = set(disable) - set(FEATURES)
        if unknown:
            raise ValueError(f"unknown features {unknown}; use {FEATURES}")
        self.mode = mode
        # Baselines have no notion of shared ownership: any owner's delete
        # removes the document for everyone.
        self.co_owner_policy = (co_owner_policy if mode == "forgetmerag"
                                else "any_owner")
        self.disabled = frozenset(disable)
        self.chunk_size = chunk_size
        self.collection = collection or InMemoryCollection()
        self.embedder = embedder or HashingEmbedder()
        self.generator = generator or extractive_generator
        self.fault = None  # name of a stage at which to raise SimulatedCrash
        self.stats = {"hits_dropped_by_verification": 0}
        self.db_path = db_path
        # Files whose raw bytes the deletion certificate scans. Add your
        # Chroma persistence directory here to include it.
        self.disk_paths = [db_path] if db_path != ":memory:" else []
        self.conn = sqlite3.connect(db_path)
        if self.uses("secure_delete"):
            # Overwrite deleted rows with zeros instead of leaving them in
            # free pages of the database file.
            self.conn.execute("PRAGMA secure_delete = ON")
        self._create_schema()

    # ------------------------------------------------------------------ setup
    @property
    def tracks_lineage(self):
        return self.mode == "forgetmerag"

    def uses(self, feature):
        """True when running ForgetMeRAG with this feature switched on."""
        return self.tracks_lineage and feature not in self.disabled

    def _create_schema(self):
        pk = (
            "INTEGER PRIMARY KEY AUTOINCREMENT"
            if self.uses("permanent_ids") else "INTEGER PRIMARY KEY"
        )
        self.conn.executescript(f"""
            CREATE TABLE IF NOT EXISTS users (
                user_id {pk},
                username TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS documents (
                document_id {pk},
                owner_id INTEGER NOT NULL,
                title TEXT,
                content TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'active',
                current_version INTEGER NOT NULL DEFAULT 1,
                created_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS permissions (
                document_id INTEGER NOT NULL,
                user_id INTEGER NOT NULL,
                role TEXT NOT NULL
                    CHECK (role IN ('owner', 'editor', 'viewer')),
                granted_by INTEGER,
                granted_at REAL NOT NULL,
                PRIMARY KEY (document_id, user_id)
            );
            CREATE TABLE IF NOT EXISTS document_versions (
                document_id INTEGER NOT NULL,
                version INTEGER NOT NULL,
                editor_id INTEGER,
                content_sha256 TEXT NOT NULL,
                chunk_count INTEGER NOT NULL,
                created_at REAL NOT NULL,
                PRIMARY KEY (document_id, version)
            );
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id {pk},
                document_id INTEGER NOT NULL,
                version INTEGER NOT NULL,
                chunk_index INTEGER NOT NULL,
                content TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS lineage (
                vector_id TEXT PRIMARY KEY,
                chunk_id INTEGER NOT NULL,
                document_id INTEGER NOT NULL,
                version INTEGER NOT NULL,
                created_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS lineage_doc
                ON lineage (document_id, version);
            CREATE INDEX IF NOT EXISTS chunks_doc
                ON chunks (document_id, version);
            CREATE TABLE IF NOT EXISTS answer_cache (
                cache_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                created_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS answer_sources (
                cache_id INTEGER NOT NULL,
                document_id INTEGER NOT NULL,
                chunk_id INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS permissions_user
                ON permissions (user_id);
            CREATE INDEX IF NOT EXISTS sources_doc
                ON answer_sources (document_id);
            CREATE INDEX IF NOT EXISTS sources_cache
                ON answer_sources (cache_id);
            CREATE INDEX IF NOT EXISTS cache_user
                ON answer_cache (user_id, question);
            CREATE TABLE IF NOT EXISTS deletion_requests (
                document_id INTEGER NOT NULL,
                user_id INTEGER NOT NULL,
                requested_at REAL NOT NULL,
                PRIMARY KEY (document_id, user_id)
            );
            CREATE TABLE IF NOT EXISTS deletion_log (
                request_id INTEGER PRIMARY KEY AUTOINCREMENT,
                kind TEXT NOT NULL,
                actor_id INTEGER,
                document_id INTEGER,
                target_user_id INTEGER,
                status TEXT NOT NULL,
                plan TEXT,
                report TEXT,
                created_at REAL NOT NULL,
                completed_at REAL
            );
        """)
        self.conn.commit()

    def _checkpoint(self, stage):
        if self.fault == stage:
            self.fault = None
            raise SimulatedCrash(stage)

    def _one(self, sql, params=()):
        return self.conn.execute(sql, params).fetchone()

    def _count(self, sql, params=()):
        return self._one(sql, params)[0]

    # ------------------------------------------------------------ users/auth
    def add_user(self, username):
        cur = self.conn.execute(
            "INSERT INTO users (username) VALUES (?)", (username,)
        )
        self.conn.commit()
        return cur.lastrowid

    def _require_user(self, user_id):
        if self._one("SELECT 1 FROM users WHERE user_id = ?", (user_id,)) \
                is None:
            raise AccessDenied(f"Unknown user {user_id}")

    def role(self, user_id, document_id):
        row = self._one("""
            SELECT p.role FROM permissions p
            JOIN documents d ON d.document_id = p.document_id
            WHERE p.user_id = ? AND p.document_id = ?
              AND d.status = 'active'
        """, (user_id, document_id))
        return row[0] if row else None

    def authorized_documents(self, user_id):
        rows = self.conn.execute("""
            SELECT p.document_id FROM permissions p
            JOIN documents d ON d.document_id = p.document_id
            WHERE p.user_id = ? AND d.status = 'active'
        """, (user_id,)).fetchall()
        return [r[0] for r in rows]

    def _require_role(self, user_id, document_id, allowed):
        self._require_user(user_id)
        role = self.role(user_id, document_id)
        if role not in allowed:
            raise AccessDenied(
                f"User {user_id} has role {role!r} on document "
                f"{document_id}; needs one of {allowed}"
            )
        return role

    def owners(self, document_id):
        """User ids holding the owner role, oldest grant first."""
        return [r[0] for r in self.conn.execute("""
            SELECT user_id FROM permissions
            WHERE document_id = ? AND role = 'owner'
            ORDER BY granted_at, user_id""", (document_id,)).fetchall()]

    def deletion_requested_by(self, document_id):
        return [r[0] for r in self.conn.execute(
            "SELECT user_id FROM deletion_requests WHERE document_id = ? "
            "ORDER BY requested_at, user_id", (document_id,)).fetchall()]

    # ------------------------------------------------------------- ingestion
    def ingest(self, owner_id, content, title=None):
        self._require_user(owner_id)
        now = time.time()
        cur = self.conn.execute("""
            INSERT INTO documents (owner_id, title, content, created_at)
            VALUES (?, ?, ?, ?)
        """, (owner_id, title, content, now))
        document_id = cur.lastrowid
        self.conn.execute("""
            INSERT INTO permissions VALUES (?, ?, 'owner', ?, ?)
        """, (document_id, owner_id, owner_id, now))
        self._index(document_id, 1, content, owner_id)
        self.conn.commit()
        return document_id

    def _index(self, document_id, version, content, editor_id):
        chunks = split_into_chunks(content, self.chunk_size)
        now = time.time()
        chunk_ids = []
        for index, text in enumerate(chunks):
            cur = self.conn.execute("""
                INSERT INTO chunks (document_id, version, chunk_index,
                                    content)
                VALUES (?, ?, ?, ?)
            """, (document_id, version, index, text))
            chunk_ids.append(cur.lastrowid)
        vector_ids = [f"chunk_{cid}" for cid in chunk_ids]
        if self.tracks_lineage:
            self.conn.executemany(
                "INSERT INTO lineage VALUES (?, ?, ?, ?, ?)",
                [(vid, cid, document_id, version, now)
                 for vid, cid in zip(vector_ids, chunk_ids)],
            )
        self.conn.execute("""
            INSERT OR REPLACE INTO document_versions VALUES (?, ?, ?, ?, ?, ?)
        """, (document_id, version, editor_id,
              hashlib.sha256(content.encode()).hexdigest(), len(chunks), now))
        if chunks:
            # upsert mirrors the original prototype; with reused ids it
            # silently overwrites stale vectors instead of failing.
            self.collection.upsert(
                ids=vector_ids,
                embeddings=self.embedder(chunks),
                documents=chunks,
                metadatas=[
                    {"document_id": document_id, "chunk_id": cid,
                     "version": version}
                    for cid in chunk_ids
                ],
            )
        return vector_ids

    # ------------------------------------------------------------- retrieval
    def _vector_ids_for(self, document_id, version=None):
        sql = "SELECT vector_id FROM lineage WHERE document_id = ?"
        params = [document_id]
        if version is not None:
            sql += " AND version = ?"
            params.append(version)
        return [r[0] for r in self.conn.execute(sql, params).fetchall()]

    def search(self, user_id, query, k=3, enforce_permissions=True):
        """Retrieve chunks. With enforce_permissions=False this behaves like
        the original prototype's search_chunks(): no access control at all.
        """
        where = None
        allowed = None
        if enforce_permissions:
            self._require_user(user_id)
            allowed = set(self.authorized_documents(user_id))
            if not allowed:
                return []
            where = {"document_id": {"$in": sorted(allowed)}}
        if self.collection.count() == 0:
            return []
        result = self.collection.query(
            query_embeddings=self.embedder([query]),
            n_results=k,
            where=where,
        )
        hits = []
        for vid, text, meta, dist in zip(
            result["ids"][0], result["documents"][0],
            result["metadatas"][0], result["distances"][0],
        ):
            hits.append({
                "vector_id": vid, "text": text, "distance": dist,
                "document_id": meta["document_id"],
                "chunk_id": meta["chunk_id"],
                "version": meta.get("version"),
            })
        if enforce_permissions:
            hits = self._verify_context(hits, allowed)
        return hits

    def _verify_context(self, hits, allowed):
        """Server-side check of every retrieved chunk before it reaches the
        LLM: the document must be authorized and, under ForgetMeRAG, the
        vector must be a live, current-version entry in the lineage table."""
        kept = []
        for hit in hits:
            ok = hit["document_id"] in allowed
            if ok and self.uses("retrieval_check"):
                row = self._one("""
                    SELECT 1 FROM lineage l JOIN documents d
                      ON d.document_id = l.document_id
                    WHERE l.vector_id = ? AND l.version = d.current_version
                """, (hit["vector_id"],))
                ok = row is not None
            if ok:
                kept.append(hit)
            else:
                self.stats["hits_dropped_by_verification"] += 1
        return kept

    def answer(self, user_id, question, k=3, use_cache=True):
        self._require_user(user_id)
        if use_cache:
            row = self._one("""
                SELECT cache_id, answer FROM answer_cache
                WHERE user_id = ? AND question = ?
                ORDER BY cache_id DESC LIMIT 1
            """, (user_id, question))
            if row and self._cache_entry_valid(user_id, row[0]):
                return {"answer": row[1], "cached": True, "sources": []}
        hits = self.search(user_id, question, k=k)
        text = self.generator(question, [h["text"] for h in hits])
        cur = self.conn.execute("""
            INSERT INTO answer_cache (user_id, question, answer, created_at)
            VALUES (?, ?, ?, ?)
        """, (user_id, question, text, time.time()))
        self.conn.executemany(
            "INSERT INTO answer_sources VALUES (?, ?, ?)",
            [(cur.lastrowid, h["document_id"], h["chunk_id"]) for h in hits],
        )
        self.conn.commit()
        return {"answer": text, "cached": False, "sources": hits}

    def _cache_entry_valid(self, user_id, cache_id):
        if not self.uses("cache_invalidation"):
            return True  # baselines trust their cache
        allowed = set(self.authorized_documents(user_id))
        sources = {r[0] for r in self.conn.execute(
            "SELECT document_id FROM answer_sources WHERE cache_id = ?",
            (cache_id,)).fetchall()}
        return sources <= allowed

    def _purge_cache(self, document_id, user_id=None):
        if not self.uses("cache_invalidation"):
            return 0
        sql = """
            SELECT DISTINCT s.cache_id FROM answer_sources s
            JOIN answer_cache c ON c.cache_id = s.cache_id
            WHERE s.document_id = ?
        """
        params = [document_id]
        if user_id is not None:
            sql += " AND c.user_id = ?"
            params.append(user_id)
        ids = [r[0] for r in self.conn.execute(sql, params).fetchall()]
        self._delete_cache_ids(ids)
        return len(ids)

    def _delete_cache_ids(self, ids):
        for cid in ids:
            self.conn.execute(
                "DELETE FROM answer_sources WHERE cache_id = ?", (cid,))
            self.conn.execute(
                "DELETE FROM answer_cache WHERE cache_id = ?", (cid,))

    # --------------------------------------------------------------- sharing
    def share(self, actor_id, document_id, target_id, role):
        """Grant 'viewer', 'editor' or 'owner' (a co-owner, with the same
        rights as the original uploader). Only an owner can share."""
        if role not in ROLES:
            raise ValueError(f"role must be one of {ROLES}")
        self._require_role(actor_id, document_id, ("owner",))
        self._require_user(target_id)
        if self.role(target_id, document_id) == "owner":
            raise ValueError("Target is already the owner")
        self.conn.execute("""
            INSERT OR REPLACE INTO permissions VALUES (?, ?, ?, ?, ?)
        """, (document_id, target_id, role, actor_id, time.time()))
        self.conn.commit()

    def transfer_ownership(self, actor_id, document_id, new_owner_id,
                           commit=True):
        self._require_role(actor_id, document_id, ("owner",))
        self._require_user(new_owner_id)
        now = time.time()
        self.conn.execute("""
            UPDATE permissions SET role = 'editor', granted_at = ?
            WHERE document_id = ? AND user_id = ?
        """, (now, document_id, actor_id))
        self.conn.execute("""
            INSERT OR REPLACE INTO permissions VALUES (?, ?, 'owner', ?, ?)
        """, (document_id, new_owner_id, actor_id, now))
        self.conn.execute(
            "UPDATE documents SET owner_id = ? WHERE document_id = ?",
            (new_owner_id, document_id))
        if commit:
            self.conn.commit()

    # ------------------------------------------------------- deletion log
    def _log_start(self, kind, actor_id, document_id=None,
                   target_user_id=None, plan=None):
        cur = self.conn.execute("""
            INSERT INTO deletion_log (kind, actor_id, document_id,
                target_user_id, status, plan, created_at)
            VALUES (?, ?, ?, ?, 'pending', ?, ?)
        """, (kind, actor_id, document_id, target_user_id,
              json.dumps(plan or {}), time.time()))
        return cur.lastrowid

    def _unlog(self, request_id):
        """Ablation only: mark a request so recover() will not pick it up,
        as if there were no write-ahead log."""
        self.conn.execute("UPDATE deletion_log SET status = 'unlogged' "
                          "WHERE request_id = ?", (request_id,))

    def _log_finish(self, request_id, report):
        self.conn.execute("""
            UPDATE deletion_log
            SET status = ?, report = ?, completed_at = ?
            WHERE request_id = ?
        """, ("completed" if report.get("verified") else "failed",
              json.dumps(report), time.time(), request_id))
        self.conn.commit()

    def deletion_log(self):
        cols = ["request_id", "kind", "actor_id", "document_id",
                "target_user_id", "status", "plan", "report"]
        rows = self.conn.execute(
            f"SELECT {', '.join(cols)} FROM deletion_log").fetchall()
        return [dict(zip(cols, r)) for r in rows]

    # ------------------------------------- deletion type 1: revoke access
    def revoke_access(self, actor_id, document_id, target_id=None):
        """A collaborator removes their own access, or the owner removes a
        collaborator. The document itself is preserved for everyone else."""
        target_id = actor_id if target_id is None else target_id
        if actor_id != target_id:
            self._require_role(actor_id, document_id, ("owner",))
        target_role = self._require_role(target_id, document_id, ROLES)
        if target_role == "owner" and actor_id != target_id:
            raise AccessDenied("An owner cannot remove another owner")
        if target_role == "owner" and len(self.owners(document_id)) < 2:
            raise ValueError(
                "The only owner cannot just drop access: transfer ownership "
                "first, or delete the document globally")
        if self.mode != "forgetmerag":
            # Baselines: drop the permission row only. No cache purge,
            # no verification.
            self.conn.execute(
                "DELETE FROM permissions WHERE document_id = ? "
                "AND user_id = ?", (document_id, target_id))
            self.conn.commit()
            return {"kind": "revoke", "verified": None}
        probes = self._probe_texts(document_id)
        request_id = self._log_start("revoke", actor_id, document_id,
                                     target_id)
        self.conn.execute(
            "DELETE FROM permissions WHERE document_id = ? AND user_id = ?",
            (document_id, target_id))
        self.conn.execute(
            "DELETE FROM deletion_requests WHERE document_id = ? "
            "AND user_id = ?", (document_id, target_id))
        if target_role == "owner":
            # documents.owner_id names the owner of record; hand it to the
            # longest-standing remaining owner.
            self.conn.execute(
                "UPDATE documents SET owner_id = ? WHERE document_id = ? "
                "AND owner_id = ?",
                (self.owners(document_id)[0], document_id, target_id))
        purged = self._purge_cache(document_id, user_id=target_id)
        self.conn.commit()
        leaked = sum(
            1 for text in probes
            for hit in self.search(target_id, text, k=5)
            if hit["document_id"] == document_id
        )
        report = {
            "kind": "revoke",
            "released_ownership": target_role == "owner",
            "remaining_owners": len(self.owners(document_id)),
            "document_id": document_id,
            "target_user_id": target_id,
            "remaining_permission": int(
                self.role(target_id, document_id) is not None),
            "cache_entries_purged": purged,
            "remaining_cache_entries": self._cache_count(
                document_id, target_id),
            "retrieval_hits_after": leaked,
            "document_preserved": int(self._count(
                "SELECT COUNT(*) FROM documents WHERE document_id = ?",
                (document_id,)) == 1),
        }
        report["verified"] = (
            report["remaining_permission"] == 0
            and report["remaining_cache_entries"] == 0
            and leaked == 0
            and report["document_preserved"] == 1
        )
        self._log_finish(request_id, report)
        return report

    def _cache_count(self, document_id, user_id=None):
        sql = """SELECT COUNT(DISTINCT s.cache_id) FROM answer_sources s
                 JOIN answer_cache c ON c.cache_id = s.cache_id
                 WHERE s.document_id = ?"""
        params = [document_id]
        if user_id is not None:
            sql += " AND c.user_id = ?"
            params.append(user_id)
        return self._count(sql, params)

    def _probe_texts(self, document_id):
        """Chunk texts kept in memory only, used as retrieval probes. They are
        never written to the deletion log, which stores ids and counts only."""
        return [r[0] for r in self.conn.execute(
            "SELECT content FROM chunks WHERE document_id = ?",
            (document_id,)).fetchall()]

    # ---------------------------------- deletion type 3: global deletion
    def find_copies(self, document_id):
        """Other documents that contain this one's content (duplicates under
        another name, near-duplicates, or documents quoting it)."""
        return audit.find_copies(self, audit.capture(self, document_id))

    def delete_document(self, actor_id, document_id, certify=False,
                        include_my_copies=False):
        """Owner permanently deletes a (possibly shared) document.

        certify=True additionally produces a content-based deletion
        certificate (see audit.py): it fingerprints the document before
        deletion and afterwards searches every table, every vector, the
        embedding space, retrieval results and the raw database files for
        it, without relying on metadata. Residue is repaired and the
        document is certified again.
        """
        self._require_role(actor_id, document_id, ("owner",))
        if self.mode != "forgetmerag":
            return self._baseline_delete(document_id)
        others = [o for o in self.owners(document_id) if o != actor_id]
        if others and self.co_owner_policy == "last_owner_out":
            # Erase this owner's claim only; the other owners keep the
            # document. The last owner's request deletes it for everyone.
            report = self.revoke_access(actor_id, document_id)
            report["kind"] = "release_ownership"
            report["deleted_for_everyone"] = False
            return report
        if others and self.co_owner_policy == "unanimous":
            self.conn.execute(
                "INSERT OR IGNORE INTO deletion_requests VALUES (?, ?, ?)",
                (document_id, actor_id, time.time()))
            self.conn.commit()
            waiting = [o for o in others
                       if o not in self.deletion_requested_by(document_id)]
            if waiting:
                return {"kind": "deletion_requested",
                        "document_id": document_id,
                        "waiting_for_owners": waiting,
                        "deleted_for_everyone": False, "verified": None}
        if include_my_copies:
            # Duplicates and near-duplicates that the same owner uploaded
            # under other names go too. Other people's copies are reported
            # by the certificate but never deleted: they are not ours.
            mine = [c["document_id"] for c in self.find_copies(document_id)
                    if c["owner_id"] == actor_id
                    and c["kind"] in ("duplicate", "near-duplicate")]
            report = self.delete_document(actor_id, document_id, certify)
            report["also_deleted_copies"] = [
                {"document_id": d,
                 "verified": self.delete_document(actor_id, d,
                                                  certify)["verified"]}
                for d in mine]
            report["verified"] = report["verified"] and all(
                c["verified"] for c in report["also_deleted_copies"])
            if certify and "certificate" in report:
                report["certificate"]["copies_elsewhere"] = [
                    c for c in report["certificate"]["copies_elsewhere"]
                    if c["document_id"] not in mine]
            return report
        if certify and self.uses("content_certificate"):
            fingerprint = audit.capture(self, document_id)
            report = self.delete_document(actor_id, document_id)
            return self._certify(report, fingerprint)

        probes = self._probe_texts(document_id)
        plan = {
            "vector_ids": self._vector_ids_for(document_id),
            "chunk_ids": [r[0] for r in self.conn.execute(
                "SELECT chunk_id FROM chunks WHERE document_id = ?",
                (document_id,)).fetchall()],
        }
        # Write-ahead: record intent and block all access in one commit,
        # before touching either store.
        request_id = self._log_start("global", actor_id, document_id,
                                     plan=plan)
        if self.uses("write_ahead_log"):
            self.conn.execute(
                "UPDATE documents SET status = 'deleting' "
                "WHERE document_id = ?", (document_id,))
        else:
            self._unlog(request_id)   # ablation: nothing to recover from
        self.conn.commit()
        self._checkpoint("after_mark")
        return self._execute_global_deletion(request_id, probes)

    def _execute_global_deletion(self, request_id, probes=()):
        row = self._one(
            "SELECT document_id, plan FROM deletion_log WHERE request_id = ?",
            (request_id,))
        document_id, plan = row[0], json.loads(row[1])
        vector_ids = plan["vector_ids"]
        started = time.perf_counter()

        # 1. Vector store (idempotent: deleting a missing id is a no-op).
        if vector_ids:
            self.collection.delete(ids=vector_ids)
        self._checkpoint("after_vectors")

        # 2. Relational store, all in one transaction.
        try:
            cache_purged = self._purge_cache(document_id)
            for table in ("lineage", "chunks", "permissions",
                          "deletion_requests", "document_versions",
                          "documents"):
                self.conn.execute(
                    f"DELETE FROM {table} WHERE document_id = ?",
                    (document_id,))
            self._checkpoint("before_sql_commit")
            self.conn.commit()
        except BaseException:
            self.conn.rollback()
            raise

        deleted_at = time.perf_counter()
        report = self.verify_document_deleted(
            document_id, vector_ids, probes)
        # Safety net, counted as verification: if a metadata scan finds
        # vectors that lineage missed, remove them and verify again.
        orphans = []
        if report["remaining_vectors_by_metadata"]:
            orphans = self.collection.get(
                where={"document_id": document_id})["ids"]
            self.collection.delete(ids=orphans)
            report = self.verify_document_deleted(
                document_id, vector_ids, probes)
        report.update({
            "kind": "global",
            "deleted_for_everyone": True,
            "delete_ms": (deleted_at - started) * 1000,
            "verify_ms": (time.perf_counter() - deleted_at) * 1000,
            "orphan_vectors_swept": len(orphans),
            "cache_entries_purged": cache_purged,
        })
        self._log_finish(request_id, report)
        return report

    def certify_deletion(self, fingerprint):
        """Run the content certificate for a fingerprint taken earlier."""
        return audit.certify(self, fingerprint, self.disk_paths)

    def _certify(self, report, fingerprint):
        started = time.perf_counter()
        self.conn.commit()
        first = self.certify_deletion(fingerprint)
        report["certificate"] = audit.public(first)
        if not first["verified_application"]:
            report["repaired"] = audit.repair(self, first)
            second = self.certify_deletion(fingerprint)
            report["certificate_before_repair"] = report["certificate"]
            report["certificate"] = audit.public(second)
        report["certify_ms"] = (time.perf_counter() - started) * 1000
        cert = report["certificate"]
        # 'verified' means deleted at application level (the proposal's
        # scope); leftovers in files on disk are reported separately.
        report["verified"] = bool(
            report["verified"] and cert["verified_application"])
        report["physically_clean"] = cert["verified_physical"]
        self.conn.execute("""
            UPDATE deletion_log SET report = ?, status = ?
            WHERE request_id = (SELECT MAX(request_id) FROM deletion_log
                                WHERE document_id = ? AND kind = 'global')
        """, (json.dumps(report), "completed" if report["verified"]
              else "failed", fingerprint.document_id))
        self.conn.commit()
        return report

    def _baseline_delete(self, document_id):
        if self.mode == "metadata":
            self.collection.delete(where={"document_id": document_id})
        self._checkpoint("after_vectors")
        for table in ("chunks", "permissions", "document_versions",
                      "documents"):
            self.conn.execute(
                f"DELETE FROM {table} WHERE document_id = ?", (document_id,))
        self.conn.commit()
        return {"kind": "global", "document_id": document_id,
                "verified": None}  # baselines do not verify

    def verify_document_deleted(self, document_id, vector_ids=(),
                                probes=()):
        """Count every trace of a document in every store. Works for any
        mode, so the evaluation also uses it as an independent auditor."""
        report = {"document_id": document_id}
        for table in ("documents", "chunks", "lineage", "permissions",
                      "document_versions", "answer_sources"):
            report[f"remaining_{table}"] = self._count(
                f"SELECT COUNT(*) FROM {table} WHERE document_id = ?",
                (document_id,))
        report["remaining_vectors_by_id"] = len(
            self.collection.get(ids=list(vector_ids))["ids"]
        ) if vector_ids else 0
        report["remaining_vectors_by_metadata"] = len(
            self.collection.get(where={"document_id": document_id})["ids"])
        hits = 0
        for text in probes:
            for hit in self.search(None, text, k=5,
                                   enforce_permissions=False):
                if hit["document_id"] == document_id:
                    hits += 1
        report["retrieval_probe_hits"] = hits
        report["verified"] = all(
            v == 0 for key, v in report.items() if key.startswith(
                ("remaining_", "retrieval_")))
        return report

    # -------------------------------------------------------------- recovery
    def recover(self):
        """Finish any deletion that crashed part-way. Safe to run at start-up
        and safe to run repeatedly."""
        pending = self.conn.execute("""
            SELECT request_id, kind FROM deletion_log
            WHERE status = 'pending' ORDER BY request_id
        """).fetchall()
        reports = []
        for request_id, kind in pending:
            if kind == "global":
                reports.append(self._execute_global_deletion(request_id))
            elif kind == "update":
                reports.append(self._finish_update(request_id))
        return reports

    def find_orphan_vectors(self):
        """Vectors whose lineage or document no longer exists."""
        everything = self.collection.get()
        orphans = []
        for vid, meta in zip(everything["ids"], everything["metadatas"]):
            if self.tracks_lineage:
                alive = self._one("""
                    SELECT 1 FROM lineage l JOIN documents d
                      ON d.document_id = l.document_id
                    WHERE l.vector_id = ?""", (vid,))
            else:
                alive = self._one("""
                    SELECT 1 FROM chunks c JOIN documents d
                      ON d.document_id = c.document_id
                    WHERE c.chunk_id = ? AND c.document_id = ?""",
                    (meta["chunk_id"], meta["document_id"]))
            if alive is None:
                orphans.append(vid)
        return orphans

    # ---------------------------------------------- updates and versioning
    def update_document(self, actor_id, document_id, new_content):
        self._require_role(actor_id, document_id, CAN_EDIT)
        old_version = self._one(
            "SELECT current_version FROM documents WHERE document_id = ?",
            (document_id,))[0]
        new_version = old_version + 1

        if self.mode != "forgetmerag":
            # Baselines: replace SQL rows. naive leaves old vectors behind;
            # metadata removes them by filter.
            if self.mode == "metadata":
                self.collection.delete(where={"$and": [
                    {"document_id": document_id},
                    {"version": {"$ne": new_version}}]})
            self.conn.execute(
                "DELETE FROM chunks WHERE document_id = ?", (document_id,))
            self._index(document_id, new_version, new_content, actor_id)
            self.conn.execute("""
                UPDATE documents SET content = ?, current_version = ?
                WHERE document_id = ?
            """, (new_content, new_version, document_id))
            self.conn.commit()
            return {"kind": "update", "version": new_version,
                    "verified": None}

        old_vectors = self._vector_ids_for(document_id, old_version)
        request_id = self._log_start(
            "update", actor_id, document_id,
            plan={"old_version": old_version, "new_version": new_version,
                  "old_vector_ids": old_vectors})
        if not self.uses("write_ahead_log"):
            self._unlog(request_id)
        # Index the new version first so the document never disappears from
        # search, then switch current_version atomically.
        self._index(document_id, new_version, new_content, actor_id)
        self.conn.execute("""
            UPDATE documents SET content = ?, current_version = ?
            WHERE document_id = ?
        """, (new_content, new_version, document_id))
        self.conn.commit()
        self._checkpoint("update_after_switch")
        return self._finish_update(request_id)

    def _finish_update(self, request_id):
        row = self._one(
            "SELECT document_id, plan FROM deletion_log WHERE request_id = ?",
            (request_id,))
        document_id, plan = row[0], json.loads(row[1])
        new_version = plan["new_version"]
        if plan["old_vector_ids"]:
            self.collection.delete(ids=plan["old_vector_ids"])
        stale = self.collection.get(where={"$and": [
            {"document_id": document_id},
            {"version": {"$ne": new_version}}]})["ids"]
        if stale:
            self.collection.delete(ids=stale)
        for table in ("lineage", "chunks"):
            self.conn.execute(
                f"DELETE FROM {table} WHERE document_id = ? AND version != ?",
                (document_id, new_version))
        purged = self._purge_cache(document_id)  # answers may be stale now
        self.conn.commit()
        report = {
            "kind": "update",
            "document_id": document_id,
            "version": new_version,
            "cache_entries_purged": purged,
            "remaining_old_chunks": self._count("""
                SELECT COUNT(*) FROM chunks
                WHERE document_id = ? AND version != ?""",
                (document_id, new_version)),
            "remaining_old_vectors": len(self.collection.get(where={"$and": [
                {"document_id": document_id},
                {"version": {"$ne": new_version}}]})["ids"]),
        }
        report["verified"] = (report["remaining_old_chunks"] == 0
                              and report["remaining_old_vectors"] == 0)
        self._log_finish(request_id, report)
        return report

    # ------------------------------- deletion type 2: user-specific data
    def delete_user_data(self, user_id):
        """Right to erasure for one user.

        - Documents they own and share with an editor: ownership moves to the
          longest-standing editor; content stays for the collaborators.
        - Documents they own with no editor: deleted globally (a viewer cannot
          become responsible owner).
        - Their access to other people's documents is revoked.
        - Their query history and cached answers are deleted.
        - Their id is removed from version history and grant records.
        """
        if self.mode != "forgetmerag":
            raise NotImplementedError("Only ForgetMeRAG supports this")
        self._require_user(user_id)
        request_id = self._log_start("user", user_id, target_user_id=user_id)
        transferred, deleted = [], []
        owned = [r[0] for r in self.conn.execute("""
            SELECT document_id FROM permissions
            WHERE user_id = ? AND role = 'owner'""", (user_id,)).fetchall()]
        released = []
        for doc in owned:
            if len(self.owners(doc)) > 1:
                # Another owner remains: drop only this owner's claim.
                self.revoke_access(user_id, doc)
                released.append(doc)
                self._complete_unanimous(doc)
                continue
            editor = self._one("""
                SELECT user_id FROM permissions
                WHERE document_id = ? AND role = 'editor'
                ORDER BY granted_at, user_id LIMIT 1""", (doc,))
            if editor:
                self.transfer_ownership(user_id, doc, editor[0],
                                        commit=False)
                transferred.append((doc, editor[0]))
            else:
                report = self.delete_document(user_id, doc)
                deleted.append((doc, report["verified"]))

        history = [r[0] for r in self.conn.execute(
            "SELECT cache_id FROM answer_cache WHERE user_id = ?",
            (user_id,)).fetchall()]
        self._delete_cache_ids(history)
        self.conn.execute(
            "DELETE FROM permissions WHERE user_id = ?", (user_id,))
        self.conn.execute(
            "DELETE FROM deletion_requests WHERE user_id = ?", (user_id,))
        self.conn.execute("""UPDATE document_versions SET editor_id = NULL
                             WHERE editor_id = ?""", (user_id,))
        self.conn.execute("""UPDATE permissions SET granted_by = NULL
                             WHERE granted_by = ?""", (user_id,))
        self.conn.execute(
            "UPDATE deletion_log SET actor_id = NULL WHERE actor_id = ?",
            (user_id,))
        self.conn.execute("DELETE FROM users WHERE user_id = ?", (user_id,))
        self.conn.commit()

        checks = {
            "users": "SELECT COUNT(*) FROM users WHERE user_id = ?",
            "permissions": "SELECT COUNT(*) FROM permissions "
                           "WHERE user_id = ? OR granted_by = ?",
            "answer_cache": "SELECT COUNT(*) FROM answer_cache "
                            "WHERE user_id = ?",
            "document_versions": "SELECT COUNT(*) FROM document_versions "
                                 "WHERE editor_id = ?",
            "documents_owned": "SELECT COUNT(*) FROM documents "
                               "WHERE owner_id = ?",
        }
        report = {"kind": "user", "transferred": transferred,
                  "released_co_owned": released,
                  "deleted_documents": deleted}
        for name, sql in checks.items():
            params = (user_id,) * sql.count("?")
            report[f"remaining_{name}"] = self._count(sql, params)
        report["verified"] = (
            all(v == 0 for k, v in report.items()
                if k.startswith("remaining_"))
            and all(ok for _, ok in deleted)
        )
        # The log row records the request but keeps no link to the person.
        self.conn.execute(
            "UPDATE deletion_log SET target_user_id = NULL "
            "WHERE request_id = ?", (request_id,))
        self._log_finish(request_id, report)
        return report

    def _complete_unanimous(self, document_id):
        """Under the unanimous policy, if every remaining owner has already
        asked for deletion (e.g. the last holdout erased their account),
        carry it out."""
        if self.co_owner_policy != "unanimous":
            return None
        owners = self.owners(document_id)
        asked = self.deletion_requested_by(document_id)
        if owners and all(o in asked for o in owners):
            return self.delete_document(owners[0], document_id)
        return None

    def physical_scrub(self, chroma_dir=None):
        """Batch job: remove deleted records' leftovers from ChromaDB's own
        files (operation log + free pages). See scrub.py. Run it
        periodically or at shutdown, not after every deletion: VACUUM
        rewrites the whole file."""
        from .scrub import scrub_chroma

        chroma_dir = chroma_dir or getattr(self, "chroma_dir", None)
        if not chroma_dir:
            return {"skipped": "no Chroma persistence directory"}
        result = scrub_chroma(self.collection, chroma_dir)
        self._log_start("physical_scrub", None, plan={})
        self.conn.execute("""
            UPDATE deletion_log SET status = ?, report = ?, completed_at = ?
            WHERE request_id = (SELECT MAX(request_id) FROM deletion_log)
        """, ("completed" if result.get("chroma_healthy_after") else
              "failed", json.dumps(result), time.time()))
        self.conn.commit()
        return result

    def close(self):
        self.conn.close()
