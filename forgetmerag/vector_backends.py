"""Vector store backends.

Both backends expose the subset of the ChromaDB Collection API that
ForgetMeRAG uses: add, delete, get, query and count. Embeddings are always
computed by ForgetMeRAG and passed in explicitly, so both backends see
identical vectors.

- "chroma": a real ChromaDB collection (persistent if a path is given).
- "memory": a small pure-Python store that mimics Chroma's behaviour. It lets
  the test suite run where chromadb is not installed.
"""

import numpy as np


def _matches(metadata, where):
    if not where:
        return True
    for key, condition in where.items():
        if key == "$and":
            if not all(_matches(metadata, c) for c in condition):
                return False
            continue
        if key == "$or":
            if not any(_matches(metadata, c) for c in condition):
                return False
            continue
        value = metadata.get(key)
        if isinstance(condition, dict):
            for op, operand in condition.items():
                if op == "$in" and value not in operand:
                    return False
                if op == "$nin" and value in operand:
                    return False
                if op == "$eq" and value != operand:
                    return False
                if op == "$ne" and value == operand:
                    return False
        elif value != condition:
            return False
    return True


class InMemoryCollection:
    """Numpy-backed store with Chroma's API (cosine distance). Fast enough
    for tens of thousands of vectors, so scale experiments can run without
    Chroma installed."""

    def __init__(self, name="memory"):
        self.name = name
        self._slot = {}          # id -> row index
        self._ids = []
        self._docs = []
        self._meta = []
        self._emb = None         # (capacity, dim) unit vectors
        self._active = None      # (capacity,) bool

    def _ensure(self, needed, dim):
        if self._emb is None:
            cap = max(1024, needed)
            self._emb = np.zeros((cap, dim), dtype=np.float32)
            self._active = np.zeros(cap, dtype=bool)
        elif needed > len(self._emb):
            cap = max(needed, 2 * len(self._emb))
            emb = np.zeros((cap, self._emb.shape[1]), dtype=np.float32)
            emb[:len(self._emb)] = self._emb
            active = np.zeros(cap, dtype=bool)
            active[:len(self._active)] = self._active
            self._emb, self._active = emb, active

    def add(self, ids, embeddings, documents=None, metadatas=None):
        if not ids:
            return
        documents = documents or [None] * len(ids)
        metadatas = metadatas or [{}] * len(ids)
        vectors = np.asarray(embeddings, dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        vectors = vectors / np.where(norms == 0, 1, norms)
        self._ensure(len(self._ids) + len(ids), vectors.shape[1])
        for i, vec, doc, meta in zip(ids, vectors, documents, metadatas):
            if i in self._slot:
                raise ValueError(f"ID already exists: {i}")
            row = len(self._ids)
            self._slot[i] = row
            self._ids.append(i)
            self._docs.append(doc)
            self._meta.append(dict(meta))
            self._emb[row] = vec
            self._active[row] = True

    def upsert(self, ids, embeddings, documents=None, metadatas=None):
        self.delete(ids=list(ids))
        self.add(ids, embeddings, documents, metadatas)

    def _select(self, ids=None, where=None):
        if ids is not None:
            rows = [self._slot[i] for i in ids if i in self._slot]
        else:
            rows = sorted(self._slot.values())
        if where:
            rows = [r for r in rows if _matches(self._meta[r], where)]
        return rows

    def delete(self, ids=None, where=None):
        for row in self._select(ids, where):
            self._active[row] = False
            del self._slot[self._ids[row]]

    def get(self, ids=None, where=None, include=None):
        rows = self._select(ids, where)
        return {
            "ids": [self._ids[r] for r in rows],
            "documents": [self._docs[r] for r in rows],
            "metadatas": [self._meta[r] for r in rows],
        }

    def query(self, query_embeddings, n_results=10, where=None,
              include=None):
        out = {"ids": [], "documents": [], "metadatas": [], "distances": []}
        if where:
            rows = np.array(self._select(None, where), dtype=np.int64)
        elif self._active is not None:
            rows = np.flatnonzero(self._active)
        else:
            rows = np.array([], dtype=np.int64)
        for q in query_embeddings:
            if len(rows) == 0:
                for key in out:
                    out[key].append([])
                continue
            q = np.asarray(q, dtype=np.float32)
            q = q / (np.linalg.norm(q) or 1.0)
            sims = self._emb[rows] @ q
            k = min(n_results, len(rows))
            top = np.argpartition(-sims, k - 1)[:k]
            top = top[np.argsort(-sims[top], kind="stable")]
            chosen = rows[top]
            out["ids"].append([self._ids[r] for r in chosen])
            out["documents"].append([self._docs[r] for r in chosen])
            out["metadatas"].append([self._meta[r] for r in chosen])
            out["distances"].append([float(1 - sims[t]) for t in top])
        return out

    def count(self):
        return len(self._slot)


def chroma_available():
    try:
        import chromadb  # noqa: F401
        return True
    except ImportError:
        return False


def make_collection(backend="chroma", path=None, name="forgetmerag",
                    reset=False):
    """Create or open a vector collection.

    backend="auto" uses Chroma when it is installed, otherwise memory.
    reset=True drops an existing Chroma collection with the same name.
    """
    if backend == "auto":
        backend = "chroma" if chroma_available() else "memory"
    if backend == "memory":
        return InMemoryCollection(name)
    if backend == "chroma":
        import chromadb

        if path:
            client = chromadb.PersistentClient(path=path)
        else:
            client = chromadb.EphemeralClient()
        if reset:
            try:
                client.delete_collection(name)
            except Exception:
                pass
        return client.get_or_create_collection(
            name=name,
            embedding_function=None,
            metadata={"hnsw:space": "cosine"},
        )
    raise ValueError(f"Unknown backend: {backend}")
