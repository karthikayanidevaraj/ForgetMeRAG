"""Vector store backends.

Both backends expose the subset of the ChromaDB Collection API that
ForgetMeRAG uses: add, delete, get, query and count. Embeddings are always
computed by ForgetMeRAG and passed in explicitly, so both backends see
identical vectors.

- "chroma": a real ChromaDB collection (persistent if a path is given).
- "memory": a small pure-Python store that mimics Chroma's behaviour. It lets
  the test suite run where chromadb is not installed.
"""

import math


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
    def __init__(self, name="memory"):
        self.name = name
        self._rows = {}  # id -> (embedding, document, metadata)

    def add(self, ids, embeddings, documents=None, metadatas=None):
        documents = documents or [None] * len(ids)
        metadatas = metadatas or [{}] * len(ids)
        for i, e, d, m in zip(ids, embeddings, documents, metadatas):
            if i in self._rows:
                raise ValueError(f"ID already exists: {i}")
            self._rows[i] = (list(e), d, dict(m))

    def upsert(self, ids, embeddings, documents=None, metadatas=None):
        for i in ids:
            self._rows.pop(i, None)
        self.add(ids, embeddings, documents, metadatas)

    def delete(self, ids=None, where=None):
        targets = set(self._select(ids, where))
        for i in targets:
            self._rows.pop(i, None)

    def _select(self, ids=None, where=None):
        candidates = ids if ids is not None else list(self._rows)
        return [
            i for i in candidates
            if i in self._rows and _matches(self._rows[i][2], where)
        ]

    def get(self, ids=None, where=None, include=None):
        selected = self._select(ids, where)
        return {
            "ids": selected,
            "documents": [self._rows[i][1] for i in selected],
            "metadatas": [self._rows[i][2] for i in selected],
        }

    def query(self, query_embeddings, n_results=10, where=None,
              include=None):
        out = {"ids": [], "documents": [], "metadatas": [], "distances": []}
        candidates = self._select(None, where)
        for q in query_embeddings:
            q_norm = math.sqrt(sum(v * v for v in q)) or 1.0
            scored = []
            for i in candidates:
                e = self._rows[i][0]
                e_norm = math.sqrt(sum(v * v for v in e)) or 1.0
                cosine = sum(a * b for a, b in zip(q, e)) / (q_norm * e_norm)
                scored.append((1.0 - cosine, i))
            scored.sort()
            top = scored[:n_results]
            out["ids"].append([i for _, i in top])
            out["documents"].append([self._rows[i][1] for _, i in top])
            out["metadatas"].append([self._rows[i][2] for _, i in top])
            out["distances"].append([d for d, _ in top])
        return out

    def count(self):
        return len(self._rows)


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
