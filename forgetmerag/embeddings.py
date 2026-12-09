"""Embedding functions.

HashingEmbedder is deterministic and needs no model download, so the tests and
experiments are reproducible on any machine. It captures lexical overlap, which
is exactly what canary-based leakage tests need (a query containing a canary
identifier should retrieve the chunk that contains it).

SentenceTransformerEmbedder is optional and gives real semantic embeddings if
`sentence-transformers` is installed. Use it to check that results hold with a
real embedding model.
"""

import hashlib
import math
import re

TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9\-]*")


def tokenize(text):
    return TOKEN_RE.findall(text.lower())


class HashingEmbedder:
    name = "hashing"

    def __init__(self, dim=384):
        self.dim = dim

    def _embed_one(self, text):
        vector = [0.0] * self.dim
        for token in tokenize(text):
            digest = hashlib.md5(token.encode()).digest()
            index = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def __call__(self, texts):
        return [self._embed_one(text) for text in texts]


class SentenceTransformerEmbedder:
    name = "sentence-transformers"

    def __init__(self, model_name="all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)

    def __call__(self, texts):
        return self.model.encode(
            list(texts), normalize_embeddings=True
        ).tolist()


def make_embedder(kind="hashing"):
    if kind == "hashing":
        return HashingEmbedder()
    if kind in ("st", "sentence-transformers"):
        return SentenceTransformerEmbedder()
    raise ValueError(f"Unknown embedder: {kind}")
