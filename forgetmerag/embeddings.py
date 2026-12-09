"""Embedding functions.

HashingEmbedder is deterministic and needs no model download, so the tests and
experiments are reproducible on any machine. It captures lexical overlap, which
is exactly what canary-based leakage tests need (a query containing a canary
identifier should retrieve the chunk that contains it).

MiniLMEmbedder ("minilm") gives real semantic embeddings (all-MiniLM-L6-v2)
through ChromaDB's bundled ONNX runtime, with no PyTorch needed.
SentenceTransformerEmbedder ("st") is the same model via
sentence-transformers, if that is installed and working.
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

        # First use downloads the model (about 90 MB), then it is cached.
        self.model = SentenceTransformer(model_name)

    def __call__(self, texts):
        return self.model.encode(
            list(texts), normalize_embeddings=True
        ).tolist()


class MiniLMEmbedder:
    """all-MiniLM-L6-v2 via ChromaDB's bundled ONNX runtime: the same model
    as sentence-transformers' default, without PyTorch. The first use
    downloads the model (about 80 MB) into Chroma's cache."""

    name = "minilm-onnx"

    def __init__(self):
        try:
            from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
            self.model = ONNXMiniLM_L6_V2()
        except ImportError:
            from chromadb.utils.embedding_functions import \
                DefaultEmbeddingFunction
            self.model = DefaultEmbeddingFunction()

    def __call__(self, texts):
        vectors = self.model(list(texts))
        return [[float(x) for x in v] for v in vectors]


_LOADED = {}


def make_embedder(kind="hashing"):
    if kind == "hashing":
        return HashingEmbedder()
    if kind in ("st", "sentence-transformers"):
        # Load the neural model once and share it: experiments create
        # hundreds of systems.
        if "st" not in _LOADED:
            try:
                _LOADED["st"] = SentenceTransformerEmbedder()
            except ImportError as error:
                raise RuntimeError(
                    "Semantic embeddings need the sentence-transformers "
                    "package: pip install sentence-transformers") from error
        return _LOADED["st"]
    if kind in ("minilm", "onnx"):
        if "minilm" not in _LOADED:
            try:
                _LOADED["minilm"] = MiniLMEmbedder()
            except ImportError as error:
                raise RuntimeError("The minilm embedder needs chromadb "
                                   "installed") from error
        return _LOADED["minilm"]
    raise ValueError(f"Unknown embedder: {kind}")
