"""ForgetMeRAG: verifiable data deletion in Retrieval-Augmented Generation.

    from forgetmerag import ForgetMeRAG, make_collection
    rag = ForgetMeRAG(db_path="app.db",
                      collection=make_collection("chroma", path="chroma"))
    alice = rag.add_user("alice")
    doc = rag.ingest(alice, open("notes.txt").read())
    rag.answer(alice, "What do my notes say about X?")
    report = rag.delete_document(alice, doc, certify=True)
"""

from . import audit
from .embeddings import HashingEmbedder, make_embedder
from .llm import make_generator
from .system import (
    FEATURES,
    MODES,
    AccessDenied,
    ForgetMeRAG,
    SimulatedCrash,
    extractive_generator,
    split_into_chunks,
)
from .vector_backends import InMemoryCollection, chroma_available, make_collection

__all__ = [
    "audit", "FEATURES", "MODES", "AccessDenied", "ForgetMeRAG", "SimulatedCrash",
    "HashingEmbedder", "InMemoryCollection", "chroma_available",
    "extractive_generator", "make_collection", "make_embedder",
    "make_generator", "split_into_chunks",
]
