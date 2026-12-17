import itertools
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from forgetmerag import ForgetMeRAG, chroma_available, make_collection  # noqa

BACKENDS = ["memory"] + (["chroma"] if chroma_available() else [])
_names = itertools.count()


@pytest.fixture(params=BACKENDS)
def backend(request):
    return request.param


@pytest.fixture
def make_system(backend):
    systems = []

    def factory(mode="forgetmerag", **options):
        collection = make_collection(
            backend, name=f"test_{next(_names)}", reset=True)
        system = ForgetMeRAG(collection=collection, mode=mode, chunk_size=20,
                             **options)
        systems.append(system)
        return system

    yield factory
    for system in systems:
        system.close()


@pytest.fixture
def team(make_system):
    """Research_Paper shared as in the roadmap: A owner, B editor, C viewer,
    D has no access."""
    rag = make_system()
    a, b, c, d = (rag.add_user(n) for n in "ABCD")
    paper = rag.ingest(a, (
        "Our research paper studies verifiable deletion. "
        "The secret experiment codename is BLUEHERON-7731. "
        "Results show lineage tracking costs under one percent."
    ), title="Research_Paper.pdf")
    rag.share(a, paper, b, "editor")
    rag.share(a, paper, c, "viewer")
    private = rag.ingest(d, (
        "D keeps a private diary. "
        "D's locker combination is MAGENTA-4410."
    ), title="diary.txt")
    return rag, (a, b, c, d), paper, private


def doc_ids(hits):
    return {h["document_id"] for h in hits}
